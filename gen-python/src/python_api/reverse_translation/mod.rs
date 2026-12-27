mod graph;

use std::collections::{BTreeMap, HashMap, HashSet};

use r#gen::{
    graphs::{
        graph_search::{GenGraphMatcher, SequenceKind},
        translation::CodonTable,
    },
    views::annotation_track::LoadedNodeSlices,
};
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
use gen_graph::{GraphNode, GraphNodeSlice, all_reachable_nodes};
use gen_models::{
    block_group::BlockGroup,
    db::DbContext,
    locus::GraphLocus,
    operations::{OperationInfo, OperationSummary},
    sequence::reverse_complement,
};
use petgraph::{algo::toposort, visit::Reversed};
use pyo3::{
    Bound, FromPyObject, IntoPyObject, PyAny, PyResult, Python,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    types::PyAnyMethods as _,
};

use self::graph::{ProteinGraph, Reference, check_destination, reverse_translate_graph};
use super::{
    block_group::PySequenceGraph, graph_read::current_graph, graph_search::PyGraphLocus,
    repository::run_context_operation_write,
};

pub(super) struct ReverseTranslationOptions<'py, 'options> {
    pub constraints: Option<Bound<'py, PyAny>>,
    pub objectives: Option<Bound<'py, PyAny>>,
    pub codon_table: u8,
    pub seed: Option<u32>,
    pub output_collection: &'options str,
    pub name: Option<&'options str>,
}

// Python integers preserve the ordering of Gen's 128-bit IDs without string keys.
fn python_id(id: HashId) -> u128 {
    u128::from_be_bytes(id.0)
}

#[derive(Eq, IntoPyObject, Ord, PartialEq, PartialOrd)]
struct GraphSlice(u128, i64, i64);

impl From<GraphNode> for GraphSlice {
    fn from(node: GraphNode) -> Self {
        Self(
            python_id(node.node_id),
            node.sequence_start,
            node.sequence_end,
        )
    }
}

fn route_blocks(slices: &[GraphNodeSlice]) -> Vec<GraphSlice> {
    slices
        .iter()
        .map(|slice| GraphSlice::from(slice.block))
        .collect()
}

#[derive(Eq, IntoPyObject, Ord, PartialEq, PartialOrd)]
struct Link(GraphSlice, GraphSlice, bool, Vec<u128>, u128);

#[derive(FromPyObject)]
struct EnzymeSite(String, String, i8);

#[derive(FromPyObject)]
struct OptimizedPaths(HashMap<u128, String>, Option<Vec<u128>>, Vec<EnzymeSite>);

impl ProteinGraph {
    /// Reuse the live edge records in stored path order. If an edit retired any
    /// of them, the planner must infer both the reference and its edge IDs.
    fn live_reference(
        &mut self,
        source: &PySequenceGraph,
        loaded: &LoadedNodeSlices,
    ) -> PyResult<Option<Vec<GraphSlice>>> {
        let Some(path) = self.reference.as_ref() else {
            return Ok(None);
        };
        let edges = self
            .edges
            .iter()
            .map(|entry| (entry.edge.id, &entry.edge))
            .collect::<HashMap<_, _>>();
        if path.edges.is_empty() || path.edges.iter().any(|id| !edges.contains_key(id)) {
            self.reference = None;
            return Ok(None);
        }
        let locus = source.locus_from_path_edges(path.edges.iter().map(|id| edges[id]));
        Ok(Some(route_blocks(&locus.live_slices(loaded, source)?)))
    }

    fn links(&self) -> Vec<Link> {
        let reference_edges = self
            .reference
            .iter()
            .flat_map(|path| &path.edges)
            .copied()
            .collect::<HashSet<_>>();
        let variant_edges = self
            .edges
            .iter()
            .filter(|entry| {
                let edge = &entry.edge;
                !reference_edges.contains(&edge.id)
                    && (edge.source_node_id != edge.target_node_id
                        || edge.source_coordinate != edge.target_coordinate)
            })
            .map(|entry| entry.edge.id)
            .collect::<HashSet<_>>();
        let mut links = self
            .graph
            .all_edges()
            .map(|(source, target, weights)| {
                let mut variants = weights
                    .iter()
                    .filter(|weight| variant_edges.contains(&weight.edge_id))
                    .map(|weight| python_id(weight.edge_id))
                    .collect::<Vec<_>>();
                variants.sort_unstable();
                variants.dedup();
                let off_reference = weights.iter().all(|weight| {
                    variant_edges.contains(&weight.edge_id)
                        && (self.reference.is_some() || weight.chromosome_index != 0)
                });
                let preferred = weights
                    .iter()
                    .min_by_key(|weight| (weight.chromosome_index != 0, weight.edge_id))
                    .expect("should have a stored edge for every live link");
                Link(
                    source.into(),
                    target.into(),
                    off_reference,
                    variants,
                    python_id(preferred.edge_id),
                )
            })
            .collect::<Vec<_>>();
        links.sort_unstable();
        links
    }

    fn optimize(
        &mut self,
        py: Python<'_>,
        options: &ReverseTranslationOptions<'_, '_>,
        reference: Option<Vec<GraphSlice>>,
        paths: &[GraphLocus],
    ) -> PyResult<(HashMap<HashId, String>, Vec<EnzymeSite>)> {
        let mut proteins = BTreeMap::new();
        for (&node_id, protein) in &self.proteins {
            proteins.insert(python_id(node_id), protein.to_ascii_uppercase());
        }
        // Only the distinction between clipped and whole loci affects completion.
        // Keep the exact offsets here for projection onto the identical DNA topology.
        let selections = paths
            .iter()
            .map(|path| {
                let clipped = path
                    .slices
                    .iter()
                    .any(|slice| slice.start != 0 || slice.end != slice.block.length() as usize);
                (route_blocks(&path.slices), clipped)
            })
            .collect::<Vec<_>>();
        let termini = (python_id(PATH_START_NODE_ID), python_id(PATH_END_NODE_ID));
        let optimize = py.import("gen._reverse_translation")?.getattr("optimize")?;
        let OptimizedPaths(dna, inferred, sites) = optimize
            .call1((
                proteins,
                options.codon_table,
                reference,
                self.links(),
                selections,
                termini,
                &options.constraints,
                &options.objectives,
                options.seed,
            ))?
            .extract::<OptimizedPaths>()?;
        if let Some(edges) = inferred {
            self.reference = Some(Reference {
                name: self.source.name.clone(),
                edges: edges
                    .into_iter()
                    .map(|id| HashId(id.to_be_bytes()))
                    .collect(),
            });
        }
        Ok((
            dna.into_iter()
                .map(|(id, sequence)| (HashId(id.to_be_bytes()), sequence))
                .collect(),
            sites,
        ))
    }
}

/// Validate paths before optimization and project them before committing the DNA graph.
pub(super) fn backtranslate<'py>(
    py: Python<'py>,
    source: &PySequenceGraph,
    options: ReverseTranslationOptions<'py, '_>,
    paths: &[PyGraphLocus],
) -> PyResult<(BlockGroup, Vec<GraphLocus>)> {
    let context = source.require_context("reverse translation")?;
    // Keep forward and reverse translation on the same supported NCBI codes.
    if CodonTable::ncbi(options.codon_table).is_none() {
        return Err(PyValueError::new_err(format!(
            "Unknown NCBI codon table id {}",
            options.codon_table
        )));
    }
    run_context_operation_write(
        context,
        |context| {
            let conn = context.graph().conn();
            let default_name = format!("{} (DNA)", source.name);
            let name = options.name.unwrap_or(&default_name);
            let check_output =
                || check_destination(conn, options.output_collection, &source.sample_name, name);
            check_output()?;
            let mut prepared = ProteinGraph::load(conn, context.workspace(), &source.id)?;
            // Share the live index for the reference and every selected locus.
            let loaded = LoadedNodeSlices::new(&prepared.graph);
            let reference = prepared.live_reference(source, &loaded)?;
            let mut projected = live_paths(source, &loaded, paths)?;
            let changes = conn.total_changes();
            let (assignments, sites) = prepared.optimize(py, &options, reference, &projected)?;
            // Python iterators and specifications can write to this transaction.
            if conn.total_changes() != changes {
                check_output()?;
            }
            let (graph, mapping) = reverse_translate_graph(
                conn,
                &prepared,
                &assignments,
                options.output_collection,
                name,
            )?;
            project_paths(&mut projected, &mapping)?;
            if !sites.is_empty() {
                check_sites(context, &graph.id, &sites)?;
            }
            let summary = OperationSummary::new(
                OperationInfo {
                    files: vec![],
                    description: "reverse translate protein graph".to_string(),
                },
                format!(" {}: DNA sequence graph derived from protein", graph.name),
            );
            Ok(((graph, projected), summary))
        },
        |error| PyRuntimeError::new_err(error.to_string()),
    )
}

fn check_sites(context: &DbContext, graph_id: &HashId, sites: &[EnzymeSite]) -> PyResult<()> {
    let mut graph = current_graph(context, graph_id)?;
    let end = PySequenceGraph::sentinel(&graph, PATH_END_NODE_ID)?;
    let can_finish = all_reachable_nodes(Reversed(&graph), &[end]);
    for node in graph
        .nodes()
        .filter(|node| !can_finish.contains(node))
        .collect::<Vec<_>>()
    {
        graph.remove_node(node);
    }
    // Only cycles can force a block revisit when completing a local hit.
    let cyclic = toposort(&graph, None).is_err();
    let mut matcher = GenGraphMatcher::new(context.graph().conn(), context.workspace(), graph);
    for EnzymeSite(name, sequence, strand) in sites {
        matcher.set_sequence_kind(if *strand == 0 {
            SequenceKind::Dna
        } else {
            SequenceKind::SsDna
        });
        let reverse = (*strand == -1).then(|| reverse_complement(sequence.as_bytes()));
        let query = reverse.as_deref().unwrap_or(sequence.as_bytes());
        let found = if cyclic {
            matcher.contains_on_simple_path(query, end)
        } else {
            matcher.contains(query)
        };
        if found {
            return Err(PyValueError::new_err(format!(
                "Forbidden restriction site across the DNA graph: {name} ({sequence})"
            )));
        }
    }
    Ok(())
}

pub(super) fn path_inputs(values: &Bound<'_, PyAny>) -> PyResult<Vec<PyGraphLocus>> {
    values
        .try_iter()?
        .enumerate()
        .map(|(index, value)| {
            value?.extract().map_err(|_| {
                PyTypeError::new_err(format!("Expected a Locus for the path at index {index}"))
            })
        })
        .collect()
}

/// Resolve all loci against the same snapshot used for optimization. A saved
/// range can still exist after an edit removes the link to the next range.
fn live_paths(
    source: &PySequenceGraph,
    loaded: &LoadedNodeSlices,
    paths: &[PyGraphLocus],
) -> PyResult<Vec<GraphLocus>> {
    let workspace = source
        .require_context("reverse_translate_with_paths()")?
        .workspace();
    let mut resolved = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        // IDs are deterministic across repositories and sample copies share nodes.
        if !path.sequence_graph().is_some_and(|owner| {
            owner.id == source.id
                && owner
                    .context
                    .as_ref()
                    .is_some_and(|context| context.workspace() == workspace)
        }) {
            return Err(PyValueError::new_err(format!(
                "Path at index {index} does not belong to this graph"
            )));
        }
        let mut slices = path.live_slices(loaded, source).map_err(|error| {
            PyValueError::new_err(format!("Invalid path at index {index}: {error}"))
        })?;
        // Exact and protein searches leave the strand unspecified.
        if slices.is_empty()
            || slices
                .iter()
                .any(|slice| !matches!(slice.strand, Strand::Forward | Strand::Unknown))
        {
            return Err(PyValueError::new_err(format!(
                "Expected a non-empty forward path at index {index}"
            )));
        }
        // The route planner checks every join against the live graph, including
        // hidden routing blocks. Only the two outer ends may be clipped.
        if slices
            .windows(2)
            .any(|pair| pair[0].end != pair[0].block.length() as usize || pair[1].start != 0)
        {
            return Err(PyValueError::new_err(format!(
                "Path at index {index} is disconnected in the current graph"
            )));
        }
        for slice in &mut slices {
            slice.strand = Strand::Forward;
        }
        resolved.push(GraphLocus { slices });
    }
    Ok(resolved)
}

fn project_paths(paths: &mut [GraphLocus], mapping: &HashMap<HashId, HashId>) -> PyResult<()> {
    for (index, locus) in paths.iter_mut().enumerate() {
        for slice in &mut locus.slices {
            // Both the live block and its local slice scale by a codon.
            let block = &mut slice.block;
            block.node_id = *mapping.get(&block.node_id).ok_or_else(|| {
                PyValueError::new_err(format!("Path at index {index} has no DNA counterpart"))
            })?;
            block.sequence_start *= 3;
            block.sequence_end *= 3;
            slice.start *= 3;
            slice.end *= 3;
        }
    }
    Ok(())
}
