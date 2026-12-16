mod codon_usage;
mod graph;

use alloc::collections::BTreeMap;
use std::collections::{HashMap, HashSet};

use r#gen::graphs::translation::CodonTable;
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, is_terminal};
use gen_graph::GraphNode;
use gen_models::{
    Direction,
    block_group::BlockGroup,
    block_group_edge::BlockGroupEdge,
    db::DbContext,
    operations::{OperationInfo, OperationSummary},
    path::{Path, PathSelect},
};
use petgraph::algo::kosaraju_scc;
use pyo3::{
    Bound, IntoPyObject, PyAny, PyResult, Python,
    exceptions::{PyRuntimeError, PyValueError},
    types::{PyAnyMethods as _, PyDict, PyDictMethods as _},
};

use self::{
    codon_usage::CodonUsage,
    graph::{load_protein_nodes, reverse_translate_with_edges},
};
use super::repository::run_context_operation_write;

pub(super) struct ReverseTranslationOptions<'py, 'options> {
    pub constraints: Option<Bound<'py, PyAny>>,
    pub objectives: Option<Bound<'py, PyAny>>,
    pub kazusa: Option<&'options str>,
    pub codon_table: u8,
    pub output_collection: &'options str,
    pub name: Option<&'options str>,
}

#[derive(Eq, IntoPyObject, Ord, PartialEq, PartialOrd)]
struct GraphSlice(String, i64, i64);

fn graph_slice(node: GraphNode) -> GraphSlice {
    GraphSlice(
        node.node_id.to_string(),
        node.sequence_start,
        node.sequence_end,
    )
}

pub(super) fn backtranslate<'py>(
    py: Python<'py>,
    context: &DbContext,
    graph_id: &HashId,
    options: ReverseTranslationOptions<'py, '_>,
) -> PyResult<(BlockGroup, Bound<'py, PyDict>)> {
    let optimize = py.import("gen._reverse_translation")?.getattr("optimize")?;
    let genetic_code = CodonTable::ncbi(options.codon_table).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Unknown NCBI codon table id {}",
            options.codon_table
        ))
    })?;
    let usage = match options.kazusa {
        Some(table) => CodonUsage::from_kazusa(table, genetic_code)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
        None => CodonUsage::from_genetic_code(genetic_code),
    };
    run_context_operation_write(
        context,
        |context| {
            let conn = context.graph().conn();
            let workspace = context.workspace();
            let edges = BlockGroupEdge::edges_for_block_group(conn, graph_id, None);
            let source_proteins = load_protein_nodes(conn, workspace, &edges)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let mut proteins = BTreeMap::new();
            let mut choices = BTreeMap::new();
            for (node_id, protein) in source_proteins {
                let protein = protein.to_ascii_uppercase();
                usage
                    .validate_protein(&protein)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                for residue in protein.bytes() {
                    choices
                        .entry(char::from(residue).to_string())
                        .or_insert_with(|| {
                            usage
                                .candidates(residue)
                                .iter()
                                .filter(|entry| entry.frequency > 0.0)
                                .map(|entry| (entry.codon.clone(), entry.frequency))
                                .collect::<Vec<_>>()
                        });
                }
                proteins.insert(node_id.to_string(), (node_id, protein));
            }
            let reference_path = Path::select(conn)
                .block_group_id(*graph_id)
                .order_by(PathSelect::CreatedOn, Direction::Desc)
                .order_by(PathSelect::Id, Direction::Desc)
                .limit(1)
                .load()
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
                .into_iter()
                .next();
            let reference_edges: HashSet<_> = reference_path
                .as_ref()
                .into_iter()
                .flat_map(|path| Path::edge_ids_for_path(conn, &path.id, None))
                .collect();
            let reference = reference_path.as_ref().map(|path| {
                path.coordinate_blocks(conn, None)
                    .into_iter()
                    .filter(|block| !is_terminal(block.node_id))
                    .map(|block| {
                        (
                            block.node_id.to_string(),
                            block.sequence_start,
                            block.sequence_end,
                        )
                    })
                    .collect::<Vec<_>>()
            });
            let graph = BlockGroup::get_graph(conn, workspace, graph_id, None)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            let variant_edges: HashSet<_> = edges
                .iter()
                .filter(|entry| {
                    let edge = &entry.edge;
                    !reference_edges.contains(&edge.id)
                        && (edge.source_node_id != edge.target_node_id
                            || edge.source_coordinate != edge.target_coordinate)
                })
                .map(|entry| entry.edge.id)
                .collect();
            let mut links = graph
                .all_edges()
                .map(|(source, target, weights)| {
                    let mut variants = weights
                        .iter()
                        .filter(|weight| variant_edges.contains(&weight.edge_id))
                        .map(|weight| weight.edge_id.to_string())
                        .collect::<Vec<_>>();
                    variants.sort_unstable();
                    variants.dedup();
                    let off_reference = weights.iter().all(|weight| {
                        variant_edges.contains(&weight.edge_id)
                            && (reference.is_some() || weight.chromosome_index != 0)
                    });
                    let preferred_edge = weights
                        .iter()
                        .min_by_key(|weight| (weight.chromosome_index != 0, weight.edge_id))
                        .map(|weight| weight.edge_id.to_string());
                    (
                        graph_slice(source),
                        graph_slice(target),
                        off_reference,
                        variants,
                        preferred_edge,
                    )
                })
                .collect::<Vec<_>>();
            links.sort_unstable();
            let cyclic_components = kosaraju_scc(&graph)
                .into_iter()
                .filter(|component| {
                    component.len() > 1 || graph.contains_edge(component[0], component[0])
                })
                .map(|component| component.into_iter().map(graph_slice).collect::<Vec<_>>())
                .collect::<Vec<_>>();

            let protein_strings = proteins
                .iter()
                .map(|(key, (_, protein))| (key, protein))
                .collect::<BTreeMap<_, _>>();
            let termini = (PATH_START_NODE_ID.to_string(), PATH_END_NODE_ID.to_string());
            let (mut dna, report): (HashMap<String, String>, Bound<'py, PyDict>) = optimize
                .call1((
                    protein_strings,
                    choices,
                    reference,
                    links,
                    cyclic_components,
                    termini,
                    options.constraints,
                    options.objectives,
                    options.kazusa.is_some(),
                ))?
                .extract()?;
            if dna.len() != proteins.len() {
                return Err(PyRuntimeError::new_err(
                    "Expected a DNA assignment for every protein node",
                ));
            }
            let assignments = proteins
                .into_iter()
                .map(|(key, (node_id, _))| {
                    dna.remove(&key)
                        .map(|sequence| (node_id, sequence))
                        .ok_or_else(|| {
                            PyRuntimeError::new_err(format!(
                                "Missing DNA assignment for node {key}"
                            ))
                        })
                })
                .collect::<PyResult<_>>()?;
            let (graph, mapping) = reverse_translate_with_edges(
                conn,
                workspace,
                graph_id,
                &usage,
                &assignments,
                options.output_collection,
                options.name,
            )
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
            report.set_item(
                "edge_mapping",
                mapping
                    .into_iter()
                    .map(|(source, target)| (source.to_string(), target.to_string()))
                    .collect::<HashMap<_, _>>(),
            )?;
            let summary = OperationSummary::new(
                OperationInfo {
                    files: vec![],
                    description: "reverse translate protein graph".to_string(),
                },
                format!(" {}: DNA sequence graph derived from protein", graph.name),
            );
            Ok(((graph, report), summary))
        },
        |error| PyRuntimeError::new_err(error.to_string()),
    )
}
