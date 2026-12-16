use std::collections::{HashMap, HashSet};

use r#gen::graphs::translation::CodonTable;
use gen_core::{
    HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, is_terminal,
};
use gen_graph::GenGraph;
use gen_models::{
    block_group::{BlockGroup, BlockGroupError, NewBlockGroup},
    block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
    db::GraphConnection,
    edge::{Edge, EdgeData},
    errors::QueryError,
    operations::{OperationInfo, OperationSummary},
    path::Path,
    sample::{NewSample, Sample},
};
use pyo3::{
    PyResult,
    exceptions::{PyRuntimeError, PyValueError},
    pymethods,
};

use super::{
    block_group::PySequenceGraph, graph_node::PyGraphNode, graph_read::current_graph,
    hash_id::PyHashId, repository::run_context_operation_write, sample::PySample,
    utils::block_group_err_to_pyerr,
};

// Edge membership loses traversal order. Check that rebuilding the child cannot
// introduce a branch or cycle through shared slice boundaries.
fn linear_edges(graph: &GenGraph) -> PyResult<Vec<HashId>> {
    let mut ids = Vec::new();
    let invalid = || PyValueError::new_err("Selection does not form a single linear graph");
    let mut node = graph
        .nodes()
        .find(|node| node.node_id == PATH_START_NODE_ID)
        .ok_or_else(invalid)?;
    let mut visited = HashSet::new();
    while node.node_id != PATH_END_NODE_ID {
        let mut outgoing = graph.edges(node);
        let (_, target, weights) = outgoing.next().ok_or_else(invalid)?;
        if !visited.insert(node) || outgoing.next().is_some() || weights.len() != 1 {
            return Err(invalid());
        }
        ids.push(weights[0].edge_id);
        node = target;
    }
    Ok(ids)
}

/// Retain the reference for coordinate lookup and history rendering without adding
/// alternatives to the sample's active traversal.
fn store_history(
    conn: &GraphConnection,
    child_id: HashId,
    ids: &[HashId],
    backbone: &[HashId],
    available: &HashMap<HashId, Edge>,
) {
    let selected = ids.iter().copied().collect::<HashSet<_>>();
    let mut history = backbone
        .iter()
        .copied()
        .filter(|id| !selected.contains(id))
        .collect::<HashSet<_>>();
    // A cut inside a reference node needs a retired continuation at the
    // cut port even when both terminal edges are shared with the selection.
    let mut spans = HashMap::new();
    for pair in backbone.windows(2) {
        let incoming_edge = &available[&pair[0]];
        let outgoing_edge = &available[&pair[1]];
        spans
            .entry(incoming_edge.target_node_id)
            .or_insert_with(Vec::new)
            .push((
                incoming_edge.target_coordinate,
                outgoing_edge.source_coordinate,
            ));
    }
    let mut markers = HashSet::new();
    for id in ids {
        let edge = &available[id];
        for (node, coordinate, strand) in [
            (
                edge.source_node_id,
                edge.source_coordinate,
                edge.source_strand,
            ),
            (
                edge.target_node_id,
                edge.target_coordinate,
                edge.target_strand,
            ),
        ] {
            if spans.get(&node).is_some_and(|ranges| {
                ranges
                    .iter()
                    .any(|&(start, end)| start < coordinate && coordinate < end)
            }) {
                let marker = EdgeData {
                    source_node_id: node,
                    source_coordinate: coordinate,
                    source_strand: strand,
                    target_node_id: node,
                    target_coordinate: coordinate,
                    target_strand: strand,
                };
                if !selected.contains(&marker.id_hash()) {
                    markers.insert(marker);
                }
            }
        }
    }
    if !markers.is_empty() {
        history.extend(Edge::bulk_create(
            conn,
            &markers.into_iter().collect::<Vec<_>>(),
        ));
    }
    let retired = history
        .into_iter()
        .map(|edge_id| BlockGroupEdgeData {
            block_group_id: child_id,
            edge_id,
            chromosome_index: PRESERVE_EDIT_SITE_CHROMOSOME_INDEX,
            phased: 0,
        })
        .collect::<Vec<_>>();
    if !retired.is_empty() {
        BlockGroupEdge::bulk_create(conn, &retired);
    }
}

#[pymethods]
impl PySequenceGraph {
    fn _path_terminals(&self) -> (PyHashId, PyHashId) {
        (
            PyHashId::new(PATH_START_NODE_ID),
            PyHashId::new(PATH_END_NODE_ID),
        )
    }

    fn _linear_edges(&self) -> PyResult<Vec<PyHashId>> {
        let graph = current_graph(self.require_context("linear traversal")?, &self.id)?;
        Ok(linear_edges(&graph)?
            .into_iter()
            .map(PyHashId::new)
            .collect())
    }

    // A reference can span a retired interval which no longer exists as one live graph node.
    fn _reference_route(&self) -> PyResult<Option<(Vec<PyGraphNode>, Vec<PyHashId>)>> {
        let conn = self.require_context("reference path")?.graph().conn();
        let path = match BlockGroup::get_current_path(conn, &self.id, None) {
            Ok(path) => path,
            Err(BlockGroupError::QueryError(QueryError::ResultsNotFound(_))) => return Ok(None),
            Err(error) => return Err(block_group_err_to_pyerr(error)),
        };
        let nodes = path
            .coordinate_blocks(conn, None)
            .into_iter()
            .filter(|block| !is_terminal(block.node_id))
            .map(|block| {
                PyGraphNode::new(block.node_id, block.sequence_start, block.sequence_end)
                    .with_context(self.context.clone())
            })
            .collect();
        let edges = Path::edge_ids_for_path(conn, &path.id, None)
            .into_iter()
            .map(PyHashId::new)
            .collect();
        Ok(Some((nodes, edges)))
    }

    fn _translate_sequence(&self, sequence: &str, table: u8) -> PyResult<String> {
        let code =
            CodonTable::ncbi(table).ok_or_else(|| PyValueError::new_err("Unknown codon table"))?;
        Ok(sequence
            .as_bytes()
            .chunks_exact(3)
            .map(|codon| char::from(code.translate_codon(codon)))
            .collect())
    }

    #[tracing::instrument(skip_all, fields(path_count = paths.len()))]
    fn _materialize_paths(
        &self,
        paths: Vec<(String, Vec<PyHashId>, String)>,
        reference: Vec<PyHashId>,
    ) -> PyResult<Vec<PySample>> {
        let context = self.require_context("materialize")?;
        run_context_operation_write(
            context,
            |context| {
                let conn = context.graph().conn();
                let reference = reference
                    .iter()
                    .map(PyHashId::gen_hash_id)
                    .collect::<PyResult<Vec<_>>>()?;
                let available = BlockGroupEdge::edges_for_block_group(conn, &self.id, None)
                    .into_iter()
                    .map(|entry| (entry.edge.id, entry.edge))
                    .collect::<HashMap<_, _>>();
                if reference.iter().any(|id| !available.contains_key(id)) {
                    return Err(PyValueError::new_err(
                        "Reference contains missing graph edges",
                    ));
                }
                let mut samples = Vec::new();
                for (name, edges, sequence) in paths {
                    let ids = edges
                        .iter()
                        .map(PyHashId::gen_hash_id)
                        .collect::<PyResult<Vec<_>>>()?;
                    if ids.is_empty() || ids.iter().any(|id| !available.contains_key(id)) {
                        return Err(PyValueError::new_err("Path contains missing graph edges"));
                    }
                    Sample::create(
                        conn,
                        NewSample {
                            name: &name,
                            ..Default::default()
                        },
                    )
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    let child = BlockGroup::create(
                        conn,
                        NewBlockGroup {
                            collection_name: &self.collection_name,
                            sample_name: &name,
                            name: &self.name,
                            parent_block_group_id: Some(&self.id),
                            ..Default::default()
                        },
                    )
                    .map_err(block_group_err_to_pyerr)?;
                    // A selected traversal has no competing alleles in its new sample.
                    let memberships = ids
                        .iter()
                        .map(|id| BlockGroupEdgeData {
                            block_group_id: child.id,
                            edge_id: *id,
                            chromosome_index: 0,
                            phased: 0,
                        })
                        .collect::<Vec<_>>();
                    BlockGroupEdge::bulk_create(conn, &memberships);
                    let graph = current_graph(context, &child.id)?;
                    if linear_edges(&graph)? != ids
                        || BlockGroup::get_all_sequences(conn, context.workspace(), &child.id, true)
                            .map_err(block_group_err_to_pyerr)?
                            != HashSet::from([sequence])
                    {
                        return Err(PyValueError::new_err(
                            "Stored traversal differs from selection",
                        ));
                    }
                    let backbone = if reference.is_empty() {
                        &ids
                    } else {
                        &reference
                    };
                    if ids != *backbone {
                        store_history(conn, child.id, &ids, backbone, &available);
                    }
                    Path::create(conn, &self.name, &child.id, backbone)
                        .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    samples.push(PySample::new(
                        self.collection_name.clone(),
                        name,
                        context.clone(),
                    ));
                }
                let summary = OperationSummary::new(
                    OperationInfo {
                        files: vec![],
                        description: "materialize paths".to_string(),
                    },
                    format!("Created {} samples from {}", samples.len(), self.name),
                );
                Ok((samples, summary))
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }
}
