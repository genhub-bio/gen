//! Recover the stored edges of a complete locus without modifying the live graph.

use r#gen::views::annotation_track::LoadedNodeSlices;
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
use gen_graph::GenGraph;
use gen_models::path::Path;
use pyo3::{PyResult, exceptions::PyValueError};

use super::{create_path, edit_error, edit_summary, run_context_operation_write};
use crate::python_api::{
    block_group::PySequenceGraph,
    graph_read::{current_graph, current_path, forward_edge, shortest_route_through},
    graph_search::PyGraphLocus,
    locus::GraphLocusExt,
    position::is_routing_block,
    utils::block_group_err_to_pyerr,
};

fn path_edges(
    owner: &PySequenceGraph,
    graph: &GenGraph,
    path: &PyGraphLocus,
) -> PyResult<Vec<HashId>> {
    let invalid =
        || PyValueError::new_err("path must be a complete live route from source to sink");
    let slices = path.live_slices(&LoadedNodeSlices::new(graph), owner)?;
    let mut previous = PySequenceGraph::sentinel(graph, PATH_START_NODE_ID)?;
    let sink = PySequenceGraph::sentinel(graph, PATH_END_NODE_ID).map_err(|_| invalid())?;
    for slice in &slices {
        if !matches!(slice.strand, Strand::Forward | Strand::Unknown) {
            return Err(PyValueError::new_err("path must follow the forward strand"));
        }
        if slice.start != 0 || slice.end != slice.block.length() as usize {
            return Err(invalid());
        }
    }

    let mut edges = Vec::with_capacity(slices.len() + 1);
    for next in slices.iter().map(|slice| slice.block).chain([sink]) {
        if forward_edge(graph, previous, next) {
            edges.push(graph[(previous, next)][0].edge_id);
        } else {
            // Search hits and composed loci omit junctions. Reconstruct only zero-width
            // steps so a missing edge can never be repaired by adding unrequested bases.
            let route = shortest_route_through(graph, previous, next, is_routing_block)
                .filter(|route| route.len() > 1)
                .ok_or_else(invalid)?;
            let mut last = None;
            for pair in route.windows(2) {
                let edge = graph[(pair[0], pair[1])][0].edge_id;
                // Both halves of a connection through a junction can share one stored edge.
                if last != Some(edge) {
                    edges.push(edge);
                    last = Some(edge);
                }
            }
        }
        previous = next;
    }
    Ok(edges)
}

pub(crate) fn set_path(owner: &PySequenceGraph, path: &PyGraphLocus) -> PyResult<()> {
    let context = owner.require_context("set_path")?;
    run_context_operation_write(
        context,
        |context| {
            let conn = context.graph().conn();
            let graph = current_graph(context, &owner.id)?;
            let edges = path_edges(owner, &graph, path)?;
            if let Some(current) = current_path(conn, &owner.id)? {
                // Connections can split a block without changing the route. Compare
                // positions after validating the joins, treating unstranded search
                // hits as forward just as path_edges does.
                let mut selected = path.graph_locus();
                for slice in &mut selected.slices {
                    slice.strand = Strand::Forward;
                }
                let stored = Path::edges_for_path(conn, &current.id, None);
                if owner.locus_from_path_edges(&stored).graph_locus() == selected.canonical() {
                    return Ok(((), None));
                }
                create_path(conn, &current, edges)?;
            } else {
                Path::create(conn, &owner.name, &owner.id, &edges)
                    .map_err(|error| block_group_err_to_pyerr(error.into()))?;
            }
            let summary = edit_summary(None, || {
                format!("{}: set_path in sample '{}'", owner.name, owner.sample_name)
            });
            Ok(((), Some(summary)))
        },
        edit_error,
    )
}
