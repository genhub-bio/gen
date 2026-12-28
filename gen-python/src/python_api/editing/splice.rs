use std::collections::HashSet;

use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, RESOLVED_JUNCTION_CHROMOSOME_INDEX, is_terminal,
};
use gen_graph::{GenGraph, GraphNode};
use gen_models::{
    block_group_edge::AugmentedEdge,
    db::GraphConnection,
    edge::{Edge, EdgeData},
    path::Path,
};
use pyo3::{
    PyResult,
    exceptions::{PyRuntimeError, PyValueError},
};

use super::{
    Edit, EditPlan, Port, TargetInterval, TargetSite, enclosed_blocks,
    fragment::{Fragment, record_route, reference_flank},
};
use crate::python_api::block_group::PySequenceGraph;

fn runtime_error(error: impl core::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// Compare node-local slices on every route, including alternatives. A match
/// inside the cut is harmless, but a second match outside would reuse a base
/// twice. The two retained flanks can belong to the same block.
fn overlaps_retained(
    graph: &GenGraph,
    plan: &EditPlan,
    replaced: &HashSet<GraphNode>,
    donor: &mut [GraphNode],
) -> bool {
    // Blocks of one node partition its sequence, so only the last block
    // starting before the end of a retained slice can overlap it.
    donor.sort_unstable();
    let overlaps = |block: GraphNode| {
        if is_terminal(block.node_id) || block.length() <= 0 {
            return false;
        }
        let end = donor.partition_point(|other| {
            (other.node_id, other.sequence_start) < (block.node_id, block.sequence_end)
        });
        donor[..end]
            .iter()
            .rev()
            .take_while(|other| other.node_id == block.node_id)
            .find(|other| other.length() > 0)
            .is_some_and(|other| other.sequence_end > block.sequence_start)
    };
    graph
        .nodes()
        .filter(|block| !replaced.contains(block))
        .any(overlaps)
        || plan.lefts.iter().any(|left| {
            overlaps(GraphNode {
                sequence_end: left.coordinate,
                ..left.block
            })
        })
        || plan.rights.iter().any(|right| {
            overlaps(GraphNode {
                sequence_start: right.coordinate,
                ..right.block
            })
        })
}

/// Decide identity before mapping graph edges, path edges and annotations.
/// Only a two-sided replacement frees positions for reuse.
pub(super) fn prepare_nodes(
    graph: &GenGraph,
    plan: &mut EditPlan,
    site: &TargetSite<'_>,
    fragment: &mut Fragment<'_>,
) -> PyResult<()> {
    let mut replaced = if !plan.stack && matches!(site, TargetSite::Between { .. }) {
        // Junctions inside the cut count as replaced too. A route can enter one from a variant
        // and leave it over an edge that no replaced sequence block has.
        enclosed_blocks(graph, &plan.lefts, &plan.rights, true)?
    } else {
        HashSet::new()
    };
    if overlaps_retained(graph, plan, &replaced, &mut fragment.blocks) {
        fragment.relabel_nodes();
        return Ok(());
    }

    // Reattaching shared nodes can revive old alternatives. Only the donor
    // should supply connections inside the replacement.
    for right in &plan.rights {
        replaced.remove(&right.block);
    }
    for block in replaced {
        for (_, _, edges) in graph.edges(block) {
            plan.retired_edges
                .extend(edges.iter().map(|edge| edge.edge_id));
        }
    }
    Ok(())
}

fn attach(mut edge: EdgeData, left: &Port, right: &Port) -> EdgeData {
    if edge.source_node_id == PATH_START_NODE_ID {
        edge.source_node_id = left.node_id;
        edge.source_coordinate = left.coordinate;
    }
    if edge.target_node_id == PATH_END_NODE_ID {
        edge.target_node_id = right.node_id;
        edge.target_coordinate = right.coordinate;
    }
    edge
}

/// Resolve the destination first so a fragment without a designated path
/// can still be spliced into an alternative route.
pub(super) fn splice_reference(
    conn: &GraphConnection,
    path: Path,
    insert: &mut Fragment<'_>,
    plan: &EditPlan,
    site: &TargetSite<'_>,
    additions: &mut Vec<(EdgeData, i64, i64)>,
) -> PyResult<Option<(Path, Vec<HashId>)>> {
    let edges = Path::edges_for_path(conn, &path.id, None);
    if edges.is_empty() {
        return Ok(None);
    }
    let left = || reference_flank(&edges, &plan.lefts, true);
    let right = || reference_flank(&edges, &plan.rights, false);
    let ((first, entry), (last, exit)) = match site {
        TargetSite::Between { .. } => {
            let (Some(left), Some(right)) = (left()?, right()?) else {
                return Ok(None);
            };
            (left, right)
        }
        TargetSite::After(_) => {
            let Some((i, port)) = left()? else {
                return Ok(None);
            };
            let next = edges
                .get(i)
                .filter(|edge| Port::source(edge) == port)
                .map_or((i, port), |edge| (i + 1, Port::target(edge)));
            ((i, port), next)
        }
        TargetSite::Before(_) => {
            let Some((i, port)) = right()? else {
                return Ok(None);
            };
            let previous = i
                .checked_sub(1)
                .filter(|&j| Port::target(&edges[j]) == port)
                .map_or((i, port), |j| (j, Port::source(&edges[j])));
            (previous, (i, port))
        }
    };
    if first > last || (first == last && entry.coordinate > exit.coordinate) {
        return Err(PyValueError::new_err(
            "splice flanks are reversed on the current path",
        ));
    }

    let (_, route) = insert.reference(conn)?.ok_or_else(|| {
        PyValueError::new_err(
            "The insert has no designated path. Use add_subgraph() to keep the destination's current path intact.",
        )
    })?;
    let mut ids = edges[..first]
        .iter()
        .map(|edge| edge.id)
        .collect::<Vec<_>>();
    ids.extend(record_route(
        additions,
        route.into_iter().map(|edge| attach(edge, &entry, &exit)),
    ));
    ids.extend(edges[last..].iter().map(|edge| edge.id));
    Ok(Some((path, ids)))
}

pub(crate) fn splice_graph(
    destination: &PySequenceGraph,
    insert: &PySequenceGraph,
    interval: Option<&TargetInterval>,
    site: TargetSite<'_>,
    stack: bool,
) -> PyResult<()> {
    let method = if stack { "add_subgraph" } else { "splice" };
    let context = destination.require_context(method)?;
    let donor = insert.require_context(method)?;
    if context.gen_db_path().map_err(runtime_error)?
        != donor.gen_db_path().map_err(runtime_error)?
    {
        return Err(PyValueError::new_err(format!(
            "{method} requires graphs from the same repository"
        )));
    }
    Edit::Splice {
        site,
        insert,
        interval,
    }
    .apply(context, destination, stack)?;
    Ok(())
}

/// Reattach the fragment's terminal edges while preserving its internal routes.
pub(super) fn graph_edges(
    mut insert_rows: Vec<AugmentedEdge>,
    plan: &EditPlan,
) -> Vec<(EdgeData, i64, i64)> {
    // At a shared boundary a terminal link into a junction becomes a
    // same-coordinate edge. Recreating a continuation retired by a fragment
    // edit would reopen the original sequence alongside the replacement.
    // Any live copy of that edge is already carried by the internal rows.
    let retired_continuations = insert_rows
        .iter()
        .filter(|row| {
            row.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
                && Port::source(&row.edge) == Port::target(&row.edge)
        })
        .map(|row| EdgeData::from(&row.edge))
        .collect::<HashSet<_>>();
    insert_rows.retain(|row| row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);
    let mut additions = Vec::new();
    // Returning to a cut inside a block would otherwise let one arm enter
    // another through the shared junction. Keep the two sides of the cut distinct.
    let multiple = |terminal: fn(&Edge) -> bool| {
        insert_rows
            .iter()
            .filter(|row| terminal(&row.edge))
            .nth(1)
            .is_some()
    };
    if let ([left], [right]) = (&plan.lefts[..], &plan.rights[..])
        && left == right
        && multiple(Edge::is_start_edge)
        && multiple(Edge::is_end_edge)
    {
        let port = left.port();
        additions.push((port.edge_to(port), RESOLVED_JUNCTION_CHROMOSOME_INDEX, 0));
    }
    for row in insert_rows {
        let edge = EdgeData::from(&row.edge);
        if !row.edge.is_start_edge() && !row.edge.is_end_edge() {
            additions.push((edge, row.chromosome_index, row.phased));
            continue;
        }
        // A terminal edge only depends on the flank it meets, except
        // for a direct start-to-end edge representing an empty route.
        let lefts = if row.edge.is_start_edge() {
            &plan.lefts[..]
        } else {
            &plan.lefts[..1]
        };
        let rights = if row.edge.is_end_edge() {
            &plan.rights[..]
        } else {
            &plan.rights[..1]
        };
        for left in lefts {
            for right in rights {
                let attached = attach(edge, &left.port(), &right.port());
                if !retired_continuations.contains(&attached) {
                    additions.push((attached, INDETERMINATE_CHROMOSOME_INDEX, 0));
                }
            }
        }
    }
    additions
}
