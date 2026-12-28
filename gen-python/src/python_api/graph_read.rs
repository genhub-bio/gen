//! Read-only graph projection and region resolution shared by navigation and editing.

use core::{fmt::Display, ops::Range};
use std::collections::{HashMap, HashSet, VecDeque};

use r#gen::views::annotation_search::resolve_file_annotation_region;
use gen_core::{
    HashId, NodeIntervalBlock, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, Strand, Workspace, is_terminal,
};
use gen_graph::{GenGraph, GraphNode, GraphNodeSlice};
use gen_models::{
    block_group::{BlockGroup, BlockGroupError},
    block_group_edge::{AugmentedEdge, BlockGroupEdge},
    db::{DbContext, GraphConnection},
    errors::QueryError,
    locus::GraphLocus,
    path::Path,
    region::{GenRegionError, Region, ResolvedGenRegion, ResolvedRegionKind, resolve},
};
use petgraph::Direction::Outgoing;
use pyo3::{
    PyErr, PyResult,
    exceptions::{PyRuntimeError, PyValueError},
};

use super::{locus::GraphLocusExt as _, position::Position, utils::block_group_err_to_pyerr};

/// The sequence graph's current path, if it has one.
pub(crate) fn current_path(
    conn: &GraphConnection,
    block_group_id: &HashId,
) -> PyResult<Option<Path>> {
    match BlockGroup::get_current_path(conn, block_group_id, None) {
        Ok(path) => Ok(Some(path)),
        Err(BlockGroupError::QueryError(QueryError::ResultsNotFound(_))) => Ok(None),
        Err(error) => Err(block_group_err_to_pyerr(error)),
    }
}

/// Converts a region string into the block slices it covers in one sequence graph, for
/// lookups and edits alike. Names are looked up in the database, and then in whichever
/// `annotation_files` the caller names.
pub(crate) fn locus_from_region(
    context: &DbContext,
    region: &str,
    block_group_id: &HashId,
    annotation_files: &[String],
) -> PyResult<GraphLocus> {
    let parsed = parse_region(region)?;
    locus_from_coordinates(context, &parsed, block_group_id, annotation_files)
}

/// Also accept parsed coordinates for unnamed graphs, which have no region string.
pub(crate) fn locus_from_coordinates(
    context: &DbContext,
    parsed: &Region,
    block_group_id: &HashId,
    annotation_files: &[String],
) -> PyResult<GraphLocus> {
    let conn = context.graph().conn();
    let block_group = BlockGroup::get_by_id(conn, block_group_id, None)
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let resolved = match resolve(
        parsed,
        conn,
        &block_group.collection_name,
        &block_group.sample_name,
    ) {
        Ok(resolved) => resolved,
        Err(err @ GenRegionError::NotFound(_)) if !annotation_files.is_empty() => {
            resolve_file_annotation_region(
                conn,
                context.workspace(),
                &block_group,
                parsed,
                annotation_files,
            )
            .map_err(|file_error| unresolved_region(parsed, &file_error))?
            .ok_or_else(|| unresolved_region(parsed, &err))?
        }
        Err(err) => return Err(unresolved_region(parsed, &err)),
    };
    if resolved.block_group.id != block_group.id {
        return Err(PyValueError::new_err(format!(
            "region resolves outside sequence graph '{}'",
            block_group.name
        )));
    }
    locus_from_resolved(context, parsed, resolved)
}

fn parse_region(region: &str) -> PyResult<Region> {
    Region::parse(region)
        .map_err(|err| PyValueError::new_err(format!("invalid region '{region}': {err}")))
}

fn unresolved_region(region: &Region, reason: &impl Display) -> PyErr {
    PyValueError::new_err(format!("cannot resolve region '{region}': {reason}"))
}

fn locus_from_resolved(
    context: &DbContext,
    region: &Region,
    resolved: ResolvedGenRegion,
) -> PyResult<GraphLocus> {
    let conn = context.graph().conn();
    // A block-group region's own tree spans every route through the graph, so once
    // edits add bubbles one coordinate maps to several blocks. Its current path gives
    // the single linear reading the coordinates were written against.
    let tree = match (resolved.kind, &resolved.path) {
        (ResolvedRegionKind::BlockGroup, Some(path)) => path
            .intervaltree(conn)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
        _ => resolved
            .intervaltree(conn, context.workspace())
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
    };
    let mut blocks: Vec<_> = tree
        .iter()
        .filter(|entry| !is_terminal(entry.value.node_id))
        .map(|entry| (entry.range.clone(), entry.value))
        .collect();
    blocks.sort_by_key(|(range, _)| (range.start, range.end));
    if blocks
        .windows(2)
        .any(|pair| pair[1].0.start < pair[0].0.end)
    {
        return Err(PyValueError::new_err(format!(
            "region '{region}' maps to more than one route through the graph"
        )));
    }

    let slice_of = |range: &Range<i64>, block: &NodeIntervalBlock, from: i64, to: i64| {
        let length = (block.sequence_end - block.sequence_start) as usize;
        let (local_from, local_to) = ((from - range.start) as usize, (to - range.start) as usize);
        let (start, end) = if block.strand == Strand::Reverse {
            (length - local_to, length - local_from)
        } else {
            (local_from, local_to)
        };
        GraphNodeSlice {
            block: GraphNode {
                node_id: block.node_id,
                sequence_start: block.sequence_start,
                sequence_end: block.sequence_end,
            },
            start,
            end,
            strand: block.strand,
        }
    };

    let slices: Vec<GraphNodeSlice> = blocks
        .iter()
        .filter(|(range, _)| range.start < resolved.end && resolved.start < range.end)
        .map(|(range, block)| {
            slice_of(
                range,
                block,
                range.start.max(resolved.start),
                range.end.min(resolved.end),
            )
        })
        .collect();
    if slices.is_empty() {
        return Err(PyValueError::new_err(format!(
            "region '{region}' does not cover any sequence"
        )));
    }
    let locus = GraphLocus { slices };
    if locus.length() as i64 != resolved.end - resolved.start {
        return Err(PyValueError::new_err(format!(
            "region '{region}' extends beyond the available sequence"
        )));
    }
    Ok(locus)
}

/// The 0-based coordinate of `position` along the current path of a sequence graph, so a pair
/// of positions can be turned into the region `Locus` building already understands.
pub(crate) fn path_coordinate(
    context: &DbContext,
    block_group_id: &HashId,
    position: &Position,
) -> PyResult<i64> {
    let conn = context.graph().conn();
    let path = BlockGroup::get_current_path(conn, block_group_id, None)
        .map_err(block_group_err_to_pyerr)?;
    let tree = path
        .intervaltree(conn)
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let mut coordinates = tree
        .iter()
        .filter(|entry| {
            let block = entry.value;
            block.node_id == position.node_id
                && block.strand == position.strand
                && (block.sequence_start..block.sequence_end).contains(&position.coordinate)
        })
        .map(|entry| {
            let block = entry.value;
            if block.strand == Strand::Reverse {
                entry.range.start + (block.sequence_end - 1 - position.coordinate)
            } else {
                entry.range.start + (position.coordinate - block.sequence_start)
            }
        });
    match (coordinates.next(), coordinates.next()) {
        (Some(coordinate), None) => Ok(coordinate),
        (None, _) => Err(PyValueError::new_err(
            "position is not on the current path of this sequence graph",
        )),
        _ => Err(PyValueError::new_err(
            "position occurs more than once on the current path",
        )),
    }
}

/// The graph as sequence reading sees it: retired edit sites dropped, then pruned.
pub(crate) fn current_graph(context: &DbContext, block_group_id: &HashId) -> PyResult<GenGraph> {
    current_graph_with_edges(context.graph().conn(), context.workspace(), block_group_id)
        .map(|(graph, _)| graph)
        .map_err(block_group_err_to_pyerr)
}

/// Keep the stored edge origins available to transformations that persist the live graph.
pub(super) fn current_graph_with_edges(
    conn: &GraphConnection,
    workspace: &Workspace,
    block_group_id: &HashId,
) -> Result<(GenGraph, Vec<AugmentedEdge>), BlockGroupError> {
    // Markers are excluded before projection, as in sequence enumeration, because a later
    // edit can reuse a marker's edge as a live one.
    let edges = BlockGroupEdge::edges_for_block_group(conn, block_group_id, None)
        .into_iter()
        .filter(|edge| edge.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
        .collect::<Vec<_>>();
    let mut graph = BlockGroup::get_graph_from_edges(conn, workspace, block_group_id, &edges)?;
    BlockGroup::prune_graph(&mut graph);
    Ok((graph, edges))
}

pub(crate) fn forward_edge(graph: &GenGraph, source: GraphNode, target: GraphNode) -> bool {
    graph.edge_weight(source, target).is_some_and(|edges| {
        edges.iter().all(|edge| {
            edge.source_strand == Strand::Forward && edge.target_strand == Strand::Forward
        })
    })
}

/// The fewest-block forward route from `start` to `end`, both included, if `end` can be reached.
pub(crate) fn shortest_route(
    graph: &GenGraph,
    start: GraphNode,
    end: GraphNode,
) -> Option<Vec<GraphNode>> {
    let mut parents: HashMap<GraphNode, GraphNode> = HashMap::new();
    let mut queue = VecDeque::from([start]);
    let mut seen = HashSet::from([start]);
    while let Some(block) = queue.pop_front() {
        if block == end {
            let mut route = vec![end];
            while let Some(parent) = parents.get(route.last()?) {
                route.push(*parent);
            }
            route.reverse();
            return Some(route);
        }
        for successor in graph.neighbors_directed(block, Outgoing) {
            if (successor == end || !is_terminal(successor.node_id))
                && forward_edge(graph, block, successor)
                && seen.insert(successor)
            {
                parents.insert(successor, block);
                queue.push_back(successor);
            }
        }
    }
    None
}
