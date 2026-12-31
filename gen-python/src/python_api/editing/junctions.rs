//! Resolve only the routing ports touched by an edit. Read their original rows before
//! changing any of them, since one leg can participate in several projected connections.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, RESOLVED_JUNCTION_CHROMOSOME_INDEX, Strand, is_terminal,
};
use gen_graph::{GenGraph, GraphNode};
use gen_models::{
    block_group_edge::AugmentedEdge, db::GraphConnection, edge::EdgeData,
    operations::record_operation_summary, path::Path, port_crawl::PortCrawler,
};
use petgraph::{
    Direction::{Incoming, Outgoing},
    algo::{has_path_connecting, kosaraju_scc},
    visit::NodeFiltered,
};
use pyo3::{PyErr, PyResult, exceptions::PyRuntimeError};

use super::{
    Anchor, EditPlan, Port, Position, PySequenceGraph, create_path, current_graph, current_path,
    edit_error, edit_summary, is_routing_block, write_edges,
};
use crate::python_api::repository::run_context_savepoint_write;

fn read_error(error: impl core::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("cannot read junction: {error}"))
}

fn adjacent(
    conn: &GraphConnection,
    crawler: &mut PortCrawler,
    positions: impl IntoIterator<Item = (Position, bool)>,
) -> PyResult<BTreeSet<GraphNode>> {
    let mut junctions = BTreeSet::new();
    for (position, after) in positions {
        let block = position.resolve_block(conn, crawler)?;
        let outgoing = after != (position.strand == Strand::Reverse);
        let boundary = if outgoing {
            position.coordinate + 1 == block.sequence_end
        } else {
            position.coordinate == block.sequence_start
        };
        if position.points_outside(outgoing) || (!boundary && !is_terminal(block.node_id)) {
            continue;
        }
        let direction = if outgoing { Outgoing } else { Incoming };
        let edges = crawler
            .port_edges(conn, block, direction)
            .map_err(read_error)?;
        for edge in edges {
            for (source, target) in edge.links {
                let (here, neighbor) = if outgoing {
                    (source, target)
                } else {
                    (target, source)
                };
                if here != block {
                    continue;
                }
                if is_routing_block(neighbor) {
                    junctions.insert(neighbor);
                }
            }
        }
    }
    Ok(junctions)
}

pub(crate) fn is_adjacent(graph: &PySequenceGraph, position: Position) -> PyResult<bool> {
    let conn = graph
        .require_context("_is_adjacent_to_junction")?
        .graph()
        .conn();
    let mut crawler = PortCrawler::for_editing(graph.id);
    Ok(!adjacent(conn, &mut crawler, [(position, true), (position, false)])?.is_empty())
}

/// Directed links incident on routing blocks, including the strands at each end.
type JunctionExits = BTreeMap<GraphNode, BTreeSet<(GraphNode, Strand, Strand)>>;

/// Whether `right` picks up the sequence of a node where `left` stops.
fn continues_into(left: GraphNode, right: GraphNode) -> bool {
    left.node_id == right.node_id && left.sequence_end == right.sequence_start
}

/// Navigation and edits must agree on which pairs a junction connects. Only edits
/// need to turn those pairs into stored edges.
///
/// An insertion inside a node leaves from the port it returns to, so its junction also leads
/// back into it. That link is no route: the insertion's start already reaches its end without
/// passing a junction. A block joined to itself without crossing a junction is a real route, as
/// where a circular sequence closes. So is a link that leaves or enters the node cut at the
/// junction, even if a loop elsewhere leads back.
fn visit_direct_links(
    graph: &GenGraph,
    exits: &JunctionExits,
    mut visit: impl FnMut(GraphNode, GraphNode, Strand, Strand),
) {
    // Each (block, strand) needs visiting only once per entrance, including
    // in a cycle of routing ports. A return to the same insertion is not a new loop.
    // Only blocks on a common cycle can reach each other both ways. Searching for a way back
    // from every other junction would take quadratic time on a graph with many variants.
    let cycles = kosaraju_scc(graph)
        .into_iter()
        .filter(|component| component.len() > 1)
        .enumerate()
        .flat_map(|(cycle, component)| component.into_iter().map(move |block| (block, cycle)))
        .collect::<HashMap<_, _>>();
    let returns_to = |target, source| {
        cycles.get(&source).is_some_and(|cycle| {
            let within = NodeFiltered::from_fn(graph, |block| {
                cycles.get(&block) == Some(cycle) && !is_routing_block(block)
            });
            cycles.get(&target) == Some(cycle) && has_path_connecting(&within, target, source, None)
        })
    };
    for (&source, links) in exits {
        if is_routing_block(source) {
            continue;
        }
        let mut pending = Vec::from_iter(links.iter().map(|&link| {
            let may_return = is_routing_block(link.0) && !continues_into(source, link.0);
            (link, may_return)
        }));
        let mut seen = HashSet::new();
        while let Some((link, may_return)) = pending.pop() {
            if !seen.insert((link, may_return)) {
                continue;
            }
            let (target, source_strand, target_strand) = link;
            if is_routing_block(target) {
                for &(next, start, end) in exits.get(&target).into_iter().flatten() {
                    if Strand::is_compatible(target_strand, start) {
                        pending.push((
                            (next, source_strand, end),
                            may_return && !continues_into(target, next),
                        ));
                    }
                }
            } else if !(may_return && returns_to(target, source)) {
                visit(source, target, source_strand, target_strand);
            }
        }
    }
}

/// Collapse the junctions of a pruned graph for topology queries only. A bypass can
/// span several stored connections, so it has no single edge record of its own.
pub(crate) fn without_junctions(mut graph: GenGraph) -> GenGraph {
    let junctions: Vec<_> = graph
        .nodes()
        .filter(|&node| is_routing_block(node))
        .collect();
    let mut exits = JunctionExits::new();
    for &junction in &junctions {
        for direction in [Incoming, Outgoing] {
            for (source, target, records) in graph.edges_directed(junction, direction) {
                for record in records {
                    exits.entry(source).or_default().insert((
                        target,
                        record.source_strand,
                        record.target_strand,
                    ));
                }
            }
        }
    }
    let mut direct = Vec::new();
    visit_direct_links(&graph, &exits, |source, target, _, _| {
        direct.push((source, target));
    });
    for junction in junctions {
        graph.remove_node(junction);
    }
    for (source, target) in direct {
        if !graph.contains_edge(source, target) {
            graph.add_edge(source, target, Vec::new());
        }
    }
    graph
}

#[derive(Default)]
struct Projection {
    junctions: BTreeSet<GraphNode>,
    originals: BTreeSet<AugmentedEdge>,
    direct: BTreeSet<EdgeData>,
}

impl Projection {
    /// Follow zero-width neighbors in both directions. Stop at every sequence block,
    /// even if its other end also touches a junction.
    fn collect(
        conn: &GraphConnection,
        crawler: &mut PortCrawler,
        graph: &GenGraph,
        mut pending: BTreeSet<GraphNode>,
    ) -> PyResult<Self> {
        let mut projection = Self::default();
        let mut exits = JunctionExits::new();
        while let Some(junction) = pending.pop_first() {
            if !projection.junctions.insert(junction) {
                continue;
            }
            for direction in [Incoming, Outgoing] {
                for edge in crawler
                    .port_edges(conn, junction, direction)
                    .map_err(read_error)?
                {
                    let stored = &edge.row.edge;
                    for (source, target) in edge.links {
                        for block in [source, target] {
                            if is_routing_block(block) && !projection.junctions.contains(&block) {
                                pending.insert(block);
                            }
                        }
                        exits.entry(source).or_default().insert((
                            target,
                            stored.source_strand,
                            stored.target_strand,
                        ));
                    }
                    projection.originals.insert(edge.row);
                }
            }
        }

        visit_direct_links(
            graph,
            &exits,
            |source, target, source_strand, target_strand| {
                projection.direct.insert(EdgeData {
                    source_strand,
                    target_strand,
                    ..Anchor::end_of(source)
                        .port()
                        .edge_to(Anchor::start_of(target).port())
                });
            },
        );
        Ok(projection)
    }

    fn write(
        self,
        conn: &GraphConnection,
        block_group_id: &HashId,
        update_path: bool,
    ) -> PyResult<()> {
        let original_ids = self
            .originals
            .iter()
            .map(|row| row.edge.id)
            .collect::<HashSet<_>>();
        let direct_ids = self
            .direct
            .iter()
            .map(EdgeData::id_hash)
            .collect::<HashSet<_>>();
        let retired = original_ids.difference(&direct_ids).copied().collect();
        // Keep existing direct records (including their chromosome and phase).
        // Bypasses combine independent choices and must not prune one another.
        let mut additions = self
            .direct
            .iter()
            .filter(|edge| !original_ids.contains(&edge.id_hash()))
            .map(|edge| (*edge, INDETERMINATE_CHROMOSOME_INDEX, 0))
            .collect::<Vec<_>>();
        let ports = self
            .junctions
            .iter()
            .map(|&block| Anchor::start_of(block).port())
            .collect::<HashSet<_>>();
        for &port in &ports {
            additions.push((port.edge_to(port), RESOLVED_JUNCTION_CHROMOSOME_INDEX, 0));
        }
        let plan = EditPlan::new([], [], BTreeSet::new(), retired, false);
        let originals = Vec::from_iter(self.originals);
        write_edges(conn, block_group_id, &plan, None, &originals, additions)?;
        if update_path {
            project_reference(conn, block_group_id, &originals, &ports, &direct_ids)?;
        }
        Ok(())
    }
}

/// Collapse consecutive path legs meeting at a resolved port so a later edit
/// can find the new connection on the reference. Earlier paths remain immutable.
fn project_reference(
    conn: &GraphConnection,
    block_group_id: &HashId,
    originals: &[AugmentedEdge],
    ports: &HashSet<Port>,
    direct: &HashSet<HashId>,
) -> PyResult<()> {
    let Some(path) = current_path(conn, block_group_id)? else {
        return Ok(());
    };
    // Path identifiers are stored together in a blob. Only the local rows
    // are needed to identify and collapse runs through the selected ports.
    let local = originals
        .iter()
        .map(|row| (row.edge.id, &row.edge))
        .collect::<HashMap<_, _>>();
    let edges = Path::edge_ids_for_path(conn, &path.id, None);
    let mut ids = Vec::new();
    let mut start = 0;
    while start < edges.len() {
        let Some(&first) = local.get(&edges[start]) else {
            ids.push(edges[start]);
            start += 1;
            continue;
        };
        let mut last = first;
        let mut end = start;
        while ports.contains(&Port::target(last))
            && let Some(&next) = edges.get(end + 1).and_then(|id| local.get(id))
            && Port::target(last) == Port::source(next)
        {
            last = next;
            end += 1;
        }
        let bypass = EdgeData {
            target_node_id: last.target_node_id,
            target_coordinate: last.target_coordinate,
            target_strand: last.target_strand,
            ..EdgeData::from(first)
        }
        .id_hash();
        if start != end && direct.contains(&bypass) {
            ids.push(bypass);
        } else {
            ids.extend_from_slice(&edges[start..=end]);
        }
        start = end + 1;
    }
    if ids.len() != edges.len() {
        create_path(conn, &path, ids)?;
    }
    Ok(())
}

/// Store the routes through each port pair by pair, including ports whose junction only
/// a coming edit would create. Returns whether any port still needed it.
pub(super) fn resolve_ports(
    conn: &GraphConnection,
    block_group_id: &HashId,
    graph: &GenGraph,
    stored: &[AugmentedEdge],
    mut ports: BTreeSet<Port>,
    update_path: bool,
) -> PyResult<bool> {
    for row in stored {
        if row.chromosome_index == RESOLVED_JUNCTION_CHROMOSOME_INDEX {
            ports.remove(&Port::source(&row.edge));
        }
    }
    let mut crawler = PortCrawler::for_editing(*block_group_id);
    let selected = ports.into_iter().map(Port::junction).collect();
    Ok(write_direct(
        conn,
        block_group_id,
        &mut crawler,
        graph,
        selected,
        update_path,
    )? > 0)
}

fn write_direct(
    conn: &GraphConnection,
    block_group_id: &HashId,
    crawler: &mut PortCrawler,
    graph: &GenGraph,
    selected: BTreeSet<GraphNode>,
    update_path: bool,
) -> PyResult<usize> {
    let projection = Projection::collect(conn, crawler, graph, selected)?;
    let count = projection.junctions.len();
    if count > 0 {
        projection.write(conn, block_group_id, update_path)?;
    }
    Ok(count)
}

pub(crate) fn resolve(
    graph: &PySequenceGraph,
    after: &[Position],
    before: &[Position],
    message: Option<&str>,
) -> PyResult<usize> {
    let context = graph.require_context("_resolve_junctions")?;
    let (count, _) = run_context_savepoint_write(context, || {
        let conn = context.graph().conn();
        let mut crawler = PortCrawler::for_editing(graph.id);
        let positions = after
            .iter()
            .map(|&position| (position, true))
            .chain(before.iter().map(|&position| (position, false)));
        let selected = adjacent(conn, &mut crawler, positions)?;
        let current = current_graph(context, &graph.id)?;
        let count = write_direct(conn, &graph.id, &mut crawler, &current, selected, true)?;
        let summary = edit_summary(message, || {
            let noun = if count == 1 { "junction" } else { "junctions" };
            format!(
                "{}: resolve {count} {noun} in sample '{}'",
                graph.name, graph.sample_name
            )
        });
        if count > 0 {
            record_operation_summary(context, &summary).map_err(edit_error)?;
        }
        Ok((count, summary))
    })?;
    Ok(count)
}
