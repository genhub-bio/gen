//! Vertical offsets that keep a node's arriving and leaving edges apart in the curved layout.
//!
//! Two edges that join the same two ports in opposite directions would be drawn on top of each
//! other, and a shared endpoint would hide which way each one runs. Instead an edge that travels
//! east runs a quarter row above its attachment row and one that travels west a quarter row
//! below, so the two stay half a row apart from end to end. On the west side of a node an
//! arriving edge travels east and a leaving one west; on the east side the roles swap.

use std::collections::{HashMap, HashSet};

use petgraph::graph::NodeIndex;

use crate::{
    edge_ports::{NodeSide, PortedEdge},
    geometry::WorldPos,
    layout::NodeRole,
    routed_window_graph::RoutedWindowGraph,
};

/// A quarter row, written as 5 of the 21 logical pixels of a cell row so that an offset lands on
/// whole pixels at every integer raster scale instead of blurring a one-pixel stroke.
pub(crate) const EDGE_OFFSET_ROWS: f64 = 5.0 / 21.0;

/// How far an edge's two ends sit from their attachment rows, in rows with world y growing
/// upward. `first` is for the segment's first position and `second` for its other.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct EndOffsets {
    pub first: f64,
    pub second: f64,
}

/// One stroke of a segment: the rows its two ends keep, in the order the segment is drawn in, and
/// the domain edges that share it. Highlighting decides per stroke from its edges.
pub(crate) type Stroke = (EndOffsets, Vec<PortedEdge<NodeIndex>>);

/// The rows the domain edges of a routed window keep, worked out once by walking each edge.
///
/// An edge is offset at both its data node ends when either of its sides carries edges in both
/// directions, and keeps its attachment rows all the way when neither does. A side port stands for
/// the side of the node it is attached to, so it keeps that end's row. The routing between the
/// ends stays on the attachment rows, except where an edge shares it with its mirror.
#[derive(Debug, Clone, Default)]
pub(crate) struct EdgeRows {
    /// The strokes of each segment, by its two ends in the order it is drawn in (see
    /// [`RoutedWindowGraph::drawings`]). A segment no domain edge walks has none, and a hairpin is
    /// drawn on its own.
    pub strokes: HashMap<(WorldPos, WorldPos), Vec<Stroke>>,
    /// The offsets of each traced edge on the last segment of its route, from the position before
    /// the end to the end, which is where its arrowhead goes.
    pub arrivals: HashMap<PortedEdge<NodeIndex>, EndOffsets>,
}

impl EdgeRows {
    /// Walks every domain edge along its route, or, when it has none, along every segment that
    /// carries it, so that an untraced edge still gets its rows.
    pub(crate) fn new(graph: &RoutedWindowGraph) -> Self {
        let offset_sides = sides_to_offset(&graph.domain_edges);
        // A routing node is only ever shared by an edge and its mirror, which run in opposite
        // directions, so exactly these edges are offset at routing nodes.
        let mirrored: HashSet<PortedEdge<NodeIndex>> = graph
            .mirrors
            .iter()
            .flat_map(|(kept, dropped)| [*kept, *dropped])
            .collect();
        let mut arrivals = HashMap::new();
        let mut walked: HashMap<((WorldPos, WorldPos), PortedEdge<NodeIndex>), EndOffsets> =
            HashMap::new();
        for edge in graph.domain_edges.iter().filter(|edge| !edge.is_hairpin()) {
            let route = graph.routes.get(edge);
            let segments: Vec<(WorldPos, WorldPos)> = match route {
                Some(route) => route.windows(2).map(|step| (step[0], step[1])).collect(),
                None => graph
                    .edges()
                    .filter(|(_, _, bundle)| bundle.contains(edge))
                    .map(|(first, second, _)| (first, second))
                    .collect(),
            };
            let (source_raw, target_raw) = raw_end_offsets(edge);
            // The edge's two sides are joined, so they are offset together or not at all.
            let (source_row, target_row) =
                if offset_sides.contains(&(edge.source, edge.ports.source)) {
                    (source_raw, target_raw)
                } else {
                    (0.0, 0.0)
                };
            // A loop beside an end is where an edge changes rows and turns around, so the routing
            // beyond it takes the opposite of the row at that node, whichever end the loop is at.
            // A route without a loop follows the direction its edge leaves in. This row is never
            // zero, which keeps an edge apart from its mirror.
            let is_bent = |node, side| {
                segments.iter().any(|&(first, second)| {
                    graph.lateral_sides(first, second).contains(&side)
                        && [first, second].iter().any(|position| {
                            graph
                                .node_data_by_pos
                                .get(position)
                                .is_some_and(|data| data.role == NodeRole::Data(node))
                        })
                })
            };
            let routing_row = if !mirrored.contains(edge) {
                0.0
            } else if is_bent(edge.source, edge.ports.source) {
                -source_raw
            } else if is_bent(edge.target, edge.ports.target) {
                -target_raw
            } else {
                source_raw
            };
            let row_at = |position| {
                if is_at_side(graph, position, edge.source, edge.ports.source) {
                    source_row
                } else if is_at_side(graph, position, edge.target, edge.ports.target) {
                    target_row
                } else {
                    routing_row
                }
            };
            for (index, &(from, to)) in segments.iter().enumerate() {
                let is_last = route.is_some() && index + 1 == segments.len();
                // The route ends at its target, which for a loop around its node is the node it
                // left, now on the other side.
                let arrives = is_last && is_at_side(graph, to, edge.target, edge.ports.target);
                let from_row = row_at(from);
                let to_row = if arrives { target_row } else { row_at(to) };
                if is_last {
                    arrivals.insert(
                        *edge,
                        EndOffsets {
                            first: from_row,
                            second: to_row,
                        },
                    );
                }
                // A route that leaves and returns along one segment takes it once for each of
                // its loops.
                let drawings = graph.drawings(from, to);
                let end_side = Some(if index == 0 {
                    edge.ports.source
                } else {
                    edge.ports.target
                });
                let takes_one_loop =
                    route.is_some() && drawings.iter().any(|&(_, side)| side == end_side);
                for (ends, side) in drawings {
                    if takes_one_loop && side != end_side {
                        continue;
                    }
                    let (first, second) = if ends.0 == from {
                        (from_row, to_row)
                    } else {
                        (to_row, from_row)
                    };
                    walked.insert((ends, *edge), EndOffsets { first, second });
                }
            }
        }

        let mut strokes: HashMap<(WorldPos, WorldPos), Vec<Stroke>> = HashMap::new();
        for (first, second, bundle) in graph.edges() {
            // Strokes are painted in this order: node pairs as the segment lists them, and the
            // edges of one pair by their sides.
            let mut ordered: Vec<_> = bundle.iter().collect();
            ordered.sort_by_cached_key(|edge| {
                let pair_position = bundle
                    .iter()
                    .position(|entry| entry.node_pair() == edge.node_pair());
                (pair_position, edge.ports)
            });
            for (ends, _) in graph.drawings(first, second) {
                let mut segment_strokes: Vec<Stroke> = Vec::new();
                for &edge in &ordered {
                    let Some(&offsets) = walked.get(&(ends, *edge)) else {
                        continue;
                    };
                    match segment_strokes
                        .iter_mut()
                        .find(|(known, _)| *known == offsets)
                    {
                        Some((_, edges)) => edges.push(*edge),
                        None => segment_strokes.push((offsets, vec![*edge])),
                    }
                }
                if !segment_strokes.is_empty() {
                    strokes.insert(ends, segment_strokes);
                }
            }
        }
        Self { strokes, arrivals }
    }
}

/// Whether `position` is where `node` is placed, or the side port beside it that serves `side`.
fn is_at_side(
    graph: &RoutedWindowGraph,
    position: WorldPos,
    node: NodeIndex,
    side: NodeSide,
) -> bool {
    let Some(&node_position) = graph.node_positions.get(&node) else {
        return false;
    };
    let port_side = graph
        .node_data_by_pos
        .get(&position)
        .filter(|port| port.side_port_anchor.is_some())
        .map(|port| {
            if port.side_port_offset < 0 {
                NodeSide::West
            } else {
                NodeSide::East
            }
        });
    position == node_position
        || (port_side == Some(side) && graph.graph.contains_edge(position, node_position))
}

/// The node sides whose edge ends are all offset. Every edge has a raw offset at each end
/// (`raw_end_offsets`), the row it would take to stay apart from an edge running the other way. A
/// node side whose ends fall on both rows has edges to keep apart. Sides joined by an edge are
/// decided together: when any side of such a group has edges on both rows, every edge end of the
/// group is offset, since otherwise an edge held apart at one end would arrive beside edges at the
/// same flank that stay on its attachment row.
///
/// A hairpin counts: it leaves and arrives on one side, so that side carries both ways. A loop
/// around its node leaves one side and arrives at the other, so it counts for both.
fn sides_to_offset(domain_edges: &[PortedEdge<NodeIndex>]) -> HashSet<(NodeIndex, NodeSide)> {
    // For each node side, whether some edge end there is raw-offset above its attachment row and
    // whether some is below.
    let mut rows: HashMap<(NodeIndex, NodeSide), (bool, bool)> = HashMap::new();
    for edge in domain_edges {
        let (source_raw, target_raw) = raw_end_offsets(edge);
        for (node, side, raw) in [
            (edge.source, edge.ports.source, source_raw),
            (edge.target, edge.ports.target, target_raw),
        ] {
            let (above, below) = rows.entry((node, side)).or_default();
            if raw > 0.0 {
                *above = true;
            } else {
                *below = true;
            }
        }
    }

    let mut parents: HashMap<(NodeIndex, NodeSide), (NodeIndex, NodeSide)> = HashMap::new();
    fn root(
        parents: &mut HashMap<(NodeIndex, NodeSide), (NodeIndex, NodeSide)>,
        side: (NodeIndex, NodeSide),
    ) -> (NodeIndex, NodeSide) {
        let parent = *parents.entry(side).or_insert(side);
        if parent == side {
            return side;
        }
        let found = root(parents, parent);
        parents.insert(side, found);
        found
    }
    for edge in domain_edges {
        let source = root(&mut parents, (edge.source, edge.ports.source));
        let target = root(&mut parents, (edge.target, edge.ports.target));
        parents.insert(source, target);
    }
    let sides: Vec<_> = parents.keys().copied().collect();
    let held_roots: HashSet<_> = sides
        .iter()
        .filter(|&side| rows.get(side) == Some(&(true, true)))
        .map(|&side| root(&mut parents, side))
        .collect();
    sides
        .into_iter()
        .filter(|&side| held_roots.contains(&root(&mut parents, side)))
        .collect()
}

/// The row each end of `edge` would take to stay apart from an edge running the other way: its
/// source end leaving and its target end arriving.
fn raw_end_offsets(edge: &PortedEdge<NodeIndex>) -> (f64, f64) {
    (
        leaving_direction(edge.ports.source) * EDGE_OFFSET_ROWS,
        arriving_direction(edge.ports.target) * EDGE_OFFSET_ROWS,
    )
}

/// +1 for the row above the attachment row and -1 for the row below.
pub(crate) const fn leaving_direction(side: NodeSide) -> f64 {
    match side {
        NodeSide::East => 1.0,
        NodeSide::West => -1.0,
    }
}

pub(crate) const fn arriving_direction(side: NodeSide) -> f64 {
    match side {
        NodeSide::West => 1.0,
        NodeSide::East => -1.0,
    }
}

#[cfg(test)]
mod tests {
    use petgraph::graph::NodeIndex;

    use super::{EDGE_OFFSET_ROWS, EndOffsets, sides_to_offset};
    use crate::{
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::{LocalPos, WorldPos},
        layout::{LayoutNode, NodeRole},
        routed_window_graph::RoutedWindowGraph,
    };

    const WEST_EAST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);

    const WEST: WorldPos = WorldPos { x: 0, y: 0 };
    const EAST: WorldPos = WorldPos { x: 10, y: 0 };

    /// Nodes 0 and 1 at `WEST` and `EAST`, with `edges` all carried by each of `segments`.
    fn graph_with(
        edges: &[PortedEdge<NodeIndex>],
        segments: &[(WorldPos, WorldPos)],
    ) -> RoutedWindowGraph {
        let mut graph = RoutedWindowGraph::empty();
        graph.node_positions.insert(NodeIndex::new(0), WEST);
        graph.node_positions.insert(NodeIndex::new(1), EAST);
        graph.domain_edges = edges.to_vec();
        for &(first, second) in segments {
            graph.graph.add_edge(first, second, edges.to_vec());
        }
        graph
    }

    fn node_at(graph: &mut RoutedWindowGraph, position: WorldPos, role: NodeRole) {
        graph.node_data_by_pos.insert(
            position,
            LayoutNode::new(role, LocalPos::new_xy(position.x, position.y), (1, 1), None),
        );
    }

    fn offsets_on(graph: &RoutedWindowGraph, ends: (WorldPos, WorldPos)) -> Vec<EndOffsets> {
        graph.edge_rows.strokes[&ends]
            .iter()
            .map(|&(offsets, _)| offsets)
            .collect()
    }

    const fn level(offset: f64) -> EndOffsets {
        EndOffsets {
            first: offset,
            second: offset,
        }
    }

    #[test]
    fn test_loops_around_a_node_in_both_directions_are_held_apart_at_each_side() {
        let node = NodeIndex::new(0);
        let west_to_east = PortedEdge::new(node, node, WEST_EAST);
        let east_to_west = PortedEdge::new(node, node, EdgePorts::default());
        let turnaround = WorldPos::new(0, 2);
        let mut graph = graph_with(&[west_to_east, east_to_west], &[(WEST, turnaround)]);
        node_at(&mut graph, WEST, NodeRole::Data(node));
        node_at(&mut graph, turnaround, NodeRole::Routing);
        graph.add_lateral_side(WEST, turnaround, NodeSide::West);
        graph.add_lateral_side(WEST, turnaround, NodeSide::East);

        graph.trace_edges();

        // The west loop is drawn from the routing node to the node.
        let at_west_side: Vec<_> = graph.edge_rows.strokes[&(turnaround, WEST)]
            .iter()
            .map(|(offsets, edges)| (offsets.second, edges.clone()))
            .collect();
        assert_eq!(
            at_west_side,
            vec![
                (-EDGE_OFFSET_ROWS, vec![west_to_east]),
                (EDGE_OFFSET_ROWS, vec![east_to_west]),
            ]
        );
    }

    #[test]
    fn test_a_stroke_lists_its_offsets_in_the_order_its_segment_is_drawn_in() {
        let node = NodeIndex::new(0);
        let around = PortedEdge::new(node, node, WEST_EAST);
        let hairpin = PortedEdge::new(node, node, EdgePorts::new(NodeSide::West, NodeSide::West));
        let (before, after) = (WorldPos::new(0, 2), WorldPos::new(0, -2));
        let mut graph = graph_with(&[around, hairpin], &[(WEST, before), (WEST, after)]);
        node_at(&mut graph, WEST, NodeRole::Data(node));
        for (turnaround, side) in [(before, NodeSide::West), (after, NodeSide::East)] {
            node_at(&mut graph, turnaround, NodeRole::Routing);
            graph.add_lateral_side(WEST, turnaround, side);
        }
        graph.graph.add_edge(before, after, vec![around]);

        graph.trace_edges();

        // A west loop is drawn toward its node and an east loop away from it, whichever way the
        // edge runs.
        assert_eq!(
            offsets_on(&graph, (before, WEST)),
            vec![EndOffsets {
                first: 0.0,
                second: -EDGE_OFFSET_ROWS
            }]
        );
        assert_eq!(
            offsets_on(&graph, (WEST, after)),
            vec![EndOffsets {
                first: -EDGE_OFFSET_ROWS,
                second: 0.0
            }]
        );
    }

    #[test]
    fn test_an_edge_between_a_plain_side_and_a_shared_one_is_offset_at_both_ends() {
        let node = NodeIndex::new(1);
        let forward = PortedEdge::new(NodeIndex::new(0), node, EdgePorts::default());
        let loop_around = PortedEdge::new(node, node, WEST_EAST);
        let mut graph = graph_with(&[forward, loop_around], &[]);
        graph.graph.add_edge(WEST, EAST, vec![forward]);
        graph.trace_edges();
        assert_eq!(
            offsets_on(&graph, (WEST, EAST)),
            vec![level(EDGE_OFFSET_ROWS)]
        );
    }

    #[test]
    fn test_every_edge_end_on_a_flank_is_offset_when_a_joined_side_needs_it() {
        // The edge from 2 to 1 leaves the west side of 2, where edges also arrive, so it is held
        // apart. It arrives at the west side of 1 beside the edge from 0, which must follow it.
        let (start, bubble, other) = (NodeIndex::new(0), NodeIndex::new(1), NodeIndex::new(2));
        let west_to_west = EdgePorts::new(NodeSide::West, NodeSide::West);
        let into_flank = PortedEdge::new(start, bubble, EdgePorts::default());
        let held = PortedEdge::new(other, bubble, west_to_west);
        let feeding = PortedEdge::new(NodeIndex::new(3), other, EdgePorts::default());
        let sides = sides_to_offset(&[into_flank, held, feeding]);
        for edge in [into_flank, held, feeding] {
            assert!(sides.contains(&(edge.source, edge.ports.source)));
            assert!(sides.contains(&(edge.target, edge.ports.target)));
        }
    }

    #[test]
    fn test_a_side_with_traffic_in_one_direction_keeps_its_row() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let mut graph = graph_with(&[forward], &[(WEST, EAST)]);
        graph.trace_edges();
        assert_eq!(offsets_on(&graph, (WEST, EAST)), vec![level(0.0)]);
    }

    #[test]
    fn test_opposite_edges_between_two_nodes_run_half_a_row_apart() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let backward = PortedEdge::new(NodeIndex::new(1), NodeIndex::new(0), WEST_EAST);
        let mut graph = graph_with(&[forward, backward], &[(WEST, EAST)]);
        graph.trace_edges();
        assert_eq!(
            offsets_on(&graph, (WEST, EAST)),
            vec![level(EDGE_OFFSET_ROWS), level(-EDGE_OFFSET_ROWS)]
        );
    }

    #[test]
    fn test_a_routing_node_shared_by_mirrored_edges_offsets_each() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let backward = PortedEdge::new(NodeIndex::new(1), NodeIndex::new(0), WEST_EAST);
        let routing = WorldPos::new(5, 0);
        let mut graph = graph_with(&[forward, backward], &[(WEST, routing), (routing, EAST)]);
        graph.mirrors = vec![(forward, backward)];
        node_at(&mut graph, routing, NodeRole::Routing);
        graph.trace_edges();
        let first = offsets_on(&graph, (WEST, routing));
        let second = offsets_on(&graph, (routing, EAST));
        // Each edge keeps one row on both sides of the routing node.
        for edge_index in 0..2 {
            assert_eq!(first[edge_index].second, second[edge_index].first);
        }
        assert_eq!(first[1].second, -EDGE_OFFSET_ROWS);
    }

    #[test]
    fn test_a_routing_node_keeps_its_row_when_neither_end_is_offset() {
        let backward = PortedEdge::new(NodeIndex::new(1), NodeIndex::new(0), WEST_EAST);
        let routing = WorldPos::new(5, 0);
        let mut graph = graph_with(&[backward], &[(WEST, routing), (routing, EAST)]);
        graph.trace_edges();
        assert_eq!(offsets_on(&graph, (WEST, routing)), vec![level(0.0)]);
    }

    #[test]
    fn test_a_side_port_keeps_the_row_of_the_data_node_it_serves() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let backward = PortedEdge::new(NodeIndex::new(1), NodeIndex::new(0), WEST_EAST);
        let port = WorldPos::new(4, 0);
        let mut graph = graph_with(&[forward, backward], &[(WEST, port), (port, EAST)]);
        node_at(&mut graph, WEST, NodeRole::Data(NodeIndex::new(0)));
        node_at(&mut graph, port, NodeRole::Routing);
        let port_node = graph
            .node_data_by_pos
            .get_mut(&port)
            .expect("should have added the port");
        port_node.side_port_offset = 4;
        port_node.side_port_anchor = Some(NodeIndex::new(0));
        graph.trace_edges();
        // The east port of the west node serves its east side, which carries both edges: the
        // forward edge leaves it high and the backward edge arrives low, from the data node to
        // the port without a jog.
        assert_eq!(
            offsets_on(&graph, (WEST, port)),
            vec![level(EDGE_OFFSET_ROWS), level(-EDGE_OFFSET_ROWS)]
        );
    }

    #[test]
    fn test_a_dead_end_beside_a_route_takes_no_row() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let spur = WorldPos::new(5, 3);
        let graph = {
            let mut graph = graph_with(&[forward], &[(WEST, EAST), (WEST, spur)]);
            graph.trace_edges();
            graph
        };
        assert!(graph.edge_rows.strokes.contains_key(&(WEST, EAST)));
        assert!(!graph.edge_rows.strokes.contains_key(&(WEST, spur)));
    }

    #[test]
    fn test_an_edge_without_a_route_is_listed_and_takes_rows_wherever_it_is_carried() {
        let forward = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(1), EdgePorts::default());
        let loop_around = PortedEdge::new(NodeIndex::new(1), NodeIndex::new(1), WEST_EAST);
        let stop = WorldPos::new(5, 0);
        let mut graph = graph_with(&[forward, loop_around], &[]);
        graph.graph.add_edge(WEST, stop, vec![forward]);
        graph.trace_edges();
        assert_eq!(graph.untraced_edges, vec![forward, loop_around]);
        assert_eq!(
            offsets_on(&graph, (WEST, stop)),
            vec![EndOffsets {
                first: EDGE_OFFSET_ROWS,
                second: 0.0
            }]
        );
    }

    #[test]
    fn test_a_hairpin_makes_its_side_carry_traffic_both_ways() {
        let node = NodeIndex::new(0);
        let hairpin = PortedEdge::new(node, node, EdgePorts::new(NodeSide::East, NodeSide::East));
        let sides = sides_to_offset(&[hairpin]);
        assert!(sides.contains(&(node, NodeSide::East)));
        assert!(!sides.contains(&(node, NodeSide::West)));
    }

    #[test]
    fn test_a_lone_loop_around_a_node_leaves_its_sides_unshared() {
        let node = NodeIndex::new(0);
        let around = PortedEdge::new(node, node, EdgePorts::default());
        assert!(sides_to_offset(&[around]).is_empty());
    }
}
