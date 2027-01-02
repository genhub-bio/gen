//! Carries curved-mode edges around the ends of their nodes through lateral bend nodes.
//!
//! In a curved drawing a loop is a turnaround beside its node and a straight return run, never a
//! vertex of its own, and a vertex in the layered layout would claim a layer, rows and columns of
//! empty space and pull the chains of the edges it serves far from their nodes. So those edges
//! join the layered layout as ordinary edges. Once Sugiyama has ordered the layers, an end that
//! attaches on the side its edge does not leave toward gets a routing node in its own layer,
//! seated beside its node at the place that keeps the edge from crossing any other edge between
//! the two layers. As in a rectilinear layout, an in-layer edge tagged with the side the end
//! attaches to joins the routing node to its node, and the renderers read the side the loop
//! bulges toward from that edge.

use std::collections::BTreeMap;

use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph};

use crate::{
    edge_ports::{NodeSide, PortedEdge},
    lateral_bends::seat_lateral_bends,
    layout::{LayoutEdge, LayoutNode, NodeRole},
};

type LayoutGraph = StableGraph<LayoutNode, LayoutEdge, Undirected, u32>;

/// Remove the routing nodes that no edge reaches. When parallel edges between two nodes share one
/// dummy chain, the chains Sugiyama made for the others stay in their layers with nothing attached,
/// and each would claim a row of its layer for nothing.
pub(crate) fn drop_orphaned_routing_nodes(graph: &mut LayoutGraph) {
    let orphans: Vec<NodeIndex<u32>> = graph
        .node_indices()
        .filter(|&index| {
            matches!(graph[index].role, NodeRole::Routing)
                && graph.neighbors(index).next().is_none()
        })
        .collect();
    for index in orphans {
        graph.remove_node(index);
    }
}

/// What [`insert_lateral_bend_nodes`] added to the layout.
#[derive(Default)]
pub(crate) struct LateralBendNodes {
    /// Each self edge's routing node with the node it serves, which have to stay together.
    self_loops: Vec<(NodeIndex<u32>, NodeIndex<u32>)>,
}

/// Seat a routing node beside every end of `domain_edges` that attaches on the wrong side (see
/// [`seat_lateral_bends`]) and join each to its node with an in-layer edge that records the side
/// its loop bulges toward.
pub(crate) fn insert_lateral_bend_nodes(
    graph: &mut LayoutGraph,
    domain_edges: &[PortedEdge<NodeIndex>],
) -> LateralBendNodes {
    let bends = seat_lateral_bends(graph, domain_edges);
    for end in bends.ends {
        join_lateral_bend(
            graph,
            (end.node, end.routing),
            (end.side, end.is_source),
            end.edge,
        );
    }
    let mut self_loops = Vec::new();
    for bend in bends.self_edges {
        self_loops.push((bend.node, bend.routing));
        let ports = bend.edge.ports;
        for (side, is_source) in [(ports.source, true), (ports.target, false)] {
            join_lateral_bend(
                graph,
                (bend.node, bend.routing),
                (side, is_source),
                bend.edge,
            );
        }
    }
    LateralBendNodes { self_loops }
}

/// Pull each self edge's routing node up against its node, or against the routing node of
/// another self edge that already sits between them. Coordinate assignment places a routing node
/// with no edge to another layer anywhere in its gap of the layer order, which can leave rows
/// between it and its node for other edges to cross the loop through. Compaction keeps the
/// distance it is given only as a minimum, so each also records a tie that holds it there.
pub(crate) fn tether_self_loops(graph: &mut LayoutGraph, lateral_bend_nodes: &LateralBendNodes) {
    let mut by_node: BTreeMap<NodeIndex<u32>, Vec<NodeIndex<u32>>> = BTreeMap::new();
    for &(node, routing) in &lateral_bend_nodes.self_loops {
        by_node.entry(node).or_default().push(routing);
    }
    for (node, mut routing_nodes) in by_node {
        let node_row = graph[node].pos.y;
        routing_nodes.sort_by_key(|&routing| graph[routing].pos.y);
        let (above, below): (Vec<_>, Vec<_>) = routing_nodes
            .into_iter()
            .partition(|&routing| graph[routing].pos.y < node_row);
        let mut previous = node;
        for routing in above.into_iter().rev() {
            let row = graph[previous].pos.y - graph[routing].vertical_separation(&graph[previous]);
            graph[routing].pos.y = row;
            graph[routing].row_tether = Some((previous, row - graph[previous].pos.y));
            previous = routing;
        }
        let mut previous = node;
        for routing in below {
            let row = graph[previous].pos.y + graph[previous].vertical_separation(&graph[routing]);
            graph[routing].pos.y = row;
            graph[routing].row_tether = Some((previous, row - graph[previous].pos.y));
            previous = routing;
        }
    }
}

/// The in-layer edge from `node` to the `routing` node beside it that carries the loop of one end
/// of a domain edge. It runs from `node` to `routing` when the end is a target and the other way
/// when it is a source.
fn join_lateral_bend(
    graph: &mut LayoutGraph,
    (node, routing): (NodeIndex<u32>, NodeIndex<u32>),
    (side, is_source): (NodeSide, bool),
    domain_edge: PortedEdge<NodeIndex>,
) {
    let weight = LayoutEdge {
        bundle: vec![domain_edge],
        in_layer_side: Some(side),
    };
    if is_source {
        graph.add_edge(routing, node, weight);
    } else {
        graph.add_edge(node, routing, weight);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{edge_ports::EdgePorts, geometry::LocalPos};

    fn domain(index: usize) -> NodeIndex {
        NodeIndex::new(index)
    }

    fn data(index: usize, x: i64, y: i64) -> LayoutNode {
        LayoutNode::new(
            NodeRole::Data(domain(index)),
            LocalPos::new_xy(x, y),
            (1, 1),
            Some(x as i32),
        )
    }

    fn ported_edge(source: usize, target: usize, ports: EdgePorts) -> PortedEdge<NodeIndex> {
        PortedEdge {
            source: domain(source),
            target: domain(target),
            ports,
        }
    }

    const WEST_EAST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);
    const EAST_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);

    /// Data nodes 0 and 1 in adjacent layers, joined by one edge from 0 to 1 with `ports`.
    fn two_nodes(ports: EdgePorts) -> (LayoutGraph, NodeIndex<u32>, NodeIndex<u32>) {
        let mut graph = LayoutGraph::default();
        let first = graph.add_node(data(0, 0, 0));
        let second = graph.add_node(data(1, 1, 0));
        graph.add_edge(first, second, LayoutEdge::new(ported_edge(0, 1, ports)));
        (graph, first, second)
    }

    /// Each in-layer edge as its data node, its routing node and the side it records.
    fn lateral_edges(graph: &LayoutGraph) -> Vec<(NodeIndex<u32>, NodeIndex<u32>, NodeSide)> {
        graph
            .edge_indices()
            .filter_map(|edge| {
                let side = graph[edge].in_layer_side?;
                let (first, second) = graph.edge_endpoints(edge)?;
                let is_routing =
                    |index: NodeIndex<u32>| matches!(graph[index].role, NodeRole::Routing);
                Some(if is_routing(first) {
                    (second, first, side)
                } else {
                    (first, second, side)
                })
            })
            .collect()
    }

    fn routing_nodes(graph: &LayoutGraph) -> Vec<NodeIndex<u32>> {
        graph
            .node_indices()
            .filter(|&index| matches!(graph[index].role, NodeRole::Routing))
            .collect()
    }

    #[test]
    fn test_routing_nodes_without_edges_are_dropped() {
        let (mut graph, first, second) = two_nodes(EdgePorts::default());
        let orphan = graph.add_node(LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(0, 1),
            (1, 1),
            Some(0),
        ));
        drop_orphaned_routing_nodes(&mut graph);
        assert!(graph.node_weight(orphan).is_none());
        assert!(graph.node_weight(first).is_some() && graph.node_weight(second).is_some());
    }

    #[test]
    fn test_edge_leaving_the_side_it_continues_toward_gets_no_routing_node() {
        let (mut graph, _, _) = two_nodes(EdgePorts::default());
        let edges = [ported_edge(
            0,
            1,
            EdgePorts::new(NodeSide::East, NodeSide::West),
        )];
        insert_lateral_bend_nodes(&mut graph, &edges);
        assert!(routing_nodes(&graph).is_empty());
        assert!(lateral_edges(&graph).is_empty());
    }

    #[test]
    fn test_east_to_east_edge_gets_a_routing_node_beside_each_end() {
        let (mut graph, first, second) = two_nodes(EAST_EAST);
        // From 0 east to 1 east: 1 continues west toward 0 from its east side, so it loops.
        let edges = [ported_edge(0, 1, EAST_EAST)];
        insert_lateral_bend_nodes(&mut graph, &edges);
        let [routing] = routing_nodes(&graph)[..] else {
            panic!("should add one routing node");
        };
        assert_eq!(graph[routing].pos.x, graph[second].pos.x);
        assert!(graph.find_edge(routing, first).is_some());
        assert!(graph.find_edge(first, second).is_none());
        assert_eq!(lateral_edges(&graph), [(second, routing, NodeSide::East)]);
    }

    #[test]
    fn test_routing_node_takes_the_gap_that_crosses_the_fewest_edges() {
        // Layer 0 holds three nodes, and the edge from `node` (layer 1, row 1) continues to the
        // middle one. `other` above `node` connects to the lowest, so the only gap that does not
        // cross it is the one above `other`, though that is not beside `node`.
        let mut graph = LayoutGraph::default();
        let other = graph.add_node(data(2, 1, 0));
        let node = graph.add_node(data(0, 1, 1));
        let _first = graph.add_node(data(4, 0, 0));
        let middle = graph.add_node(data(1, 0, 1));
        let last = graph.add_node(data(3, 0, 2));
        graph.add_edge(node, middle, LayoutEdge::new(ported_edge(0, 1, EAST_EAST)));
        graph.add_edge(
            other,
            last,
            LayoutEdge::new(ported_edge(2, 3, EdgePorts::default())),
        );
        insert_lateral_bend_nodes(&mut graph, &[ported_edge(0, 1, EAST_EAST)]);
        let [routing] = routing_nodes(&graph)[..] else {
            panic!("should add one routing node");
        };
        assert!(graph[routing].pos.y < graph[other].pos.y);
    }

    #[test]
    fn test_loop_is_found_when_the_layout_edge_runs_toward_the_claiming_node() {
        // The layout edge runs from node 1 (layer 1) to node 0 (layer 0), but the domain edge
        // starts at node 0 and attaches east, so its end at node 1 needs a loop and its chain is
        // found from the edge's target side.
        let mut graph = LayoutGraph::default();
        let first = graph.add_node(data(0, 0, 0));
        let second = graph.add_node(data(1, 1, 0));
        graph.add_edge(second, first, LayoutEdge::new(ported_edge(0, 1, EAST_EAST)));
        insert_lateral_bend_nodes(&mut graph, &[ported_edge(0, 1, EAST_EAST)]);
        assert_eq!(routing_nodes(&graph).len(), 1);
        assert_eq!(lateral_edges(&graph).len(), 1);
    }

    #[test]
    fn test_routing_node_prefers_the_gap_beside_its_node_when_none_crosses_less() {
        let (mut graph, _, second) = two_nodes(EAST_EAST);
        insert_lateral_bend_nodes(&mut graph, &[ported_edge(0, 1, EAST_EAST)]);
        let [routing] = routing_nodes(&graph)[..] else {
            panic!("should add one routing node");
        };
        assert_eq!((graph[routing].pos.y - graph[second].pos.y).abs(), 1);
    }

    #[test]
    fn test_self_edge_between_sides_gets_one_routing_node_and_two_in_layer_edges() {
        let mut graph = LayoutGraph::default();
        let node = graph.add_node(data(0, 0, 0));
        let edges = [ported_edge(0, 0, WEST_EAST)];
        insert_lateral_bend_nodes(&mut graph, &edges);
        let [routing] = routing_nodes(&graph)[..] else {
            panic!("should add one routing node");
        };
        let mut sides: Vec<_> = lateral_edges(&graph)
            .into_iter()
            .map(|(anchor, bend, side)| {
                assert_eq!((anchor, bend), (node, routing));
                side
            })
            .collect();
        sides.sort_by_key(|side| matches!(side, NodeSide::East));
        assert_eq!(sides, [NodeSide::West, NodeSide::East]);
    }

    #[test]
    fn test_in_layer_edge_keeps_the_domain_edge_it_carries() {
        let (mut graph, _, _) = two_nodes(EAST_EAST);
        insert_lateral_bend_nodes(&mut graph, &[ported_edge(0, 1, EAST_EAST)]);
        let bundles: Vec<_> = graph
            .edge_weights()
            .filter(|weight| weight.in_layer_side.is_some())
            .map(|weight| weight.bundle.clone())
            .collect();
        assert_eq!(bundles, [vec![ported_edge(0, 1, EAST_EAST)]]);
    }
}
