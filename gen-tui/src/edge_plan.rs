//! Every decision about how the declared edges of a window are laid out: the order of the nodes,
//! which window-graph leg and lateral bends each edge needs, which edges share a leg, and which
//! endpoints have to keep their order. [`plan_window_edges`] takes all of them at once, and
//! `crate::crawl` only turns the result into a window graph.
//!
//! Layers run left to right, so an edge from the east of its source to the west of its target is
//! only drawable directly when the source comes first. Every other combination joins the layered
//! layout as a single leg that runs the way the layout reads, and routing nodes seated beside its
//! ends after the layers are placed carry it around the nodes (see [`crate::lateral_bends`]).

use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

use LegEnd::{Source, Target};
use petgraph::{graph::NodeIndex, graphmap::DiGraphMap};

use crate::{
    crawl::StructuralSubgraph,
    cycle_removal::remove_cycles,
    edge_ports::{EdgePorts, NodeSide, PortedEdge},
    layout_mode::LayoutMode,
};

/// Each kept edge of a mirrored pair with the same-sided reverse edge that is dropped for it (see
/// `mirrored_edges`).
pub(crate) type MirroredEdges<N = NodeIndex> = Vec<(PortedEdge<N>, PortedEdge<N>)>;

/// A window-graph edge to add, oriented the way the layout reads it (earlier layer first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WindowLeg<N> {
    pub(crate) from: N,
    pub(crate) to: N,
    /// The domain edge the leg stands for.
    pub(crate) edge: PortedEdge<N>,
}

/// Two nodes whose layers must keep their order because a bent route joins them, with the node
/// each endpoint's route leaves it toward, if any, so the request can follow an endpoint that
/// replication split into copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OrderingRequest<N> {
    pub(crate) earlier: N,
    pub(crate) later: N,
    pub(crate) earlier_via: Option<N>,
    pub(crate) later_via: Option<N>,
}

/// How the declared edges of a window are laid out.
#[derive(Debug)]
pub(crate) struct WindowEdgePlan<N> {
    /// Every declared edge, sorted, whether or not it has a leg of its own.
    pub(crate) domain_edges: Vec<PortedEdge<N>>,
    /// The edges the layered layout gets, in the order they are to be added.
    pub(crate) legs: Vec<WindowLeg<N>>,
    /// At most one request per `(earlier, later)` pair.
    pub(crate) ordering_requests: Vec<OrderingRequest<N>>,
    /// The domain edges that are drawn on the route of another and so have no leg.
    pub(crate) mirrors: MirroredEdges<N>,
}

/// One end of a leg in a [`LateralBendPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegEnd {
    Source,
    Target,
}

/// A window-graph edge of a [`LateralBendPlan`], oriented the way the layout reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Leg {
    from: LegEnd,
    to: LegEnd,
}

/// The window-graph edges standing in for one domain edge.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LateralBendPlan {
    legs: Vec<Leg>,
    /// Whether the edge is carried around its nodes by routing nodes seated beside them after
    /// layout (see [`crate::lateral_bends::seat_lateral_bends`]). False only for a plain leg or
    /// an arc.
    lateral_bend_nodes: bool,
}

/// How an edge constrains the order of its endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrderingConstraint {
    /// The source must come before the target.
    SourceFirst,
    /// The target must come before the source.
    TargetFirst,
}

/// Decide how the edges inside `neighborhood` are laid out.
///
/// The nodes are first ordered by the edges that ask for an order (cycle removal breaks any cycle
/// among them). Each edge then gets at most one leg that runs the way the layout reads. When its
/// sides disagree with that order it is carried around its nodes later, and an
/// [`OrderingRequest`] keeps the ranks of its endpoints in the chosen order. Two edges that would
/// add the same plain leg share one, which names the first of them; the second is laid out beside
/// it (see [`crate::lateral_bends::insert_in_layer_bends`]) or else drawn on its route (see
/// `crate::routed_window_graph`).
///
/// `order_hints` gives the places of the nodes whose left to right order the caller knows.
///
/// When `layout_mode` is curved, an edge and its same-sided reverse (see `mirrored_edges`) join the
/// layered layout as one edge; the reverse is a domain edge only, restored on the route of the
/// other. This is the one place those pairs are decided: later stages read them instead of working
/// them out again.
pub(crate) fn plan_window_edges<N>(
    neighborhood: &StructuralSubgraph<N>,
    order_hints: &HashMap<N, i64>,
    layout_mode: LayoutMode,
) -> WindowEdgePlan<N>
where
    N: Copy + Eq + Hash + Ord + 'static,
{
    let domain_edges = declare_edges(neighborhood);
    let position_in_order = order_nodes(&neighborhood.nodes, &domain_edges, order_hints);

    // A curved layout draws an edge and its same-sided reverse along one route, so only the kept
    // one of each pair takes part in the layered layout. The other stays a domain edge, and
    // `RoutedWindowGraph` puts it back on the route of the one it mirrors.
    let mirrors = if layout_mode.is_curved() {
        mirrored_edges(&domain_edges)
    } else {
        Vec::new()
    };
    let dropped_mirrors: HashSet<PortedEdge<N>> =
        mirrors.iter().map(|&(_, dropped)| dropped).collect();

    let mut legs = Vec::new();
    let mut plain_legs: HashSet<(N, N)> = HashSet::new();
    let mut ordering_requests: Vec<OrderingRequest<N>> = Vec::new();
    for &edge in &domain_edges {
        if dropped_mirrors.contains(&edge) {
            continue;
        }
        // An edge that leaves a side of a node and returns to it is a hairpin, which an arc
        // beside that side turns around.
        let plan = if edge.is_hairpin() {
            plan_hairpin_arc()
        } else {
            // A loop's target never follows its source in the order, but a loop that leaves the
            // west side and returns on the east side travels the same legs the other way round.
            let target_follows_source = if edge.source == edge.target {
                edge.ports == EdgePorts::new(NodeSide::West, NodeSide::East)
            } else {
                position_in_order[&edge.target] > position_in_order[&edge.source]
            };
            plan_lateral_bends(
                edge.ports,
                target_follows_source,
                edge.source == edge.target,
            )
        };
        let resolve = |end: LegEnd| match end {
            Source => edge.source,
            Target => edge.target,
        };
        for leg in &plan.legs {
            let (from, to) = (resolve(leg.from), resolve(leg.to));
            // Two domain edges can lay out as one plain window edge; the first one wins.
            if !plan.lateral_bend_nodes && !plain_legs.insert((from, to)) {
                continue;
            }
            legs.push(WindowLeg { from, to, edge });
        }
        // The legs alone do not tie the endpoints' ranks to the cycle-removal order, so a
        // bent route also asks for its endpoints to stay in that order.
        if plan.lateral_bend_nodes && edge.source != edge.target {
            let source_first = position_in_order[&edge.source] < position_in_order[&edge.target];
            let source_via = plan
                .legs
                .iter()
                .find(|leg| leg.from == Source)
                .map(|leg| resolve(leg.to));
            let target_via = plan
                .legs
                .iter()
                .find(|leg| leg.to == Target)
                .map(|leg| resolve(leg.from));
            let request = if source_first {
                OrderingRequest {
                    earlier: edge.source,
                    later: edge.target,
                    earlier_via: source_via,
                    later_via: target_via,
                }
            } else {
                OrderingRequest {
                    earlier: edge.target,
                    later: edge.source,
                    earlier_via: target_via,
                    later_via: source_via,
                }
            };
            if !ordering_requests
                .iter()
                .any(|known| (known.earlier, known.later) == (request.earlier, request.later))
            {
                ordering_requests.push(request);
            }
        }
    }

    WindowEdgePlan {
        domain_edges,
        legs,
        ordering_requests,
        mirrors,
    }
}

/// The edges to lay out: one per set of ports of each node pair inside the window, sorted and
/// without repeats.
fn declare_edges<N>(neighborhood: &StructuralSubgraph<N>) -> Vec<PortedEdge<N>>
where
    N: Copy + Eq + Hash + Ord,
{
    let mut declared_edges: Vec<PortedEdge<N>> = neighborhood
        .edges
        .iter()
        .flat_map(|&(source, target)| {
            neighborhood
                .ports_of(source, target)
                .into_iter()
                .map(move |ports| PortedEdge::new(source, target, ports))
        })
        .collect();
    declared_edges.sort();
    declared_edges.dedup();
    declared_edges
}

/// The first sort: an order of the nodes that agrees with the hints and with as many edges as
/// possible, as each node's position in it. Only edges that attach east to west or west to east
/// say anything about the order.
fn order_nodes<N>(
    nodes: &[N],
    declared_edges: &[PortedEdge<N>],
    order_hints: &HashMap<N, i64>,
) -> HashMap<N, usize>
where
    N: Copy + Eq + Hash + Ord + 'static,
{
    let mut ordering_graph: DiGraphMap<N, ()> = DiGraphMap::new();
    for &node in nodes {
        ordering_graph.add_node(node);
    }
    let mut hinted_nodes: Vec<(i64, N)> = order_hints
        .iter()
        .map(|(&node, &hint)| (hint, node))
        .collect();
    hinted_nodes.sort();
    for pair in hinted_nodes.windows(2) {
        ordering_graph.add_edge(pair[0].1, pair[1].1, ());
    }
    let against_hints = |edge: &PortedEdge<N>| {
        matches!(
            (order_hints.get(&edge.source), order_hints.get(&edge.target)),
            (Some(source_hint), Some(target_hint)) if target_hint < source_hint
        )
    };
    for edge in declared_edges
        .iter()
        .filter(|edge| edge.source != edge.target && !against_hints(edge))
    {
        match ordering_constraint(edge.ports) {
            Some(OrderingConstraint::SourceFirst) => {
                ordering_graph.add_edge(edge.source, edge.target, ());
            }
            Some(OrderingConstraint::TargetFirst) => {
                ordering_graph.add_edge(edge.target, edge.source, ());
            }
            None => {}
        }
    }
    remove_cycles(&ordering_graph, None, None)
        .ordering
        .into_iter()
        .enumerate()
        .map(|(position, node)| (node, position))
        .collect()
}

/// The order an edge asks for, or `None` when it attaches to the same side at both ends.
fn ordering_constraint(ports: EdgePorts) -> Option<OrderingConstraint> {
    match (ports.source, ports.target) {
        (NodeSide::East, NodeSide::West) => Some(OrderingConstraint::SourceFirst),
        (NodeSide::West, NodeSide::East) => Some(OrderingConstraint::TargetFirst),
        _ => None,
    }
}

/// The plan of an edge between two nodes, or from a node to itself when `is_loop`. The edge joins
/// the layered layout as a single leg that runs the way the layout reads, so it takes no room of
/// its own there. `target_follows_source` is the endpoints' relative order in the cycle-removal
/// ordering; an edge from a node to itself never has its target following its source.
///
/// When the sides disagree with that order, a west side on the earlier node or an east side on the
/// later one, or when the edge leaves a node and returns to it on the other side, routing nodes
/// beside its nodes carry it around them once the layers are placed. A self edge has no leg at all.
fn plan_lateral_bends(
    ports: EdgePorts,
    target_follows_source: bool,
    is_loop: bool,
) -> LateralBendPlan {
    let leg = match (is_loop, target_follows_source) {
        (true, _) => None,
        (false, true) => Some(Leg {
            from: Source,
            to: Target,
        }),
        (false, false) => Some(Leg {
            from: Target,
            to: Source,
        }),
    };
    let reads_in_order = !is_loop
        && match (ports.source, ports.target) {
            (NodeSide::East, NodeSide::West) => target_follows_source,
            (NodeSide::West, NodeSide::East) => !target_follows_source,
            _ => false,
        };
    LateralBendPlan {
        legs: leg.into_iter().collect(),
        lateral_bend_nodes: !reads_in_order,
    }
}

/// The edge pairs a curved layout lays out once. An edge and its reverse that attach to the same
/// two sides run the same route in opposite directions, so the layered layout (and the loop
/// routing nodes it seats) only needs one of them; the other is restored on the same route
/// afterwards. Returns `(kept, dropped)` for each pair. Of an east-to-west edge and its
/// west-to-east reverse the east-to-west one is kept; of two edges that attach to the same side at
/// both ends, the one with the lower `(source, target)` is kept, so the choice never depends on
/// the order the edges came in. A loop that leaves one side of its node and returns on the other
/// pairs with the loop that runs it the other way round; a hairpin, which leaves and returns on
/// one side, is its own reverse and pairs with nothing.
fn mirrored_edges<N: Copy + Eq + Ord>(edges: &[PortedEdge<N>]) -> MirroredEdges<N> {
    let mut mirrored = Vec::new();
    for &edge in edges {
        let reverse = edge.reversed();
        if !edges.contains(&reverse) {
            continue;
        }
        let kept = if edge.ports == reverse.ports {
            (edge.source, edge.target) < (reverse.source, reverse.target)
        } else {
            edge.ports == EdgePorts::default()
        };
        if kept {
            mirrored.push((edge, reverse));
        }
    }
    mirrored
}

/// The edges that are hairpins.
pub(crate) fn hairpins(domain_edges: &[PortedEdge<NodeIndex>]) -> Vec<PortedEdge<NodeIndex>> {
    domain_edges
        .iter()
        .filter(|edge| edge.is_hairpin())
        .copied()
        .collect()
}

/// The plan of a hairpin: no legs, because the loop needs no layout space until the
/// layers are placed. The curved renderer draws it as an arc beside its node and the rectilinear
/// router as a lane (see [`crate::lateral_bends::insert_in_layer_bends`]).
fn plan_hairpin_arc() -> LateralBendPlan {
    LateralBendPlan {
        legs: Vec::new(),
        lateral_bend_nodes: false,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, HashMap},
        iter,
    };

    use super::{
        Leg, LegEnd,
        LegEnd::{Source, Target},
        OrderingConstraint, OrderingRequest, WindowEdgePlan, mirrored_edges, ordering_constraint,
        plan_lateral_bends, plan_window_edges,
    };
    use crate::{
        crawl::StructuralSubgraph,
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        layout_mode::LayoutMode,
    };

    const WEST_WEST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::West);
    const EAST_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);
    const WEST_EAST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);

    #[test]
    fn test_plan_is_one_leg_in_layout_order_with_lateral_bends() {
        for ports in [WEST_WEST, EAST_EAST] {
            let forward = plan_lateral_bends(ports, true, false);
            assert!(forward.lateral_bend_nodes);
            assert_eq!(
                forward.legs,
                vec![Leg {
                    from: Source,
                    to: Target
                }]
            );
            let backward = plan_lateral_bends(ports, false, false);
            assert_eq!(
                backward.legs,
                vec![Leg {
                    from: Target,
                    to: Source
                }]
            );
        }
    }

    #[test]
    fn test_plan_leaves_edges_that_read_in_order_alone() {
        let forward = plan_lateral_bends(EdgePorts::default(), true, false);
        assert!(!forward.lateral_bend_nodes);
        assert_eq!(forward.legs.len(), 1);
        assert!(!plan_lateral_bends(WEST_EAST, false, false).lateral_bend_nodes);
    }

    #[test]
    fn test_default_edge_against_the_order_is_bent_around_its_nodes() {
        let backward = plan_lateral_bends(EdgePorts::default(), false, false);
        assert!(backward.lateral_bend_nodes);
        assert_eq!(backward.legs.len(), 1);
    }

    #[test]
    fn test_west_to_east_is_bent_around_its_nodes_when_the_target_follows() {
        assert!(plan_lateral_bends(WEST_EAST, true, false).lateral_bend_nodes);
    }

    #[test]
    fn test_loop_between_opposite_sides_has_no_leg() {
        for ports in [WEST_EAST, EdgePorts::default()] {
            let plan = plan_lateral_bends(ports, ports == WEST_EAST, true);
            assert!(plan.lateral_bend_nodes && plan.legs.is_empty());
        }
    }

    #[test]
    fn test_west_to_east_is_a_reversed_straight_edge_when_the_target_comes_first() {
        let plan = plan_lateral_bends(WEST_EAST, false, false);
        assert!(!plan.lateral_bend_nodes);
        assert_eq!(
            plan.legs,
            vec![Leg {
                from: LegEnd::Target,
                to: LegEnd::Source
            }]
        );
    }

    #[test]
    fn test_only_mixed_sides_constrain_the_order() {
        assert_eq!(
            ordering_constraint(EdgePorts::default()),
            Some(OrderingConstraint::SourceFirst)
        );
        assert_eq!(
            ordering_constraint(WEST_EAST),
            Some(OrderingConstraint::TargetFirst)
        );
        assert_eq!(ordering_constraint(WEST_WEST), None);
        assert_eq!(ordering_constraint(EAST_EAST), None);
    }

    #[test]
    fn test_loops_around_a_node_in_both_directions_are_one_route() {
        let east_to_west = PortedEdge::new(0, 0, EdgePorts::default());
        let west_to_east = PortedEdge::new(0, 0, WEST_EAST);
        assert_eq!(
            mirrored_edges(&[west_to_east, east_to_west]),
            vec![(east_to_west, west_to_east)]
        );
    }

    #[test]
    fn test_a_hairpin_has_no_mirror() {
        assert!(mirrored_edges(&[PortedEdge::new(0, 0, EAST_EAST)]).is_empty());
    }

    #[test]
    fn test_east_to_east_pair_keeps_the_lower_edge() {
        let low = PortedEdge::new(0, 1, EAST_EAST);
        let high = PortedEdge::new(1, 0, EAST_EAST);
        assert_eq!(mirrored_edges(&[high, low]), vec![(low, high)]);
    }

    /// A window of the nodes that `edges` name, in node order, holding exactly those edges.
    fn window_of(edges: &[PortedEdge<u32>]) -> StructuralSubgraph<u32> {
        let mut nodes: Vec<u32> = edges
            .iter()
            .flat_map(|edge| iter::once(edge.source).chain(iter::once(edge.target)))
            .collect();
        nodes.sort();
        nodes.dedup();
        let mut edge_ports: BTreeMap<(u32, u32), Vec<EdgePorts>> = BTreeMap::new();
        for edge in edges {
            edge_ports
                .entry((edge.source, edge.target))
                .or_default()
                .push(edge.ports);
        }
        StructuralSubgraph {
            anchor: nodes[0],
            nodes,
            edges: edge_ports.keys().copied().collect(),
            edge_ports,
            wormhole_doors: Vec::new(),
        }
    }

    /// The plan of those edges with the nodes hinted into node order, so edges that say nothing
    /// about the order still see a known one.
    fn plan_of(edges: &[PortedEdge<u32>], layout_mode: LayoutMode) -> WindowEdgePlan<u32> {
        let window = window_of(edges);
        let hints = window
            .nodes
            .iter()
            .map(|&node| (node, i64::from(node)))
            .collect();
        plan_window_edges(&window, &hints, layout_mode)
    }

    /// Each leg of `plan` as its two ends in layout order.
    fn leg_ends(plan: &WindowEdgePlan<u32>) -> Vec<(u32, u32)> {
        plan.legs.iter().map(|leg| (leg.from, leg.to)).collect()
    }

    #[test]
    fn test_dropped_mirror_is_a_domain_edge_without_a_leg() {
        let kept = PortedEdge::new(0, 1, EAST_EAST);
        let dropped = PortedEdge::new(1, 0, EAST_EAST);

        let plan = plan_of(&[kept, dropped], LayoutMode::Curved);

        assert_eq!(plan.domain_edges, vec![kept, dropped]);
        assert_eq!(plan.mirrors, vec![(kept, dropped)]);
        assert_eq!(leg_ends(&plan), vec![(0, 1)]);
        assert_eq!(plan.legs[0].edge, kept);
    }

    #[test]
    fn test_without_mirror_dedup_both_edges_of_a_pair_get_a_leg() {
        let forward = PortedEdge::new(0, 1, EAST_EAST);
        let reverse = PortedEdge::new(1, 0, EAST_EAST);

        let plan = plan_of(&[forward, reverse], LayoutMode::Rectilinear);

        assert!(plan.mirrors.is_empty());
        assert_eq!(leg_ends(&plan), vec![(0, 1), (0, 1)]);
    }

    #[test]
    fn test_edges_that_read_as_the_same_plain_leg_share_the_first_ones() {
        // 0 -> 1 east to west and 1 -> 0 west to east both read left to right on the page, in
        // opposite directions between the same two nodes.
        let first = PortedEdge::new(0, 1, EdgePorts::default());
        let twin = PortedEdge::new(1, 0, WEST_EAST);

        let plan = plan_of(&[first, twin], LayoutMode::Rectilinear);

        assert_eq!(plan.domain_edges, vec![first, twin]);
        assert_eq!(leg_ends(&plan), vec![(0, 1)]);
        assert_eq!(plan.legs[0].edge, first);
        assert!(plan.ordering_requests.is_empty());
    }

    #[test]
    fn test_bent_edges_keep_a_leg_each_beside_a_plain_one() {
        let edges = [
            PortedEdge::new(0, 1, WEST_WEST),
            PortedEdge::new(0, 1, EdgePorts::default()),
            PortedEdge::new(0, 1, EAST_EAST),
        ];

        let plan = plan_of(&edges, LayoutMode::Rectilinear);

        assert_eq!(leg_ends(&plan), vec![(0, 1), (0, 1), (0, 1)]);
    }

    #[test]
    fn test_bent_routes_ask_once_per_pair_for_their_endpoint_order() {
        let edges = [
            PortedEdge::new(0, 1, WEST_WEST),
            PortedEdge::new(0, 1, EAST_EAST),
            PortedEdge::new(1, 1, EdgePorts::default()),
        ];

        let plan = plan_of(&edges, LayoutMode::Rectilinear);

        assert_eq!(
            plan.ordering_requests,
            vec![OrderingRequest {
                earlier: 0,
                later: 1,
                earlier_via: Some(1),
                later_via: Some(0),
            }]
        );
    }

    #[test]
    fn test_bent_route_with_a_reversed_leg_names_no_neighbor() {
        let plan = plan_of(&[PortedEdge::new(1, 0, EAST_EAST)], LayoutMode::Rectilinear);

        assert_eq!(leg_ends(&plan), vec![(0, 1)]);
        assert_eq!(
            plan.ordering_requests,
            vec![OrderingRequest {
                earlier: 0,
                later: 1,
                earlier_via: None,
                later_via: None,
            }]
        );
    }

    #[test]
    fn test_hairpin_is_a_domain_edge_without_a_leg_or_request() {
        let hairpin = PortedEdge::new(0, 0, EAST_EAST);

        let plan = plan_of(&[hairpin], LayoutMode::Rectilinear);

        assert_eq!(plan.domain_edges, vec![hairpin]);
        assert!(plan.legs.is_empty());
        assert!(plan.ordering_requests.is_empty());
    }

    #[test]
    fn test_edge_closing_a_cycle_is_bent_and_asks_for_its_endpoint_order() {
        let window = window_of(&[
            PortedEdge::new(0, 1, EdgePorts::default()),
            PortedEdge::new(1, 2, EdgePorts::default()),
            PortedEdge::new(2, 0, EdgePorts::default()),
        ]);

        let plan = plan_window_edges(&window, &HashMap::new(), LayoutMode::Curved);

        let looped = PortedEdge::new(2, 0, EdgePorts::default());
        assert_eq!(plan.domain_edges.len(), 3);
        assert_eq!(plan.domain_edges.last(), Some(&looped));
        assert_eq!(leg_ends(&plan), vec![(0, 1), (1, 2), (0, 2)]);
        assert_eq!(plan.ordering_requests.len(), 1);
    }

    #[test]
    fn test_order_hints_decide_which_edge_of_a_cycle_runs_backward() {
        let window = window_of(&[
            PortedEdge::new(0, 1, EdgePorts::default()),
            PortedEdge::new(1, 0, EdgePorts::default()),
        ]);

        for (hints, earlier, later) in [([(0, 0), (1, 1)], 0, 1), ([(0, 1), (1, 0)], 1, 0)] {
            let hints = HashMap::from(hints);
            let plan = plan_window_edges(&window, &hints, LayoutMode::Rectilinear);

            assert_eq!(leg_ends(&plan), vec![(earlier, later), (earlier, later)]);
        }
    }
}
