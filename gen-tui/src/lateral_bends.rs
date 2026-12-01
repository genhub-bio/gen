//! Seats a routing node beside every node end that attaches on the side its edge does not leave
//! toward, once Sugiyama has ordered the layers.
//!
//! Both render modes carry such an edge around its node with a routing node in the node's own
//! layer, seated at the place that keeps the edge from crossing any other edge between the two
//! layers. The seating is shared here. Both then join the routing node to its node with an
//! in-layer edge tagged with the side the end attaches to (see [`crate::curved_bends`] for the
//! curved layout). The edge router routes it as a lane on that side, and the curved renderers
//! draw the loop that bulges toward it.

use std::collections::{BTreeMap, HashMap, HashSet};

use petgraph::{
    Undirected,
    graph::NodeIndex,
    stable_graph::{EdgeIndex, StableGraph},
    visit::EdgeRef,
};

use crate::{
    edge_ports::{NodeSide, PortedEdge},
    layout::{LayoutEdge, LayoutNode, NodeRole},
};

type LayoutGraph = StableGraph<LayoutNode, LayoutEdge, Undirected, u32>;

/// A domain edge with an end on the wrong side: the layout nodes it joins and which of its ends,
/// source first, bend.
type BentEdge = (PortedEdge<NodeIndex>, [NodeIndex<u32>; 2], [bool; 2]);

/// A routing node seated beside the end of a domain edge that attaches on the wrong side.
pub(crate) struct BendEnd {
    pub(crate) routing: NodeIndex<u32>,
    pub(crate) node: NodeIndex<u32>,
    pub(crate) side: NodeSide,
    pub(crate) is_source: bool,
    pub(crate) edge: PortedEdge<NodeIndex>,
}

/// A routing node seated beside a node that an edge leaves on one side and returns to on the
/// other. It has no chain, so the one routing node serves both ends.
pub(crate) struct SelfBend {
    pub(crate) routing: NodeIndex<u32>,
    pub(crate) node: NodeIndex<u32>,
    pub(crate) edge: PortedEdge<NodeIndex>,
}

/// What [`seat_lateral_bends`] added to the layout.
#[derive(Default)]
pub(crate) struct LateralBends {
    pub(crate) ends: Vec<BendEnd>,
    pub(crate) self_edges: Vec<SelfBend>,
}

/// Where a routing node sits in its layer: in the gap before the original node at `slot`, ordered
/// among the other nodes in that gap by the row of the neighbor it connects to.
struct Seat {
    routing: NodeIndex<u32>,
    slot: usize,
    neighbor_row: usize,
    /// The layer the seat's edge continues into; `None` for a self edge.
    neighbor_layer: Option<i64>,
}

/// The order of every layer as Sugiyama left it, before any routing node is seated.
struct LayerOrder {
    layers: BTreeMap<i64, Vec<NodeIndex<u32>>>,
    row: HashMap<NodeIndex<u32>, usize>,
}

impl LayerOrder {
    fn new(graph: &LayoutGraph) -> Self {
        let mut layers: BTreeMap<i64, Vec<NodeIndex<u32>>> = BTreeMap::new();
        for index in graph.node_indices() {
            layers.entry(graph[index].pos.x).or_default().push(index);
        }
        let mut row = HashMap::new();
        for layer in layers.values_mut() {
            layer.sort_by_key(|&index| (graph[index].pos.y, index));
            for (position, &index) in layer.iter().enumerate() {
                row.insert(index, position);
            }
        }
        Self { layers, row }
    }
}

/// The end of `edge` that is not `node`. An undirected edge reference always reports the node it
/// was found from as its source, so the true endpoints have to come from the graph.
fn other_end(graph: &LayoutGraph, edge: EdgeIndex<u32>, node: NodeIndex<u32>) -> NodeIndex<u32> {
    let (source, target) = graph
        .edge_endpoints(edge)
        .expect("should have the edge it was listed from");
    if source == node { target } else { source }
}

/// Whether an end on `side` of its node is the wrong side for an edge that continues east or west.
fn on_wrong_side(side: NodeSide, continues_east: bool) -> bool {
    matches!(
        (side, continues_east),
        (NodeSide::West, true) | (NodeSide::East, false)
    )
}

/// A chain of layout edges that joins `ends[0]` to `ends[1]` and whose first hop carries an
/// entry that `is_wanted` accepts: the nodes along it, ends included, with that first hop. A
/// chain's hops are routing nodes with two neighbors, so it is followed from the first hop on to
/// wherever it stops. Of several such chains the one with the first hop added first is taken.
fn find_chain(
    graph: &LayoutGraph,
    ends: [NodeIndex<u32>; 2],
    is_wanted: impl Fn(&PortedEdge<NodeIndex>) -> bool,
) -> Option<(Vec<NodeIndex<u32>>, EdgeIndex<u32>)> {
    let [from, to] = ends;
    let mut first_hops: Vec<_> = graph
        .edges(from)
        .filter(|edge| {
            let other = other_end(graph, edge.id(), from);
            graph[other].pos.x != graph[from].pos.x && edge.weight().bundle.iter().any(&is_wanted)
        })
        .map(|edge| (edge.id(), other_end(graph, edge.id(), from)))
        .collect();
    first_hops.sort_by_key(|&(edge, _)| edge);
    for (edge, first) in first_hops {
        let mut chain = vec![from, first];
        while let Some(&last) = chain.last() {
            if !matches!(graph[last].role, NodeRole::Routing) {
                break;
            }
            let neighbors: Vec<_> = graph.neighbors(last).collect();
            let [one, other] = neighbors[..] else { break };
            let previous = chain[chain.len() - 2];
            let next = if one == previous { other } else { one };
            if one == other || chain.contains(&next) {
                break;
            }
            chain.push(next);
        }
        if chain.last() == Some(&to) {
            return Some((chain, edge));
        }
    }
    None
}

/// Decide which of the parallel chains between two nodes each bent edge takes. Layering makes one
/// chain per parallel edge and cannot tell them apart, so which chain is whose is still open until
/// the bends are seated. The bent edges take, in the order given, the chains that were added
/// first, trading places with the edges that held them.
fn hand_out_chains(graph: &mut LayoutGraph, bent_edges: &[BentEdge]) {
    let mut handed_out: HashSet<PortedEdge<NodeIndex>> = HashSet::new();
    for &(edge, ends, _) in bent_edges {
        let is_available = |entry: &PortedEdge<NodeIndex>| {
            entry.node_pair() == edge.node_pair() && !handed_out.contains(entry)
        };
        let Some((_, first_hop)) = find_chain(graph, ends, is_available) else {
            continue;
        };
        let bundle = &graph[first_hop].bundle;
        if !bundle.contains(&edge)
            && let Some(&holder) = bundle.iter().find(|&entry| is_available(entry))
        {
            trade_places(graph, edge, holder);
        }
        handed_out.insert(edge);
    }
}

/// Put each of two domain edges on the layout edges the other was on.
fn trade_places(graph: &mut LayoutGraph, one: PortedEdge<NodeIndex>, other: PortedEdge<NodeIndex>) {
    for layout_edge in graph.edge_weights_mut() {
        for entry in &mut layout_edge.bundle {
            if *entry == one {
                *entry = other;
            } else if *entry == other {
                *entry = one;
            }
        }
    }
}

/// Replace the hop between `hop` (two adjacent nodes of a chain) by one between `replacement`,
/// keeping the hop's direction and taking `domain_edge` off the old edge.
fn reroute_hop(
    graph: &mut LayoutGraph,
    hop: [NodeIndex<u32>; 2],
    domain_edge: PortedEdge<NodeIndex>,
    replacement: [NodeIndex<u32>; 2],
) {
    let [from, to] = hop;
    let Some(edge) = graph
        .edges(from)
        .find(|edge| {
            other_end(graph, edge.id(), from) == to && edge.weight().bundle.contains(&domain_edge)
        })
        .map(|edge| edge.id())
    else {
        return;
    };
    let from_is_source = graph
        .edge_endpoints(edge)
        .is_some_and(|(source, _)| source == from);
    let bundle = &mut graph[edge].bundle;
    bundle.retain(|&entry| entry != domain_edge);
    if bundle.is_empty() {
        graph.remove_edge(edge);
    }
    let weight = LayoutEdge::new(domain_edge);
    if from_is_source {
        graph.add_edge(replacement[0], replacement[1], weight);
    } else {
        graph.add_edge(replacement[1], replacement[0], weight);
    }
}

fn add_routing_node(graph: &mut LayoutGraph, beside: NodeIndex<u32>) -> NodeIndex<u32> {
    let node = &graph[beside];
    let routing = LayoutNode::new(NodeRole::Routing, node.pos, (1, 1), node.layer);
    graph.add_node(routing)
}

/// One end of a loopback edge that gets a routing node beside its node.
struct LoopEnd {
    routing: NodeIndex<u32>,
    node: NodeIndex<u32>,
    /// The next node along the edge's chain, in another layer.
    neighbor: NodeIndex<u32>,
    side: NodeSide,
    is_source: bool,
}

/// The side of its node, above (`true`) or below, that both routing nodes of a two-ended loopback
/// edge seat on. The edge's lane runs between its two routing nodes, and a lane that starts above
/// one node and ends below the other pulls the two nodes' rows apart. Seating the ends
/// independently let any edge seated earlier decide which side each end found free, so the side
/// is chosen for the pair by the summed cost of its best seats, above first on a tie. An edge with
/// a single routing node chooses its own side.
fn joint_side(
    graph: &LayoutGraph,
    order: &LayerOrder,
    ends: &[LoopEnd],
    seats: &HashMap<i64, Vec<Seat>>,
) -> Option<bool> {
    if ends.len() < 2 {
        return None;
    }
    let cost = |above: bool| {
        ends.iter().fold((0, 0, 0), |total, end| {
            let seated = seats
                .get(&graph[end.node].pos.x)
                .map_or(&[][..], Vec::as_slice);
            let (_, key) = best_slot(
                graph,
                order,
                (end.node, Some(end.neighbor)),
                Some(above),
                seated,
            );
            (total.0 + key.0, total.1 + key.1, total.2 + key.2)
        })
    };
    [true, false].into_iter().min_by_key(|&above| cost(above))
}

/// The gap in `node`'s layer where a routing node for an edge to `neighbor` crosses the fewest
/// edges between the two layers, the one nearest `node` among equals. `only_side` limits the
/// gaps to those above (`true`) or below `node`, and the cost of the gap chosen comes back with
/// it. Each gap is numbered by the
/// original node it precedes. An edge from a node above the gap to a neighbor below `neighbor`
/// crosses it, and so does one from a node below the gap to a neighbor above `neighbor`. The edge
/// from `node` to `neighbor` itself is the one being replaced, so it does not count. Without a
/// neighbor nothing can cross, and the gaps beside `node` that hold fewer seats win.
fn best_slot(
    graph: &LayoutGraph,
    order: &LayerOrder,
    (node, neighbor): (NodeIndex<u32>, Option<NodeIndex<u32>>),
    only_side: Option<bool>,
    seated: &[Seat],
) -> (usize, (usize, usize, usize)) {
    let layer = &order.layers[&graph[node].pos.x];
    let node_row = order.row[&node];
    let (neighbor_layer, neighbor_row) = neighbor.map_or((None, 0), |neighbor| {
        (Some(graph[neighbor].pos.x), order.row[&neighbor])
    });
    let mut below = vec![0usize; layer.len()];
    let mut above = vec![0usize; layer.len()];
    for (row, &member) in layer.iter().enumerate() {
        for other in graph.neighbors(member) {
            let Some(&other_row) = order.row.get(&other) else {
                continue;
            };
            let replaced = member == node && Some(other) == neighbor;
            if replaced || Some(graph[other].pos.x) != neighbor_layer {
                continue;
            }
            if other_row > neighbor_row {
                below[row] += 1;
            } else if other_row < neighbor_row {
                above[row] += 1;
            }
        }
    }
    // Seats already placed bring their own edges into the same layer pair.
    // A self edge has no neighbor, but its loop wraps the node's own edges on the side it seats on:
    // each edge to a neighbor on that side of the node, judged by relative position in its layer,
    // crosses the loop's return run.
    let fan = |above_node: bool| -> usize {
        graph
            .neighbors(node)
            .filter(|&other| graph[other].pos.x != graph[node].pos.x)
            .filter_map(|other| {
                let other_layer = &order.layers[&graph[other].pos.x];
                let other_row = *order.row.get(&other)?;
                let is_above = other_row * layer.len() < node_row * other_layer.len();
                let is_below = other_row * layer.len() > node_row * other_layer.len();
                (if above_node { is_above } else { is_below }).then_some(())
            })
            .count()
    };
    let crossings = |slot: usize| -> usize {
        if neighbor.is_none() {
            return fan(slot <= node_row);
        }
        let earlier = seated
            .iter()
            .filter(|seat| seat.neighbor_layer == neighbor_layer && neighbor_layer.is_some())
            .filter(|seat| {
                (seat.slot < slot && seat.neighbor_row > neighbor_row)
                    || (seat.slot > slot && seat.neighbor_row < neighbor_row)
            })
            .count();
        earlier + below[..slot].iter().sum::<usize>() + above[slot..].iter().sum::<usize>()
    };
    let distance = |slot: usize| {
        if slot <= node_row {
            node_row - slot
        } else {
            slot - node_row - 1
        }
    };
    let taken = |slot: usize| seated.iter().filter(|seat| seat.slot == slot).count();
    (0..=layer.len())
        .filter(|&slot| only_side.is_none_or(|above| (slot <= node_row) == above))
        .map(|slot| (slot, (crossings(slot), distance(slot), taken(slot))))
        .min_by_key(|&(slot, key)| (key, slot))
        .expect("should have a gap in the layer")
}

/// Put every routing node in its gap of the layer order, then make each layer's ordinals dense
/// again. Nodes in one gap keep the order of the rows they connect to.
fn seat_in_layers(graph: &mut LayoutGraph, order: &LayerOrder, seats: &HashMap<i64, Vec<Seat>>) {
    for (layer_x, members) in &order.layers {
        let mut keyed: Vec<((usize, usize, usize), NodeIndex<u32>)> = members
            .iter()
            .enumerate()
            .map(|(row, &index)| ((2 * row + 1, 0, index.index()), index))
            .collect();
        for seat in seats.get(layer_x).into_iter().flatten() {
            keyed.push((
                (2 * seat.slot, seat.neighbor_row, seat.routing.index()),
                seat.routing,
            ));
        }
        keyed.sort_by_key(|&(key, _)| key);
        for (row, (_, index)) in keyed.into_iter().enumerate() {
            graph[index].pos.y = row as i64;
        }
    }
}

/// Lay out the domain edges whose ends no layout edge joins in their direction, because layering
/// draws the edge that runs the opposite way between the same two nodes as one leg that names
/// only that edge. A twin joins the bundle of the edge it follows when the two nodes are in
/// adjacent layers, and otherwise gets a chain of its own with a routing node seated right below
/// each routing node of that edge, so the two run side by side. When another edge already joins
/// the ends in the twin's direction no room is made for it, and it is drawn on the route of the
/// edge it follows (see `RoutedWindowGraph`).
fn seat_twin_chains(
    graph: &mut LayoutGraph,
    order: &LayerOrder,
    domain_edges: &[PortedEdge<NodeIndex>],
    copies_of: &HashMap<NodeIndex, Vec<NodeIndex<u32>>>,
    seats: &mut HashMap<i64, Vec<Seat>>,
) {
    let joined_pairs: HashSet<(NodeIndex, NodeIndex)> = graph
        .edge_weights()
        .flat_map(|edge| edge.bundle.iter().map(PortedEdge::node_pair))
        .collect();
    for edge in domain_edges {
        if edge.source == edge.target || joined_pairs.contains(&edge.node_pair()) {
            continue;
        }
        let followed = (edge.target, edge.source);
        let (Some(sources), Some(targets)) =
            (copies_of.get(&followed.0), copies_of.get(&followed.1))
        else {
            continue;
        };
        let Some(chain) = sources
            .iter()
            .flat_map(|&source| targets.iter().map(move |&target| (source, target)))
            .find_map(|(source, target)| {
                find_chain(graph, [source, target], |entry| {
                    entry.node_pair() == followed
                })
                .map(|(chain, _)| chain)
            })
        else {
            continue;
        };
        if chain.len() == 2 {
            if let Some(shared) = graph.find_edge(chain[0], chain[1]) {
                graph[shared].bundle.push(*edge);
            }
            continue;
        }
        let last = chain.len() - 1;
        let mut previous = chain[0];
        for position in 1..last {
            let beside = chain[position];
            let routing = add_routing_node(graph, beside);
            seats.entry(graph[beside].pos.x).or_default().push(Seat {
                routing,
                slot: order.row[&beside] + 1,
                neighbor_row: order.row[&chain[position + 1]],
                neighbor_layer: Some(graph[chain[position + 1]].pos.x),
            });
            graph.add_edge(previous, routing, LayoutEdge::new(*edge));
            previous = routing;
        }
        graph.add_edge(previous, chain[last], LayoutEdge::new(*edge));
    }
}

/// Give every end of `domain_edges` that attaches on the wrong side a routing node beside its
/// node, seated in its layer, and report where each one went. The chain of the edge is re-hung
/// from the routing node. Joining the routing node to its node is left to the caller.
///
/// An end is on the wrong side when its edge continues to a later layer from a west side or to
/// an earlier layer from an east side. A self edge between a node's two sides has no chain, so
/// one routing node serves both of its ends.
pub(crate) fn seat_lateral_bends(
    graph: &mut LayoutGraph,
    domain_edges: &[PortedEdge<NodeIndex>],
) -> LateralBends {
    // A replicated node has a copy for each neighbor it is drawn beside, all with one domain
    // index, so an edge's ends are the copies that its chain actually joins.
    let mut copies_of: HashMap<NodeIndex, Vec<NodeIndex<u32>>> = HashMap::new();
    for index in graph.node_indices() {
        if let NodeRole::Data(domain_node) = graph[index].role {
            copies_of.entry(domain_node).or_default().push(index);
        }
    }
    let mut bent_edges: Vec<BentEdge> = Vec::new();
    let mut self_loops = Vec::new();
    for edge in domain_edges {
        let (Some(sources), Some(targets)) =
            (copies_of.get(&edge.source), copies_of.get(&edge.target))
        else {
            continue;
        };
        if edge.source == edge.target {
            if edge.ports.source != edge.ports.target {
                self_loops.push((sources[0], edge));
            }
            continue;
        }
        let bend = sources
            .iter()
            .flat_map(|&source| targets.iter().map(move |&target| (source, target)))
            .find_map(|(source, target)| {
                let (source_layer, target_layer) = (graph[source].pos.x, graph[target].pos.x);
                let source_loops = on_wrong_side(edge.ports.source, target_layer > source_layer);
                let target_loops = on_wrong_side(edge.ports.target, source_layer > target_layer);
                let bends = source_layer != target_layer && (source_loops || target_loops);
                (bends && find_chain(graph, [source, target], |entry| entry == edge).is_some())
                    .then_some(([source, target], [source_loops, target_loops]))
            });
        if let Some((ends, loops)) = bend {
            bent_edges.push((*edge, ends, loops));
        }
    }
    hand_out_chains(graph, &bent_edges);

    let order = LayerOrder::new(graph);
    let mut seats: HashMap<i64, Vec<Seat>> = HashMap::new();
    let mut bends = LateralBends::default();
    seat_twin_chains(graph, &order, domain_edges, &copies_of, &mut seats);
    for (edge, [source, target], loops) in bent_edges {
        let Some((chain, _)) = find_chain(graph, [source, target], |&entry| entry == edge) else {
            continue;
        };
        let routing_nodes = [
            loops[0].then(|| add_routing_node(graph, source)),
            loops[1].then(|| add_routing_node(graph, target)),
        ];
        let last = chain.len() - 1;
        let hops = if chain.len() == 2 {
            vec![(0, last)]
        } else {
            vec![(0, 1), (last - 1, last)]
        };
        for (from, to) in hops {
            let replacement = |position: usize| match (position == 0, position == last) {
                (true, _) => routing_nodes[0].unwrap_or(chain[position]),
                (_, true) => routing_nodes[1].unwrap_or(chain[position]),
                _ => chain[position],
            };
            reroute_hop(
                graph,
                [chain[from], chain[to]],
                edge,
                [replacement(from), replacement(to)],
            );
        }
        let ends: Vec<LoopEnd> = routing_nodes
            .into_iter()
            .enumerate()
            .filter_map(|(end, routing)| {
                let routing = routing?;
                Some(if end == 0 {
                    LoopEnd {
                        routing,
                        node: source,
                        neighbor: chain[1],
                        side: edge.ports.source,
                        is_source: true,
                    }
                } else {
                    LoopEnd {
                        routing,
                        node: target,
                        neighbor: chain[last - 1],
                        side: edge.ports.target,
                        is_source: false,
                    }
                })
            })
            .collect();
        let shared_side = joint_side(graph, &order, &ends, &seats);
        for end in ends {
            let layer_seats = seats.entry(graph[end.node].pos.x).or_default();
            let (slot, _) = best_slot(
                graph,
                &order,
                (end.node, Some(end.neighbor)),
                shared_side,
                layer_seats,
            );
            layer_seats.push(Seat {
                routing: end.routing,
                slot,
                neighbor_row: order.row[&end.neighbor],
                neighbor_layer: Some(graph[end.neighbor].pos.x),
            });
            bends.ends.push(BendEnd {
                routing: end.routing,
                node: end.node,
                side: end.side,
                is_source: end.is_source,
                edge,
            });
        }
    }
    for (node, edge) in self_loops {
        let routing = add_routing_node(graph, node);
        let layer_seats = seats.entry(graph[node].pos.x).or_default();
        let (slot, _) = best_slot(graph, &order, (node, None), None, layer_seats);
        // A self edge's routing node sits nearest its node in whichever gap it took.
        let nearest = if slot <= order.row[&node] {
            usize::MAX
        } else {
            0
        };
        layer_seats.push(Seat {
            routing,
            slot,
            neighbor_row: nearest,
            neighbor_layer: None,
        });
        bends.self_edges.push(SelfBend {
            routing,
            node,
            edge: *edge,
        });
    }
    seat_in_layers(graph, &order, &seats);
    bends
}

/// Seat the routing nodes of [`seat_lateral_bends`] for a rectilinear layout and join each to its
/// node with an in-layer edge tagged with the side its end attaches on. The edge router routes
/// that edge as a lane in the channel on that side of the layer, in the net of the node's other
/// edges there. A self edge's one routing node gets two such edges, one for each side.
pub(crate) fn insert_in_layer_bends(
    graph: &mut LayoutGraph,
    domain_edges: &[PortedEdge<NodeIndex>],
) {
    let bends = seat_lateral_bends(graph, domain_edges);
    let in_layer_edge = |domain_edge: PortedEdge<NodeIndex>, side: NodeSide| {
        let mut edge = LayoutEdge::new(domain_edge);
        edge.in_layer_side = Some(side);
        edge
    };
    for end in bends.ends {
        graph.add_edge(end.node, end.routing, in_layer_edge(end.edge, end.side));
    }
    for bend in bends.self_edges {
        for side in [bend.edge.ports.source, bend.edge.ports.target] {
            graph.add_edge(bend.node, bend.routing, in_layer_edge(bend.edge, side));
        }
    }
    // A hairpin leaves a side of its node and returns to it, so its loop is an in-layer edge from
    // the node to itself, routed in the channel on that side with two terminals of the node.
    let first_copy: HashMap<NodeIndex, NodeIndex<u32>> = graph
        .node_indices()
        .rev()
        .filter_map(|index| match graph[index].role {
            NodeRole::Data(domain_node) => Some((domain_node, index)),
            _ => None,
        })
        .collect();
    for edge in domain_edges {
        if edge.source == edge.target
            && edge.ports.source == edge.ports.target
            && let Some(&node) = first_copy.get(&edge.source)
        {
            graph.add_edge(node, node, in_layer_edge(*edge, edge.ports.source));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        edge_ports::{EdgePorts, NodeSide},
        geometry::LocalPos,
    };

    const EAST_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);
    const WEST_WEST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::West);
    const WEST_EAST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);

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

    fn in_layer_edges(graph: &LayoutGraph) -> Vec<NodeSide> {
        let mut sides: Vec<NodeSide> = graph
            .edge_weights()
            .filter_map(|edge| edge.in_layer_side)
            .collect();
        sides.sort();
        sides
    }

    #[test]
    fn test_west_to_west_edge_gets_a_west_in_layer_edge_at_its_source() {
        // 0 in layer 0 leaves its west side toward 1 in layer 1, so only its end bends.
        let mut graph = LayoutGraph::default();
        let source = graph.add_node(data(0, 0, 0));
        let target = graph.add_node(data(1, 1, 0));
        graph.add_edge(
            source,
            target,
            LayoutEdge::new(ported_edge(0, 1, WEST_WEST)),
        );

        insert_in_layer_bends(&mut graph, &[ported_edge(0, 1, WEST_WEST)]);

        assert_eq!(in_layer_edges(&graph), vec![NodeSide::West]);
        let bend = graph
            .node_indices()
            .find(|&index| matches!(graph[index].role, NodeRole::Routing))
            .expect("should seat a routing node");
        assert_eq!(graph[bend].pos.x, graph[source].pos.x);
        assert!(graph.find_edge(source, bend).is_some());
        assert!(graph.find_edge(bend, target).is_some());
        assert!(graph.find_edge(source, target).is_none());
    }

    #[test]
    fn test_east_to_east_edge_gets_an_east_in_layer_edge_at_its_target() {
        let mut graph = LayoutGraph::default();
        let source = graph.add_node(data(0, 0, 0));
        let target = graph.add_node(data(1, 1, 0));
        graph.add_edge(
            source,
            target,
            LayoutEdge::new(ported_edge(0, 1, EAST_EAST)),
        );

        insert_in_layer_bends(&mut graph, &[ported_edge(0, 1, EAST_EAST)]);

        assert_eq!(in_layer_edges(&graph), vec![NodeSide::East]);
        let bend = graph
            .node_indices()
            .find(|&index| matches!(graph[index].role, NodeRole::Routing))
            .expect("should seat a routing node");
        assert_eq!(graph[bend].pos.x, graph[target].pos.x);
    }

    #[test]
    fn test_self_edge_between_sides_gets_one_routing_node_and_two_in_layer_edges() {
        let mut graph = LayoutGraph::default();
        let node = graph.add_node(data(0, 0, 0));

        insert_in_layer_bends(&mut graph, &[ported_edge(0, 0, WEST_EAST)]);

        let routing: Vec<_> = graph
            .node_indices()
            .filter(|&index| matches!(graph[index].role, NodeRole::Routing))
            .collect();
        assert_eq!(routing.len(), 1);
        assert_eq!(in_layer_edges(&graph), vec![NodeSide::West, NodeSide::East]);
        assert_eq!(graph.edges_connecting(node, routing[0]).count(), 2);
    }

    #[test]
    fn test_hairpin_gets_one_in_layer_edge_from_its_node_to_itself() {
        for (ports, side) in [(EAST_EAST, NodeSide::East), (WEST_WEST, NodeSide::West)] {
            let mut graph = LayoutGraph::default();
            let node = graph.add_node(data(0, 0, 0));

            insert_in_layer_bends(&mut graph, &[ported_edge(0, 0, ports)]);

            assert_eq!(graph.node_count(), 1, "a hairpin seats no routing node");
            assert_eq!(in_layer_edges(&graph), vec![side]);
            assert!(graph.find_edge(node, node).is_some());
        }
    }

    fn routing_nodes_in_layer(graph: &LayoutGraph, layer: i64) -> Vec<NodeIndex<u32>> {
        let mut nodes: Vec<_> = graph
            .node_indices()
            .filter(|&index| {
                matches!(graph[index].role, NodeRole::Routing) && graph[index].pos.x == layer
            })
            .collect();
        nodes.sort_by_key(|&index| graph[index].pos.y);
        nodes
    }

    #[test]
    fn test_twin_of_an_edge_across_a_layer_gets_a_chain_beside_the_chain_of_the_edge() {
        // 0 -> 1 is laid out as 0 - dummy - 1 across three layers, and 1 -> 0 has no chain.
        let mut graph = LayoutGraph::default();
        let first = graph.add_node(data(0, 0, 0));
        let dummy = graph.add_node(LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(1, 1),
            (1, 1),
            Some(1),
        ));
        let last = graph.add_node(data(1, 2, 0));
        graph.add_edge(
            first,
            dummy,
            LayoutEdge::new(ported_edge(0, 1, EdgePorts::default())),
        );
        graph.add_edge(
            dummy,
            last,
            LayoutEdge::new(ported_edge(0, 1, EdgePorts::default())),
        );

        insert_in_layer_bends(
            &mut graph,
            &[
                ported_edge(0, 1, EdgePorts::default()),
                ported_edge(1, 0, WEST_EAST),
            ],
        );

        let routing = routing_nodes_in_layer(&graph, 1);
        assert_eq!(routing.len(), 2, "the twin gets a routing node of its own");
        let twin = routing[0..2]
            .iter()
            .copied()
            .find(|&index| index != dummy)
            .expect("should add a routing node for the twin");
        assert_eq!(
            (graph[twin].pos.y - graph[dummy].pos.y).abs(),
            1,
            "it sits right beside the chain it follows"
        );
        let twin_edge = ported_edge(1, 0, WEST_EAST);
        for end in [first, last] {
            let edge = graph
                .find_edge(end, twin)
                .expect("should join the twin's node to both ends");
            assert_eq!(graph[edge].bundle, vec![twin_edge]);
        }
    }

    #[test]
    fn test_bent_edge_takes_the_first_parallel_chain_and_leaves_its_own_to_the_holder() {
        // Two edges from 0 to 1 across three layers. The chain through the upper dummy was added
        // first and names the forward edge, but the bent edge is the one that takes it.
        let forward = ported_edge(0, 1, EdgePorts::default());
        let bent = ported_edge(0, 1, WEST_WEST);
        let mut graph = LayoutGraph::default();
        let first = graph.add_node(data(0, 0, 0));
        let dummy = |graph: &mut LayoutGraph, y: i64| {
            graph.add_node(LayoutNode::new(
                NodeRole::Routing,
                LocalPos::new_xy(1, y),
                (1, 1),
                Some(1),
            ))
        };
        let upper = dummy(&mut graph, 0);
        let lower = dummy(&mut graph, 1);
        let last = graph.add_node(data(1, 2, 0));
        for (middle, edge) in [(upper, forward), (lower, bent)] {
            graph.add_edge(first, middle, LayoutEdge::new(edge));
            graph.add_edge(middle, last, LayoutEdge::new(edge));
        }

        insert_in_layer_bends(&mut graph, &[bent, forward]);

        let carried = |from, to| {
            let edge = graph.find_edge(from, to).expect("should join the two");
            graph[edge].bundle.clone()
        };
        assert_eq!(carried(first, lower), vec![forward]);
        assert_eq!(carried(lower, last), vec![forward]);
        assert_eq!(carried(upper, last), vec![bent]);
        assert!(graph.find_edge(first, upper).is_none());
    }

    #[test]
    fn test_twin_of_an_edge_between_adjacent_layers_joins_its_bundle() {
        let mut graph = LayoutGraph::default();
        let first = graph.add_node(data(0, 0, 0));
        let last = graph.add_node(data(1, 1, 0));
        graph.add_edge(
            first,
            last,
            LayoutEdge::new(ported_edge(0, 1, EdgePorts::default())),
        );

        insert_in_layer_bends(
            &mut graph,
            &[
                ported_edge(0, 1, EdgePorts::default()),
                ported_edge(1, 0, WEST_EAST),
            ],
        );

        assert_eq!(graph.node_count(), 2);
        let edge = graph.find_edge(first, last).expect("should keep the edge");
        assert_eq!(
            graph[edge].bundle,
            vec![
                ported_edge(0, 1, EdgePorts::default()),
                ported_edge(1, 0, WEST_EAST)
            ]
        );
    }

    #[test]
    fn test_edge_leaving_the_side_it_continues_toward_gets_no_in_layer_edge() {
        let mut graph = LayoutGraph::default();
        let source = graph.add_node(data(0, 0, 0));
        let target = graph.add_node(data(1, 1, 0));
        graph.add_edge(
            source,
            target,
            LayoutEdge::new(ported_edge(0, 1, EdgePorts::default())),
        );

        insert_in_layer_bends(
            &mut graph,
            &[ported_edge(
                0,
                1,
                EdgePorts::new(NodeSide::East, NodeSide::West),
            )],
        );

        assert!(in_layer_edges(&graph).is_empty());
        assert_eq!(graph.node_count(), 2);
    }

    #[test]
    fn test_bend_goes_to_the_copy_of_a_replicated_source_that_the_edge_leaves() {
        // Source 0 is replicated, one copy per neighbor. The edge from 0 to 1 leaves its west
        // side and continues east, so it bends at the copy that leads to 1, whichever copy the
        // domain node is looked up by.
        let mut graph = LayoutGraph::default();
        let copy = |y: i64| {
            let mut node = data(0, 0, y);
            node.is_replica = true;
            node
        };
        let copy_to_one = graph.add_node(copy(0));
        let copy_to_two = graph.add_node(copy(1));
        let one = graph.add_node(data(1, 1, 0));
        let two = graph.add_node(data(2, 1, 1));
        graph.add_edge(
            copy_to_one,
            one,
            LayoutEdge::new(ported_edge(0, 1, WEST_WEST)),
        );
        graph.add_edge(
            copy_to_two,
            two,
            LayoutEdge::new(ported_edge(0, 2, EdgePorts::default())),
        );

        insert_in_layer_bends(
            &mut graph,
            &[
                ported_edge(0, 1, WEST_WEST),
                ported_edge(0, 2, EdgePorts::new(NodeSide::East, NodeSide::West)),
            ],
        );

        assert_eq!(in_layer_edges(&graph), vec![NodeSide::West]);
        let bend = graph
            .node_indices()
            .find(|&index| matches!(graph[index].role, NodeRole::Routing))
            .expect("should seat a routing node");
        assert!(graph.find_edge(copy_to_one, bend).is_some());
        assert!(graph.find_edge(bend, one).is_some());
    }
}
