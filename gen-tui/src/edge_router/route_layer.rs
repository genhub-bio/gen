use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use itertools::Itertools;
use petgraph::{
    Undirected, algo::astar, graph::NodeIndex, stable_graph::StableGraph, visit::EdgeRef,
};

use super::{
    NodeData, RoutingError,
    route_channel::ChannelRouter,
    route_simplification::{
        BundledLeg, BundledLegEdges, node_pairs, share_node_pair, simplify_graph,
    },
    temp_graph::TempGraph,
};
use crate::{
    edge_ports::PortedEdge,
    geometry::LocalPos,
    layout::{LayoutEdge, LayoutNode, NodeRole},
};

#[derive(Clone, Debug)]
struct Terminal {
    node_id: u64,
    position: i64,
    net_index: u64,
}

#[derive(Clone, Debug)]
struct ChannelPin {
    net: u64,
    position: i64,
}

type Biclique = (HashSet<u64>, HashSet<u64>);

/// An edge between two nodes of one layer: a lateral bend's anchor and the routing node seated
/// beside it. Both indices are into the list of the layer the edge belongs to.
#[derive(Clone, Debug)]
pub struct InLayerEdge {
    pub anchor: NodeIndex,
    pub bend: NodeIndex,
    pub bundle: BundledLeg,
}

/// The in-layer edges of a layer pair. Those on the right layer's west side and those on the left
/// layer's east side face the channel between the two. They stay out of biclique detection, since
/// no node on the other layer is involved: the bend joins the net its anchor already belongs to,
/// or a net of its own when the anchor has none.
#[derive(Clone, Debug, Default)]
pub struct InLayerEdges {
    pub left: Vec<InLayerEdge>,
    pub right: Vec<InLayerEdge>,
    /// Edges between a pair of nodes that another edge joins in the opposite direction. They get
    /// terminals and a net of their own, so each direction has its own lane.
    pub opposite: Vec<OppositeEdge>,
}

/// The edges of one direction between a left and a right node whose other direction is an
/// ordinary edge of the layer pair. Both indices are into the lists of their layers.
#[derive(Clone, Debug)]
pub struct OppositeEdge {
    pub left: NodeIndex,
    pub right: NodeIndex,
    pub bundle: BundledLeg,
}

impl InLayerEdges {
    /// The same edges seen from the swapped layers. The channel stays between the two layers, so
    /// the bends facing it stay facing it: the right layer's west-side bends become the left
    /// layer's east-side bends.
    fn swapped(&self) -> Self {
        Self {
            left: self.right.clone(),
            right: self.left.clone(),
            opposite: self
                .opposite
                .iter()
                .map(|edge| OppositeEdge {
                    left: edge.right,
                    right: edge.left,
                    bundle: edge.bundle.clone(),
                })
                .collect(),
        }
    }
}

/// A node that belongs to a net without an edge to the other side of it.
type NetMember = (usize, u64, bool);

fn enumerate_bicliques(edges: &[(u64, u64)]) -> Result<Vec<Biclique>, RoutingError> {
    // MBEA from Zhang et al. (2014), "On finding bicliques in bipartite graphs."
    let mut part1 = HashSet::new();
    let mut part2 = HashSet::new();
    for edge in edges {
        part1.insert(edge.0);
        part2.insert(edge.1);
    }

    // The algorithm assumes that the left side is smaller than the right side,
    // so we need to check for that and swap if necessary.
    let swapped = if part1.len() > part2.len() {
        part1.clear();
        part2.clear();
        for edge in edges {
            part1.insert(edge.1);
            part2.insert(edge.0);
        }
        true
    } else {
        false
    };

    let mut graph = TempGraph::new();
    for node_id in edges.iter().flat_map(|edge| [edge.0, edge.1]) {
        graph.add_node(
            node_id,
            NodeData {
                node_id,
                position: (0, 0),
                node_type: None,
                size: (1, 1),
                original_node_id: None,
                layer: None,
            },
        );
    }

    for edge in edges {
        graph.add_edge(edge.0, edge.1)?;
        graph.add_edge(edge.1, edge.0)?;
    }

    let left_neighbors = part1.clone();
    let right_neighbors: HashSet<u64> = HashSet::new();
    let mut right_candidates = part2.clone().into_iter().collect::<Vec<u64>>();
    // Sort with stable key: first by neighbor count, then by node id for determinism
    right_candidates.sort_by_key(|x| {
        let neighbor_count = graph.neighbors(*x).len();
        (neighbor_count, *x)
    });
    let clique_outsiders: Vec<u64> = vec![];

    let mut bicliques = find_biclique(
        &graph,
        &left_neighbors,
        &right_neighbors,
        &right_candidates,
        &clique_outsiders,
    );

    if swapped {
        for entry in bicliques.iter_mut() {
            let (l, r) = entry;
            *entry = (r.clone(), l.clone());
        }
    }

    // Sanity check: all edges from the bicliques should be in the original graph,
    // and all edges from the original graph should be in the bicliques
    let edge_set = edges.iter().copied().collect::<HashSet<(u64, u64)>>();
    for biclique in &bicliques {
        // Sort HashSet elements for deterministic iteration
        let u_sorted: Vec<_> = biclique.0.iter().copied().collect();
        let v_sorted: Vec<_> = biclique.1.iter().copied().collect();
        for u in &u_sorted {
            for v in &v_sorted {
                assert!(edge_set.contains(&(*u, *v)));
            }
        }
    }
    for (u, v) in edge_set {
        let mut found_biclique = false;
        for biclique in &bicliques {
            if biclique.0.contains(&u) && biclique.1.contains(&v) {
                found_biclique = true;
            }
        }
        assert!(found_biclique);
    }

    Ok(bicliques)
}

fn find_biclique(
    graph: &TempGraph,
    left_neighbors: &HashSet<u64>,
    right_neighbors: &HashSet<u64>,
    right_candidates: &[u64],
    clique_outsiders: &[u64],
) -> Vec<Biclique> {
    let mut found_bicliques = vec![];

    let mut clique_outsiders_copy = clique_outsiders.to_vec();

    for (i, candidate) in right_candidates.iter().enumerate() {
        // (*1) Select next candidate from right_candidates and attempt to extend the biclique
        let mut new_right_neighbors = right_neighbors.clone();
        new_right_neighbors.insert(*candidate);
        let candidate_neighbors = graph
            .neighbors(*candidate)
            .iter()
            .copied()
            .collect::<HashSet<u64>>();
        let new_left_neighbors: HashSet<u64> = left_neighbors
            .intersection(&candidate_neighbors)
            .copied()
            .collect();

        // New containers for the *next* level's candidates / non-candidates
        let mut new_right_candidates: Vec<u64> = vec![];
        let mut new_clique_outsiders: Vec<u64> = vec![];

        // (*2)  Check if the biclique is maximal by looking at new_left_neighbors
        let mut is_maximal = true;
        for outsider in &clique_outsiders_copy {
            let outsider_neighbors = graph
                .neighbors(*outsider)
                .iter()
                .copied()
                .collect::<HashSet<u64>>();
            if new_left_neighbors == outsider_neighbors {
                is_maximal = false;
                break;
            } else if !new_left_neighbors
                .intersection(&outsider_neighbors)
                .collect::<Vec<_>>()
                .is_empty()
            {
                new_clique_outsiders.push(*outsider);
            }
        }

        clique_outsiders_copy.push(*candidate);

        // Stop exploring this branch if the biclique is not maximal
        if !is_maximal {
            continue;
        }

        // (*3)  Expand R' to maximal size
        for remaining_candidate in &right_candidates[i + 1..] {
            let candidate_neighbors = graph.neighbors(*remaining_candidate);
            if new_left_neighbors.is_subset(&candidate_neighbors) {
                // fully connected
                new_right_neighbors.insert(*remaining_candidate); // extend biclique
            } else if !new_left_neighbors
                .intersection(&candidate_neighbors)
                .collect::<Vec<_>>()
                .is_empty()
            {
                // partially connected
                new_right_candidates.push(*remaining_candidate); // stay as candidate
            }
        }

        // Store the biclique
        found_bicliques.push((new_left_neighbors.clone(), new_right_neighbors.clone()));

        // (*4)  Recurse if there are still candidates left
        if !new_right_candidates.is_empty() {
            let result_bicliques = find_biclique(
                graph,
                &new_left_neighbors,
                &new_right_neighbors,
                &new_right_candidates,
                &new_clique_outsiders,
            );
            found_bicliques.extend(result_bicliques);
        }
    }

    found_bicliques
}

fn make_nets(bicliques: &mut [(HashSet<u64>, HashSet<u64>)]) -> Vec<HashSet<(u64, u64)>> {
    // Assign each edge to one net, preferring the largest containing biclique.
    let mut nets: Vec<HashSet<(u64, u64)>> = vec![];

    // Sort the bicliques by number of edges (descending)
    // Note: Sorting on negative value to get the largest bicliques first
    for biclique in bicliques
        .iter()
        .sorted_by_key(|biclique| -(biclique.0.len() as i64 * biclique.1.len() as i64))
    {
        let mut biclique_edges = HashSet::new();
        // Sort HashSet elements for deterministic iteration
        let mut u_sorted: Vec<_> = biclique.0.iter().copied().collect();
        u_sorted.sort_unstable();
        let mut v_sorted: Vec<_> = biclique.1.iter().copied().collect();
        v_sorted.sort_unstable();
        for u in &u_sorted {
            for v in &v_sorted {
                biclique_edges.insert((*u, *v));
            }
        }

        let unique_edges: HashSet<(u64, u64)> = biclique_edges
            .difference(&nets.clone().into_iter().flatten().collect())
            .cloned()
            .collect();
        if !unique_edges.is_empty() {
            nets.push(unique_edges);
        }
    }

    nets
}

fn place_terminals(node_position: i64, last_position: Option<i64>, num_terminals: i64) -> Vec<i64> {
    // Attempts to place num_terminals terminals symmetrically around node_pos,
    // unless the position is already taken, in which case
    // it returns the next available position.
    let mut result = vec![];

    let mut last_pos = 0;
    if let Some(pos) = last_position {
        last_pos = pos;
    }

    for i in 0..num_terminals {
        // Mirror Python's symmetric half-step spacing around the node position
        let center = (num_terminals as f64 - 1.0) / 2.0;
        let d = i as f64 - center;
        let attempt_position = node_position + (d.signum() * d.abs().ceil()) as i64;

        if last_position.is_none() || last_pos < attempt_position {
            result.push(attempt_position);
            last_pos = attempt_position;
        } else {
            result.push(last_pos + 1);
            last_pos += 1;
        }
    }

    result
}

fn nudge_terminals(
    left_terminals: &mut [Terminal],
    right_terminals: &mut [Terminal],
    node_coord: &HashMap<u64, (i64, i64)>,
) -> Vec<Terminal> {
    // Eliminate unnecessary bends when two nodes are facing each other,
    // even if this breaks symmetry.

    for i in 0..left_terminals.len() {
        for j in 0..right_terminals.len() {
            let left_node_pos = node_coord.get(&left_terminals[i].node_id).unwrap().1;
            let right_node_pos = node_coord.get(&right_terminals[j].node_id).unwrap().1;

            if left_node_pos != right_node_pos {
                continue;
            }

            // Left side:
            let current_pos = left_terminals[i].position;
            let delta = current_pos - left_node_pos;
            let occupied_positions = left_terminals
                .iter()
                .map(|t| t.position)
                .collect::<HashSet<i64>>();
            let target_pos = current_pos - delta;
            if !occupied_positions.contains(&target_pos) {
                left_terminals[i].position = target_pos;
            }

            // Right side:
            let current_pos = right_terminals[j].position;
            let delta = current_pos - right_node_pos;
            let occupied_positions = right_terminals
                .iter()
                .map(|t| t.position)
                .collect::<HashSet<i64>>();
            let target_pos = current_pos - delta;
            if !occupied_positions.contains(&target_pos) {
                right_terminals[j].position = target_pos;
            }
        }
    }

    [left_terminals.to_owned(), right_terminals.to_owned()].concat()
}

fn make_terminals(
    nets: &[HashSet<(u64, u64)>],
    extra_members: &[NetMember],
    node_coord: HashMap<u64, (i64, i64)>,
) -> Vec<Terminal> {
    // Nodes connect to nets via terminal nodes that become the pins in the routing algorithm.
    // We place the terminal nodes at the same within-rank position as the original nodes, except
    // if there is already a terminal node there, in which case we move everything up.

    // Returns a list of Terminal objects that each refer to a node,
    // net index (starting from 1) and within-rank position.

    // Assign nodes and an average position to each net

    let mut net_nodes = vec![];
    for (i, net) in nets.iter().enumerate() {
        let mut left_nodes = HashSet::new();
        let mut right_nodes = HashSet::new();
        for edge in net {
            left_nodes.insert(edge.0);
            right_nodes.insert(edge.1);
        }
        for &(_, node, is_left) in extra_members.iter().filter(|member| member.0 == i) {
            if is_left {
                left_nodes.insert(node);
            } else {
                right_nodes.insert(node);
            }
        }

        let nodes: HashSet<u64> = left_nodes.union(&right_nodes).copied().collect();
        let node_coordinate_sum: i64 = nodes
            .iter()
            .map(|node| node_coord.get(node).unwrap().1)
            .sum();
        net_nodes.push((
            i + 1,
            node_coordinate_sum / nodes.len() as i64,
            left_nodes,
            right_nodes,
        ));
    }

    net_nodes.sort_by_key(|node| node.1);

    // Assign nets to each node, in the order of the position of the net
    let mut left_node_nets = HashMap::new();
    let mut right_node_nets = HashMap::new();
    for (net_index, _net_position, left_nodes, right_nodes) in net_nodes {
        for node in left_nodes {
            left_node_nets.entry(node).or_insert(vec![]).push(net_index);
        }
        for node in right_nodes {
            right_node_nets
                .entry(node)
                .or_insert(vec![])
                .push(net_index);
        }
    }

    // Loop over the nodes in the order of their position within each rank
    // to place the terminals.
    let mut left_terminals: Vec<Terminal> = vec![];
    let mut right_terminals: Vec<Terminal> = vec![];

    // Place the terminals for the left nodes
    for node in left_node_nets
        .keys()
        .sorted_by_key(|x| (node_coord.get(x).unwrap().1, **x))
    {
        let node_position = node_coord.get(node).unwrap().1;
        let last_position = if left_terminals.is_empty() {
            None
        } else {
            Some(left_terminals[left_terminals.len() - 1].position)
        };

        let num_terminals = left_node_nets.get(node).unwrap().len();
        let terminal_places = place_terminals(node_position, last_position, num_terminals as i64);
        for (i, net_index) in left_node_nets.get(node).unwrap().iter().enumerate() {
            left_terminals.push(Terminal {
                node_id: *node,
                position: terminal_places[i],
                net_index: *net_index as u64,
            });
        }
    }

    // Same for the right nodes
    for node in right_node_nets
        .keys()
        .sorted_by_key(|x| (node_coord.get(x).unwrap().1, **x))
    {
        let node_position = node_coord.get(node).unwrap().1;
        let last_position = if right_terminals.is_empty() {
            None
        } else {
            Some(right_terminals[right_terminals.len() - 1].position)
        };

        let num_terminals = right_node_nets.get(node).unwrap().len();
        let terminal_places = place_terminals(node_position, last_position, num_terminals as i64);
        for (i, net_index) in right_node_nets.get(node).unwrap().iter().enumerate() {
            right_terminals.push(Terminal {
                node_id: *node,
                position: terminal_places[i],
                net_index: *net_index as u64,
            });
        }
    }

    nudge_terminals(&mut left_terminals, &mut right_terminals, &node_coord)
}

fn make_pin_lists(left_pins: Vec<ChannelPin>, right_pins: Vec<ChannelPin>) -> (Vec<u64>, Vec<u64>) {
    let all_pins = [left_pins.clone(), right_pins.clone()].concat();

    assert!(!all_pins.is_empty(), "Both lists are empty");

    // Always shift so the minimum position becomes 0
    let min_pos = all_pins.iter().map(|pin| pin.position).min().unwrap();
    let max_pos = all_pins.iter().map(|pin| pin.position).max().unwrap();

    let offset = -min_pos;
    let length = (max_pos - min_pos + 1) as usize;

    let mut left_out = vec![0u64; length];
    for pin in left_pins {
        log::debug!(
            "pin position: {}, adjusted: {}",
            pin.position,
            pin.position + offset
        );
        let adjusted_pos = (pin.position + offset) as usize;
        left_out[adjusted_pos] = pin.net;
    }

    let mut right_out = vec![0u64; length];
    for pin in right_pins {
        let adjusted_pos = (pin.position + offset) as usize;
        right_out[adjusted_pos] = pin.net;
    }

    (left_out, right_out)
}

fn translate_graph(
    graph: &mut TempGraph,
    x_offset: i64,
    y_offset: i64,
) -> Result<(), RoutingError> {
    for node_index in graph.node_indices() {
        let mut node_data = graph.get_node(node_index).unwrap();
        let (x, y) = node_data.position;
        node_data.position = (x + x_offset, y + y_offset);
        graph.update_node(node_index, node_data)?;
    }

    Ok(())
}

pub fn route_layer(
    left_positions: &[LayoutNode],
    right_positions: &[LayoutNode],
    edges: &[(NodeIndex, NodeIndex)],
    edge_bundles: &BundledLegEdges,
    in_layer: &InLayerEdges,
) -> Result<StableGraph<LayoutNode, LayoutEdge, Undirected>, RoutingError> {
    let mut selected = route_layer_internal(
        left_positions,
        right_positions,
        (edges, edge_bundles, in_layer),
        false,
    )?;
    simplify_graph(&mut selected)?;
    let mut selected_score = (total_edge_length(&selected), selected.node_count());
    for (swap_layers, reverse_order) in [(false, true), (true, false), (true, true)] {
        let mut candidate = if swap_layers {
            route_layer_swapped(
                left_positions,
                right_positions,
                (edges, edge_bundles, in_layer),
                reverse_order,
            )?
        } else {
            route_layer_internal(
                left_positions,
                right_positions,
                (edges, edge_bundles, in_layer),
                reverse_order,
            )?
        };
        simplify_graph(&mut candidate)?;
        let score = (total_edge_length(&candidate), candidate.node_count());
        if score < selected_score {
            selected = candidate;
            selected_score = score;
        }
    }
    Ok(selected)
}

/// Route from the opposite layer in the requested vertical orientation.
fn route_layer_swapped(
    left_positions: &[LayoutNode],
    right_positions: &[LayoutNode],
    (edges, edge_bundles, in_layer): (&[(NodeIndex, NodeIndex)], &BundledLegEdges, &InLayerEdges),
    reverse_order: bool,
) -> Result<StableGraph<LayoutNode, LayoutEdge, Undirected>, RoutingError> {
    let reflect_positions = |positions: &[LayoutNode]| {
        positions
            .iter()
            .map(|node| {
                let mut reflected = node.clone();
                reflected.pos.x = -node.pos.x;
                reflected
            })
            .collect::<Vec<_>>()
    };
    let swapped_edges = edges
        .iter()
        .map(|&(left, right)| (right, left))
        .collect::<Vec<_>>();
    let swapped_bundles = edge_bundles
        .iter()
        .map(|(&(left, right), bundle)| ((right, left), bundle.clone()))
        .collect();
    let mut graph = route_layer_internal(
        &reflect_positions(right_positions),
        &reflect_positions(left_positions),
        (&swapped_edges, &swapped_bundles, &in_layer.swapped()),
        reverse_order,
    )?;

    // Undo the reflection. Anchored to the original left nodes when there are some; otherwise the
    // routed span is mirrored onto itself, which leaves the original right nodes at its far end.
    if let Some(left_node) = left_positions.first() {
        let routed_left = graph[NodeIndex::new(right_positions.len())].pos.x;
        for node in graph.node_weights_mut() {
            node.pos.x = left_node.pos.x + (routed_left - node.pos.x);
        }
    } else if let Some((min_x, max_x)) = graph
        .node_weights()
        .map(|node| node.pos.x)
        .minmax()
        .into_option()
    {
        for node in graph.node_weights_mut() {
            node.pos.x = min_x + max_x - node.pos.x;
        }
    }
    Ok(graph)
}

fn total_edge_length(graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>) -> i64 {
    graph
        .edge_indices()
        .filter_map(|edge_index| {
            let (source_index, target_index) = graph.edge_endpoints(edge_index)?;
            let source = graph.node_weight(source_index)?;
            let target = graph.node_weight(target_index)?;
            Some((source.pos.x - target.pos.x).abs() + (source.pos.y - target.pos.y).abs())
        })
        .sum()
}

fn route_layer_internal(
    left_positions: &[LayoutNode],
    right_positions: &[LayoutNode],
    (edges, edge_bundles, in_layer): (&[(NodeIndex, NodeIndex)], &BundledLegEdges, &InLayerEdges),
    reverse_order: bool,
) -> Result<StableGraph<LayoutNode, LayoutEdge, Undirected>, RoutingError> {
    // If reverse_order is true, mirror both layers across the horizontal axis y=0.
    // A global negation is its own inverse regardless of either layer's extent.
    let (left_positions_flipped, right_positions_flipped) = if reverse_order {
        let left_flipped = left_positions
            .iter()
            .map(|node| {
                let mut flipped = node.clone();
                flipped.pos.y = -node.pos.y;
                flipped
            })
            .collect();
        let right_flipped = right_positions
            .iter()
            .map(|node| {
                let mut flipped = node.clone();
                flipped.pos.y = -node.pos.y;
                flipped
            })
            .collect();

        (left_flipped, right_flipped)
    } else {
        (left_positions.to_vec(), right_positions.to_vec())
    };

    let left_positions = &left_positions_flipped;
    let right_positions = &right_positions_flipped;

    // Route consecutive layers through terminal channels and shared buses.

    // Create a mapping from edge NodeIndex to sequential u64 IDs for routing algorithm
    // The edges use indices into left_positions and right_positions arrays
    let left_node_ids: HashSet<u64> = (0..left_positions.len() as u64).collect();
    let right_node_ids: HashSet<u64> = (left_positions.len() as u64
        ..(left_positions.len() + right_positions.len()) as u64)
        .collect();

    // Convert edges to u64 pairs for routing algorithm
    // Source indices are relative to left_positions, target indices are relative to right_positions
    let edges_u64: Vec<(u64, u64)> = edges
        .iter()
        .map(|(source, target)| {
            let source_id = source.index() as u64;
            let target_id = (left_positions.len() + target.index()) as u64;
            (source_id, target_id)
        })
        .collect();

    for (source, target) in &edges_u64 {
        assert!(
            left_node_ids.contains(source),
            "Source {} not in left_node_ids",
            source
        );
        assert!(
            right_node_ids.contains(target),
            "Target {} not in right_node_ids",
            target
        );
        assert!(
            !left_node_ids.contains(target),
            "Target {} should not be in left_node_ids",
            target
        );
        assert!(
            !right_node_ids.contains(source),
            "Source {} should not be in right_node_ids",
            source
        );
    }

    // The opposite direction of a node pair is routed between virtual copies of its two nodes, so
    // the biclique search keeps it apart from the ordinary edges and it gets terminals of its
    // own. A copy sits where its node does and connects to the node's pins in the outer channels.
    let real_node_count = (left_positions.len() + right_positions.len()) as u64;
    let virtual_of = |node_id: u64| real_node_count + node_id;
    let real_of = |node_id: u64| node_id % real_node_count.max(1);
    let is_left_terminal = |node_id: u64| real_of(node_id) < left_positions.len() as u64;
    let opposite_edges_u64: Vec<(u64, u64)> = in_layer
        .opposite
        .iter()
        .map(|edge| {
            (
                virtual_of(edge.left.index() as u64),
                virtual_of((left_positions.len() + edge.right.index()) as u64),
            )
        })
        .collect();
    let routed_edges_u64: Vec<(u64, u64)> = edges_u64
        .iter()
        .chain(&opposite_edges_u64)
        .copied()
        .collect();

    // Nets are non-overlapping subgraphs where every node on one side,
    // has an edge to every node on the other side.
    // This is similar to the definition of bicliques, except that those may overlap.
    let mut bicliques = enumerate_bicliques(&routed_edges_u64)?;
    let mut nets = make_nets(&mut bicliques);

    // A bend joins the net its anchor is in, so the bend's lane shares the anchor's bus. An anchor
    // outside every net starts a net with the bend alone, which has no edge to the other layer.
    let mut extra_members: Vec<NetMember> = vec![];
    for (layer_edges, offset, is_left) in [
        (&in_layer.left, 0, true),
        (&in_layer.right, left_positions.len(), false),
    ] {
        for edge in layer_edges {
            let anchor = (offset + edge.anchor.index()) as u64;
            let bend = (offset + edge.bend.index()) as u64;
            // A hairpin leaves a side of its node and returns to it. It is a net of its own, with
            // two terminals of the node on that side that the net's trunk joins into a loop.
            if anchor == bend {
                nets.push(HashSet::new());
                let net = nets.len() - 1;
                extra_members.push((net, anchor, is_left));
                extra_members.push((net, virtual_of(anchor), is_left));
                continue;
            }
            let net = nets
                .iter()
                .position(|net| net.iter().any(|&(u, v)| u == anchor || v == anchor))
                .or_else(|| {
                    extra_members
                        .iter()
                        .find(|member| member.1 == anchor)
                        .map(|member| member.0)
                })
                .unwrap_or_else(|| {
                    nets.push(HashSet::new());
                    nets.len() - 1
                });
            for node in [anchor, bend] {
                let member = (net, node, is_left);
                let in_edges = nets[net].iter().any(|&(u, v)| u == node || v == node);
                if !in_edges && !extra_members.contains(&member) {
                    extra_members.push(member);
                }
            }
        }
    }

    // For each node, we create one terminal per net that it is part of.
    // Each terminal is defined by a linear position within its rank, and its net index.
    let mut all_positions_by_node = HashMap::new();

    for (i, node) in left_positions.iter().enumerate() {
        let node_id = i as u64;
        all_positions_by_node.insert(node_id, (node.pos.x, node.pos.y));
    }
    for (i, node) in right_positions.iter().enumerate() {
        let node_id = (left_positions.len() + i) as u64;
        all_positions_by_node.insert(node_id, (node.pos.x, node.pos.y));
    }

    for node_id in 0..real_node_count {
        if let Some(&coordinate) = all_positions_by_node.get(&node_id) {
            all_positions_by_node.insert(virtual_of(node_id), coordinate);
        }
    }

    let terminals = make_terminals(&nets, &extra_members, all_positions_by_node);

    // First channel: left nodes to left terminals (as nodes)
    let left_pins = left_positions
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let node_id = i as u64;
            ChannelPin {
                net: node_id + 1,
                position: node.pos.y,
            }
        })
        .collect::<Vec<ChannelPin>>();
    let right_pins = terminals
        .iter()
        .filter(|terminal| is_left_terminal(terminal.node_id))
        .map(|terminal| ChannelPin {
            net: real_of(terminal.node_id) + 1,
            position: terminal.position,
        })
        .collect::<Vec<ChannelPin>>();

    // Without nodes on the left there is nothing for the first channel to connect, which is the
    // case in front of the first layer where only bends on its west side need a channel.
    let mut graph1 = if left_positions.is_empty() {
        TempGraph::new()
    } else {
        let (left_pin_list, right_pin_list) = make_pin_lists(left_pins, right_pins);
        ChannelRouter::new(
            left_pin_list,
            right_pin_list,
            None, // Use computed density
            1,    // minimum_jog_length
            10,   // steady_net_constant
        )
        .route()?
    };

    // Only anchor and translate if graph1 has nodes
    if graph1.node_count() > 0 {
        // Anchor the bottom-left node of G1 to the bottom-left node of U_pos
        let left_anchor = left_positions
            .iter()
            .sorted_by_key(|node| (node.pos.x, node.pos.y))
            .collect::<Vec<&LayoutNode>>()[0]
            .pos;
        // `node_id` breaks ties deterministically: `TempGraph::nodes()` iterates a `HashMap`, so
        // without a tie-break, two nodes sharing this corner's position would sort in whatever
        // arbitrary bucket order the map happens to produce - which can differ between otherwise
        // identical calls (see the `node_id` sort in the channel-merge loop below for the same
        // hazard). Since `node_id`s are assigned in construction order, sorting by it recovers a
        // stable order that only depends on the graph's own topology.
        let graph1_nodes: Vec<_> = graph1
            .nodes()
            .sorted_by_key(|node| (node.position, node.node_id))
            .collect();
        if !graph1_nodes.is_empty() {
            let graph1_anchor = graph1_nodes[0].position;
            let offset_x = left_anchor.x - graph1_anchor.0;
            let offset_y = left_anchor.y - graph1_anchor.1;

            translate_graph(&mut graph1, offset_x, offset_y)?;
        }
    }

    // Second channel: U terminals (as nets) to V terminals (as nets)
    let left_pins2 = terminals
        .iter()
        .filter(|terminal| is_left_terminal(terminal.node_id))
        .map(|terminal| ChannelPin {
            net: terminal.net_index + 1,
            position: terminal.position,
        })
        .collect::<Vec<ChannelPin>>();
    let right_pins2 = terminals
        .iter()
        .filter(|terminal| !is_left_terminal(terminal.node_id))
        .map(|terminal| ChannelPin {
            net: terminal.net_index + 1,
            position: terminal.position,
        })
        .collect::<Vec<ChannelPin>>();

    let channel_origin_y = left_pins2
        .iter()
        .chain(&right_pins2)
        .map(|pin| pin.position)
        .min()
        .unwrap_or(0);
    let (left_pin_list2, right_pin_list2) = make_pin_lists(left_pins2, right_pins2);

    let mut router2 = ChannelRouter::new(
        left_pin_list2.clone(),
        right_pin_list2.clone(),
        None, // Use computed density
        1,    // minimum_jog_length
        10,   // steady_net_constant
    );

    let mut graph2 = router2.route()?;

    // A channel's rows start at its lowest pin. Normally the first channel is anchored to the left
    // nodes and the others follow it; with no left nodes this one stands first, so its rows are
    // put back at the pins' own positions.
    if graph1.node_count() == 0 && graph2.node_count() > 0 {
        translate_graph(&mut graph2, 0, channel_origin_y)?;
    }

    // Only anchor and translate if both graphs have nodes
    if graph1.node_count() > 0 && graph2.node_count() > 0 {
        // Anchor the bottom-left node of G2 to the bottom-right node of G1
        // For G1, we sort the nodes descending by x coordinate and ascending by y coordinate to get bottom-right.
        let graph1_nodes: Vec<_> = graph1
            .nodes()
            .sorted_by_key(|node| (-node.position.0, node.position.1, node.node_id))
            .collect();
        // For G2 conventional sorting (x and y ascending) is sufficient to get bottom-left
        let graph2_nodes: Vec<_> = graph2
            .nodes()
            .sorted_by_key(|node| (node.position.0, node.position.1, node.node_id))
            .collect();

        if !graph1_nodes.is_empty() && !graph2_nodes.is_empty() {
            let graph1_bottom_right_anchor = graph1_nodes[0].position;
            let graph2_bottom_left_anchor = graph2_nodes[0].position;

            let offset_x_2 = graph1_bottom_right_anchor.0 - graph2_bottom_left_anchor.0;
            let offset_y_2 = graph1_bottom_right_anchor.1 - graph2_bottom_left_anchor.1;
            translate_graph(&mut graph2, offset_x_2, offset_y_2)?;
        }
    }

    // Third channel: V terminals (as nodes) to V nodes
    let left_pins3 = terminals
        .iter()
        .filter(|terminal| !is_left_terminal(terminal.node_id))
        .map(|terminal| ChannelPin {
            net: real_of(terminal.node_id) + 1,
            position: terminal.position,
        })
        .collect::<Vec<ChannelPin>>();
    let right_pins3 = right_positions
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let node_id = (left_positions.len() + i) as u64;
            ChannelPin {
                net: node_id + 1,
                position: node.pos.y,
            }
        })
        .collect::<Vec<ChannelPin>>();

    // Likewise nothing is left to connect behind the last layer when it has no nodes.
    let mut graph3 = if right_positions.is_empty() {
        TempGraph::new()
    } else {
        let (left_pin_list3, right_pin_list3) = make_pin_lists(left_pins3, right_pins3);
        ChannelRouter::new(
            left_pin_list3,
            right_pin_list3,
            None, // Use computed density
            1,    // minimum_jog_length
            10,   // steady_net_constant
        )
        .route()?
    };

    // Only anchor and translate if both graphs have nodes
    if graph2.node_count() > 0 && graph3.node_count() > 0 {
        // Anchor the bottom-left node of G3 to the bottom-right node of G2.
        let graph2_nodes: Vec<_> = graph2
            .nodes()
            .sorted_by_key(|node| (-node.position.0, node.position.1, node.node_id))
            .collect();
        let graph3_nodes: Vec<_> = graph3
            .nodes()
            .sorted_by_key(|node| (node.position.0, node.position.1, node.node_id))
            .collect();

        if !graph2_nodes.is_empty() && !graph3_nodes.is_empty() {
            let graph2_bottom_right_anchor = graph2_nodes[0].position;
            let graph3_bottom_left_anchor = graph3_nodes[0].position;

            let offset_x_3 = graph2_bottom_right_anchor.0 - graph3_bottom_left_anchor.0;
            let offset_y_3 = graph2_bottom_right_anchor.1 - graph3_bottom_left_anchor.1;
            translate_graph(&mut graph3, offset_x_3, offset_y_3)?;
        }
    }

    // Combine all channel graphs into a single StableGraph layer graph, merging nodes by position
    // Use StableGraph with LayoutNode and LayoutEdge for the combined graph
    let mut layer_graph: StableGraph<LayoutNode, LayoutEdge, Undirected> = StableGraph::default();

    // Map from (position) to NodeIndex in layer_graph for coordinate-based deduplication
    let mut position_to_node_idx: HashMap<(i64, i64), NodeIndex> = HashMap::new();

    // Helper function to convert NodeData to LayoutNode
    let convert_to_layout_node =
        |node: &NodeData, adjusted_position: (i64, i64)| -> Result<LayoutNode, RoutingError> {
            let pos = LocalPos::new(adjusted_position.into());

            // Determine node role
            let role = if let Some(ref node_type) = node.node_type {
                if node_type == "Routing" {
                    NodeRole::Routing
                } else if let Some(original_id) = node.original_node_id {
                    NodeRole::Data(NodeIndex::new(original_id as usize))
                } else {
                    return Err(RoutingError::MissingOriginalNodeId(node.node_id));
                }
            } else if let Some(original_id) = node.original_node_id {
                NodeRole::Data(NodeIndex::new(original_id as usize))
            } else {
                return Err(RoutingError::MissingOriginalNodeId(node.node_id));
            };

            // Convert i64 to u64 for size, preserve original layer information
            Ok(LayoutNode::new(
                role,
                pos,
                (node.size.0 as u64, node.size.1 as u64),
                node.layer, // Preserve the original layer from NodeData
            ))
        };

    // The left side corresponds to the original U nodes, including their position
    // Track mapping from array index to layer_graph NodeIndex
    let mut left_array_idx_to_node: HashMap<usize, NodeIndex> = HashMap::new();
    for (array_idx, node) in left_positions.iter().enumerate() {
        let position = (node.pos.x, node.pos.y);
        let node_idx = layer_graph.add_node(node.clone());
        position_to_node_idx.insert(position, node_idx);
        left_array_idx_to_node.insert(array_idx, node_idx);
    }

    // The right side corresponds to the original V nodes, with updated x coordinates.
    let right_boundary = [&graph3, &graph2, &graph1]
        .into_iter()
        .find(|graph| graph.node_count() > 0)
        .and_then(|graph| graph.nodes().map(|node| node.position.0).max())
        .unwrap_or(0);

    let mut right_array_idx_to_node: HashMap<usize, NodeIndex> = HashMap::new();
    for (array_idx, node) in right_positions.iter().enumerate() {
        let new_position = (right_boundary, node.pos.y);
        // Create layout node with updated x position
        let new_pos = LocalPos::new(new_position.into());
        let mut updated_node = node.clone();
        updated_node.pos = new_pos;
        let node_idx = layer_graph.add_node(updated_node);
        position_to_node_idx.insert(new_position, node_idx);
        right_array_idx_to_node.insert(array_idx, node_idx);
    }

    // Sort temporary nodes by geometry so randomized hash order cannot affect insertion order.
    for source_graph in [graph1, graph2, graph3] {
        let mut graph_nodes: Vec<NodeData> = source_graph.nodes().collect();
        graph_nodes.sort_by_key(|node| (node.position, node.node_id));
        for node_data in &graph_nodes {
            let position = node_data.position;

            // Check if a node already exists at this position (coordinate-based deduplication).
            if position_to_node_idx.contains_key(&position) {
                // Already added (e.g. an original right or left node position)
                continue;
            }

            // Create new routing node with proper node_type
            let mut final_node_data = node_data.clone();
            if final_node_data.node_type.is_none() {
                final_node_data.node_type = Some("Routing".to_string());
            }

            let layout_node = convert_to_layout_node(&final_node_data, position)?;
            let node_idx = layer_graph.add_node(layout_node);
            position_to_node_idx.insert(position, node_idx);
        }

        // Add edges using coordinate-based mapping
        for node1_data in &graph_nodes {
            let node1_pos = node1_data.position;

            // Get the mapped node index for this position in the layer graph
            if let Some(&layer_node1_idx) = position_to_node_idx.get(&node1_pos) {
                // Iterate through neighbors in the source graph, sorted by their deterministic
                // geometry for the same reason as `graph_nodes` above. Sorting the randomized
                // `HashSet` by router-assigned id is not sufficient: those ids inherit any
                // nondeterminism in node creation order and would make edge insertion order vary.
                let mut sorted_neighbors: Vec<NodeData> = source_graph
                    .neighbors(node1_data.node_id)
                    .into_iter()
                    .filter_map(|node_id| source_graph.get_node(node_id))
                    .collect();
                sorted_neighbors.sort_by_key(|node| (node.position, node.node_id));
                for node2_data in sorted_neighbors {
                    let node2_pos = node2_data.position;
                    if let Some(&layer_node2_idx) = position_to_node_idx.get(&node2_pos)
                        && layer_node1_idx != layer_node2_idx
                    {
                        // Check if edge already exists to avoid duplicates
                        if layer_graph
                            .find_edge(layer_node1_idx, layer_node2_idx)
                            .is_none()
                            && layer_graph
                                .find_edge(layer_node2_idx, layer_node1_idx)
                                .is_none()
                        {
                            // An ordinary edge is born empty; bundles (including a wormhole's,
                            // which is now a real domain-labelled edge like any other) are
                            // applied via BFS below, once every edge exists to search over.
                            let layout_edge = LayoutEdge {
                                bundle: Vec::new(),
                                in_layer_side: None,
                            };
                            layer_graph.add_edge(layer_node1_idx, layer_node2_idx, layout_edge);
                        }
                    }
                }
            }
        }
    }

    // Apply bundles to routing paths
    // For each edge in edge_bundles, find the path in layer_graph and label all edges with the bundle
    // Sort the keys to ensure deterministic iteration order
    let mut sorted_bundles: Vec<_> = edge_bundles.iter().collect();
    sorted_bundles.sort_by_key(|((left, right), _)| (*left, *right));
    for ((left_idx, right_idx), bundle) in sorted_bundles {
        let start_node = match left_array_idx_to_node.get(&left_idx.index()) {
            Some(&node) => node,
            None => continue, // Node not found, skip
        };
        let end_node = match right_array_idx_to_node.get(&right_idx.index()) {
            Some(&node) => node,
            None => continue, // Node not found, skip
        };

        // Use BFS to find the path between start and end nodes
        if let Some(path) = find_path_bfs(&layer_graph, start_node, end_node) {
            // Label all edges in the path with the bundle
            for i in 0..path.len() - 1 {
                let u = path[i];
                let v = path[i + 1];

                let edge_idx = layer_graph
                    .find_edge(u, v)
                    .or_else(|| layer_graph.find_edge(v, u));
                if let Some(edge_idx) = edge_idx
                    && let Some(edge_weight) = layer_graph.edge_weight_mut(edge_idx)
                {
                    // Add the bundle to this edge (avoiding duplicates)
                    for label in bundle {
                        if !edge_weight.bundle.contains(label) {
                            edge_weight.bundle.push(*label);
                        }
                    }
                }
            }
        }
    }

    // The opposite direction of a node pair runs on the other lane between the same two nodes, so
    // its path avoids the edges the ordinary direction was just labelled onto.
    for edge in &in_layer.opposite {
        let (Some(&start_node), Some(&end_node)) = (
            left_array_idx_to_node.get(&edge.left.index()),
            right_array_idx_to_node.get(&edge.right.index()),
        ) else {
            continue;
        };
        let Some(path) = find_lane_avoiding(&layer_graph, start_node, end_node, &edge.bundle)
        else {
            continue;
        };
        for hop in path.windows(2) {
            let edge_idx = layer_graph
                .find_edge(hop[0], hop[1])
                .or_else(|| layer_graph.find_edge(hop[1], hop[0]));
            if let Some(edge_idx) = edge_idx {
                for label in &edge.bundle {
                    if !layer_graph[edge_idx].bundle.contains(label) {
                        layer_graph[edge_idx].bundle.push(*label);
                    }
                }
            }
        }
    }

    // A hairpin's lane starts and ends at its node, so no path between two nodes finds it. It is
    // the part of the routing that no other edge claimed.
    for (layer_edges, array_idx_to_node) in [
        (&in_layer.left, &left_array_idx_to_node),
        (&in_layer.right, &right_array_idx_to_node),
    ] {
        for edge in layer_edges.iter().filter(|edge| edge.anchor == edge.bend) {
            if let Some(&node) = array_idx_to_node.get(&edge.anchor.index()) {
                label_loop_lane(&mut layer_graph, node, &edge.bundle);
            }
        }
    }

    // An in-layer edge is routed as the lane between its anchor and its bend, which the BFS
    // finds the same way as for any other edge.
    for (layer_edges, array_idx_to_node) in [
        (&in_layer.left, &left_array_idx_to_node),
        (&in_layer.right, &right_array_idx_to_node),
    ] {
        for edge in layer_edges {
            let (Some(&start_node), Some(&end_node)) = (
                array_idx_to_node.get(&edge.anchor.index()),
                array_idx_to_node.get(&edge.bend.index()),
            ) else {
                continue;
            };
            let Some(path) = find_path_bfs(&layer_graph, start_node, end_node) else {
                continue;
            };
            for hop in path.windows(2) {
                let edge_idx = layer_graph
                    .find_edge(hop[0], hop[1])
                    .or_else(|| layer_graph.find_edge(hop[1], hop[0]));
                if let Some(edge_idx) = edge_idx {
                    for label in &edge.bundle {
                        if !layer_graph[edge_idx].bundle.contains(label) {
                            layer_graph[edge_idx].bundle.push(*label);
                        }
                    }
                }
            }
        }
    }

    // If we flipped the positions for routing, flip the result back. Negation
    // about y=0 is its own exact inverse regardless of either side's vertical
    // extent, so this always restores the original coordinates.
    if reverse_order {
        for node in layer_graph.node_weights_mut() {
            node.pos.y = -node.pos.y;
        }

        for node_index in layer_graph.node_indices() {
            let node = &layer_graph[node_index];
            if matches!(node.role, NodeRole::Routing) {
                let incident_bundles: Vec<_> = layer_graph
                    .edges(node_index)
                    .map(|edge| &edge.weight().bundle)
                    .collect();
                assert!(
                    incident_bundles.len() != 2
                        || node_pairs(incident_bundles[0]) == node_pairs(incident_bundles[1]),
                    "degree-two routing node {node_index:?} joins different bundles"
                );
            }
        }
    }

    Ok(layer_graph)
}

/// Label the lane of a loop that starts and ends at `node`: the edges around the node that no
/// bundle has claimed, together with the edge that leads from the node into them.
fn label_loop_lane(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected>,
    node: NodeIndex,
    bundle: &[PortedEdge<NodeIndex>],
) {
    let neighbors: Vec<NodeIndex> = graph.neighbors(node).collect();
    let mut seen: HashSet<NodeIndex> = HashSet::new();
    let mut queue: VecDeque<NodeIndex> = VecDeque::new();
    for start in neighbors.iter().copied().chain([node]) {
        if seen.insert(start) {
            queue.push_back(start);
        }
    }
    let mut lane_edges = Vec::new();
    while let Some(current) = queue.pop_front() {
        for edge in graph.edges(current) {
            if !edge.weight().bundle.is_empty() {
                continue;
            }
            lane_edges.push(edge.id());
            for next in [edge.source(), edge.target()] {
                if seen.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }
    // An edge from the node into the lane may already carry another bundle; the loop shares it.
    for neighbor in neighbors {
        let touches_lane = graph
            .edges(neighbor)
            .any(|edge| lane_edges.contains(&edge.id()));
        if touches_lane && let Some(entry) = graph.find_edge(node, neighbor) {
            lane_edges.push(entry);
        }
    }
    // The loop may also run along a bus other edges use further from the node. Skipping such a
    // stretch leaves the lane with a loose end, which is joined back to the node.
    let mut lane_degrees: BTreeMap<NodeIndex, usize> = BTreeMap::new();
    for &edge_idx in lane_edges.iter().unique() {
        if let Some((first, second)) = graph.edge_endpoints(edge_idx) {
            *lane_degrees.entry(first).or_default() += 1;
            *lane_degrees.entry(second).or_default() += 1;
        }
    }
    for (&end, _) in lane_degrees
        .iter()
        .filter(|&(&end, &degree)| degree == 1 && end != node)
    {
        let Some(path) = find_path_bfs(graph, node, end) else {
            continue;
        };
        lane_edges.extend(
            path.windows(2)
                .filter_map(|hop| graph.find_edge(hop[0], hop[1])),
        );
    }
    for edge_idx in lane_edges {
        for label in bundle {
            if !graph[edge_idx].bundle.contains(label) {
                graph[edge_idx].bundle.push(*label);
            }
        }
    }
}

/// The cheapest path between two nodes that stays off edges already labelled for other bundles.
/// Where the lanes of two directions share a stretch the penalty is the same on every path, so the
/// path still follows the lane of its own direction.
fn find_lane_avoiding(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
    start: NodeIndex,
    end: NodeIndex,
    bundle: &[PortedEdge<NodeIndex>],
) -> Option<Vec<NodeIndex>> {
    const FOREIGN_LABEL_COST: u32 = 1000;
    astar(
        graph,
        start,
        |node| node == end,
        |edge| {
            let labelled_for_others = edge
                .weight()
                .bundle
                .iter()
                .any(|&label| !share_node_pair(bundle, &[label]));
            1 + if labelled_for_others {
                FOREIGN_LABEL_COST
            } else {
                0
            }
        },
        |_| 0,
    )
    .map(|(_, path)| path)
}

/// BFS to find path between two nodes in the layer graph
fn find_path_bfs(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
    start: NodeIndex,
    end: NodeIndex,
) -> Option<Vec<NodeIndex>> {
    use std::collections::{HashMap as StdHashMap, VecDeque};

    let mut queue = VecDeque::new();
    let mut visited = std::collections::HashSet::new();
    let mut predecessors = StdHashMap::new();

    queue.push_back(start);
    visited.insert(start);

    while let Some(current) = queue.pop_front() {
        if current == end {
            // Reconstruct path
            let mut path = Vec::new();
            let mut node = end;

            while node != start {
                path.push(node);
                node = predecessors[&node];
            }
            path.push(start);
            path.reverse();

            return Some(path);
        }

        for neighbor in graph.neighbors(current) {
            if !visited.contains(&neighbor) {
                visited.insert(neighbor);
                predecessors.insert(neighbor, current);
                queue.push_back(neighbor);
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use more_asserts::{assert_ge, assert_gt};

    use super::*;

    #[test]
    fn test_enumerate_bicliques() {
        // Simple graph
        let edges = vec![(1, 3), (1, 4), (2, 3), (2, 4)];
        let bicliques = enumerate_bicliques(&edges);

        assert!(bicliques.is_ok());
        let bicliques = bicliques.unwrap();

        // Expected output should have exactly one biclique with nodes 1,2 on one side and 3,4 on the other
        let expected = [(HashSet::from([1, 2]), HashSet::from([3, 4]))];
        assert_eq!(bicliques, expected);

        // # Another test case with multiple bicliques
        let edges2 = vec![(1, 3), (1, 4), (2, 3), (2, 4), (2, 5)];
        let bicliques2 = enumerate_bicliques(&edges2);

        assert!(bicliques2.is_ok());
        let bicliques2 = bicliques2.unwrap();

        // Expected output should have two bicliques
        let expected2 = [
            (HashSet::from([1, 2]), HashSet::from([3, 4])),
            (HashSet::from([2]), HashSet::from([3, 4, 5])),
        ];
        assert_eq!(
            bicliques2
                .iter()
                .sorted_by_key(|biclique| (biclique.0.len(), biclique.1.len()))
                .collect::<Vec<_>>(),
            expected2
                .iter()
                .sorted_by_key(|biclique| (biclique.0.len(), biclique.1.len()))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_make_nets() {
        // Simple case with two bicliques
        let mut bicliques = vec![
            (HashSet::from([1, 2]), HashSet::from([3, 4])),
            (HashSet::from([2]), HashSet::from([5])),
        ];
        let nets = make_nets(&mut bicliques);

        // Verify we get two nets, first one should be larger
        assert_eq!(nets.len(), 2);
        assert_eq!(nets[0].len(), 4);
        assert_eq!(nets[1].len(), 1);

        // Check contents of the nets
        assert!(
            nets[0] == HashSet::from([(1, 3), (1, 4), (2, 3), (2, 4)])
                || nets[0] == HashSet::from([(3, 1), (4, 1), (3, 2), (4, 2)])
        );
        assert!(nets[1] == HashSet::from([(2, 5)]) || nets[1] == HashSet::from([(5, 2)]));
    }

    #[test]
    fn test_make_terminals() {
        let nets = vec![
            HashSet::from([(1, 3), (1, 4)]),
            HashSet::from([(2, 3), (2, 4), (2, 5)]),
        ];
        let positions_by_node = HashMap::from([
            (1, (0, 0)),
            (2, (1, 0)),
            (3, (0, 1)),
            (4, (1, 1)),
            (5, (2, 1)),
        ]);

        let terminals = make_terminals(&nets, &[], positions_by_node.clone());

        assert_eq!(terminals.len(), 7);

        // Verify terminal properties
        for terminal in &terminals {
            assert!(positions_by_node.contains_key(&terminal.node_id));
            assert!(HashSet::from([1, 2]).contains(&terminal.net_index));
        }
    }

    #[test]
    fn test_make_pin_lists() {
        let left = vec![
            ChannelPin {
                net: 1,
                position: 2,
            },
            ChannelPin {
                net: 2,
                position: 4,
            },
        ];
        let right = vec![
            ChannelPin {
                net: 1,
                position: 1,
            },
            ChannelPin {
                net: 2,
                position: 3,
            },
        ];

        let (left_list, right_list) = make_pin_lists(left, right);

        // After normalization (subtracting min position of 1):
        // left pins will be at positions 1 and 3 (2-1=1, 4-1=3)
        // right pins will be at positions 0 and 2 (1-1=0, 3-1=2)
        let expected_left = vec![0, 1, 0, 2];
        let expected_right = vec![1, 0, 2, 0];

        assert_eq!(left_list, expected_left);
        assert_eq!(right_list, expected_right);
    }

    #[test]
    #[should_panic]
    fn test_make_pin_lists_with_empty_inputs() {
        // Test with empty lists--should cause an assertion error
        make_pin_lists(vec![], vec![]);
    }

    #[test]
    fn test_route_layer_example_1() {
        // Create LayoutNodes for the test
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 1), (0, 0), None),
            LayoutNode::data(NodeIndex::new(2), LocalPos::new_xy(1, 1), (0, 0), None),
        ];
        let right_nodes = vec![
            LayoutNode::data(NodeIndex::new(3), LocalPos::new_xy(0, 2), (0, 0), None),
            LayoutNode::data(NodeIndex::new(4), LocalPos::new_xy(1, 2), (0, 0), None),
            LayoutNode::data(NodeIndex::new(5), LocalPos::new_xy(2, 2), (0, 0), None),
        ];

        // Create edges using NodeIndex
        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(0), NodeIndex::new(1)), // left[0] to right[1]
            (NodeIndex::new(1), NodeIndex::new(0)), // left[1] to right[0]
            (NodeIndex::new(1), NodeIndex::new(1)), // left[1] to right[1]
            (NodeIndex::new(1), NodeIndex::new(2)), // left[1] to right[2]
        ];

        let edge_bundles = HashMap::new();
        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        );

        let graph = graph.expect("should route the first example");

        // Verify nodes and edges exist
        assert_ge!(graph.node_count(), 5); // At least original nodes
        assert_ge!(graph.edge_count(), 5); // At least original edges
    }

    #[test]
    fn test_route_layer_example_2() {
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(5), LocalPos::new_xy(2, 0), (0, 0), None),
            LayoutNode::data(NodeIndex::new(2), LocalPos::new_xy(2, 2), (0, 0), None),
        ];
        let right_nodes = vec![LayoutNode::data(
            NodeIndex::new(3),
            LocalPos::new_xy(3, 1),
            (0, 0),
            None,
        )];

        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(1), NodeIndex::new(0)), // left[1] to right[0]
        ];

        let edge_bundles = HashMap::new();
        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        );

        let graph = graph.expect("should route the second example");

        // Verify the result has the expected structure
        assert_gt!(graph.node_count(), 2); // Should have original nodes plus routing nodes
        assert_gt!(graph.edge_count(), 1); // Should have original edges plus routing edges
    }

    #[test]
    fn test_route_layer_example_3() {
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(1, 1), (0, 0), None),
            LayoutNode::data(NodeIndex::new(5), LocalPos::new_xy(2, 0), (0, 0), None),
        ];
        let right_nodes = vec![LayoutNode::data(
            NodeIndex::new(2),
            LocalPos::new_xy(2, 2),
            (0, 0),
            None,
        )];

        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(1), NodeIndex::new(0)), // left[1] to right[0]
        ];

        let edge_bundles = HashMap::new();
        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        );

        graph.expect("should route the third example");
    }

    /// A wormhole door is a real node from crawl time onward (see
    /// `crawl::build_window_graph`), not synthesized by `route_layer` - it's routed exactly
    /// like any other node given in `right_nodes` with a real edge to its boundary.
    #[test]
    fn test_route_layer_routes_a_wormhole_node_on_the_right_like_any_other_node() {
        let external_target = NodeIndex::new(999);
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 0), (0, 0), None),
            LayoutNode::data(NodeIndex::new(2), LocalPos::new_xy(0, 5), (0, 0), None),
        ];
        let right_nodes = vec![
            LayoutNode::data(NodeIndex::new(3), LocalPos::new_xy(3, 0), (0, 0), None),
            LayoutNode::new(
                NodeRole::Wormhole(external_target),
                LocalPos::new_xy(3, 5),
                (0, 0),
                None,
            ),
        ];
        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(1), NodeIndex::new(1)), // left[1] (boundary) to right[1] (wormhole)
        ];
        let edge_bundles = HashMap::new();

        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        )
        .expect("should route a wormhole node on the right");

        let wormhole_count = graph
            .node_weights()
            .filter(
                |node| matches!(node.role, NodeRole::Wormhole(target) if target == external_target),
            )
            .count();
        assert_eq!(
            wormhole_count, 1,
            "expected exactly one wormhole node, routed like any other"
        );

        let data_count = graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .count();
        assert_eq!(
            data_count, 3,
            "the wormhole node must not disturb any of the real data nodes"
        );
    }

    #[test]
    fn test_route_layer_routes_a_wormhole_node_on_the_left_like_any_other_node() {
        let external_target = NodeIndex::new(998);
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 0), (0, 0), None),
            LayoutNode::new(
                NodeRole::Wormhole(external_target),
                LocalPos::new_xy(0, 5),
                (0, 0),
                None,
            ),
        ];
        let right_nodes = vec![
            LayoutNode::data(NodeIndex::new(3), LocalPos::new_xy(3, 0), (0, 0), None),
            LayoutNode::data(NodeIndex::new(4), LocalPos::new_xy(3, 5), (0, 0), None),
        ];
        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(1), NodeIndex::new(1)), // left[1] (wormhole) to right[1] (boundary)
        ];
        let edge_bundles = HashMap::new();

        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        )
        .expect("should route a wormhole node on the left");

        let wormhole_count = graph
            .node_weights()
            .filter(
                |node| matches!(node.role, NodeRole::Wormhole(target) if target == external_target),
            )
            .count();
        assert_eq!(
            wormhole_count, 1,
            "expected exactly one wormhole node, routed like any other"
        );
    }

    #[test]
    fn test_route_layer_keeps_two_wormhole_nodes_at_distinct_positions() {
        let left_nodes = vec![
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 0), (0, 0), None),
            LayoutNode::data(NodeIndex::new(2), LocalPos::new_xy(0, 1), (0, 0), None),
        ];
        let target_a = NodeIndex::new(901);
        let target_b = NodeIndex::new(902);
        let right_nodes = vec![
            LayoutNode::new(
                NodeRole::Wormhole(target_a),
                LocalPos::new_xy(3, 0),
                (0, 0),
                None,
            ),
            LayoutNode::new(
                NodeRole::Wormhole(target_b),
                LocalPos::new_xy(3, 100),
                (0, 0),
                None,
            ),
        ];
        let edges = vec![
            (NodeIndex::new(0), NodeIndex::new(0)), // left[0] to right[0]
            (NodeIndex::new(1), NodeIndex::new(1)), // left[1] to right[1]
        ];
        let edge_bundles = HashMap::new();

        let graph = route_layer(
            &left_nodes,
            &right_nodes,
            &edges,
            &edge_bundles,
            &InLayerEdges::default(),
        )
        .expect("should route two wormhole nodes");

        let wormhole_positions: Vec<_> = graph
            .node_weights()
            .filter_map(|node| match node.role {
                NodeRole::Wormhole(target) if target == target_a || target == target_b => {
                    Some(node.pos)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            wormhole_positions.len(),
            2,
            "both wormhole nodes must be present"
        );
        assert_ne!(
            wormhole_positions[0], wormhole_positions[1],
            "distinct wormhole nodes must land at distinct positions"
        );
    }

    #[test]
    fn test_route_layer_keeps_a_west_bend_on_the_west_of_its_layer() {
        let anchor = LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 1), (1, 1), Some(0));
        let bend = LayoutNode::new(NodeRole::Routing, LocalPos::new_xy(0, 0), (1, 1), Some(0));
        let in_layer = InLayerEdges {
            left: Vec::new(),
            right: vec![InLayerEdge {
                anchor: NodeIndex::new(0),
                bend: NodeIndex::new(1),
                bundle: Vec::new(),
            }],
            opposite: Vec::new(),
        };
        let graph = route_layer(
            &[],
            &[anchor, bend],
            &[],
            &BundledLegEdges::new(),
            &in_layer,
        )
        .expect("should route the bend");
        let layer_x = graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .map(|node| node.pos.x)
            .next()
            .expect("should keep the anchor");
        let lane_x = graph.node_weights().map(|node| node.pos.x).min().unwrap();
        assert!(lane_x < layer_x);
    }

    fn bend_layer_nodes() -> [LayoutNode; 2] {
        [
            LayoutNode::data(NodeIndex::new(1), LocalPos::new_xy(0, 1), (1, 1), Some(0)),
            LayoutNode::new(NodeRole::Routing, LocalPos::new_xy(0, 0), (1, 1), Some(0)),
        ]
    }

    fn bend_edge() -> Vec<InLayerEdge> {
        vec![InLayerEdge {
            anchor: NodeIndex::new(0),
            bend: NodeIndex::new(1),
            bundle: Vec::new(),
        }]
    }

    #[test]
    fn test_swapped_route_keeps_a_west_bend_west_of_an_empty_left_layer() {
        let in_layer = InLayerEdges {
            left: Vec::new(),
            right: bend_edge(),
            opposite: Vec::new(),
        };
        for reverse_order in [false, true] {
            let graph = route_layer_swapped(
                &[],
                &bend_layer_nodes(),
                (&[], &BundledLegEdges::new(), &in_layer),
                reverse_order,
            )
            .expect("should route the bend");
            let layer_x = graph
                .node_weights()
                .find(|node| matches!(node.role, NodeRole::Data(_)))
                .map(|node| node.pos.x)
                .expect("should keep the anchor");
            let lane_x = graph.node_weights().map(|node| node.pos.x).min().unwrap();
            assert!(lane_x < layer_x);
        }
    }

    #[test]
    fn test_swapped_route_keeps_an_east_bend_east_of_an_empty_right_layer() {
        let in_layer = InLayerEdges {
            left: bend_edge(),
            right: Vec::new(),
            opposite: Vec::new(),
        };
        for reverse_order in [false, true] {
            let graph = route_layer_swapped(
                &bend_layer_nodes(),
                &[],
                (&[], &BundledLegEdges::new(), &in_layer),
                reverse_order,
            )
            .expect("should route the bend");
            let layer_x = graph
                .node_weights()
                .find(|node| matches!(node.role, NodeRole::Data(_)))
                .map(|node| node.pos.x)
                .expect("should keep the anchor");
            let lane_x = graph.node_weights().map(|node| node.pos.x).max().unwrap();
            assert!(lane_x > layer_x);
        }
    }
}
