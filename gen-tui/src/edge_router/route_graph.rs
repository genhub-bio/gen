use std::collections::{HashMap, HashSet, VecDeque};

use itertools::Itertools;
use log::{debug, info, trace};
use petgraph::{
    Undirected,
    graph::NodeIndex,
    stable_graph::StableGraph,
    visit::{EdgeRef, IntoEdgeReferences},
};

use super::{
    RoutingError,
    center_doglegs::center_doglegs,
    route_layer::{InLayerEdge, InLayerEdges, OppositeEdge, route_layer},
    route_simplification::{
        BundledLeg, BundledLegEdges, extend_with_parallel_edges, share_node_pair, simplify_graph,
    },
};
use crate::{
    edge_ports::{NodeSide, PortedEdge},
    geometry::LocalPos,
    layout::{LayoutEdge, LayoutNode, NodeRole},
};

pub(crate) fn make_rectilinear(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected>,
) -> Result<(), RoutingError> {
    info!(
        "layout_graph: Starting with {} nodes, {} edges",
        graph.node_count(),
        graph.edge_count()
    );

    // Normalize coordinates so first data node is at x=0
    let first_data_x = graph
        .node_weights()
        .filter_map(|node| matches!(node.role, NodeRole::Data(_)).then_some(node.pos.x))
        .min()
        .unwrap_or(0);

    for node in graph.node_weights_mut() {
        node.pos.x -= first_data_x;
    }

    // Sort by x-coordinate, then by y-coordinate and group nodes by x-coordinate
    let node_indices = graph
        .node_indices()
        .sorted_by_key(|&node_index| {
            let node = graph.node_weight(node_index).unwrap();
            (node.pos.x, node.pos.y)
        })
        .collect::<Vec<_>>();
    let node_indices_by_layer = node_indices
        .iter()
        .map(|node_index| {
            let node = graph.node_weight(*node_index).unwrap();
            (node.pos.x, *node_index)
        })
        .into_group_map();
    let mut combined_graph: StableGraph<LayoutNode, LayoutEdge, Undirected> =
        StableGraph::default();

    // Map from position to NodeIndex in combined_graph for deduplication
    let mut position_to_node_idx: HashMap<(i64, i64), NodeIndex> = HashMap::new();

    // Map from domain NodeIndex to combined_graph NodeIndex for Data node deduplication
    let mut domain_to_combined_idx: HashMap<NodeIndex, NodeIndex> = HashMap::new();

    // Map from layer_graph NodeIndex to combined_graph NodeIndex
    let mut layer_node_to_combined_idx: HashMap<NodeIndex, NodeIndex> = HashMap::new();

    let mut x_offset = 0;
    // Sort the keys to ensure deterministic iteration order
    let mut layer_keys: Vec<_> = node_indices_by_layer.keys().cloned().collect();
    layer_keys.sort_unstable();

    // A bend on the west side of the first layer or the east side of the last has its lane
    // outside every pair of occupied layers, so an empty layer always stands in front of the
    // first and behind the last. A pair with nothing to route is skipped below.
    let in_layer_edges = collect_in_layer_edges(graph);
    let domain_layers = domain_layers(graph);
    if let (Some(&first), Some(&last)) = (layer_keys.first(), layer_keys.last()) {
        layer_keys.insert(0, first - 1);
        layer_keys.push(last + 1);
    }

    for (x_left, x_right) in layer_keys.iter().tuple_windows() {
        info!(
            "Processing layer pair: x_left={}, x_right={}",
            x_left, x_right
        );
        let no_nodes = Vec::new();
        let all_left_indices = node_indices_by_layer.get(x_left).unwrap_or(&no_nodes);
        let all_right_indices = node_indices_by_layer.get(x_right).unwrap_or(&no_nodes);

        // The bends that face this pair's channel: those on the east side of the left layer and
        // on the west side of the right layer.
        let facing = |layer: &i64, side: NodeSide| -> Vec<&InLayerSource> {
            in_layer_edges
                .get(layer)
                .into_iter()
                .flatten()
                .filter(|edge| edge.0 == side)
                .map(|edge| &edge.1)
                .collect()
        };
        let left_bends = facing(x_left, NodeSide::East);
        let right_bends = facing(x_right, NodeSide::West);

        // A boundary node with no edge inside this layer pair contributes nothing to the pair's
        // routing, yet `route_layer` still emits a stray routing stub off it, which would stay in
        // the render. Route only the nodes that participate in an edge here; a skipped node still appears in its other adjacent
        // layer pair, where its edges live (a wormhole node's one edge to its boundary is a real
        // edge like any other, so it's naturally picked up by whichever adjacent pair it falls
        // into - no separate bookkeeping needed).
        let has_pair_edge = |node: NodeIndex, others: &[NodeIndex], bends: &[&InLayerSource]| {
            others.iter().any(|&other| {
                graph.find_edge(node, other).is_some() || graph.find_edge(other, node).is_some()
            }) || bends
                .iter()
                .any(|bend| bend.anchor == node || bend.bend == node)
        };
        let left_node_indices: Vec<NodeIndex> = all_left_indices
            .iter()
            .copied()
            .filter(|&node| has_pair_edge(node, all_right_indices, &left_bends))
            .collect();
        let right_node_indices: Vec<NodeIndex> = all_right_indices
            .iter()
            .copied()
            .filter(|&node| has_pair_edge(node, all_left_indices, &right_bends))
            .collect();

        // With every edge-bearing node filtered out there is nothing to route between these two
        // columns; the surviving nodes are picked up by their other adjacent pair. A side may
        // be empty when the other holds bends that only need its channel.
        if left_node_indices.is_empty() && right_node_indices.is_empty() {
            continue;
        }

        // Create mappings from NodeIndex to array index for route_layer
        let left_idx_to_array_idx: HashMap<NodeIndex, usize> = left_node_indices
            .iter()
            .enumerate()
            .map(|(array_idx, &node_idx)| (node_idx, array_idx))
            .collect();
        let right_idx_to_array_idx: HashMap<NodeIndex, usize> = right_node_indices
            .iter()
            .enumerate()
            .map(|(array_idx, &node_idx)| (node_idx, array_idx))
            .collect();

        // Collect edges and their bundle labels from the original graph. A pair joined in both
        // directions keeps its left-to-right edges as the ordinary edge and routes the
        // right-to-left ones as an opposite edge with a lane of its own.
        let mut opposite_edges: Vec<OppositeEdge> = Vec::new();
        let edges_with_bundles: Vec<((NodeIndex, NodeIndex), BundledLeg)> = left_node_indices
            .iter()
            .cartesian_product(right_node_indices.iter())
            .filter_map(|(node_index1, node_index2)| {
                // Check for edge in either direction and get its bundle
                let bundle = if let Some(edge_idx) = graph.find_edge(*node_index1, *node_index2) {
                    graph.edge_weight(edge_idx).unwrap().bundle.clone()
                } else {
                    let edge_index = graph.find_edge(*node_index2, *node_index1)?;
                    graph.edge_weight(edge_index).unwrap().bundle.clone()
                };

                // Convert from NodeIndex to array indices for route_layer
                let left_array_idx = *left_idx_to_array_idx.get(node_index1).unwrap();
                let right_array_idx = *right_idx_to_array_idx.get(node_index2).unwrap();

                let (forward, backward) = split_by_direction(&bundle, &domain_layers);
                let bundle = if !forward.is_empty() && !backward.is_empty() {
                    opposite_edges.push(OppositeEdge {
                        left: NodeIndex::new(left_array_idx),
                        right: NodeIndex::new(right_array_idx),
                        bundle: backward,
                    });
                    forward
                } else {
                    bundle
                };
                Some((
                    (
                        NodeIndex::new(left_array_idx),
                        NodeIndex::new(right_array_idx),
                    ),
                    bundle,
                ))
            })
            .collect();

        let to_array_edges =
            |bends: &[&InLayerSource], array_idx: &HashMap<NodeIndex, usize>| -> Vec<InLayerEdge> {
                bends
                    .iter()
                    .filter_map(|bend| {
                        Some(InLayerEdge {
                            anchor: NodeIndex::new(*array_idx.get(&bend.anchor)?),
                            bend: NodeIndex::new(*array_idx.get(&bend.bend)?),
                            bundle: bend.bundle.clone(),
                        })
                    })
                    .collect()
            };
        let in_layer = InLayerEdges {
            left: to_array_edges(&left_bends, &left_idx_to_array_idx),
            right: to_array_edges(&right_bends, &right_idx_to_array_idx),
            opposite: opposite_edges,
        };

        // Separate edges and bundles for passing to route_layer
        let edges: Vec<(NodeIndex, NodeIndex)> =
            edges_with_bundles.iter().map(|(e, _)| *e).collect();
        let edge_bundles: BundledLegEdges = edges_with_bundles.into_iter().collect();
        // Grab the nodes to use in position calculations
        let left_nodes = left_node_indices
            .iter()
            .map(|index| graph.node_weight(*index).unwrap().clone())
            .collect::<Vec<_>>();
        let right_nodes = right_node_indices
            .iter()
            .map(|index| graph.node_weight(*index).unwrap().clone())
            .collect::<Vec<_>>();

        debug!(
            "Layer pair analysis: left_layer={}, right_layer={}, left_nodes={}, right_nodes={}",
            x_left,
            x_right,
            left_nodes.len(),
            right_nodes.len()
        );
        debug!(
            "Left nodes: {:?}",
            left_nodes
                .iter()
                .map(|n| format!("{:?}", n.role))
                .collect::<Vec<_>>()
        );
        debug!(
            "Right nodes: {:?}",
            right_nodes
                .iter()
                .map(|n| format!("{:?}", n.role))
                .collect::<Vec<_>>()
        );

        let mut layer_graph = {
            // Distance between the layers according to the layout algorithm
            // Computed as the space between the centers of the nodes,
            // not including the center points themselves.
            let putative_layer_distance = *x_right - *x_left - 1;

            trace!("putative_layer_distance: {}", putative_layer_distance);

            let node_width_left = left_nodes.iter().map(|node| node.size.0).max().unwrap_or(1);

            let node_width_right = right_nodes
                .iter()
                .map(|node| node.size.0)
                .max()
                .unwrap_or(1);

            // right half of the node on the left of our current layer pair
            let left_label_extent = (node_width_left / 2) as i64;
            // left half of the node on the right of our current layer pair
            let right_label_extent = (node_width_right.div_ceil(2) - 1) as i64;
            // we use this combination of ceil/floor to make sure that when combined,
            // the exact node dimensions are reconstructed
            trace!("left_label_extent: {}", left_label_extent);
            trace!("right_label_extent: {}", right_label_extent);

            let slack = putative_layer_distance - left_label_extent - right_label_extent;

            debug!(
                "Coordinate calculations: node_width_left={}, node_width_right={}, left_label_extent={}, right_label_extent={}, slack={}",
                node_width_left, node_width_right, left_label_extent, right_label_extent, slack
            );

            // Rectilinear edge routing to replace the original edges
            let mut layer_graph =
                route_layer(&left_nodes, &right_nodes, &edges, &edge_bundles, &in_layer)?;
            // Label the rectilinear edges with a reference to original edge(s) they represent
            make_bundles(&mut layer_graph, graph)?;
            center_doglegs(&mut layer_graph)?;

            // Measure the space required for the rectilinear edge routing
            let (min_x, max_x) = layer_graph
                .node_weights()
                .map(|node| node.pos.x)
                .minmax()
                .into_option()
                .unwrap_or((0, 0));

            // Compare allocated space vs needed space and adjust accordingly
            let interlayer_span = max_x - min_x - 1; // Space needed by routing nodes
            info!(
                "Routing space analysis: routing_graph_span=({} to {}), needed_space={}, available_slack={}",
                min_x, max_x, interlayer_span, slack
            );

            layer_graph
        };

        // Common processing for both branches - normalize and handle the layer_graph
        // Apply normalization to ensure consistent coordinate system
        let (min_x, _max_x) = layer_graph
            .node_weights()
            .map(|node| node.pos.x)
            .minmax()
            .into_option()
            .unwrap_or((0, 0));

        // Normalize the x-coordinates so the subgraph starts at x = 0
        for node in layer_graph.node_weights_mut() {
            node.pos.x -= min_x;
        }
        debug!(
            "Applied normalization - shifted {} units to start at x=0",
            min_x
        );
        layer_node_to_combined_idx.clear();
        let mut max_x = 0;
        for node_index in layer_graph.node_indices() {
            let layout_node = layer_graph.node_weight(node_index).unwrap();
            let (x, y) = (layout_node.pos.x, layout_node.pos.y);
            let new_x = x + x_offset;
            let adjusted_position = (new_x, y);

            // Check if a Data node already exists with this domain NodeIndex (role-based deduplication)
            let combined_idx = match &layout_node.role {
                // Copies of a replicated node share a domain index, so only position tells them
                // apart; they fall through to the position-based arm below.
                NodeRole::Data(domain_idx) if !layout_node.is_replica => {
                    if let Some(&existing_idx) = domain_to_combined_idx.get(domain_idx) {
                        // Data node with this domain NodeIndex already exists, reuse it
                        log::debug!(
                            "edge_router: reusing existing Data node for domain NodeIndex({}) -> combined NodeIndex({})",
                            domain_idx.index(),
                            existing_idx.index()
                        );
                        existing_idx
                    } else if let Some(&existing_idx) = position_to_node_idx.get(&adjusted_position)
                    {
                        // Node already exists at this position, reuse it
                        info!("Matched node ID: {}", existing_idx.index());
                        existing_idx
                    } else {
                        // Create new Data node in combined graph
                        let pos = LocalPos::new(adjusted_position.into());
                        let role = layout_node.role.clone();
                        let mut new_layout_node = layout_node.clone();
                        new_layout_node.pos = pos;
                        log::debug!(
                            "edge_router: adding new node with role={:?} at position ({}, {})",
                            role,
                            adjusted_position.0,
                            adjusted_position.1
                        );
                        let new_idx = combined_graph.add_node(new_layout_node);

                        // Store both position and domain mappings for Data nodes
                        position_to_node_idx.insert(adjusted_position, new_idx);
                        domain_to_combined_idx.insert(*domain_idx, new_idx);
                        max_x = max_x.max(new_x);
                        new_idx
                    }
                }
                _ => {
                    // For non-Data nodes (Routing) and replica copies, use position-based
                    // deduplication only
                    if let Some(&existing_idx) = position_to_node_idx.get(&adjusted_position) {
                        // Node already exists at this position, reuse it
                        info!("Matched node ID: {}", existing_idx.index());
                        existing_idx
                    } else {
                        // Create new non-Data node in combined graph
                        let pos = LocalPos::new(adjusted_position.into());
                        let role = layout_node.role.clone();
                        let mut new_layout_node = layout_node.clone();
                        new_layout_node.pos = pos;
                        log::debug!(
                            "edge_router: adding new node with role={:?} at position ({}, {})",
                            role,
                            adjusted_position.0,
                            adjusted_position.1
                        );
                        let new_idx = combined_graph.add_node(new_layout_node);
                        position_to_node_idx.insert(adjusted_position, new_idx);
                        max_x = max_x.max(new_x);
                        new_idx
                    }
                }
            };

            // Store the mapping from layer node index to combined graph node index
            layer_node_to_combined_idx.insert(node_index, combined_idx);
        }

        // Add edges from the layer graph to the combined graph
        for edge_index in layer_graph.edge_indices() {
            if let Some((source_idx, target_idx)) = layer_graph.edge_endpoints(edge_index)
                && let Some(edge_data) = layer_graph.edge_weight(edge_index)
            {
                // Map the source and target to their combined graph node indices
                let combined_source_idx = *layer_node_to_combined_idx.get(&source_idx).unwrap();
                let combined_target_idx = *layer_node_to_combined_idx.get(&target_idx).unwrap();

                // Two distinct nodes in this layer's local graph can collapse onto the
                // same combined-graph node when their adjusted positions coincide,
                // which would turn a real edge into a self-loop. Skip it rather than
                // add one.
                //
                // Check if edge already exists (it shouldn't due to position deduplication, but let's be safe)
                if combined_source_idx == combined_target_idx {
                    continue;
                }
                let existing = combined_graph
                    .find_edge(combined_source_idx, combined_target_idx)
                    .or_else(|| combined_graph.find_edge(combined_target_idx, combined_source_idx));
                if let Some(existing) = existing {
                    extend_with_parallel_edges(
                        &mut combined_graph[existing].bundle,
                        &edge_data.bundle,
                    );
                } else {
                    let layout_edge = LayoutEdge {
                        bundle: edge_data.bundle.clone(),
                        in_layer_side: None,
                    };
                    combined_graph.add_edge(combined_source_idx, combined_target_idx, layout_edge);
                }
            }
        }

        // After merging, find the new rightmost x-coordinate in combined graph
        let combined_max_x = combined_graph
            .node_weights()
            .map(|node| node.pos.x)
            .max()
            .unwrap_or(0);

        // Make sure the next iteration has their left nodes start on the same spot:
        x_offset = combined_max_x;
    }

    // Every pair was skipped, so there is nothing routed to replace the graph with.
    if combined_graph.node_count() == 0 {
        return Ok(());
    }

    simplify_graph(&mut combined_graph)?;

    // Copy the combined graph back to the input graph
    *graph = combined_graph;
    Ok(())
}

/// The layer each domain node sits in. A replicated node appears in several; its first counts.
fn domain_layers(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
) -> HashMap<NodeIndex, i64> {
    let mut layers: HashMap<NodeIndex, i64> = HashMap::new();
    for node in graph.node_weights() {
        if let NodeRole::Data(domain_idx) = node.role {
            let layer = layers.entry(domain_idx).or_insert(node.pos.x);
            *layer = (*layer).min(node.pos.x);
        }
    }
    layers
}

/// Splits a bundle into the domain edges that run from an earlier layer to a later one and those
/// that run back. An edge whose ends are not both placed counts as running forward.
fn split_by_direction(
    bundle: &[PortedEdge<NodeIndex>],
    domain_layers: &HashMap<NodeIndex, i64>,
) -> (BundledLeg, BundledLeg) {
    bundle.iter().partition(|entry| {
        match (
            domain_layers.get(&entry.source),
            domain_layers.get(&entry.target),
        ) {
            (Some(source_layer), Some(target_layer)) => source_layer <= target_layer,
            _ => true,
        }
    })
}

/// An edge between a lateral bend's anchor and the routing node seated beside it.
struct InLayerSource {
    anchor: NodeIndex,
    bend: NodeIndex,
    bundle: BundledLeg,
}

/// The edges that join two nodes of one layer, by layer and with the side they leave from. The
/// routing node is the bend and the other end its anchor.
fn collect_in_layer_edges(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
) -> HashMap<i64, Vec<(NodeSide, InLayerSource)>> {
    let mut by_layer: HashMap<i64, Vec<(NodeSide, InLayerSource)>> = HashMap::new();
    for edge in graph.edge_references() {
        let Some(side) = edge.weight().in_layer_side else {
            continue;
        };
        let (first, second) = (edge.source(), edge.target());
        let is_bend = |index: NodeIndex| matches!(graph[index].role, NodeRole::Routing);
        let (anchor, bend) = if is_bend(first) && !is_bend(second) {
            (second, first)
        } else {
            (first, second)
        };
        by_layer.entry(graph[anchor].pos.x).or_default().push((
            side,
            InLayerSource {
                anchor,
                bend,
                bundle: edge.weight().bundle.clone(),
            },
        ));
    }
    by_layer
}

/// Copy original edge bundles onto their routed paths.
fn make_bundles(
    layer_graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected>,
    original_graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
) -> Result<(), RoutingError> {
    // Find all original (non-routing) nodes in this layer
    let original_nodes: Vec<NodeIndex> = layer_graph
        .node_indices()
        .filter(|&idx| {
            if let Some(node) = layer_graph.node_weight(idx) {
                !matches!(node.role, NodeRole::Routing)
            } else {
                false
            }
        })
        .collect();

    // For each pair of original nodes, check if there's an original edge between them
    for &start_node in &original_nodes {
        for &end_node in &original_nodes {
            if start_node == end_node {
                continue;
            }

            // Get the original node indices to look up edges in the original graph
            let start_original_idx =
                if let Some(start_layout_node) = layer_graph.node_weight(start_node) {
                    match &start_layout_node.role {
                        NodeRole::Data(original_idx) => *original_idx,
                        _ => continue,
                    }
                } else {
                    continue;
                };

            let end_original_idx = if let Some(end_layout_node) = layer_graph.node_weight(end_node)
            {
                match &end_layout_node.role {
                    NodeRole::Data(original_idx) => *original_idx,
                    _ => continue,
                }
            } else {
                continue;
            };

            // Find the corresponding nodes in the original graph using LayoutNode roles
            let mut original_bundle = Vec::new();
            let mut found_edge = false;

            // Search for an edge between the original nodes in the original graph
            for edge_ref in original_graph.edge_references() {
                let source_layout = original_graph.node_weight(edge_ref.source()).unwrap();
                let target_layout = original_graph.node_weight(edge_ref.target()).unwrap();

                // Check if this edge connects our nodes (in either direction) by comparing Data roles
                let source_matches = matches!(&source_layout.role, NodeRole::Data(idx) if *idx == start_original_idx);
                let target_matches =
                    matches!(&target_layout.role, NodeRole::Data(idx) if *idx == end_original_idx);
                let source_matches_end =
                    matches!(&source_layout.role, NodeRole::Data(idx) if *idx == end_original_idx);
                let target_matches_start = matches!(&target_layout.role, NodeRole::Data(idx) if *idx == start_original_idx);

                if (source_matches && target_matches)
                    || (source_matches_end && target_matches_start)
                {
                    original_bundle = edge_ref.weight().bundle.clone();
                    found_edge = true;
                    break;
                }
            }

            if !found_edge {
                continue; // No original edge between these nodes
            };

            // Use BFS to find routing path between start_node and end_node
            let path = find_path_bfs(layer_graph, start_node, end_node);

            if let Some(node_path) = path {
                // Label all edges in the path with the original bundle
                for i in 0..node_path.len() - 1 {
                    let u = node_path[i];
                    let v = node_path[i + 1];

                    if let Some(edge_idx) = layer_graph.find_edge(u, v)
                        && let Some(edge_weight) = layer_graph.edge_weight_mut(edge_idx)
                        && !share_node_pair(&original_bundle, &edge_weight.bundle)
                    {
                        // Add the original bundle to this edge (avoiding duplicates)
                        for &label in &original_bundle {
                            if !edge_weight.bundle.contains(&label) {
                                edge_weight.bundle.push(label);
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Find a path between two nodes in the layer graph.
fn find_path_bfs(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>,
    start: NodeIndex,
    end: NodeIndex,
) -> Option<Vec<NodeIndex>> {
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();
    let mut predecessors = HashMap::new();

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
    use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph};

    use super::*;
    use crate::{
        edge_ports::{EdgePorts, PortedEdge},
        geometry::LocalPos,
        layout::{LayoutEdge, LayoutNode, NodeRole},
    };

    /// A domain edge between two nodes that attaches east to west.
    fn domain_edge(source: NodeIndex, target: NodeIndex) -> PortedEdge<NodeIndex> {
        PortedEdge::new(source, target, EdgePorts::default())
    }

    #[test]
    fn test_linear_graph_increasing_widths() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected>::with_capacity(100, 99);
        let mut node_indices = Vec::new();

        for i in 1..=100 {
            let width = i as u64;
            let node = LayoutNode::data(
                NodeIndex::new(i),
                LocalPos::new_xy((i - 1) as i64, 0),
                (width, 1),
                Some(0),
            );
            node_indices.push(graph.add_node(node));
        }

        for i in 0..node_indices.len() - 1 {
            let source_domain_idx = NodeIndex::new(i + 1);
            let target_domain_idx = NodeIndex::new(i + 2);
            let edge = LayoutEdge::new(domain_edge(source_domain_idx, target_domain_idx));
            graph.add_edge(node_indices[i], node_indices[i + 1], edge);
        }

        make_rectilinear(&mut graph).expect("should route the graph");

        let data_node_count = graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .count();
        assert_eq!(data_node_count, 100);
    }

    /// A wormhole door is a real node from crawl time onward (see
    /// `crawl::build_window_graph`), not synthesized here - `make_rectilinear` must treat it
    /// exactly like any other degree-1 node: route it and leave it as exactly one node, even
    /// when its boundary also participates in another adjacent layer pair.
    #[test]
    fn test_make_rectilinear_preserves_a_real_wormhole_node() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected>::default();

        let d0 = LayoutNode::data(NodeIndex::new(100), LocalPos::new_xy(0, 0), (1, 1), Some(0));
        let d1 = LayoutNode::data(NodeIndex::new(101), LocalPos::new_xy(1, 0), (1, 1), Some(1));
        let d2 = LayoutNode::data(NodeIndex::new(102), LocalPos::new_xy(2, 0), (1, 1), Some(2));

        let n0 = graph.add_node(d0);
        let n1 = graph.add_node(d1);
        let n2 = graph.add_node(d2);

        graph.add_edge(
            n0,
            n1,
            LayoutEdge::new(domain_edge(NodeIndex::new(100), NodeIndex::new(101))),
        );
        graph.add_edge(
            n1,
            n2,
            LayoutEdge::new(domain_edge(NodeIndex::new(101), NodeIndex::new(102))),
        );

        let external_target = NodeIndex::new(999);
        // Adjacent to its boundary's own column (x=1), on a distinct row from `n2` (also at
        // x=2) - a real Sugiyama layering would never place a wormhole node's only edge more
        // than one rank away from its boundary without inserting dummy vertices to fill the
        // gap, so this mirrors what `make_rectilinear` actually receives in production.
        let wormhole = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(external_target),
            LocalPos::new_xy(2, 1),
            (1, 1),
            Some(2),
        ));
        graph.add_edge(
            n1,
            wormhole,
            LayoutEdge::new(domain_edge(NodeIndex::new(101), external_target)),
        );

        make_rectilinear(&mut graph).expect("should route the graph");

        let wormhole_count = graph
            .node_weights()
            .filter(
                |node| matches!(node.role, NodeRole::Wormhole(target) if target == external_target),
            )
            .count();
        assert_eq!(
            wormhole_count, 1,
            "a real wormhole node must survive routing as exactly one node"
        );
    }

    /// A wormhole door collapsing several off-window neighbors (see
    /// `crawl::neighborhood`'s wormhole-door collapsing) carries every one of them on its
    /// edge's bundle from crawl time onward - `make_rectilinear` must not lose any of them.
    #[test]
    fn test_make_rectilinear_keeps_a_wormhole_edges_full_bundle() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected>::default();

        let d0 = LayoutNode::data(NodeIndex::new(100), LocalPos::new_xy(0, 0), (1, 1), Some(0));
        let d1 = LayoutNode::data(NodeIndex::new(101), LocalPos::new_xy(1, 0), (1, 1), Some(1));
        let d2 = LayoutNode::data(NodeIndex::new(102), LocalPos::new_xy(2, 0), (1, 1), Some(2));
        let n0 = graph.add_node(d0);
        let n1 = graph.add_node(d1);
        let n2 = graph.add_node(d2);
        graph.add_edge(
            n0,
            n1,
            LayoutEdge::new(domain_edge(NodeIndex::new(100), NodeIndex::new(101))),
        );
        graph.add_edge(
            n1,
            n2,
            LayoutEdge::new(domain_edge(NodeIndex::new(101), NodeIndex::new(102))),
        );

        let boundary = NodeIndex::new(101);
        let chosen_target = NodeIndex::new(201);
        let all_collapsed = [
            NodeIndex::new(201),
            NodeIndex::new(202),
            NodeIndex::new(203),
        ];
        let bundle: Vec<PortedEdge<NodeIndex>> = all_collapsed
            .iter()
            .map(|&target| domain_edge(boundary, target))
            .collect();
        let wormhole = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(chosen_target),
            LocalPos::new_xy(2, 1),
            (1, 1),
            Some(2),
        ));
        graph.add_edge(
            n1,
            wormhole,
            LayoutEdge {
                bundle: bundle.clone(),
                in_layer_side: None,
            },
        );

        make_rectilinear(&mut graph).expect("should route the graph");

        let stub_index = graph
            .node_indices()
            .find(|&index| {
                matches!(graph[index].role, NodeRole::Wormhole(target) if target == chosen_target)
            })
            .expect("should retain the wormhole node");
        let edge_index = graph
            .edges(stub_index)
            .next()
            .expect("should give a wormhole exactly one neighbor")
            .id();
        let result_bundle = &graph[edge_index].bundle;

        for pair in &bundle {
            assert!(
                result_bundle.contains(pair),
                "bundle {result_bundle:?} should contain every collapsed domain edge, missing {pair:?}"
            );
        }
    }

    mod in_layer_edges {
        use petgraph::algo::has_path_connecting;

        use super::*;

        type TestGraph = StableGraph<LayoutNode, LayoutEdge, Undirected>;

        fn data(graph: &mut TestGraph, domain: usize, x: i64, y: i64) -> NodeIndex {
            graph.add_node(LayoutNode::data(
                NodeIndex::new(domain),
                LocalPos::new_xy(x, y),
                (1, 1),
                Some(x as i32),
            ))
        }

        fn bend(graph: &mut TestGraph, x: i64, y: i64) -> NodeIndex {
            graph.add_node(LayoutNode::new(
                NodeRole::Routing,
                LocalPos::new_xy(x, y),
                (1, 1),
                Some(x as i32),
            ))
        }

        fn join(graph: &mut TestGraph, anchor: NodeIndex, bend: NodeIndex, side: NodeSide) {
            let mut edge = LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2)));
            edge.in_layer_side = Some(side);
            graph.add_edge(anchor, bend, edge);
        }

        fn data_node(graph: &TestGraph, domain: usize) -> NodeIndex {
            graph
                .node_indices()
                .find(|&index| graph[index].role == NodeRole::Data(NodeIndex::new(domain)))
                .expect("should keep the data node")
        }

        #[test]
        fn test_west_bend_on_the_first_layer_is_routed_in_front_of_it() {
            let mut graph = TestGraph::default();
            let anchor = data(&mut graph, 1, 0, 1);
            let bend_node = bend(&mut graph, 0, 0);
            let target = data(&mut graph, 2, 1, 0);
            join(&mut graph, anchor, bend_node, NodeSide::West);
            graph.add_edge(
                bend_node,
                target,
                LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2))),
            );

            make_rectilinear(&mut graph).expect("should route the graph");

            let anchor = data_node(&graph, 1);
            let target = data_node(&graph, 2);
            assert!(has_path_connecting(&graph, anchor, target, None));
            let lane_x = graph
                .node_weights()
                .filter(|node| matches!(node.role, NodeRole::Routing))
                .map(|node| node.pos.x)
                .min()
                .expect("should have routing nodes");
            assert!(lane_x < graph[anchor].pos.x);
        }

        #[test]
        fn test_west_bend_lane_meets_its_anchor_on_the_anchors_row() {
            // Rows that start above zero: the lane must still land on the anchor's own row, and
            // every edge of it must carry its domain edge.
            let mut graph = TestGraph::default();
            let anchor = data(&mut graph, 1, 0, 3);
            let bend_node = bend(&mut graph, 0, 5);
            let target = data(&mut graph, 2, 1, 5);
            join(&mut graph, anchor, bend_node, NodeSide::West);
            graph.add_edge(
                bend_node,
                target,
                LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2))),
            );

            make_rectilinear(&mut graph).expect("should route the graph");

            let anchor = data_node(&graph, 1);
            let anchor_row = graph[anchor].pos.y;
            let beside_anchor = graph.neighbors(anchor).next().expect("should have a lane");
            assert_eq!(graph[beside_anchor].pos.y, anchor_row);
            assert!(graph.edge_weights().all(|edge| !edge.bundle.is_empty()));
        }

        #[test]
        fn test_east_bend_on_the_last_layer_is_routed_behind_it() {
            let mut graph = TestGraph::default();
            let source = data(&mut graph, 1, 0, 0);
            let bend_node = bend(&mut graph, 1, 0);
            let anchor = data(&mut graph, 2, 1, 1);
            join(&mut graph, anchor, bend_node, NodeSide::East);
            graph.add_edge(
                source,
                bend_node,
                LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2))),
            );

            make_rectilinear(&mut graph).expect("should route the graph");

            let source = data_node(&graph, 1);
            let anchor = data_node(&graph, 2);
            assert!(has_path_connecting(&graph, source, anchor, None));
            let lane_x = graph
                .node_weights()
                .filter(|node| matches!(node.role, NodeRole::Routing))
                .map(|node| node.pos.x)
                .max()
                .expect("should have routing nodes");
            assert!(lane_x > graph[anchor].pos.x);
        }

        #[test]
        fn test_bend_joins_the_net_of_its_anchor() {
            let mut graph = TestGraph::default();
            let source = data(&mut graph, 1, 0, 0);
            let anchor = data(&mut graph, 2, 1, 1);
            let bend_node = bend(&mut graph, 1, 0);
            let target = data(&mut graph, 3, 2, 0);
            graph.add_edge(
                source,
                anchor,
                LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2))),
            );
            join(&mut graph, anchor, bend_node, NodeSide::West);
            graph.add_edge(
                bend_node,
                target,
                LayoutEdge::new(domain_edge(NodeIndex::new(2), NodeIndex::new(3))),
            );

            make_rectilinear(&mut graph).expect("should route the graph");

            let anchor = data_node(&graph, 2);
            let target = data_node(&graph, 3);
            assert!(has_path_connecting(&graph, anchor, target, None));
            assert!(has_path_connecting(
                &graph,
                data_node(&graph, 1),
                anchor,
                None
            ));
        }

        #[test]
        fn test_self_edge_bend_is_one_node_reached_from_both_sides() {
            let mut graph = TestGraph::default();
            let source = data(&mut graph, 1, 0, 1);
            let anchor = data(&mut graph, 2, 1, 1);
            let bend_node = bend(&mut graph, 1, 0);
            let target = data(&mut graph, 3, 2, 1);
            graph.add_edge(
                source,
                anchor,
                LayoutEdge::new(domain_edge(NodeIndex::new(1), NodeIndex::new(2))),
            );
            graph.add_edge(
                anchor,
                target,
                LayoutEdge::new(domain_edge(NodeIndex::new(2), NodeIndex::new(3))),
            );
            join(&mut graph, anchor, bend_node, NodeSide::West);
            join(&mut graph, anchor, bend_node, NodeSide::East);

            make_rectilinear(&mut graph).expect("should route the graph");

            // The bend sits between two collinear lane segments, so simplification may merge it
            // away; what must remain is a lane on each side of the node, joined around it.
            let anchor = data_node(&graph, 2);
            let anchor_x = graph[anchor].pos.x;
            let lane_nodes = |west: bool| {
                graph
                    .node_indices()
                    .filter(|&index| {
                        matches!(graph[index].role, NodeRole::Routing)
                            && (graph[index].pos.x < anchor_x) == west
                            && graph[index].pos.x != anchor_x
                    })
                    .count()
            };
            assert!(lane_nodes(true) > 0 && lane_nodes(false) > 0);
            // Each side's lane meets the edge that already arrives on that side at one junction.
            assert!(
                graph
                    .neighbors(anchor)
                    .all(|neighbor| graph.edges(neighbor).count() >= 3)
            );
            assert!(has_path_connecting(
                &graph,
                data_node(&graph, 1),
                data_node(&graph, 3),
                None
            ));
        }
    }
    mod opposite_directions {
        use super::*;

        type TestGraph = StableGraph<LayoutNode, LayoutEdge, Undirected>;

        fn bundles(graph: &TestGraph) -> Vec<Vec<PortedEdge<NodeIndex>>> {
            graph
                .edge_weights()
                .map(|edge| edge.bundle.clone())
                .collect()
        }

        #[test]
        fn test_anti_parallel_edges_between_adjacent_layers_get_a_lane_each() {
            let mut graph = TestGraph::default();
            let first = graph.add_node(LayoutNode::data(
                NodeIndex::new(1),
                LocalPos::new_xy(0, 0),
                (1, 1),
                Some(0),
            ));
            let second = graph.add_node(LayoutNode::data(
                NodeIndex::new(2),
                LocalPos::new_xy(1, 0),
                (1, 1),
                Some(1),
            ));
            let forward = domain_edge(NodeIndex::new(1), NodeIndex::new(2));
            let backward = domain_edge(NodeIndex::new(2), NodeIndex::new(1));
            graph.add_edge(
                first,
                second,
                LayoutEdge {
                    bundle: vec![forward, backward],
                    in_layer_side: None,
                },
            );

            make_rectilinear(&mut graph).expect("should route the graph");

            let bundles = bundles(&graph);
            assert!(
                bundles.contains(&vec![forward]),
                "the forward edge should have a lane of its own, got {bundles:?}"
            );
            assert!(
                bundles.contains(&vec![backward]),
                "the backward edge should have a lane of its own, got {bundles:?}"
            );
        }
    }
    mod hairpins {
        use petgraph::algo::has_path_connecting;

        use super::*;

        type TestGraph = StableGraph<LayoutNode, LayoutEdge, Undirected>;

        fn hairpin(side: NodeSide) -> PortedEdge<NodeIndex> {
            let node = NodeIndex::new(1);
            PortedEdge::new(node, node, EdgePorts::new(side, side))
        }

        fn hairpin_graph(side: NodeSide) -> TestGraph {
            let mut graph = TestGraph::default();
            let node = graph.add_node(LayoutNode::data(
                NodeIndex::new(1),
                LocalPos::new_xy(0, 0),
                (1, 1),
                Some(0),
            ));
            let mut edge = LayoutEdge::new(hairpin(side));
            edge.in_layer_side = Some(side);
            graph.add_edge(node, node, edge);
            graph
        }

        #[test]
        fn test_hairpin_is_a_closed_lane_beside_its_node_on_its_side() {
            for (side, east) in [(NodeSide::East, true), (NodeSide::West, false)] {
                let mut graph = hairpin_graph(side);

                make_rectilinear(&mut graph).expect("should route the graph");

                let node = graph
                    .node_indices()
                    .find(|&index| matches!(graph[index].role, NodeRole::Data(_)))
                    .expect("should keep the node");
                let node_x = graph[node].pos.x;
                assert!(
                    graph
                        .node_indices()
                        .all(|index| has_path_connecting(&graph, node, index, None))
                );
                assert!(
                    graph.edge_count() >= graph.node_count(),
                    "the lane should close into a loop, got {} nodes and {} edges",
                    graph.node_count(),
                    graph.edge_count()
                );
                assert!(
                    graph
                        .node_indices()
                        .filter(|&index| index != node)
                        .all(|index| (graph[index].pos.x > node_x) == east),
                    "the lane should lie on the {side:?} side"
                );
                let label = hairpin(side);
                assert!(
                    graph
                        .edge_weights()
                        .any(|edge| edge.bundle.contains(&label)),
                    "the loop's edges should carry the self edge"
                );
            }
        }
    }
}
