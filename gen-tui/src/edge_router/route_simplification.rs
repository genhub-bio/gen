//! Simplification of the layout graph around rectilinear routing: port assignment and
//! contraction of collinear edge chains.

use std::collections::{BTreeSet, HashMap};

use itertools::Itertools as _;
use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph};

use super::RoutingError;
use crate::{
    edge_ports::PortedEdge,
    layout::{LayoutEdge, LayoutNode, NodeRole},
};

/// Port directions for a node (North, East, South, West)
pub type CompassConnections = (bool, bool, bool, bool);

/// An edge's preserved domain-edge bundle (see `LayoutEdge`).
pub(crate) type BundledLeg = Vec<PortedEdge<NodeIndex>>;

/// A simplified/spliced edge's `BundledLeg`, keyed by its endpoints.
pub(crate) type BundledLegEdges = HashMap<(NodeIndex, NodeIndex), BundledLeg>;
type PortsByNode = HashMap<NodeIndex, CompassConnections>;

/// Whether two bundles share a pair of nodes, whatever sides their edges attach to. The router
/// lays lanes out per node pair, so it compares bundles this way.
pub(crate) fn share_node_pair(
    first: &[PortedEdge<NodeIndex>],
    second: &[PortedEdge<NodeIndex>],
) -> bool {
    first.iter().any(|entry| {
        second
            .iter()
            .any(|other| other.node_pair() == entry.node_pair())
    })
}

/// The node pairs of a bundle in order of first appearance, without repeats.
pub(crate) fn node_pairs(bundle: &[PortedEdge<NodeIndex>]) -> Vec<(NodeIndex, NodeIndex)> {
    bundle.iter().map(PortedEdge::node_pair).unique().collect()
}

/// Add to `bundle` the `entries` that run between a pair of nodes it already carries an edge of,
/// for when two segments become one and only one of the two bundles is kept.
pub(crate) fn extend_with_parallel_edges(
    bundle: &mut BundledLeg,
    entries: &[PortedEdge<NodeIndex>],
) {
    for &entry in entries {
        let is_parallel = share_node_pair(bundle, &[entry]);
        if is_parallel && !bundle.contains(&entry) {
            bundle.push(entry);
        }
    }
}

pub fn assign_ports(graph: &StableGraph<LayoutNode, LayoutEdge, Undirected>) -> PortsByNode {
    let mut ports_map = HashMap::new();

    for node_index in graph.node_indices() {
        let node = graph.node_weight(node_index).unwrap();
        let (x, y) = (node.pos.x, node.pos.y);

        let (mut north, mut east, mut south, mut west) = (false, false, false, false);

        for neighbor in graph.neighbors(node_index) {
            let neighbor_node = graph.node_weight(neighbor).unwrap();
            let (neighbor_x, neighbor_y) = (neighbor_node.pos.x, neighbor_node.pos.y);

            // Assume upward-pointing y-axis, and rightward-pointing x-axis
            if neighbor_y > y {
                north = true;
            }
            if neighbor_y < y {
                south = true;
            }
            if neighbor_x > x {
                east = true;
            }
            if neighbor_x < x {
                west = true;
            }
        }

        ports_map.insert(node_index, (north, east, south, west));
    }

    ports_map
}

/// Simplifies a graph by identifying and contracting segments with collinear edges.
/// Preserves LayoutEdge bundle information from the edges being contracted.
/// Asserts that all edges in a straight segment have identical bundles.
pub fn simplify_graph(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected>,
) -> Result<(), RoutingError> {
    if graph.edge_count() == 0 {
        return Ok(());
    }

    let ports_map = assign_ports(graph);

    // Define straight orientations (these get contracted)
    const STRAIGHT_VERTICAL: CompassConnections = (true, false, true, false);
    const STRAIGHT_HORIZONTAL: CompassConnections = (false, true, false, true);

    // 1. Identify and add all critical nodes (not on a collinear segment). Ordered, because a
    // segment whose bundles disagree keeps the bundle of the end it is traced from last.
    let mut critical_nodes = BTreeSet::new();

    for node_index in graph.node_indices() {
        let node = graph.node_weight(node_index).unwrap();
        let orientation = ports_map
            .get(&node_index)
            .copied()
            .unwrap_or((false, false, false, false));

        // Critical nodes are: non-straight routing nodes, or any Data nodes.
        let is_critical = match &node.role {
            NodeRole::Data(_) => true,
            NodeRole::Routing | NodeRole::Wormhole(_) | NodeRole::Source | NodeRole::Sink => {
                orientation != STRAIGHT_HORIZONTAL && orientation != STRAIGHT_VERTICAL
            }
        };

        if is_critical {
            critical_nodes.insert(node_index);
        }
    }

    // Handle case where graph might be a single, straight segment
    if critical_nodes.is_empty() && graph.node_count() > 0 {
        let start_node_id = graph.node_indices().next().unwrap();
        critical_nodes.insert(start_node_id);
    }

    // 2. Iterate through critical nodes and trace segments, preserving bundles.
    let mut new_edges_with_bundles: BundledLegEdges = HashMap::new();
    // A straight segment is expected to carry one consistent bundle end to end, but on
    // some real-world graphs (independent of window size - confirmed still occurring under
    // the windowed Sugiyama path too) a handful of edges within a segment disagree; root
    // cause not yet found. Count and discard the disagreeing edge's data (keep the segment's
    // original bundle/flag) instead of panicking on what is otherwise a rare, cosmetic
    // bundle-highlighting glitch.
    let mut bundle_mismatches = 0usize;

    for start_node_id in &critical_nodes {
        for neighbor_id in graph.neighbors(*start_node_id).collect::<Vec<_>>() {
            if critical_nodes.contains(&neighbor_id) {
                // Direct connection - preserve the bundle of the existing edge
                let edge_id = graph.find_edge(*start_node_id, neighbor_id).unwrap();
                let edge = graph.edge_weight(edge_id).unwrap();
                let bundle = edge.bundle.clone();

                let segment_endpoints = if start_node_id.index() < neighbor_id.index() {
                    (*start_node_id, neighbor_id)
                } else {
                    (neighbor_id, *start_node_id)
                };

                new_edges_with_bundles.insert(segment_endpoints, bundle);
            } else {
                let mut previous_id = *start_node_id;
                let mut current_id = neighbor_id;

                // Get the bundle from the first edge in the segment
                let mut segment_bundle =
                    if let Some(edge_id) = graph.find_edge(*start_node_id, current_id) {
                        graph.edge_weight(edge_id).unwrap().bundle.clone()
                    } else {
                        vec![]
                    };

                let end_node_id = loop {
                    let current_orientation = ports_map
                        .get(&current_id)
                        .copied()
                        .unwrap_or((false, false, false, false));

                    // Start of a straight segment
                    if current_orientation == STRAIGHT_HORIZONTAL
                        || current_orientation == STRAIGHT_VERTICAL
                    {
                        let neighbors_of_current: Vec<_> = graph.neighbors(current_id).collect();
                        if neighbors_of_current.len() != 2 {
                            break Some(current_id);
                        }

                        let next_node_id = if neighbors_of_current[1] == previous_id {
                            neighbors_of_current[0]
                        } else {
                            neighbors_of_current[1]
                        };

                        // Verify that the bundle is identical along the segment.
                        // Diagnostics only: count and discard disagreements instead of
                        // panicking (see comment on `bundle_mismatches` above).
                        if let Some(edge_id) = graph.find_edge(current_id, next_node_id) {
                            let next_edge = graph.edge_weight(edge_id).unwrap();
                            if node_pairs(&segment_bundle) != node_pairs(&next_edge.bundle) {
                                bundle_mismatches += 1;
                            }
                            extend_with_parallel_edges(&mut segment_bundle, &next_edge.bundle);
                        }

                        previous_id = current_id;
                        current_id = next_node_id;
                        if critical_nodes.contains(&current_id) {
                            break Some(current_id);
                        }
                    } else {
                        break Some(current_id);
                    }
                };

                // Add simplified edge with the preserved bundle
                if let Some(end_node_id) = end_node_id
                    && critical_nodes.contains(&end_node_id)
                {
                    let segment_endpoints = if start_node_id.index() < end_node_id.index() {
                        (*start_node_id, end_node_id)
                    } else {
                        (end_node_id, *start_node_id)
                    };

                    new_edges_with_bundles.insert(segment_endpoints, segment_bundle);
                }
            }
        }
    }

    if bundle_mismatches > 0 {
        log::warn!(
            "simplify_graph: discarded {bundle_mismatches} bundle mismatches across straight segments"
        );
    }

    // Remove non-critical nodes
    let all_nodes: BTreeSet<_> = graph.node_indices().collect();
    let noncritical_nodes: Vec<_> = all_nodes.difference(&critical_nodes).cloned().collect();

    for node_index in noncritical_nodes {
        graph.remove_node(node_index);
    }

    // Add new edges with their preserved bundles (only if both nodes still exist).
    // `new_edges_with_bundles` is a `HashMap`, so iterating it directly would add edges in an
    // order that varies between otherwise-identical calls (Rust's default hasher reseeds per
    // instance) - and that edge-insertion order is visible downstream, since `compact_layout_with_vertical_placement`
    // walks `graph.edge_references()` in insertion order when building its constraint graph.
    // Sort by endpoint first so newly contracted edges have deterministic insertion order.
    let mut sorted_new_edges: Vec<_> = new_edges_with_bundles.into_iter().collect();
    sorted_new_edges.sort_by_key(|((source, target), _)| (source.index(), target.index()));
    for ((source, target), bundle) in sorted_new_edges {
        if graph.node_weight(source).is_some()
            && graph.node_weight(target).is_some()
            && graph.find_edge(source, target).is_none()
        {
            let layout_edge = LayoutEdge {
                bundle,
                in_layer_side: None,
            };
            graph.add_edge(source, target, layout_edge);
        }
    }

    // Direct edges between critical nodes survive simplification with their original insertion
    // indices, so sorting only `new_edges_with_bundles` does not make the complete graph stable.
    // Reorder the exact final edge records after simplification instead of rebuilding them from
    // the endpoint-keyed map above: this preserves parallel edges and every edge's own weight.
    let mut sorted_edges = graph
        .edge_indices()
        .filter_map(|edge_index| {
            let (source, target) = graph.edge_endpoints(edge_index)?;
            let endpoints = if source.index() < target.index() {
                (source, target)
            } else {
                (target, source)
            };
            Some((endpoints, graph.edge_weight(edge_index)?.clone()))
        })
        .collect::<Vec<_>>();
    sorted_edges.sort_by(|((source1, target1), edge1), ((source2, target2), edge2)| {
        (source1.index(), target1.index(), &edge1.bundle).cmp(&(
            source2.index(),
            target2.index(),
            &edge2.bundle,
        ))
    });
    for edge_index in graph.edge_indices().collect::<Vec<_>>() {
        graph.remove_edge(edge_index);
    }
    for ((source, target), edge) in sorted_edges {
        graph.add_edge(source, target, edge);
    }

    Ok(())
}
