//! Positioned, routed and compacted geometry for one assembled neighborhood window.
//!
//! `WindowGeometry` holds the result; `build_window_geometry_with_anchors` is the sizing
//! step between `assembly::assemble_window` and `WindowGeometry::new`. It gives every node of an
//! [`AssembledLayout`] the size the current renderer wants, then hands the graph to
//! `WindowGeometry::new` for coordinates, routing and compaction;
//! `RoutedWindowGraph::from_window_geometry` consumes the result. It also supplies the
//! single-glyph node marker. `WindowScene`, tests and exports call it to get positioned,
//! compacted nodes without going through a full controller.

use std::collections::{BTreeMap, HashMap, HashSet};

use itertools::Itertools;
use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph, visit::EdgeRef};
use serde::Serialize;

use crate::{
    assembly::AssembledLayout,
    cross_coordinates::{
        align_layers, assign_cross_coordinates, is_aligned_data, rotate_aligned_nodes_to_bottom,
    },
    curved_bends::{
        LateralBendNodes, drop_orphaned_routing_nodes, insert_lateral_bend_nodes, tether_self_loops,
    },
    edge_plan::hairpins,
    edge_ports::{NodeSide, PortedEdge},
    edge_router::route_graph::make_rectilinear,
    geometry::{LocalPos, WorldPos},
    lateral_bends::insert_in_layer_bends,
    layout::{LayoutEdge, LayoutNode, NodeRole, VerticalAnchor},
    layout_compaction::{GapPolicy, VerticalPlacement, compact_layout_with_vertical_placement},
    layout_mode::LayoutMode,
};

/// Single-cell glyph a node is drawn as at the lowest zoom level.
pub const NODE_GLYPH: char = '●';

/// Route and compact an assembled neighborhood window into renderable geometry.
///
/// This is the detail-dependent half of the level-of-detail split: `LayoutEngine` assembles
/// the window once into a `StableGraph<LayoutNode, LayoutEdge>` (see
/// [`crate::assembly::assemble_window`]), and this re-sizes every node at the current level of
/// detail, then assigns cross coordinates, routes, and compacts it. Sizing is applied here
/// before coordinate assignment, so the geometry reflects the detail the visual currently
/// holds; the assembled neutral sizes are discarded.
///
/// `size_of` supplies the rendered size for each node role, and `is_visible` says which domain
/// nodes are drawn; the rest become junctions of their edges (see [`WindowGeometry::new`]) and
/// should be given a routing node's size. `is_aligned` marks nodes that pin their layer to
/// y = 0 (see `NodeRenderer::is_aligned`).
#[cfg(test)]
pub(crate) fn build_window_geometry(
    assembled: AssembledLayout,
    gap_policy: &GapPolicy,
    size_of: impl FnMut(&NodeRole) -> (u64, u64),
    is_visible: impl Fn(NodeIndex) -> bool,
    is_aligned: impl Fn(NodeIndex) -> bool,
) -> WindowGeometry {
    build_window_geometry_with_anchors(
        assembled,
        gap_policy,
        LayoutMode::Rectilinear,
        size_of,
        is_visible,
        is_aligned,
        |_| VerticalAnchor::Center,
    )
}

/// Build geometry with a per-node vertical attachment row and a layout mode, shared by layout
/// and rendering.
pub(crate) fn build_window_geometry_with_anchors(
    assembled: AssembledLayout,
    gap_policy: &GapPolicy,
    layout_mode: LayoutMode,
    mut size_of: impl FnMut(&NodeRole) -> (u64, u64),
    is_visible: impl Fn(NodeIndex) -> bool,
    is_aligned: impl Fn(NodeIndex) -> bool,
    vertical_anchor: impl Fn(NodeIndex) -> VerticalAnchor,
) -> WindowGeometry {
    let laid_out_edges = assembled.laid_out_edges();
    let mut graph = assembled.graph;
    let mut junctions = HashSet::new();
    let mut aligned_nodes = HashSet::new();
    for node in graph.node_weights_mut() {
        node.size = size_of(&node.role);
        if let NodeRole::Data(domain_index) = node.role {
            node.vertical_anchor = vertical_anchor(domain_index);
            if !is_visible(domain_index) {
                junctions.insert(domain_index);
            }
            if is_aligned(domain_index) {
                aligned_nodes.insert(domain_index);
            }
        }
    }
    WindowGeometry::new(
        graph,
        gap_policy,
        &junctions,
        &aligned_nodes,
        &laid_out_edges,
        layout_mode,
    )
}

/// Final geometry for one assembled neighborhood window at a specific zoom level.
///
/// The graph is undirected to allow bidirectional edge routing, with final coordinates mapped
/// to its nodes.
#[derive(Clone, Serialize)]
pub(crate) struct WindowGeometry {
    pub graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    pub width: i64,
    pub height: i64,
    /// Each invisible domain node and the routing node it became (see [`Self::new`]).
    pub(crate) junctions: Vec<(NodeIndex, NodeIndex<u32>)>,
    /// The mode the window was routed for.
    #[serde(skip)]
    pub(crate) layout_mode: LayoutMode,
}

/// Dense layers need compact rows even if the routed coordinates spread their alternatives out.
/// Count visible data before routing, so routing nodes and display buffer size do not affect it.
fn vertical_placement_for_window(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    junctions: &HashSet<NodeIndex>,
) -> VerticalPlacement {
    const MAX_BALANCED_LAYER_MEMBERS: usize = 8;
    let mut members_by_layer = HashMap::<i32, usize>::new();
    for node in graph.node_weights() {
        if let NodeRole::Data(domain_index) = node.role
            && !junctions.contains(&domain_index)
            && let Some(layer) = node.layer
        {
            let members = members_by_layer.entry(layer).or_default();
            *members += 1;
            if *members > MAX_BALANCED_LAYER_MEMBERS {
                return VerticalPlacement::Tight;
            }
        }
    }
    VerticalPlacement::Balanced
}

/// Give every data node and dummy a departure in the cell beside its visible border before a
/// curved connection may bend. Layer columns start apart by the widest node in each layer so
/// nodes of different layers do not share a starting x, but each port starts against its own
/// node. Compaction then moves a port outward only as far as it needs to clear a wider node of
/// its layer (see `clear_wider_layer_neighbors`) and keeps it attached to its node.
fn add_curved_side_ports(graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>) {
    let mut layer_widths = BTreeMap::<i64, (i64, i64)>::new();
    for node in graph.node_weights() {
        let extents = layer_widths.entry(node.pos.x).or_insert((0, 0));
        if matches!(node.role, NodeRole::Data(_) | NodeRole::Routing) {
            let halves = crate::layout_compaction::halves(node.size.0 as i64);
            extents.0 = extents.0.max(halves.lo);
            extents.1 = extents.1.max(halves.hi + 1);
        }
    }
    if layer_widths.is_empty() {
        return;
    }

    // Distinct starting columns are essential: curved compaction moves every node that
    // starts at the same x as one rigid group.
    let mut columns = HashMap::new();
    let mut previous_right = None;
    for (&original_x, &(left, right)) in &layer_widths {
        let center = previous_right.map_or(0, |end| end + left + 1);
        columns.insert(original_x, center);
        previous_right = Some(center + right);
    }
    for node in graph.node_weights_mut() {
        node.pos.x = columns[&node.pos.x];
    }

    // Port creation runs before any port exists, so every routing node here is a dummy.
    let side_ported_nodes: Vec<_> = graph
        .node_indices()
        .filter(|&index| matches!(graph[index].role, NodeRole::Data(_) | NodeRole::Routing))
        .collect();
    let mut ports = HashMap::new();
    for index in side_ported_nodes {
        let node = &graph[index];
        let (x, y, layer) = (node.pos.x, node.pos.y, node.layer);
        let halves = crate::layout_compaction::halves(node.size.0 as i64);
        let (left, right) = (halves.lo, halves.hi + 1);
        let mut left_node = LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(x - left, y),
            (1, 1),
            layer,
        );
        left_node.side_port_offset = -left;
        left_node.side_port_anchor = Some(index);
        let left_port = graph.add_node(left_node);
        let mut right_node = LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(x + right, y),
            (1, 1),
            layer,
        );
        right_node.side_port_offset = right;
        right_node.side_port_anchor = Some(index);
        let right_port = graph.add_node(right_node);
        ports.insert(index, (left_port, right_port));
    }

    let edges: Vec<_> = graph
        .edge_indices()
        .filter_map(|edge| {
            let (source, target) = graph.edge_endpoints(edge)?;
            Some((edge, source, target, graph[edge].clone()))
        })
        .collect();
    for (edge, source, target, bundle) in edges {
        let source_port = ports.get(&source).and_then(|&(left, right)| {
            (graph[source].pos.x < graph[target].pos.x)
                .then_some(right)
                .or_else(|| (graph[source].pos.x > graph[target].pos.x).then_some(left))
        });
        let target_port = ports.get(&target).and_then(|&(left, right)| {
            (graph[target].pos.x < graph[source].pos.x)
                .then_some(right)
                .or_else(|| (graph[target].pos.x > graph[source].pos.x).then_some(left))
        });
        if source_port.is_none() && target_port.is_none() {
            continue;
        }
        graph.remove_edge(edge);
        graph.add_edge(
            source_port.unwrap_or(source),
            target_port.unwrap_or(target),
            bundle.clone(),
        );
        if let Some(port) = source_port {
            graph.add_edge(source, port, bundle.clone());
        }
        if let Some(port) = target_port {
            graph.add_edge(port, target, bundle);
        }
    }
}

/// Keep the curved hairpins of a data node as one self-edge on it that carries each of them.
fn add_hairpin_edges(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    hairpins: &[PortedEdge<NodeIndex>],
) {
    let anchors: Vec<_> = graph
        .node_indices()
        .filter_map(|anchor| {
            let NodeRole::Data(domain_index) = graph[anchor].role else {
                return None;
            };
            let bundle: Vec<_> = hairpins
                .iter()
                .filter(|hairpin| hairpin.source == domain_index)
                .copied()
                .collect();
            (!bundle.is_empty()).then_some((anchor, bundle))
        })
        .collect();
    for (anchor, bundle) in anchors {
        let leaves = |side| bundle.iter().any(|hairpin| hairpin.ports.source == side);
        graph[anchor].hairpin_west = leaves(NodeSide::West);
        graph[anchor].hairpin_east = leaves(NodeSide::East);
        graph.add_edge(
            anchor,
            anchor,
            LayoutEdge {
                bundle,
                in_layer_side: None,
            },
        );
    }
}

/// Shorten only a closed self-link route: a node whose self edge leaves one side and returns on
/// the other through one exclusive routing node, carried by an in-layer edge for each side. The
/// two loops turn around close to the node and a straight span joins them, so the routing node
/// and its side ports go. Each loop then ends at the routing node that the other loop turns around
/// toward, which keeps the span level with both. The domain index identifies a complete graph
/// vertex, not a sequence node ID shared by distinct slices. Other routing nodes keep their
/// compaction coordinates.
fn shorten_self_link_detours(graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>) {
    let anchors: Vec<_> = graph
        .node_indices()
        .filter(|&index| matches!(graph[index].role, NodeRole::Data(_)))
        .collect();
    for anchor in anchors {
        let NodeRole::Data(domain_index) = graph[anchor].role else {
            continue;
        };
        let self_edge = |edge: &LayoutEdge| {
            !edge.bundle.is_empty()
                && edge
                    .bundle
                    .iter()
                    .all(|entry| entry.node_pair() == (domain_index, domain_index))
        };
        let self_loops: Vec<_> = graph
            .edges(anchor)
            .filter(|edge| self_edge(edge.weight()))
            .map(|edge| {
                let other = if edge.source() == anchor {
                    edge.target()
                } else {
                    edge.source()
                };
                let weight = edge.weight().clone();
                (other, weight.in_layer_side, weight.bundle)
            })
            .collect();
        let [
            (first, Some(first_side), first_bundle),
            (second, Some(second_side), second_bundle),
        ] = self_loops.as_slice()
        else {
            continue;
        };
        if first != second || first_side == second_side || *first == anchor {
            continue;
        }
        let middle = *first;
        if graph[middle].role != NodeRole::Routing
            || graph.neighbors(middle).collect::<HashSet<_>>() != HashSet::from([anchor])
            || graph.edges(middle).count() != 2
            || graph.edges(middle).any(|edge| !self_edge(edge.weight()))
        {
            continue;
        }
        let ports: Vec<_> = graph
            .node_indices()
            .filter(|&index| graph[index].side_port_anchor == Some(middle))
            .collect();
        if ports
            .iter()
            .any(|&index| graph.edges(index).next().is_some())
        {
            continue;
        }

        let anchor_position = graph[anchor].pos;
        let side = if graph[middle].pos.y < anchor_position.y {
            -1
        } else {
            1
        };
        let clearance = graph[anchor].size.1.div_ceil(2) as i64 + 2;
        let reach = graph[anchor].size.0.div_ceil(2) as i64 + 6;
        let origin = WorldPos::ZERO;
        let rects = [anchor, middle].map(|index| graph[index].rect(origin));
        let near = |outer_x: i64| {
            LocalPos::new_xy(
                anchor_position.x + (outer_x - anchor_position.x).clamp(-reach, reach),
                anchor_position.y + side * clearance,
            )
        };
        let west_position = near(rects[0].left().min(rects[1].left()) - 1);
        let east_position = near(rects[0].right().max(rects[1].right()) + 1);
        let layer = graph[anchor].layer;
        let turnaround = |position| LayoutNode::new(NodeRole::Routing, position, (1, 1), layer);
        let collides = [west_position, east_position].iter().any(|&position| {
            let moved = turnaround(position);
            graph.node_indices().any(|other| {
                other != middle
                    && !ports.contains(&other)
                    && moved
                        .rect(WorldPos::ZERO)
                        .intersects(&graph[other].rect(WorldPos::ZERO))
            })
        });
        if collides {
            continue;
        }

        for port in ports {
            graph.remove_node(port);
        }
        graph.remove_node(middle);
        let west_turnaround = graph.add_node(turnaround(west_position));
        let east_turnaround = graph.add_node(turnaround(east_position));
        // The west loop turns around toward the east turnaround and the east loop toward the west
        // one, so each in-layer edge names the node its loop returns to.
        for (returning, side) in [
            (east_turnaround, NodeSide::West),
            (west_turnaround, NodeSide::East),
        ] {
            let bundle = if side == *first_side {
                first_bundle.clone()
            } else {
                second_bundle.clone()
            };
            graph.add_edge(
                anchor,
                returning,
                LayoutEdge {
                    bundle,
                    in_layer_side: Some(side),
                },
            );
        }
        graph.add_edge(
            west_turnaround,
            east_turnaround,
            LayoutEdge {
                bundle: first_bundle
                    .iter()
                    .chain(second_bundle)
                    .unique()
                    .copied()
                    .collect(),
                in_layer_side: None,
            },
        );
    }
}

/// Side ports are created in pairs before it is known which edges will use them. Drop ports with no
/// incident edge after compaction so the final geometry and DOT export contain only real routes.
fn prune_unused_side_ports(graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>) {
    let unused: Vec<_> = graph
        .node_indices()
        .filter(|&index| {
            graph[index].side_port_anchor.is_some() && graph.edges(index).next().is_none()
        })
        .collect();
    for index in unused {
        graph.remove_node(index);
    }
}

impl WindowGeometry {
    /// Route and compact an assembled window whose nodes already have their rendered sizes.
    ///
    /// The Data nodes for `junctions` (domain nodes the renderer doesn't draw) are laid out and
    /// routed like any other node, so every edge still meets at them and keeps its domain-edge
    /// bundle, then become routing nodes before compaction: they are drawn as the junction of
    /// their edges and are never placed as selectable nodes.
    ///
    /// `aligned_nodes` names the domain nodes aligned before routing (see
    /// [`crate::cross_coordinates::align_layers`]). The first surviving aligned node is
    /// returned to y = 0 after compaction; other nodes may drift if routing breaks the line.
    ///
    /// `domain_edges` tell a curved layout which edge ends attach on the side their edge does not
    /// leave toward and need a loop beside their node.
    ///
    /// With a curved `layout_mode` the router is skipped: every layer-to-layer segment, dummy
    /// chains and loop edges included, stays a straight edge, and compaction keeps layers in
    /// columns far enough apart for those edges to slope gently.
    pub fn new(
        mut layout_graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
        gap_policy: &GapPolicy,
        junctions: &HashSet<NodeIndex>,
        aligned_nodes: &HashSet<NodeIndex>,
        domain_edges: &[PortedEdge<NodeIndex>],
        layout_mode: LayoutMode,
    ) -> Self {
        let vertical_placement = vertical_placement_for_window(&layout_graph, junctions);
        // Assembly places rows at their size-independent within-layer ordinals. The edge router
        // reacts only to y, so assign real-size-aware cross coordinates before routing. This pass
        // only needs a small structural gap, not the caller's actual zoom target: compaction below
        // is the sole place the six gaps of the `GapPolicy` are enforced.
        drop_orphaned_routing_nodes(&mut layout_graph);
        rotate_aligned_nodes_to_bottom(&mut layout_graph, aligned_nodes);
        // The ends that need a loop get a routing node beside their node, joined to it by an
        // in-layer edge that records the side of the end. A rectilinear layout has the edge router
        // route it as a lane on that side; a curved one keeps it as it is and draws the loop.
        let lateral_bend_nodes = if layout_mode.is_curved() {
            insert_lateral_bend_nodes(&mut layout_graph, domain_edges)
        } else {
            insert_in_layer_bends(&mut layout_graph, domain_edges);
            LateralBendNodes::default()
        };
        assign_cross_coordinates(&mut layout_graph, 1);
        align_layers(&mut layout_graph, aligned_nodes);
        tether_self_loops(&mut layout_graph, &lateral_bend_nodes);

        if layout_mode.is_curved() {
            add_curved_side_ports(&mut layout_graph);
        }
        // A curved layout turns a hairpin into an arc beside its node. The layered layout cannot
        // carry a loop on one node, so the loop joins the node's side port to itself once the
        // ports exist, which lets compaction, drawing and highlighting treat it as an edge.
        if layout_mode.is_curved() {
            add_hairpin_edges(&mut layout_graph, &hairpins(domain_edges));
        }

        if !layout_mode.is_curved()
            && let Err(error) = make_rectilinear(&mut layout_graph)
        {
            log::warn!("Edge routing failed: {:?}", error);
        }

        // The router replaces layout-node indices, so identify the first aligned domain node
        // after routing. A final translation restores its absolute row without bending edges.
        let first_aligned_node = layout_graph
            .node_indices()
            .filter(|&node_index| is_aligned_data(&layout_graph, node_index, aligned_nodes))
            .min_by_key(|&node_index| (layout_graph[node_index].pos.x, node_index.index()));

        // Routing has already merged straight runs and labelled every segment, so a junction
        // swapped only now keeps both the edges into it and the edges out of it.
        let mut junction_nodes = Vec::new();
        for layout_index in layout_graph.node_indices().collect::<Vec<_>>() {
            let node = &mut layout_graph[layout_index];
            if let NodeRole::Data(domain_index) = node.role
                && junctions.contains(&domain_index)
            {
                node.role = NodeRole::Routing;
                node.layer = None;
                junction_nodes.push((domain_index, layout_index));
            }
        }

        // Facing ports may touch, leaving two cells between visible data boxes. Wider
        // data-to-data gaps follow the active zoom policy. Routing lanes and data nodes sit on
        // adjacent rows whatever the policy keeps from the incoming gaps: antiparallel edges
        // already run half a row apart, so extra rows between other lanes would only make the
        // spacing look uneven.
        let curved_gap_policy = GapPolicy {
            data_routing_x: |_| 0,
            routing_routing_x: |_| 0,
            data_routing_y: |_| 0,
            routing_routing_y: |_| 0,
            ..*gap_policy
        };
        let gap_policy = if layout_mode.is_curved() {
            &curved_gap_policy
        } else {
            gap_policy
        };
        compact_layout_with_vertical_placement(
            &mut layout_graph,
            gap_policy,
            vertical_placement,
            first_aligned_node,
            layout_mode,
        );
        if layout_mode.is_curved() {
            shorten_self_link_detours(&mut layout_graph);
            prune_unused_side_ports(&mut layout_graph);
        }
        if let Some(anchor) = first_aligned_node {
            let offset = layout_graph[anchor].pos.y;
            for node in layout_graph.node_weights_mut() {
                node.pos.y -= offset;
            }
        }

        let (min_x, max_x) = layout_graph
            .node_weights()
            .map(|node| node.pos.x)
            .minmax()
            .into_option()
            .unwrap_or((0, 0));
        let (min_y, max_y) = layout_graph
            .node_weights()
            .map(|node| node.pos.y)
            .minmax()
            .into_option()
            .unwrap_or((0, 0));

        Self {
            graph: layout_graph,
            width: max_x - min_x,
            height: max_y - min_y,
            junctions: junction_nodes,
            layout_mode,
        }
    }

    /// The routing node an invisible domain node became, if it is in this window.
    pub(crate) fn junction_node(&self, domain_index: NodeIndex) -> Option<&LayoutNode> {
        self.junctions
            .iter()
            .find(|(junction, _)| *junction == domain_index)
            .and_then(|(_, layout_index)| self.graph.node_weight(*layout_index))
            .filter(|node| matches!(node.role, NodeRole::Routing))
    }

    /// The invisible domain nodes still present in this window as routing nodes.
    pub fn junctions(&self) -> impl Iterator<Item = (NodeIndex, &LayoutNode)> + '_ {
        self.junctions.iter().filter_map(|&(domain_index, _)| {
            self.junction_node(domain_index)
                .map(|node| (domain_index, node))
        })
    }
}

impl std::fmt::Debug for WindowGeometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug_struct = f.debug_struct("WindowGeometry");

        debug_struct
            .field("width", &self.width)
            .field("height", &self.height)
            .field("node_count", &self.graph.node_count())
            .field("edge_count", &self.graph.edge_count());

        // Add positions for all nodes
        let mut positions = Vec::new();
        for node_idx in self.graph.node_indices() {
            if let Some(node) = self.graph.node_weight(node_idx) {
                positions.push((node_idx, node.pos, &node.role));
            }
        }
        debug_struct.field("node_positions", &positions);

        // Add edge bundle information
        let mut edge_bundles = Vec::new();
        for edge_idx in self.graph.edge_indices() {
            if let Some(edge) = self.graph.edge_weight(edge_idx)
                && let Some((source, target)) = self.graph.edge_endpoints(edge_idx)
            {
                edge_bundles.push((source, target, &edge.bundle));
            }
        }
        debug_struct.field("edge_bundles", &edge_bundles);

        debug_struct.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph};

    use super::{
        LayoutEdge, LayoutNode, NodeRole, VerticalPlacement, add_curved_side_ports,
        add_hairpin_edges, prune_unused_side_ports, shorten_self_link_detours,
        vertical_placement_for_window,
    };
    use crate::{
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::LocalPos,
    };

    /// A domain edge between two nodes that attaches east to west.
    fn domain_edge(source: NodeIndex, target: NodeIndex) -> PortedEdge<NodeIndex> {
        PortedEdge::new(source, target, EdgePorts::default())
    }

    #[test]
    fn test_more_than_eight_visible_data_nodes_in_one_layer_select_tight() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let junctions = HashSet::new();
        for index in 0..8 {
            graph.add_node(LayoutNode::data(
                NodeIndex::new(index),
                LocalPos::new_xy(0, index as i64),
                (1, 1),
                Some(0),
            ));
        }
        assert_eq!(
            vertical_placement_for_window(&graph, &junctions),
            VerticalPlacement::Balanced
        );

        let ninth = graph.add_node(LayoutNode::data(
            NodeIndex::new(8),
            LocalPos::new_xy(0, 8),
            (1, 1),
            Some(1),
        ));
        assert_eq!(
            vertical_placement_for_window(&graph, &junctions),
            VerticalPlacement::Balanced
        );
        graph[ninth].layer = Some(0);
        let mut junctions = HashSet::from([NodeIndex::new(8)]);
        assert_eq!(
            vertical_placement_for_window(&graph, &junctions),
            VerticalPlacement::Balanced
        );
        junctions.clear();
        assert_eq!(
            vertical_placement_for_window(&graph, &junctions),
            VerticalPlacement::Tight
        );
    }

    /// A data node and the routing node beside it, joined by the two in-layer edges of a self link
    /// that leaves its west side and returns to its east side.
    fn self_link_graph(
        middle_position: LocalPos,
    ) -> (
        StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
        NodeIndex<u32>,
        NodeIndex<u32>,
    ) {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let domain_index = NodeIndex::new(1);
        let anchor = graph.add_node(LayoutNode::data(
            domain_index,
            LocalPos::new_xy(10, 0),
            (5, 1),
            Some(1),
        ));
        let middle = graph.add_node(LayoutNode::routing(middle_position, (1, 1)));
        let around = domain_edge(domain_index, domain_index);
        for side in [NodeSide::West, NodeSide::East] {
            graph.add_edge(
                anchor,
                middle,
                LayoutEdge {
                    bundle: vec![around],
                    in_layer_side: Some(side),
                },
            );
        }
        (graph, anchor, middle)
    }

    #[test]
    fn test_self_link_detour_stays_near_its_data_node() {
        let (mut graph, anchor, _) = self_link_graph(LocalPos::new_xy(30, 24));

        shorten_self_link_detours(&mut graph);

        assert_eq!(graph[anchor].pos.y, 0);
        assert!(
            graph
                .node_weights()
                .all(|node| node.pos != LocalPos::new_xy(30, 24)),
            "the routing node should be gone"
        );
        let mut turnarounds: Vec<_> = graph
            .node_indices()
            .filter(|&index| index != anchor)
            .collect();
        turnarounds.sort_by_key(|&index| graph[index].pos.x);
        let [west, east] = turnarounds[..] else {
            panic!("should leave one turnaround on each side");
        };
        for index in [west, east] {
            assert_eq!(
                graph[index].pos.y, 3,
                "the self-link should stay near its anchor"
            );
        }
        assert_eq!(graph[west].pos.x, 7);
        assert_eq!(graph[east].pos.x, 19);
        assert!(graph.find_edge(west, east).is_some());
    }

    #[test]
    fn test_shortened_self_link_loops_return_to_the_opposite_turnaround() {
        let (mut graph, anchor, _) = self_link_graph(LocalPos::new_xy(30, 24));

        shorten_self_link_detours(&mut graph);

        let mut loops: Vec<_> = graph
            .edge_indices()
            .filter_map(|edge| {
                let side = graph[edge].in_layer_side?;
                let (first, second) = graph.edge_endpoints(edge)?;
                let returning = if first == anchor { second } else { first };
                Some((side, graph[returning].pos.x))
            })
            .collect();
        loops.sort_by_key(|&(_, x)| x);
        assert_eq!(loops, [(NodeSide::East, 7), (NodeSide::West, 19)]);
    }

    #[test]
    fn test_bridge_routing_node_keeps_its_compacted_position() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let first_domain = NodeIndex::new(1);
        let second_domain = NodeIndex::new(2);
        let first = graph.add_node(LayoutNode::data(
            first_domain,
            LocalPos::new_xy(0, 0),
            (5, 1),
            Some(0),
        ));
        let second = graph.add_node(LayoutNode::data(
            second_domain,
            LocalPos::new_xy(20, 0),
            (5, 1),
            Some(2),
        ));
        let bridge = graph.add_node(LayoutNode::routing(LocalPos::new_xy(10, 22), (1, 1)));
        graph.add_edge(
            first,
            bridge,
            LayoutEdge::new(domain_edge(first_domain, second_domain)),
        );
        graph.add_edge(
            bridge,
            second,
            LayoutEdge::new(domain_edge(first_domain, second_domain)),
        );

        shorten_self_link_detours(&mut graph);

        assert_eq!(graph[bridge].pos, LocalPos::new_xy(10, 22));
        assert_eq!(graph.edge_count(), 2);
    }

    #[test]
    fn test_self_link_with_shared_bridge_keeps_the_bridge_and_its_loops() {
        let (mut graph, anchor, middle) = self_link_graph(LocalPos::new_xy(10, 24));
        let other_domain = NodeIndex::new(2);
        let other = graph.add_node(LayoutNode::data(
            other_domain,
            LocalPos::new_xy(30, 0),
            (5, 1),
            Some(3),
        ));
        graph.add_edge(
            middle,
            other,
            LayoutEdge::new(domain_edge(NodeIndex::new(1), other_domain)),
        );

        shorten_self_link_detours(&mut graph);

        assert_eq!(graph[middle].pos, LocalPos::new_xy(10, 24));
        assert_eq!(graph.edges(anchor).count(), 2);
        assert_eq!(graph.edge_count(), 3);
    }

    #[test]
    fn test_unused_side_ports_do_not_leave_disconnected_routing_nodes() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let first_domain = NodeIndex::new(1);
        let second_domain = NodeIndex::new(2);
        let first = graph.add_node(LayoutNode::data(
            first_domain,
            LocalPos::new_xy(0, 0),
            (5, 1),
            Some(0),
        ));
        let second = graph.add_node(LayoutNode::data(
            second_domain,
            LocalPos::new_xy(2, 0),
            (5, 1),
            Some(2),
        ));
        let bend = graph.add_node(LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(0, 3),
            (1, 1),
            Some(0),
        ));
        graph.add_edge(
            first,
            bend,
            LayoutEdge {
                bundle: vec![domain_edge(first_domain, first_domain)],
                in_layer_side: Some(NodeSide::West),
            },
        );
        graph.add_edge(
            first,
            second,
            LayoutEdge::new(domain_edge(first_domain, second_domain)),
        );

        add_curved_side_ports(&mut graph);
        let bend_position = graph[bend].pos;
        assert!(graph.find_edge(first, bend).is_some());
        prune_unused_side_ports(&mut graph);

        assert_eq!(graph[bend].pos, bend_position);
        assert!(graph.find_edge(first, bend).is_some());
        assert!(graph.node_indices().all(|index| {
            graph[index].side_port_anchor.is_none() || graph.edges(index).next().is_some()
        }));
    }

    #[test]
    fn test_curved_hairpins_are_self_edges_on_the_data_node() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let domain_index = NodeIndex::new(0);
        let anchor = graph.add_node(LayoutNode::data(
            domain_index,
            LocalPos::new_xy(0, 0),
            (5, 1),
            Some(0),
        ));
        add_curved_side_ports(&mut graph);
        let hairpins = [NodeSide::West, NodeSide::East]
            .map(|side| PortedEdge::new(domain_index, domain_index, EdgePorts::new(side, side)));
        add_hairpin_edges(&mut graph, &hairpins);
        prune_unused_side_ports(&mut graph);

        assert!(graph.find_edge(anchor, anchor).is_some());
        assert!(graph[anchor].hairpin_west && graph[anchor].hairpin_east);
        assert!(graph.node_indices().all(|index| {
            graph[index].side_port_anchor.is_none() || graph.edges(index).next().is_some()
        }));
        assert_eq!(graph.node_count(), 1);
    }

    mod build_window_geometry {
        use super::super::*;
        use crate::{
            assembly::assemble_window,
            crawl::{EagerSource, GraphCursor, WindowOptions, build_window_graph, neighborhood},
            layout::NodeRole,
            testing::mocks::{MockDomainGraph, TestGraphs},
        };

        /// Crawl the whole graph from its first node and assemble it into one window graph.
        fn assembled_window(graph: &MockDomainGraph) -> AssembledLayout {
            let anchor = graph
                .node_indices()
                .next()
                .expect("should have graph nodes");
            let mut graph = graph.clone();
            let subgraph = neighborhood(
                anchor,
                graph.node_count(),
                &mut GraphCursor::new(&mut graph, &mut EagerSource),
                &|_| false,
            )
            .expect("should find the anchor in the graph");
            let window = build_window_graph(&subgraph, &graph, &WindowOptions::default())
                .expect("should build the window")
                .window;
            assemble_window(&window).expect("should assemble the window")
        }

        /// Size every data node 5x3 and every other node 1x1, standing in for a domain
        /// visual at a fixed level of detail.
        fn size_of(role: &NodeRole) -> (u64, u64) {
            match role {
                NodeRole::Data(_) => (5, 3),
                _ => (1, 1),
            }
        }

        #[test]
        fn test_top_anchors_survive_routing_and_compaction() {
            let graph = TestGraphs::domain_extended_diamond();
            let geometry = build_window_geometry_with_anchors(
                assembled_window(&graph),
                &GapPolicy::default(),
                LayoutMode::Rectilinear,
                |role| match role {
                    NodeRole::Data(index) => (5, 2 + index.index() as u64 % 5),
                    _ => (1, 1),
                },
                |_| true,
                |_| false,
                |_| VerticalAnchor::Top,
            );
            for index in geometry.graph.node_indices() {
                let node = &geometry.graph[index];
                if matches!(node.role, NodeRole::Data(_)) {
                    let rect = node.rect(WorldPos::ZERO);
                    assert_eq!(node.vertical_anchor, VerticalAnchor::Top);
                    assert_eq!(rect.max.y, node.pos.y);
                    assert_eq!(rect.max.y - rect.min.y + 1, node.size.1 as i64);
                    for neighbor in geometry.graph.neighbors(index) {
                        assert_eq!(
                            geometry.graph[neighbor].pos.y, rect.max.y,
                            "edges must attach horizontally on the top row"
                        );
                    }
                }
            }
        }

        #[test]
        fn test_window_geometry_keeps_data_nodes() {
            let graph = TestGraphs::domain_extended_diamond();
            let assembled = assembled_window(&graph);
            let expected_data = assembled
                .graph
                .node_weights()
                .filter(|node| matches!(node.role, NodeRole::Data(_)))
                .count();
            assert!(expected_data > 0);

            let geometry = build_window_geometry(
                assembled,
                &GapPolicy::default(),
                size_of,
                |_| true,
                |_| false,
            );

            let data_nodes = geometry
                .graph
                .node_weights()
                .filter(|node| matches!(node.role, NodeRole::Data(_)))
                .count();
            assert_eq!(
                data_nodes, expected_data,
                "routing and compaction must preserve every data node"
            );
        }

        #[test]
        fn test_window_geometry_applies_current_detail_sizes() {
            let graph = TestGraphs::domain_extended_diamond();
            let assembled = assembled_window(&graph);

            let geometry = build_window_geometry(
                assembled,
                &GapPolicy::default(),
                size_of,
                |_| true,
                |_| false,
            );

            for node in geometry.graph.node_weights() {
                if matches!(node.role, NodeRole::Data(_)) {
                    assert_eq!(
                        node.size,
                        (5, 3),
                        "data nodes must be re-sized from the renderer's sizes, not the \
                         assembled provisional size"
                    );
                }
            }
        }
    }
}
