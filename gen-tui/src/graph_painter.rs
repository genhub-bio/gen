use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

use petgraph::{
    graph::NodeIndex,
    visit::{GraphBase, NodeIndexable},
};
use ratatui::{buffer::Buffer, layout::Rect};

use crate::{
    assembly::AssembledLayout,
    crawl::DoorDirection,
    edge_ports::{EdgePorts, EdgeSelector, NodeSide, PortedEdge},
    frame_index::{FrameIndex, PlacedDoor, PlacedNode},
    geometry::{WorldPos, WorldRect, floor_half},
    highlight_style::{CellHighlight, DirectedHighlight, PathStyle},
    layout::{LayoutNode, NodeRole},
    layout_compaction::GapPolicy,
    layout_mode::LayoutMode,
    node_renderer::NodeRenderer,
    overlay_primitive::OverlayPrimitive,
    plotter::{PlotDecorations, plot_routed_window_graph_with_highlights},
    routed_window_graph::RoutedWindowGraph,
    theme::current_theme,
    window_geometry::{WindowGeometry, build_window_geometry_with_anchors},
    world_buffer::{WorldBuffer, WorldViewport},
};

/// What painting a window produced besides the cells it drew into the buffer.
pub(crate) struct RenderedWindow<NodeId> {
    /// Where every data node and wormhole door landed.
    pub frame: FrameIndex<NodeId>,
    /// Overlay primitives in buffer cell units. Empty unless the layout mode is curved.
    pub overlay_primitives: Vec<OverlayPrimitive>,
}

/// Type of element to highlight in the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HighlightKind<N> {
    /// A single node
    Node(N),
    /// One edge, named in full or by its endpoints (see [`EdgeSelector`])
    Edge(EdgeSelector<N>),
    /// Tint a sub-rectangle of a single node.
    /// first_cell/last_cell are (col, row) offsets from the node's top-left corner; last_cell is inclusive.
    Cells {
        node: N,
        first_cell: (i64, i64),
        last_cell: (i64, i64),
    },
}

/// Where the painter should anchor the window it renders, and the hard-zone boundary
/// `snap_camera` uses to decide when the anchor needs to move. `anchor`/`anchor_fraction`
/// identify a specific pixel within a specific node (matching `CursorState`'s node + fractional
/// position semantics); `anchor_screen` is the signed screen position (relative to the
/// render area's bottom-left corner with Y growing upward, allowed to go negative or past the
/// far edge) that pixel is pinned to across window changes.
#[derive(Debug, Clone, Copy)]
pub struct Camera<N> {
    pub anchor: N,
    /// When set, the pixel is within the door from `anchor` to this node rather than within
    /// `anchor` itself.
    pub anchor_door: Option<N>,
    pub anchor_fraction: (f64, f64),
    pub(crate) anchor_screen: (i64, i64),
    pub(crate) hard_zone: u16,
}

/// Persistent, domain-terms highlight/lowlight state, resolved to screen positions fresh on
/// every `GraphPainter::render` call rather than baked into any structure that survives a
/// frame.
#[derive(Debug, Clone)]
pub struct Highlights<N> {
    pub styles: Vec<(HighlightKind<N>, PathStyle)>,
    pub edge_lowlights: Vec<(N, N)>,
    pub node_lowlights: Vec<N>,
}

impl<N> Default for Highlights<N> {
    fn default() -> Self {
        Self {
            styles: Vec::new(),
            edge_lowlights: Vec::new(),
            node_lowlights: Vec::new(),
        }
    }
}

/// Keep the cursor inside `hard_zone` by shifting the camera anchor when needed.
pub(crate) fn snap_camera(
    cursor_screen: (i64, i64),
    area: Rect,
    anchor_screen: (i64, i64),
    hard_zone: u16,
) -> (i64, i64) {
    let (width, height) = (area.width, area.height);
    if width == 0 || height == 0 {
        return anchor_screen;
    }

    // Terminal cells are roughly twice as tall as they are wide.
    let min_dimension = width.min(height);
    let hard_zone = if hard_zone > min_dimension / 2 {
        1
    } else {
        hard_zone
    } as i64;
    let hard_zone_y = hard_zone / 2;

    let min_x = hard_zone;
    let max_x = width as i64 - hard_zone;
    let min_y = hard_zone_y;
    let max_y = height as i64 - hard_zone_y;

    let mut screen = anchor_screen;
    if cursor_screen.0 < min_x {
        screen.0 += min_x - cursor_screen.0;
    } else if cursor_screen.0 >= max_x {
        screen.0 -= cursor_screen.0 - (max_x - 1);
    }
    if cursor_screen.1 < min_y {
        screen.1 += min_y - cursor_screen.1;
    } else if cursor_screen.1 >= max_y {
        screen.1 -= cursor_screen.1 - (max_y - 1);
    }
    screen
}

/// One window's routed, compacted geometry at fixed node sizes and gaps, with the routed window
/// graph built from it. Neither depends on the camera, so a view that only pans or moves its
/// cursor keeps painting the same scene at a new offset instead of re-routing the window.
#[derive(Clone)]
pub(crate) struct WindowScene {
    geometry: WindowGeometry,
    routed_window_graph: RoutedWindowGraph,
    layout_mode: LayoutMode,
    /// Which way each door leaves the window, keyed by its boundary and target.
    door_sides: HashMap<(NodeIndex, NodeIndex), DoorDirection>,
}

impl WindowScene {
    /// Size every node of `window` via `visual`, then route and compact it with `gap_policy`.
    pub fn new<G, V>(
        window: AssembledLayout,
        graph: &G,
        visual: &V,
        gap_policy: &GapPolicy,
        layout_mode: LayoutMode,
    ) -> Self
    where
        G: GraphBase + NodeIndexable,
        V: NodeRenderer<G>,
    {
        let domain_edges = window.domain_edges.clone();
        let mirrors = window.mirrors.clone();
        let door_sides = window
            .wormhole_doors
            .iter()
            .map(|door| ((door.boundary, door.target), door.side))
            .collect();
        let is_visible = |node_index: NodeIndex| {
            visual.is_visible(&<G as NodeIndexable>::from_index(graph, node_index.index()))
        };
        let geometry = build_window_geometry_with_anchors(
            window,
            gap_policy,
            layout_mode,
            |role| match role {
                NodeRole::Data(node_index) if is_visible(*node_index) => {
                    let node_id = <G as NodeIndexable>::from_index(graph, node_index.index());
                    visual.get_node_size(&node_id)
                }
                _ => visual.get_dummy_size(),
            },
            is_visible,
            |node_index| {
                visual.is_aligned(&<G as NodeIndexable>::from_index(graph, node_index.index()))
            },
            |node_index| {
                visual.vertical_anchor(&<G as NodeIndexable>::from_index(graph, node_index.index()))
            },
        );
        let routed_window_graph =
            RoutedWindowGraph::from_window_geometry(&geometry, &domain_edges, &mirrors);
        Self {
            geometry,
            routed_window_graph,
            layout_mode,
            door_sides,
        }
    }

    /// Place the scene so the camera's anchor pixel lands at `camera.anchor_screen`, paint the
    /// visible parts into `buffer`, and index where everything landed (see
    /// [`GraphPainter::render`]). `graph` and `visual` must be the ones the scene was built
    /// with.
    pub fn paint<G, V>(
        &self,
        graph: &G,
        visual: &V,
        area: Rect,
        buffer: &mut Buffer,
        camera: &Camera<G::NodeId>,
        highlights: &Highlights<G::NodeId>,
    ) -> RenderedWindow<G::NodeId>
    where
        G: GraphBase + NodeIndexable,
        G::NodeId: Copy + Eq + Hash,
        V: NodeRenderer<G>,
    {
        let offset = anchor_offset(&self.geometry, graph, camera);
        let overlay_primitives = paint(self, area, buffer, offset, graph, visual, highlights);
        RenderedWindow {
            frame: frame_index(&self.geometry, graph, visual, offset, area).with_doors(door_index(
                &self.geometry,
                graph,
                offset,
                &self.door_sides,
            )),
            overlay_primitives,
        }
    }
}

impl WindowScene {
    /// The `anchor_screen` column that brings back on screen what the camera's anchor clips off the
    /// left edge by a few columns: a data node cut part way, or a lane in front of the first rank.
    /// The rank widths a view is framed with are estimates that know nothing of lanes outside the
    /// first rank, and only the routed window can tell. `None` when nothing is clipped, or when a
    /// whole data node is off screen, which the framing meant to leave so.
    pub fn column_clearing_left_overhang<G>(
        &self,
        graph: &G,
        camera: &Camera<G::NodeId>,
    ) -> Option<i64>
    where
        G: GraphBase + NodeIndexable,
    {
        let anchor_x = anchor_point(&self.geometry, graph, camera)?.x;
        let screen_of = |world_x: i64| camera.anchor_screen.0 + world_x - anchor_x;
        let nodes = &self.geometry.graph;
        let data_rects: Vec<_> = nodes
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .map(|node| node.rect(WorldPos::ZERO))
            .collect();
        if data_rects.iter().any(|rect| screen_of(rect.right()) < 0) {
            return None;
        }
        let leftmost_data = data_rects.iter().map(|rect| screen_of(rect.left())).min()?;
        let leftmost = nodes
            .node_weights()
            .map(|node| screen_of(node.rect(WorldPos::ZERO).left()))
            .min()?;
        let overhang = (-leftmost_data).max(-leftmost);
        (overhang > 0).then_some(camera.anchor_screen.0 + overhang)
    }

    /// The `anchor_screen` column that draws the whole routed window `margin` columns from the
    /// left of an `area_width` wide area while the camera's anchor stays where it is in the
    /// window; `None` when the window, margins included, is wider than the area.
    pub fn column_framing_whole_window<G>(
        &self,
        graph: &G,
        camera: &Camera<G::NodeId>,
        area_width: i64,
        margin: i64,
    ) -> Option<i64>
    where
        G: GraphBase + NodeIndexable,
    {
        let anchor_x = anchor_point(&self.geometry, graph, camera)?.x;
        let rects = self
            .geometry
            .graph
            .node_weights()
            .map(|node| node.rect(WorldPos::ZERO));
        let (left, right) = rects.fold(None, |extent: Option<(i64, i64)>, rect| {
            Some(match extent {
                Some((left, right)) => (left.min(rect.left()), right.max(rect.right())),
                None => (rect.left(), rect.right()),
            })
        })?;
        // The right edge is the last occupied column, so a window spans `right - left + 1`.
        if right - left + 1 + 2 * margin > area_width {
            return None;
        }
        Some(margin + anchor_x - left)
    }
}

/// The local position and size `geometry` gives the data node for `node_index`.
fn data_node_placement(geometry: &WindowGeometry, node_index: NodeIndex) -> Option<&LayoutNode> {
    // A replicated node has several copies; the left-most one (lowest x, then lowest y) stands
    // for it.
    geometry
        .graph
        .node_weights()
        .filter(|node| matches!(node.role, NodeRole::Data(data_index) if data_index == node_index))
        .min_by_key(|node| (node.pos.x, node.pos.y))
}

/// The local position and size `geometry` gives the door from `boundary` to `target`.
fn door_placement(
    geometry: &WindowGeometry,
    boundary: NodeIndex,
    target: NodeIndex,
) -> Option<&LayoutNode> {
    geometry
        .graph
        .node_indices()
        .find(|&stub_index| {
            matches!(geometry.graph[stub_index].role, NodeRole::Wormhole(door_target) if door_target == target)
                && geometry.graph.edges(stub_index).any(|edge| {
                    edge.weight().bundle.iter().any(|door| door_boundary(door, target) == boundary)
                })
        })
        .map(|stub_index| &geometry.graph[stub_index])
}

/// The node a door leads from: the end of the door's domain edge that is not the off-window
/// `target` it leads to.
fn door_boundary(door: &PortedEdge<NodeIndex>, target: NodeIndex) -> NodeIndex {
    if door.source == target {
        door.target
    } else {
        door.source
    }
}

/// The translation from `geometry`'s local coordinate space to screen space such that the
/// camera's anchor pixel (its node's position plus `anchor_fraction`) lands exactly at
/// `camera.anchor_screen`. The anchor's node rect, offset by the fractional position
/// within it, is the point being pinned.
fn anchor_offset<G>(geometry: &WindowGeometry, graph: &G, camera: &Camera<G::NodeId>) -> WorldPos
where
    G: GraphBase + NodeIndexable,
{
    let Some(anchor_point) = anchor_point(geometry, graph, camera) else {
        return WorldPos::ZERO;
    };
    WorldPos::new(
        camera.anchor_screen.0 - anchor_point.x,
        camera.anchor_screen.1 - anchor_point.y,
    )
}

/// The point of `geometry`'s local space the camera pins to its `anchor_screen`: its anchor
/// node's position plus `anchor_fraction`.
fn anchor_point<G>(
    geometry: &WindowGeometry,
    graph: &G,
    camera: &Camera<G::NodeId>,
) -> Option<WorldPos>
where
    G: GraphBase + NodeIndexable,
{
    let anchor_node_index = NodeIndex::new(<G as NodeIndexable>::to_index(graph, camera.anchor));
    let anchor_layout = match camera.anchor_door {
        Some(target) => door_placement(
            geometry,
            anchor_node_index,
            NodeIndex::new(<G as NodeIndexable>::to_index(graph, target)),
        ),
        None => data_node_placement(geometry, anchor_node_index),
    };

    // An invisible anchor was placed as the routing node its edges meet at.
    let node = anchor_layout.or_else(|| geometry.junction_node(anchor_node_index))?;
    let point = node
        .rect(WorldPos::ZERO)
        .point_at_fraction(camera.anchor_fraction);
    Some(WorldPos::new(point.x, point.y))
}

/// Paint the window into `buffer`, resolving `highlights` from domain terms to screen positions
/// for this call only (nothing is baked into `routed_window_graph` beyond this paint).
fn paint<G, V>(
    scene: &WindowScene,
    area: Rect,
    buffer: &mut Buffer,
    offset: WorldPos,
    graph: &G,
    visual: &V,
    highlights: &Highlights<G::NodeId>,
) -> Vec<OverlayPrimitive>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash,
    V: NodeRenderer<G>,
{
    let routed_window_graph = &scene.routed_window_graph;
    let layout_mode = scene.layout_mode;
    let half_width = floor_half(area.width as i64);
    let half_height = floor_half(area.height as i64);
    let camera_current = WorldPos::new(half_width - offset.x, half_height - offset.y);

    let mut world_viewport = WorldViewport::new();
    world_viewport.camera_current = camera_current;
    world_viewport.viewport_bounds = area;

    let mut node_highlights = Vec::new();
    let mut edge_highlights = Vec::new();
    let mut hairpin_highlights = Vec::new();
    let mut directed_highlights = Vec::new();
    let mut cell_highlights = Vec::new();
    for (kind, style) in &highlights.styles {
        match kind {
            HighlightKind::Node(node_id) => {
                apply_node_highlight(
                    routed_window_graph,
                    graph,
                    *node_id,
                    *style,
                    &mut node_highlights,
                );
            }
            HighlightKind::Edge(selector) => {
                apply_edge_highlight(
                    routed_window_graph,
                    graph,
                    *selector,
                    *style,
                    &mut edge_highlights,
                    &mut hairpin_highlights,
                    &mut directed_highlights,
                );
            }
            HighlightKind::Cells {
                node,
                first_cell,
                last_cell,
            } => {
                apply_cell_highlight(
                    routed_window_graph,
                    graph,
                    *node,
                    *first_cell,
                    *last_cell,
                    *style,
                    &mut cell_highlights,
                );
            }
        }
    }

    let edge_lowlights =
        resolve_edge_lowlights(routed_window_graph, graph, &highlights.edge_lowlights);
    let node_lowlights =
        resolve_node_lowlights(routed_window_graph, graph, &highlights.node_lowlights);

    let theme = current_theme();
    let mut world_buffer = WorldBuffer::new(buffer, &world_viewport);
    plot_routed_window_graph_with_highlights(
        routed_window_graph,
        &mut world_buffer,
        visual,
        graph,
        PlotDecorations {
            node_highlights: &node_highlights,
            edge_highlights: &edge_highlights,
            hairpin_highlights: &hairpin_highlights,
            directed_highlights: &directed_highlights,
            cell_highlights: &cell_highlights,
            lowlights: &edge_lowlights,
            node_lowlights: &node_lowlights,
        },
        &theme,
        layout_mode,
    )
}

fn apply_node_highlight<G: GraphBase + NodeIndexable>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
    node_id: G::NodeId,
    style: PathStyle,
    out: &mut Vec<(WorldPos, PathStyle)>,
) {
    let node_index = NodeIndex::new(<G as NodeIndexable>::to_index(graph, node_id));
    if let Some(pos) = routed_window_graph.node_positions.get(&node_index) {
        out.push((*pos, style));
    }
}

/// Light the routed segments of the one domain edge `selector` names. Parallel edges between
/// the same two nodes take different routes (they leave and enter by different sides), so the
/// highlight follows the edge's own route.
///
/// A pair-only selector picks the west-to-east edge between the nodes, or the only edge joining
/// them when none reads west to east, and nothing when that is ambiguous. A pair with no domain
/// edge in the window at all is a wormhole stub, whose sides stand for nothing, so it is matched
/// by its pair.
fn apply_edge_highlight<G: GraphBase + NodeIndexable>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
    selector: EdgeSelector<G::NodeId>,
    style: PathStyle,
    out: &mut Vec<((WorldPos, WorldPos), PathStyle)>,
    hairpin_out: &mut Vec<((NodeIndex, NodeSide), PathStyle)>,
    directed_out: &mut Vec<DirectedHighlight>,
) {
    let source = NodeIndex::new(<G as NodeIndexable>::to_index(graph, selector.source()));
    let target = NodeIndex::new(<G as NodeIndexable>::to_index(graph, selector.target()));

    let joins_pair = |ported_edge: &&PortedEdge<NodeIndex>| {
        (ported_edge.source, ported_edge.target) == (source, target)
            || (ported_edge.source, ported_edge.target) == (target, source)
    };
    if !routed_window_graph
        .domain_edges
        .iter()
        .any(|ported_edge| joins_pair(&ported_edge))
    {
        out.extend(segments_carrying(routed_window_graph, style, |entry| {
            entry.node_pair() == (source, target) || entry.node_pair() == (target, source)
        }));
        return;
    }

    let candidates: Vec<&PortedEdge<NodeIndex>> = routed_window_graph
        .domain_edges
        .iter()
        .filter(|ported_edge| (ported_edge.source, ported_edge.target) == (source, target))
        .collect();
    let chosen: Vec<&PortedEdge<NodeIndex>> = match selector {
        EdgeSelector::Exact(exact) => candidates
            .into_iter()
            .filter(|ported_edge| ported_edge.ports == exact.ports)
            .collect(),
        EdgeSelector::Between { .. } => {
            let forward: Vec<&PortedEdge<NodeIndex>> = candidates
                .iter()
                .copied()
                .filter(|ported_edge| ported_edge.ports == EdgePorts::default())
                .collect();
            if forward.is_empty() && candidates.len() == 1 {
                candidates
            } else {
                forward
            }
        }
    };

    for ported_edge in chosen {
        if ported_edge.is_hairpin()
            && routed_window_graph
                .node_positions
                .get(&source)
                .is_some_and(|position| {
                    routed_window_graph
                        .graph
                        .contains_edge(*position, *position)
                })
        {
            hairpin_out.push(((source, ported_edge.ports.source), style));
            continue;
        }
        match routed_window_graph.route(ported_edge) {
            Some(route) => {
                out.extend(route.windows(2).map(|hop| ((hop[0], hop[1]), style)));
                directed_out.push((*ported_edge, style));
            }
            // A junction's routing point has no sides to leave or arrive by, so when the ports
            // cannot be followed through one, every segment that carries the edge stands in.
            None if routed_window_graph.junction_positions.contains_key(&source)
                || routed_window_graph.junction_positions.contains_key(&target) =>
            {
                out.extend(segments_carrying(routed_window_graph, style, |entry| {
                    entry == ported_edge
                }));
                directed_out.push((*ported_edge, style));
            }
            None => {}
        }
    }
}

/// Every routed segment that carries a domain edge `is_wanted` accepts.
fn segments_carrying(
    routed_window_graph: &RoutedWindowGraph,
    style: PathStyle,
    is_wanted: impl Fn(&PortedEdge<NodeIndex>) -> bool,
) -> Vec<((WorldPos, WorldPos), PathStyle)> {
    routed_window_graph
        .edges()
        .filter(|(_, _, bundle)| bundle.iter().any(&is_wanted))
        .map(|(source_pos, target_pos, _)| ((source_pos, target_pos), style))
        .collect()
}

fn apply_cell_highlight<G: GraphBase + NodeIndexable>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
    node_id: G::NodeId,
    first_cell: (i64, i64),
    last_cell: (i64, i64),
    style: PathStyle,
    out: &mut Vec<CellHighlight>,
) {
    let node_index = NodeIndex::new(<G as NodeIndexable>::to_index(graph, node_id));
    if let Some(&world_pos) = routed_window_graph.node_positions.get(&node_index) {
        out.push((world_pos, first_cell, last_cell, style));
    }
}

/// The domain nodes the window places, by id. Lowlights are recorded as the crawl loads edges,
/// so one can name a node the graph has since re-carved or dropped; looking nodes up through
/// the window instead of indexing into the graph leaves such stale entries with nothing to dim.
fn window_node_indices<G>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
) -> HashMap<G::NodeId, NodeIndex>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash,
{
    routed_window_graph
        .node_positions
        .keys()
        .chain(routed_window_graph.junction_positions.keys())
        .filter(|index| index.index() < graph.node_bound())
        .map(|&index| {
            (
                <G as NodeIndexable>::from_index(graph, index.index()),
                index,
            )
        })
        .collect()
}

fn resolve_edge_lowlights<G>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
    domain_lowlights: &[(G::NodeId, G::NodeId)],
) -> Vec<(WorldPos, WorldPos)>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash,
{
    let window_nodes = window_node_indices(routed_window_graph, graph);
    let lowlight_pairs: HashSet<(NodeIndex, NodeIndex)> = domain_lowlights
        .iter()
        .filter_map(|(source, target)| {
            let source = *window_nodes.get(source)?;
            let target = *window_nodes.get(target)?;
            Some(if source <= target {
                (source, target)
            } else {
                (target, source)
            })
        })
        .collect();

    routed_window_graph
        .edges()
        .filter(|(_, _, bundle)| {
            !bundle.is_empty()
                && bundle.iter().all(|entry| {
                    let (source, target) = entry.node_pair();
                    let pair = if source <= target {
                        (source, target)
                    } else {
                        (target, source)
                    };
                    lowlight_pairs.contains(&pair)
                })
        })
        .map(|(source_pos, target_pos, _)| (source_pos, target_pos))
        .collect()
}

fn resolve_node_lowlights<G>(
    routed_window_graph: &RoutedWindowGraph,
    graph: &G,
    domain_node_lowlights: &[G::NodeId],
) -> Vec<WorldPos>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash,
{
    let window_nodes = window_node_indices(routed_window_graph, graph);
    domain_node_lowlights
        .iter()
        .filter_map(|node_id| {
            let node_index = window_nodes.get(node_id)?;
            routed_window_graph.node_positions.get(node_index).copied()
        })
        .collect()
}

/// Build the `FrameIndex` over every placed Data node, with the row `visual` holds a cursor to
/// on each.
fn frame_index<G, V>(
    geometry: &WindowGeometry,
    graph: &G,
    visual: &V,
    offset: WorldPos,
    area: Rect,
) -> FrameIndex<G::NodeId>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash,
    V: NodeRenderer<G>,
{
    let placed: Vec<PlacedNode<G::NodeId>> = geometry
        .graph
        .node_weights()
        .filter_map(|node| {
            let NodeRole::Data(node_index) = node.role else {
                return None;
            };
            let node_id = <G as NodeIndexable>::from_index(graph, node_index.index());
            let rect = node.rect(offset);
            Some(PlacedNode {
                id: node_id,
                rect,
                layer: node.layer.unwrap_or_default(),
                cursor_row: visual.cursor_row(&node_id),
                cursor_columns: visual.cursor_columns(&node_id),
            })
        })
        .collect();

    let junctions = geometry
        .junctions()
        .map(|(node_index, node)| {
            (
                <G as NodeIndexable>::from_index(graph, node_index.index()),
                WorldPos::new(node.pos.x + offset.x, node.pos.y + offset.y),
            )
        })
        .collect();

    let clip_area = WorldRect::from_coords(
        0,
        0,
        (area.width as i64).saturating_sub(1),
        (area.height as i64).saturating_sub(1),
    );
    FrameIndex::build(placed, clip_area).with_junctions(junctions)
}

/// Every placed `NodeRole::Wormhole` stub as a door: the boundary node whose edge produced it,
/// its off-screen domain target, its screen rect and its layer. The boundary comes from the
/// stub's own incident edge bundle, which the router labels with the door's domain edge. The
/// boundary and target identify the door, since two boundaries may lead to the same target.
/// Not clipped to `area`: mirrors `frame_index`'s "including ones outside area" contract, since a
/// door just past the visible edge is still a legitimate stop once panned into view.
fn door_index<G>(
    geometry: &WindowGeometry,
    graph: &G,
    offset: WorldPos,
    door_sides: &HashMap<(NodeIndex, NodeIndex), DoorDirection>,
) -> Vec<PlacedDoor<G::NodeId>>
where
    G: GraphBase + NodeIndexable,
{
    geometry
        .graph
        .node_indices()
        .filter_map(|stub_index| {
            let placed = &geometry.graph[stub_index];
            let NodeRole::Wormhole(target_index) = &placed.role else {
                return None;
            };
            let target_index = *target_index;
            let boundary_index = geometry.graph.edges(stub_index).find_map(|edge| {
                let door = edge.weight().bundle.first()?;
                Some(door_boundary(door, target_index))
            })?;
            Some(PlacedDoor {
                boundary: <G as NodeIndexable>::from_index(graph, boundary_index.index()),
                target: <G as NodeIndexable>::from_index(graph, target_index.index()),
                rect: placed.rect(offset),
                layer: placed.layer?,
                side: door_sides
                    .get(&(boundary_index, target_index))
                    .copied()
                    .unwrap_or(DoorDirection::Successor),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use petgraph::graph::NodeIndex;
    use ratatui::{
        buffer::Buffer,
        layout::Rect,
        style::{Color, Style},
    };

    use super::*;
    use crate::{
        edge_ports::PortedEdge,
        geometry::{LocalPos, WorldRect},
        layout::{LayoutEdge, LayoutNode},
        layout_engine::LayoutEngine,
        testing::mocks::{MockDomainGraph, TestGraphs},
    };

    /// Pure ephemeral graph painter for tests: renders one `AssembledLayout` window into a buffer
    /// and returns the `RenderedWindow` describing where everything landed. Never touches
    /// `LayoutEngine` or any cursor/view state - callers own the anchor and the highlight
    /// lists and pass them in fresh every call.
    struct GraphPainter<'a, G, V>
    where
        G: GraphBase,
    {
        window: AssembledLayout,
        graph: &'a G,
        visual: &'a V,
        gap_policy: GapPolicy,
        layout_mode: LayoutMode,
    }

    impl<'a, G, V> GraphPainter<'a, G, V>
    where
        G: GraphBase + NodeIndexable,
        G::NodeId: Copy + Eq + Hash,
        V: NodeRenderer<G>,
    {
        /// Construct a painter for one assembled window. `graph` is the domain graph the window
        /// was assembled from (needed only to translate its `NodeRole::Data` indices to/from
        /// `G::NodeId` when talking to `visual` and to the caller's domain-terms `Camera`/
        /// `Highlights`).
        fn new(window: AssembledLayout, graph: &'a G, visual: &'a V) -> Self {
            Self {
                window,
                graph,
                visual,
                gap_policy: GapPolicy::default(),
                layout_mode: LayoutMode::default(),
            }
        }

        /// Set the minimum inter-node gap for each axis (the current zoom level's target).
        fn spacing(mut self, gap_policy: &GapPolicy) -> Self {
            self.gap_policy = *gap_policy;
            self
        }

        /// Choose how edges are routed and drawn. Defaults to [`LayoutMode::Rectilinear`].
        fn layout_mode(mut self, layout_mode: LayoutMode) -> Self {
            self.layout_mode = layout_mode;
            self
        }

        /// Size every node via `visual`, route and compact the window, place it so the camera's
        /// anchor pixel lands at `camera.anchor_screen`, paint the visible parts into `buffer`, and
        /// return a [`RenderedWindow`]: a `FrameIndex` over every placed Data node (including
        /// ones outside `area`), a flat list of every placed wormhole (`NodeRole::Wormhole`)
        /// stub's screen rect, boundary node, and off-screen domain target - kept separate from
        /// `FrameIndex` since its `N` key space is domain node ids only and wormhole stubs are
        /// synthetic routing nodes with no domain id of their own - and the overlay primitives
        /// of a curved layout mode.
        fn render(
            self,
            area: Rect,
            buffer: &mut Buffer,
            camera: &Camera<G::NodeId>,
            highlights: &Highlights<G::NodeId>,
        ) -> RenderedWindow<G::NodeId> {
            let scene = WindowScene::new(
                self.window,
                self.graph,
                self.visual,
                &self.gap_policy,
                self.layout_mode,
            );
            scene.paint(self.graph, self.visual, area, buffer, camera, highlights)
        }
    }

    #[derive(Clone)]
    struct FixedSizeVisual {
        size: (u64, u64),
    }

    impl NodeRenderer<MockDomainGraph> for FixedSizeVisual {
        fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
            self.size
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }

        fn render_node(&self, _buffer: &mut WorldBuffer, _area: WorldRect, _node_id: &NodeIndex) {}
    }

    #[test]
    fn test_lowlights_naming_nodes_missing_from_the_graph_dim_nothing() {
        // A lowlight recorded for a slice the crawl later re-carved names a node the graph no
        // longer holds. Painting must skip it instead of indexing into the graph.
        let mut graph = petgraph::graphmap::DiGraphMap::<u32, ()>::new();
        graph.add_node(10);
        graph.add_node(20);
        let first = NodeIndex::new(<_ as NodeIndexable>::to_index(&graph, 10));
        let second = NodeIndex::new(<_ as NodeIndexable>::to_index(&graph, 20));
        let mut routed_window_graph = RoutedWindowGraph::empty();
        routed_window_graph
            .node_positions
            .insert(first, WorldPos::new(0, 0));
        routed_window_graph
            .node_positions
            .insert(second, WorldPos::new(8, 0));

        let node_lowlights = resolve_node_lowlights(&routed_window_graph, &graph, &[10, 99]);
        let edge_lowlights =
            resolve_edge_lowlights(&routed_window_graph, &graph, &[(10, 99), (99, 20)]);

        assert_eq!(node_lowlights, vec![WorldPos::new(0, 0)]);
        assert!(edge_lowlights.is_empty());
    }

    #[test]
    fn test_curved_hairpin_highlight_keeps_its_side() {
        let mut graph = MockDomainGraph::new();
        let domain_index = graph.add_node(());
        let position = WorldPos::new(0, 0);
        let mut routed_window_graph = RoutedWindowGraph::empty();
        routed_window_graph
            .node_positions
            .insert(domain_index, position);
        let hairpins = [NodeSide::West, NodeSide::East]
            .map(|side| PortedEdge::new(domain_index, domain_index, EdgePorts::new(side, side)));
        routed_window_graph
            .graph
            .add_edge(position, position, hairpins.to_vec());
        routed_window_graph.domain_edges = hairpins.into();

        for side in [NodeSide::West, NodeSide::East] {
            let mut ordinary = Vec::new();
            let mut hairpins = Vec::new();
            apply_edge_highlight(
                &routed_window_graph,
                &graph,
                EdgeSelector::Exact(PortedEdge::new(
                    domain_index,
                    domain_index,
                    EdgePorts::new(side, side),
                )),
                PathStyle::new(Color::Red),
                &mut ordinary,
                &mut hairpins,
                &mut Vec::new(),
            );
            assert!(ordinary.is_empty());
            assert_eq!(
                hairpins,
                vec![((domain_index, side), PathStyle::new(Color::Red))]
            );
        }
    }

    #[test]
    fn test_highlighting_through_a_junction_lights_only_the_segments_that_carry_the_edge() {
        let mut graph = MockDomainGraph::new();
        let (source, target) = (graph.add_node(()), graph.add_node(()));
        let [forward, parallel] = [NodeSide::West, NodeSide::East]
            .map(|side| PortedEdge::new(source, target, EdgePorts::new(NodeSide::East, side)));
        let mut routed_window_graph = RoutedWindowGraph::empty();
        // The target is a junction and nothing reaches it, so no route can be followed.
        let points = [0, 1, 2].map(|x| WorldPos::new(x, 0));
        routed_window_graph
            .junction_positions
            .insert(target, points[2]);
        routed_window_graph
            .graph
            .add_edge(points[0], points[1], vec![forward]);
        routed_window_graph
            .graph
            .add_edge(points[1], points[2], vec![parallel]);
        routed_window_graph.domain_edges = vec![forward, parallel];

        let mut ordinary = Vec::new();
        let mut directed = Vec::new();
        apply_edge_highlight(
            &routed_window_graph,
            &graph,
            EdgeSelector::Exact(forward),
            PathStyle::new(Color::Red),
            &mut ordinary,
            &mut Vec::new(),
            &mut directed,
        );

        assert_eq!(
            ordinary,
            vec![((points[0], points[1]), PathStyle::new(Color::Red))]
        );
        assert_eq!(directed, vec![(forward, PathStyle::new(Color::Red))]);
    }

    #[test]
    fn test_snap_camera_leaves_anchor_alone_inside_hard_zone() {
        let area = Rect::new(0, 0, 20, 20);
        let anchor_screen = (10, 10);
        let cursor_screen = (10, 10);
        assert_eq!(
            snap_camera(cursor_screen, area, anchor_screen, 2),
            anchor_screen
        );
    }

    #[test]
    fn test_snap_camera_snaps_when_cursor_crosses_hard_zone() {
        let area = Rect::new(0, 0, 20, 20);
        let anchor_screen = (10, 10);
        // Cursor moved to the far right edge, well past the hard zone boundary.
        let cursor_screen = (19, 10);
        let snapped = snap_camera(cursor_screen, area, anchor_screen, 2);
        assert_ne!(snapped, anchor_screen, "camera should snap immediately");
        assert_eq!(snapped.0, 8);
        assert_eq!(
            cursor_screen.0 + snapped.0 - anchor_screen.0,
            area.width as i64 - 3,
            "camera translation should put the cursor on the right hard-zone boundary"
        );
    }

    #[test]
    fn test_snap_camera_corrects_each_viewport_edge_toward_the_interior() {
        let area = Rect::new(0, 0, 20, 20);

        assert_eq!(snap_camera((-3, 10), area, (-3, 10), 2).0, 2);
        assert_eq!(snap_camera((22, 10), area, (22, 10), 2).0, 17);
        assert_eq!(snap_camera((10, -3), area, (10, -3), 2).1, 1);
        assert_eq!(snap_camera((10, 22), area, (10, 22), 2).1, 18);
    }

    #[test]
    fn test_render_places_anchor_at_requested_screen_position() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let mut engine = LayoutEngine::new(domain_graph);
        let anchor = engine.default_anchor().expect("should have graph nodes");
        let node_budget = engine.neighborhood_node_budget(20);
        let window = engine
            .window_for(anchor, node_budget)
            .expect("should build a window");

        let visual = FixedSizeVisual { size: (5, 3) };
        let graph = engine.graph();
        let camera = Camera {
            anchor,
            anchor_door: None,
            anchor_fraction: (0.5, 0.5),
            anchor_screen: (7, 4),
            hard_zone: 2,
        };
        let highlights = Highlights::default();

        let area = Rect::new(0, 0, 30, 15);
        let mut buffer = Buffer::empty(area);
        let painter = GraphPainter::new(window, graph, &visual);
        let RenderedWindow { frame, .. } = painter.render(area, &mut buffer, &camera, &highlights);

        let anchor_rect = frame.rect_of(anchor).expect("should place the anchor");
        assert_eq!(
            anchor_rect.center(),
            crate::geometry::Point::new(7, 4),
            "anchor's center should land exactly at camera.anchor_screen for a (0.5, 0.5) fraction"
        );
    }

    #[test]
    fn test_render_frame_index_covers_every_data_node() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let expected_data_nodes =
            <MockDomainGraph as petgraph::visit::NodeCount>::node_count(&domain_graph);
        let mut engine = LayoutEngine::new(domain_graph);
        let anchor = engine.default_anchor().expect("should have graph nodes");
        let node_budget = engine.neighborhood_node_budget(40).max(10);
        let window = engine
            .window_for(anchor, node_budget)
            .expect("should build a window");

        let visual = FixedSizeVisual { size: (3, 1) };
        let graph = engine.graph();
        let camera = Camera {
            anchor,
            anchor_door: None,
            anchor_fraction: (0.0, 0.5),
            anchor_screen: (2, 5),
            hard_zone: 2,
        };
        let highlights = Highlights::default();

        let area = Rect::new(0, 0, 60, 20);
        let mut buffer = Buffer::empty(area);
        let painter = GraphPainter::new(window, graph, &visual);
        let RenderedWindow { frame, .. } = painter.render(area, &mut buffer, &camera, &highlights);

        for node_index in 0..expected_data_nodes {
            let node_id = NodeIndex::new(node_index);
            assert!(
                frame.rect_of(node_id).is_some(),
                "every domain node in the window should be placed, missing {:?}",
                node_id
            );
        }
    }

    #[test]
    fn test_wormhole_index_distinguishes_stubs_with_the_same_target() {
        let mut domain_graph = MockDomainGraph::new();
        let boundary_a = domain_graph.add_node(());
        let boundary_b = domain_graph.add_node(());
        let target = domain_graph.add_node(());

        let mut graph = petgraph::stable_graph::StableGraph::<
            LayoutNode,
            LayoutEdge,
            petgraph::Undirected,
            u32,
        >::default();
        let stub_a = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(target),
            LocalPos::new_xy(2, 1),
            (1, 1),
            Some(1),
        ));
        let route_a = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 1), (1, 1)));
        graph.add_edge(
            stub_a,
            route_a,
            LayoutEdge::new(PortedEdge::new(boundary_a, target, EdgePorts::default())),
        );

        let stub_b = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(target),
            LocalPos::new_xy(8, 3),
            (1, 1),
            Some(1),
        ));
        let route_b = graph.add_node(LayoutNode::routing(LocalPos::new_xy(7, 3), (1, 1)));
        graph.add_edge(
            stub_b,
            route_b,
            LayoutEdge::new(PortedEdge::new(boundary_b, target, EdgePorts::default())),
        );

        let geometry = WindowGeometry {
            graph,
            width: 8,
            height: 3,
            junctions: Vec::new(),
            layout_mode: LayoutMode::Rectilinear,
        };

        let indexed = door_index(&geometry, &domain_graph, WorldPos::ZERO, &HashMap::new());

        assert_eq!(indexed.len(), 2);
        for (boundary, center) in [(boundary_a, (2, 1)), (boundary_b, (8, 3))] {
            let door = indexed
                .iter()
                .find(|door| door.boundary == boundary)
                .expect("should index a door for each boundary");
            assert_eq!(door.target, target);
            assert_eq!(
                door.rect,
                WorldRect::from_center_and_size(WorldPos::new(center.0, center.1), (1, 1))
            );
        }
    }

    mod curved_edges {
        use petgraph::graph::EdgeIndex;
        use ratatui::{buffer::Buffer, layout::Rect};

        use super::*;
        use crate::{
            edge_offsets::EDGE_OFFSET_ROWS,
            edge_ports::{EdgePorts, NodeSide},
        };

        struct BoxVisual;

        impl NodeRenderer<MockDomainGraph> for BoxVisual {
            fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
                (5, 1)
            }

            fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &NodeIndex) {
                let label = format!("[{:^3}]", node_id.index());
                buffer.set_string_styled(area.min, &label, Style::default());
            }
        }

        fn render_text(
            graph: MockDomainGraph,
            layout_mode: LayoutMode,
            area: Rect,
        ) -> (String, Vec<OverlayPrimitive>) {
            render_engine(LayoutEngine::new(graph), layout_mode, area)
        }

        fn render_engine(
            mut engine: LayoutEngine<MockDomainGraph>,
            layout_mode: LayoutMode,
            area: Rect,
        ) -> (String, Vec<OverlayPrimitive>) {
            // The engine builds its window graph for its own mode, so a test drawing in another
            // mode would otherwise lay out as rectilinear and draw curved.
            engine.set_layout_mode(layout_mode);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let camera = Camera {
                anchor,
                anchor_door: None,
                anchor_fraction: (0.5, 0.5),
                anchor_screen: (i64::from(area.width) / 2, i64::from(area.height) / 2),
                hard_zone: 2,
            };
            let mut buffer = Buffer::empty(area);
            let RenderedWindow {
                overlay_primitives, ..
            } = GraphPainter::new(window, engine.graph(), &BoxVisual)
                .spacing(&GapPolicy {
                    data_data_x: |_| 2,
                    data_data_y: |_| 1,
                    data_routing_x: |_| 1,
                    data_routing_y: |_| 0,
                    routing_routing_x: |_| 0,
                    routing_routing_y: |_| 0,
                })
                .layout_mode(layout_mode)
                .render(area, &mut buffer, &camera, &Highlights::default());
            let text = (0..area.height)
                .map(|row| {
                    (0..area.width)
                        .map(|column| buffer[(column, row)].symbol().to_string())
                        .collect::<String>()
                        .trim_end()
                        .to_string()
                })
                .collect::<Vec<_>>()
                .join("\n");
            (text, overlay_primitives)
        }

        struct MixedWidthVisual;

        impl NodeRenderer<MockDomainGraph> for MixedWidthVisual {
            fn get_node_size(&self, node: &NodeIndex) -> (u64, u64) {
                if node.index() % 2 == 0 {
                    (11, 1)
                } else {
                    (3, 1)
                }
            }

            fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &NodeIndex) {
                let width = self.get_node_size(node_id).0 as usize;
                buffer.set_string_styled(
                    area.min,
                    &format!("[{:^w$}]", node_id.index(), w = width - 2),
                    Style::default(),
                );
            }
        }

        /// Every curved edge should run flat for a full cell beside a node before it bends, so that
        /// it visibly leaves or enters the node horizontally. Layers that mix wide and narrow nodes
        /// start their nodes at different columns, which leaves the port-to-port curve to a wide
        /// node only a couple of cells to bend in, with just the half cell from the port center to
        /// the border as padding.
        #[test]
        fn test_curved_edges_pad_every_node_border_in_mixed_width_layers() {
            const MINIMUM_FLAT_RUN_CELLS: f64 = 1.0;
            let mut engine = LayoutEngine::new(TestGraphs::domain_extended_diamond());
            let area = Rect::new(0, 0, 200, 30);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let camera = Camera {
                anchor,
                anchor_door: None,
                anchor_fraction: (0.5, 0.5),
                anchor_screen: (100, 15),
                hard_zone: 2,
            };
            let mut buffer = Buffer::empty(area);
            let RenderedWindow {
                overlay_primitives, ..
            } = GraphPainter::new(window, engine.graph(), &MixedWidthVisual)
                .spacing(&GapPolicy::default())
                .layout_mode(LayoutMode::Curved)
                .render(area, &mut buffer, &camera, &Highlights::default());

            // Node borders as (x, row center), found from the bracketed labels in the buffer.
            let mut borders = Vec::new();
            for row in 0..area.height {
                let line: Vec<String> = (0..area.width)
                    .map(|column| buffer[(column, row)].symbol().to_string())
                    .collect();
                let mut open = None;
                for (column, symbol) in line.iter().enumerate() {
                    match symbol.as_str() {
                        "[" => open = Some(column),
                        "]" => {
                            if let Some(start) = open.take() {
                                let y = f64::from(row) + 0.5;
                                borders.push((start as f64, y));
                                borders.push((column as f64 + 1.0, y));
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(borders.len(), 16, "should find both borders of 8 nodes");

            let flat_pieces: Vec<_> = overlay_primitives
                .iter()
                .filter_map(|primitive| match primitive {
                    OverlayPrimitive::Bezier(curve) if curve.from.1 == curve.to.1 => {
                        Some((curve.from, curve.to))
                    }
                    _ => None,
                })
                .collect();
            let too_short: Vec<_> = borders
                .iter()
                .filter_map(|&border| {
                    flat_pieces
                        .iter()
                        .find(|(from, to)| *from == border || *to == border)
                        .map(|(from, to)| (border, (to.0 - from.0).abs()))
                        .filter(|&(_, run)| run < MINIMUM_FLAT_RUN_CELLS)
                })
                .collect();
            assert!(
                too_short.is_empty(),
                "flat runs at node borders should be at least {MINIMUM_FLAT_RUN_CELLS} cell, \
                 but these borders (x, y) have shorter ones: {too_short:?}"
            );
        }

        /// A curved edge should never run through the body of a data node. When a layer mixes
        /// narrow and wide nodes, the ports of a narrow node sit inside the x-range of a wider
        /// neighbor, so the curve between a node in the next layer and that port is drawn behind
        /// the wider neighbor instead of staying in the gap between the layers.
        #[test]
        fn test_curved_edges_do_not_pass_through_wider_nodes_in_their_layer() {
            let mut graph = MockDomainGraph::new();
            let nodes: Vec<_> = (0..5).map(|_| graph.add_node(())).collect();
            // Node 0 feeds a narrow, a wide and a narrow node (odd indices are narrow), which
            // all feed node 4.
            for middle in 1..=3 {
                graph.add_edge(nodes[0], nodes[middle], ());
                graph.add_edge(nodes[middle], nodes[4], ());
            }
            let mut engine = LayoutEngine::new(graph);
            let area = Rect::new(0, 0, 200, 30);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let camera = Camera {
                anchor,
                anchor_door: None,
                anchor_fraction: (0.5, 0.5),
                anchor_screen: (100, 15),
                hard_zone: 2,
            };
            let mut buffer = Buffer::empty(area);
            let RenderedWindow {
                overlay_primitives, ..
            } = GraphPainter::new(window, engine.graph(), &MixedWidthVisual)
                .spacing(&GapPolicy::default())
                .layout_mode(LayoutMode::Curved)
                .render(area, &mut buffer, &camera, &Highlights::default());

            // Node bodies as (left, right, top, bottom) in cells, found from the bracketed labels.
            let mut bodies = Vec::new();
            for row in 0..area.height {
                let mut open = None;
                for column in 0..area.width {
                    match buffer[(column, row)].symbol() {
                        "[" => open = Some(column),
                        "]" => {
                            if let Some(start) = open.take() {
                                bodies.push((
                                    f64::from(start),
                                    f64::from(column) + 1.0,
                                    f64::from(row),
                                    f64::from(row) + 1.0,
                                ));
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(bodies.len(), 5, "should find the body of every node");

            const MARGIN: f64 = 1e-6;
            const STEPS: usize = 64;
            let mut crossings = Vec::new();
            for primitive in &overlay_primitives {
                let OverlayPrimitive::Bezier(curve) = primitive else {
                    continue;
                };
                for step in 0..=STEPS {
                    let t = step as f64 / STEPS as f64;
                    let inverse = 1.0 - t;
                    let weight = [
                        inverse.powi(3),
                        3.0 * inverse.powi(2) * t,
                        3.0 * inverse * t.powi(2),
                        t.powi(3),
                    ];
                    let points = [curve.from, curve.control1, curve.control2, curve.to];
                    let x: f64 = weight.iter().zip(points).map(|(w, p)| w * p.0).sum();
                    let y: f64 = weight.iter().zip(points).map(|(w, p)| w * p.1).sum();
                    if let Some(body) = bodies.iter().find(|&&(left, right, top, bottom)| {
                        x > left + MARGIN && x < right - MARGIN && y > top && y < bottom
                    }) {
                        crossings.push(((curve.from, curve.to), *body));
                        break;
                    }
                }
            }
            assert!(
                crossings.is_empty(),
                "curves (from, to) should stay out of node bodies (left, right, top, bottom), \
                 but these run through one: {crossings:?}"
            );
        }

        #[test]
        fn test_curved_edges_report_overlay_primitives_instead_of_drawing_them() {
            let (text, overlay_primitives) = render_text(
                TestGraphs::domain_complex_dag(),
                LayoutMode::Curved,
                Rect::new(0, 0, 100, 30),
            );
            assert!(
                !text
                    .chars()
                    .any(|glyph| matches!(glyph, '\u{2800}'..='\u{28FF}')),
                "no edge dots should be drawn into the buffer:\n{text}"
            );
            assert!(!text.contains(['─', '│', '┼', '├', '┤', '┬', '┴']));
            assert!(
                overlay_primitives
                    .iter()
                    .any(|primitive| matches!(primitive, OverlayPrimitive::Bezier(_)))
            );
        }

        /// A chain with edges that skip several nodes, which gives each layer in between several
        /// routing lanes.
        fn chain_with_bypasses() -> MockDomainGraph {
            let mut graph = MockDomainGraph::new();
            let nodes: Vec<_> = (0..7).map(|_| graph.add_node(())).collect();
            for pair in nodes.windows(2) {
                graph.add_edge(pair[0], pair[1], ());
            }
            for (first, last) in [
                (0, 4),
                (0, 5),
                (0, 6),
                (1, 4),
                (1, 5),
                (1, 6),
                (2, 5),
                (2, 6),
                (3, 6),
            ] {
                graph.add_edge(nodes[first], nodes[last], ());
            }
            graph
        }

        /// A curved layout packs routing lanes on adjacent rows. Antiparallel edges already run
        /// half a row apart, so the extra rows a zoom policy that preserves incoming gaps would
        /// keep between other lanes only make the spacing look uneven; the layout must be the same
        /// whatever routing-to-routing gap the policy asks for.
        #[test]
        fn test_curved_layout_packs_routing_lanes_whatever_the_zoom_policy_asks() {
            let node_positions = |routing_routing_y: crate::layout_compaction::GapTransform| {
                let policy = GapPolicy {
                    routing_routing_y,
                    ..GapPolicy::default()
                };
                let mut engine = LayoutEngine::new(chain_with_bypasses());
                let anchor = engine.default_anchor().expect("should have graph nodes");
                let window = engine
                    .window_for(anchor, 400)
                    .expect("should build a window");
                let geometry = build_window_geometry_with_anchors(
                    window,
                    &policy,
                    LayoutMode::Curved,
                    |_| (5, 1),
                    |_| true,
                    |_| false,
                    |_| crate::layout::VerticalAnchor::Center,
                );
                let mut positions: Vec<_> = geometry
                    .graph
                    .node_weights()
                    .map(|node| (node.pos.x, node.pos.y, node.side_port_anchor.is_some()))
                    .collect();
                positions.sort();
                positions
            };
            assert_eq!(
                node_positions(|gap| gap),
                node_positions(|_| 0),
                "routing lanes should be packed the same way under a policy that keeps incoming gaps"
            );
        }

        /// A routing lane may pass a data node of its layer on the next row, the same spacing two
        /// lanes get, so lanes do not leave a blank row beside every node they pass.
        #[test]
        fn test_curved_layout_lets_a_routing_lane_pass_a_data_node_on_the_next_row() {
            let mut engine = LayoutEngine::new(chain_with_bypasses());
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 400)
                .expect("should build a window");
            let geometry = build_window_geometry_with_anchors(
                window,
                &GapPolicy::default(),
                LayoutMode::Curved,
                |_| (5, 1),
                |_| true,
                |_| false,
                |_| crate::layout::VerticalAnchor::Center,
            );
            let nodes: Vec<_> = geometry.graph.node_weights().collect();
            let closest = nodes
                .iter()
                .filter(|node| matches!(node.role, NodeRole::Data(_)))
                .flat_map(|data| {
                    nodes
                        .iter()
                        .filter(|other| {
                            matches!(other.role, NodeRole::Routing)
                                && other.side_port_anchor.is_none()
                                && other.pos.x == data.pos.x
                        })
                        .map(|other| (data.pos.y - other.pos.y).abs())
                })
                .min()
                .expect("should have a routing lane in a data layer");
            assert_eq!(
                closest, 1,
                "a lane should be able to pass a data node on the next row"
            );
        }

        #[test]
        fn test_curved_arrows_on_replicated_sources_and_sinks() {
            let mut graph = MockDomainGraph::new();
            let start = graph.add_node(());
            let end = graph.add_node(());
            for _ in 0..3 {
                let branch = graph.add_node(());
                graph.add_edge(start, branch, ());
                graph.add_edge(branch, end, ());
            }
            let mut engine = LayoutEngine::new(graph);
            engine
                .set_replicate_nodes(Some(Arc::new(move |node| node == start || node == end)))
                .expect("should replicate both ends");
            let (_, primitives) =
                render_engine(engine, LayoutMode::Curved, Rect::new(0, 0, 100, 20));
            let arrows = primitives
                .iter()
                .filter(|primitive| matches!(primitive, OverlayPrimitive::Arrow(_)))
                .count();
            assert_eq!(
                arrows, 6,
                "each branch should have an incoming and outgoing arrow"
            );
        }

        #[test]
        fn test_curved_edges_end_in_one_flank_arrowhead_each() {
            let (_, overlay_primitives) = render_text(
                TestGraphs::domain_simple_chain(),
                LayoutMode::Curved,
                Rect::new(0, 0, 100, 15),
            );
            let tips: Vec<_> = overlay_primitives
                .iter()
                .filter_map(|primitive| match primitive {
                    OverlayPrimitive::Arrow(mark) => Some(mark.tip),
                    _ => None,
                })
                .collect();
            let ends: Vec<_> = overlay_primitives
                .iter()
                .filter_map(|primitive| match primitive {
                    OverlayPrimitive::Bezier(curve) => Some(curve.to),
                    _ => None,
                })
                .collect();
            assert_eq!(tips.len(), 2, "a chain of three nodes has two edges");
            for tip in tips {
                assert!(
                    ends.contains(&tip),
                    "an arrowhead tip should rest on the end of a curve"
                );
            }
            let (rectilinear, _) = render_text(
                TestGraphs::domain_simple_chain(),
                LayoutMode::Rectilinear,
                Rect::new(0, 0, 100, 15),
            );
            assert!(!rectilinear.contains('▶'));
        }

        /// Every arrowhead should rest on the border of the node it points into. A loopback
        /// reaches its node through a flat stub and a turnaround curve that starts beyond the
        /// stub, so an arrowhead taken from the end of the curve alone floats a cell away from
        /// the node, beside the arrowheads of the other edges that arrive on that side.
        #[test]
        fn test_curved_arrowheads_rest_on_node_borders_including_loopbacks() {
            let mut graph = MockDomainGraph::new();
            let nodes: Vec<_> = (0..4).map(|_| graph.add_node(())).collect();
            for pair in nodes.windows(2) {
                graph.add_edge(pair[0], pair[1], ());
            }
            graph.add_edge(nodes[3], nodes[0], ());
            let mut engine = LayoutEngine::new(graph);
            engine.set_order_hint(Arc::new(|node| Some(node.index() as i64)));
            let (text, overlay_primitives) =
                render_engine(engine, LayoutMode::Curved, Rect::new(0, 0, 100, 20));

            // Node borders as (x, row), found from the bracketed labels.
            let mut borders = Vec::new();
            for (row, line) in text.lines().enumerate() {
                let mut open = None;
                for (column, symbol) in line.chars().enumerate() {
                    match symbol {
                        '[' => open = Some(column),
                        ']' => {
                            if let Some(start) = open.take() {
                                borders.push((start as f64, row));
                                borders.push((column as f64 + 1.0, row));
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(
                borders.len(),
                8,
                "should find both borders of 4 nodes:\n{text}"
            );

            let floating: Vec<_> = overlay_primitives
                .iter()
                .filter_map(|primitive| match primitive {
                    OverlayPrimitive::Arrow(mark) => Some(mark.tip),
                    _ => None,
                })
                .filter(|tip| {
                    !borders.iter().any(|&(x, row)| {
                        (tip.0 - x).abs() < 1e-9 && tip.1 > row as f64 && tip.1 < row as f64 + 1.0
                    })
                })
                .collect();
            assert!(
                floating.is_empty(),
                "arrowhead tips (x, y) should lie on a node border, but these do not: \
                 {floating:?}\n{text}"
            );
        }

        /// The edges of a node with an east hairpin, a west hairpin and a loop that leaves its east
        /// side and returns to its west side.
        fn hairpins_and_a_loop_around_the_node(
            _graph: &MockDomainGraph,
            edge: &EdgeIndex,
        ) -> EdgePorts {
            match edge.index() {
                0 => EdgePorts::new(NodeSide::East, NodeSide::East),
                1 => EdgePorts::new(NodeSide::West, NodeSide::West),
                _ => EdgePorts::default(),
            }
        }

        /// A side that carries edges in both directions shows exactly two attachment rows, a
        /// quarter row above and below its attachment row, and every edge on it joins one of
        /// them. A loop around a node leaves one side and returns to the other like any edge, so
        /// its ends follow the same rule instead of keeping the attachment row.
        #[test]
        fn test_a_loop_around_a_node_shares_the_two_rows_of_its_sides() {
            let mut graph = MockDomainGraph::new();
            let node = graph.add_node(());
            for _ in 0..3 {
                graph.add_edge(node, node, ());
            }
            let mut engine = LayoutEngine::new(graph);
            engine.set_edge_ports(hairpins_and_a_loop_around_the_node);
            let (text, overlay_primitives) =
                render_engine(engine, LayoutMode::Curved, Rect::new(0, 0, 80, 20));

            let (row, left, right) = text
                .lines()
                .enumerate()
                .find_map(|(row, line)| {
                    let left = line.chars().position(|symbol| symbol == '[')?;
                    let right = line.chars().position(|symbol| symbol == ']')?;
                    Some((row, left as f64, right as f64 + 1.0))
                })
                .expect("should draw the node");
            let attachment_row = row as f64 + 0.5;

            let arrows = overlay_primitives
                .iter()
                .filter(|primitive| matches!(primitive, OverlayPrimitive::Arrow(_)))
                .count();
            assert_eq!(
                arrows, 3,
                "each hairpin and the loop should end in an arrowhead:\n{text}"
            );
            let mut points = Vec::new();
            for primitive in &overlay_primitives {
                match primitive {
                    OverlayPrimitive::Line(segment) => points.extend([segment.from, segment.to]),
                    OverlayPrimitive::Bezier(curve) => points.extend([curve.from, curve.to]),
                    OverlayPrimitive::Arrow(mark) => points.push(mark.tip),
                    _ => {}
                }
            }
            for (side, border) in [("west", left), ("east", right)] {
                let mut rows: Vec<f64> = points
                    .iter()
                    .filter(|point| (point.0 - border).abs() < 0.03)
                    .map(|point| (point.1 - attachment_row) * 1e6)
                    .map(f64::round)
                    .map(|micro| micro / 1e6)
                    .collect();
                rows.sort_by(f64::total_cmp);
                rows.dedup();
                assert_eq!(
                    rows.len(),
                    2,
                    "the {side} side should show two attachment rows, not {rows:?}:\n{text}"
                );
                for row in rows {
                    assert!(
                        (row.abs() - EDGE_OFFSET_ROWS).abs() < 1e-5,
                        "the {side} side has a row {row} that is not a quarter row off the \
                         attachment row"
                    );
                }
            }
        }

        /// The edge between the two nodes of a twin pair, 0 -> 1 reading west to east and 1 -> 0
        /// leaving the west side of its source for the east side of its target.
        fn twin_edge_ports(_graph: &MockDomainGraph, edge: &EdgeIndex) -> EdgePorts {
            if edge.index() == 0 {
                EdgePorts::default()
            } else {
                EdgePorts::new(NodeSide::West, NodeSide::East)
            }
        }

        #[test]
        fn test_twin_curves_run_parallel_half_a_row_apart() {
            let mut graph = MockDomainGraph::new();
            let first = graph.add_node(());
            let second = graph.add_node(());
            graph.add_edge(first, second, ());
            graph.add_edge(second, first, ());
            let mut engine = LayoutEngine::new(graph);
            engine.set_edge_ports(twin_edge_ports);
            let (text, overlay_primitives) =
                render_engine(engine, LayoutMode::Curved, Rect::new(0, 0, 60, 12));
            let curves: Vec<_> = overlay_primitives
                .iter()
                .filter_map(|primitive| match primitive {
                    OverlayPrimitive::Bezier(curve) => Some(*curve),
                    _ => None,
                })
                .collect();
            // Side ports split each edge into three curves, which all run level on its own row.
            assert_eq!(curves.len(), 6, "each direction should be drawn:\n{text}");
            assert!(curves.iter().all(|curve| curve.from.1 == curve.to.1));
            let mut rows: Vec<f64> = curves.iter().map(|curve| curve.from.1).collect();
            rows.sort_by(f64::total_cmp);
            rows.dedup();
            assert_eq!(rows.len(), 2, "the two directions should use two rows");
            assert!(
                ((rows[1] - rows[0]) - 2.0 * EDGE_OFFSET_ROWS).abs() < 1e-9,
                "the rows should be half a row apart, not {}",
                rows[1] - rows[0]
            );
            let arrows = overlay_primitives
                .iter()
                .filter(|primitive| matches!(primitive, OverlayPrimitive::Arrow(_)))
                .count();
            assert_eq!(arrows, 2, "each direction should have its own arrowhead");
        }

        #[test]
        fn test_curve_leaves_a_node_from_its_border_at_its_row() {
            let area = Rect::new(0, 0, 60, 10);
            let (text, overlay_primitives) =
                render_text(TestGraphs::domain_simple_chain(), LayoutMode::Curved, area);
            assert!(
                overlay_primitives.len() >= 6,
                "side ports should split the chain edges:\n{text}"
            );
            let row_of = |label: &str| {
                text.lines()
                    .position(|line| line.contains(label))
                    .expect("should draw the node") as f64
                    + 0.5
            };
            let right_border = |label: &str| {
                let row = text.lines().find(|line| line.contains(label)).unwrap();
                (row.find(label).unwrap() + label.len()) as f64
            };
            let first = overlay_primitives
                .iter()
                .find_map(|edge| match edge {
                    OverlayPrimitive::Bezier(curve)
                        if (curve.from.0 - right_border("[ 0 ]")).abs() < 1e-9 =>
                    {
                        Some(curve)
                    }
                    _ => None,
                })
                .expect("a curve should leave the first node's right border");
            assert_eq!(first.from.1, row_of("[ 0 ]"));
        }

        #[test]
        fn test_curved_geometry_keeps_data_layers_in_columns_with_side_ports() {
            let graph = TestGraphs::domain_strut(4, 3);
            let mut engine = LayoutEngine::new(graph);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let assembled_nodes = window.graph.node_count();
            let assembled_edges = window.graph.edge_count();
            let geometry = build_window_geometry_with_anchors(
                window,
                &GapPolicy::default(),
                LayoutMode::Curved,
                |role| match role {
                    NodeRole::Data(_) => (5, 1),
                    _ => (1, 1),
                },
                |_| true,
                |_| false,
                |_| crate::layout::VerticalAnchor::Center,
            );
            assert!(geometry.graph.node_count() > assembled_nodes);
            assert!(geometry.graph.edge_count() > assembled_edges);
            let mut column_of_layer = HashMap::new();
            for node in geometry.graph.node_weights() {
                if let NodeRole::Data(_) = node.role
                    && let Some(layer) = node.layer
                {
                    assert_eq!(
                        *column_of_layer.entry(layer).or_insert(node.pos.x),
                        node.pos.x,
                        "layer {layer} should stay in one column"
                    );
                }
            }
            for edge in geometry.graph.edge_indices() {
                let (source, target) = geometry.graph.edge_endpoints(edge).unwrap();
                let (left, right) = (&geometry.graph[source], &geometry.graph[target]);
                assert!(
                    (left.pos.x - right.pos.x).abs()
                        >= i64::try_from((left.size.0 + right.size.0) / 2).unwrap(),
                    "an edge's ends should not overlap horizontally"
                );
            }
        }

        #[test]
        fn test_curved_side_ports_stay_tied_to_their_node_at_or_beyond_its_border() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_extended_diamond());
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let geometry = build_window_geometry_with_anchors(
                window,
                &GapPolicy::default(),
                LayoutMode::Curved,
                |role| match role {
                    NodeRole::Data(index) if index.index() % 2 == 0 => (11, 1),
                    NodeRole::Data(_) => (3, 1),
                    _ => (1, 1),
                },
                |_| true,
                |_| false,
                |_| crate::layout::VerticalAnchor::Center,
            );
            for node in geometry.graph.node_weights() {
                if node.side_port_offset != 0 {
                    let anchor = node
                        .side_port_anchor
                        .expect("should link a side port to its data node");
                    assert_eq!(
                        node.pos.x,
                        geometry.graph[anchor].pos.x + node.side_port_offset
                    );
                    assert_eq!(node.pos.y, geometry.graph[anchor].pos.y);
                    let rect = geometry.graph[anchor].rect(WorldPos::ZERO);
                    // A port clears wider nodes of its layer, so it may sit beyond the cell
                    // beside its node's border but never inside the node.
                    if node.side_port_offset < 0 {
                        assert!(node.pos.x <= rect.min.x - 1);
                    } else {
                        assert!(node.pos.x >= rect.max.x + 1);
                    }
                }
            }
        }

        #[test]
        fn test_curved_linear_chain_respects_two_cell_floor_and_gap_policy() {
            for (policy_gap, expected_gap) in [(1, 2), (2, 2), (5, 5)] {
                let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
                let anchor = engine.default_anchor().expect("should have graph nodes");
                let window = engine
                    .window_for(anchor, 200)
                    .expect("should build a window");
                let gap_policy = GapPolicy {
                    data_data_x: match policy_gap {
                        5 => |_| 5,
                        2 => |_| 2,
                        _ => |_| 1,
                    },
                    ..GapPolicy::default()
                };
                let geometry = build_window_geometry_with_anchors(
                    window,
                    &gap_policy,
                    LayoutMode::Curved,
                    |role| match role {
                        NodeRole::Data(_) => (5, 1),
                        _ => (1, 1),
                    },
                    |_| true,
                    |_| false,
                    |_| crate::layout::VerticalAnchor::Center,
                );
                let mut boxes: Vec<_> = geometry
                    .graph
                    .node_weights()
                    .filter(|node| matches!(node.role, NodeRole::Data(_)))
                    .map(|node| node.rect(WorldPos::ZERO))
                    .collect();
                boxes.sort_by_key(|rect| rect.min.x);
                for pair in boxes.windows(2) {
                    assert_eq!(pair[1].min.x - pair[0].max.x - 1, expected_gap);
                }
            }
        }

        #[test]
        fn test_curved_dummies_get_side_ports_like_data_nodes() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_skip_layer());
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 200)
                .expect("should build a window");
            let geometry = build_window_geometry_with_anchors(
                window,
                &GapPolicy::default(),
                LayoutMode::Curved,
                |role| match role {
                    NodeRole::Data(_) => (5, 1),
                    _ => (1, 1),
                },
                |_| true,
                |_| false,
                |_| crate::layout::VerticalAnchor::Center,
            );
            let graph = &geometry.graph;
            let dummies: Vec<_> = graph
                .node_indices()
                .filter(|&index| {
                    graph[index].role == NodeRole::Routing
                        && graph[index].side_port_anchor.is_none()
                })
                .collect();
            assert!(!dummies.is_empty(), "the skip edge should leave a dummy");
            for dummy in dummies {
                let ports: Vec<_> = graph
                    .node_indices()
                    .filter(|&index| graph[index].side_port_anchor == Some(dummy))
                    .collect();
                assert_eq!(ports.len(), 2, "a dummy should get a left and a right port");
                for port in ports {
                    assert_eq!(graph[port].pos.y, graph[dummy].pos.y);
                    assert_eq!(
                        graph[port].pos.x,
                        graph[dummy].pos.x + graph[port].side_port_offset
                    );
                    assert!(graph[port].side_port_offset.abs() >= 1);
                }
            }
        }

        #[test]
        fn test_curved_loopbacks_keep_their_data_anchor() {
            let mut graph = MockDomainGraph::new();
            let nodes: Vec<_> = (0..4).map(|_| graph.add_node(())).collect();
            for pair in nodes.windows(2) {
                graph.add_edge(pair[0], pair[1], ());
            }
            graph.add_edge(nodes[3], nodes[0], ());
            let mut engine = LayoutEngine::new(graph);
            engine.set_order_hint(Arc::new(|node| Some(node.index() as i64)));
            let window = engine
                .window_for(nodes[0], 200)
                .expect("should build a window");
            let geometry = build_window_geometry_with_anchors(
                window,
                &GapPolicy::default(),
                LayoutMode::Curved,
                |role| match role {
                    NodeRole::Data(_) => (5, 1),
                    _ => (1, 1),
                },
                |_| true,
                |_| false,
                |_| crate::layout::VerticalAnchor::Center,
            );
            let loops: Vec<_> = geometry
                .graph
                .edge_indices()
                .filter(|&edge| geometry.graph[edge].in_layer_side.is_some())
                .collect();
            assert!(
                !loops.is_empty(),
                "the backward edge should create loop edges"
            );
            for edge in loops {
                let (first, second) = geometry
                    .graph
                    .edge_endpoints(edge)
                    .expect("should have both ends");
                let roles = [&geometry.graph[first].role, &geometry.graph[second].role];
                assert!(
                    roles.iter().any(|role| matches!(role, NodeRole::Data(_)))
                        && roles.iter().any(|role| matches!(role, NodeRole::Routing)),
                    "a loop edge joins a data anchor to the routing node it returns to"
                );
            }
        }

        #[test]
        fn test_wider_drop_gets_wider_column_gap() {
            let layer_gap = |width: usize| {
                let mut engine = LayoutEngine::new(TestGraphs::domain_strut(2, width));
                let anchor = engine.default_anchor().expect("should have graph nodes");
                let window = engine
                    .window_for(anchor, 200)
                    .expect("should build a window");
                let geometry = build_window_geometry_with_anchors(
                    window,
                    &GapPolicy::default(),
                    LayoutMode::Curved,
                    |role| match role {
                        NodeRole::Data(_) => (5, 1),
                        _ => (1, 1),
                    },
                    |_| true,
                    |_| false,
                    |_| crate::layout::VerticalAnchor::Center,
                );
                let columns: std::collections::BTreeSet<i64> = geometry
                    .graph
                    .node_weights()
                    .map(|node| node.pos.x)
                    .collect();
                columns.last().unwrap() - columns.first().unwrap()
            };
            assert!(layer_gap(6) > layer_gap(1));
        }
    }

    mod parallel_edge_highlights {
        use petgraph::graph::EdgeIndex;
        use ratatui::style::Color;

        use super::*;
        use crate::edge_ports::{EdgePorts, NodeSide, PortedEdge};

        const EAST_TO_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);
        const WEST_TO_WEST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::West);

        /// The first parallel edge reads west to east; the second leaves and enters by the east
        /// side, so it detours around its target.
        fn ports_by_edge_index(_graph: &MockDomainGraph, edge: &EdgeIndex) -> EdgePorts {
            if edge.index() == 0 {
                EdgePorts::default()
            } else {
                EAST_TO_EAST
            }
        }

        fn both_sides_west(_graph: &MockDomainGraph, edge: &EdgeIndex) -> EdgePorts {
            if edge.index() == 0 {
                WEST_TO_WEST
            } else {
                EAST_TO_EAST
            }
        }

        fn only_east_to_east(_graph: &MockDomainGraph, _edge: &EdgeIndex) -> EdgePorts {
            EAST_TO_EAST
        }

        /// The cells painted red when `selector` is highlighted on two nodes joined by two
        /// parallel edges whose ports `ports_of` assigns.
        fn red_cells(
            ports_of: fn(&MockDomainGraph, &EdgeIndex) -> EdgePorts,
            edge_count: usize,
            selector: impl Fn(NodeIndex, NodeIndex) -> EdgeSelector<NodeIndex>,
        ) -> HashSet<(u16, u16)> {
            let mut domain_graph = MockDomainGraph::new();
            let source = domain_graph.add_node(());
            let target = domain_graph.add_node(());
            for _ in 0..edge_count {
                domain_graph.add_edge(source, target, ());
            }
            assert_eq!(
                domain_graph.edge_count(),
                edge_count,
                "should keep every parallel edge"
            );
            let mut engine = LayoutEngine::new(domain_graph);
            engine.set_edge_ports(ports_of);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 20)
                .expect("should build a window");
            let visual = FixedSizeVisual { size: (5, 1) };
            let camera = Camera {
                anchor,
                anchor_door: None,
                anchor_fraction: (0.5, 0.5),
                anchor_screen: (20, 10),
                hard_zone: 2,
            };
            let highlights = Highlights {
                styles: vec![(
                    HighlightKind::Edge(selector(source, target)),
                    PathStyle::new(Color::Red),
                )],
                ..Highlights::default()
            };
            let area = Rect::new(0, 0, 60, 20);
            let mut buffer = Buffer::empty(area);
            GraphPainter::new(window, engine.graph(), &visual).render(
                area,
                &mut buffer,
                &camera,
                &highlights,
            );
            let mut cells = HashSet::new();
            for y in 0..area.height {
                for x in 0..area.width {
                    if buffer[(x, y)].fg == Color::Red {
                        cells.insert((x, y));
                    }
                }
            }
            cells
        }

        fn exact(ports: EdgePorts) -> impl Fn(NodeIndex, NodeIndex) -> EdgeSelector<NodeIndex> {
            move |source, target| EdgeSelector::Exact(PortedEdge::new(source, target, ports))
        }

        fn between(source: NodeIndex, target: NodeIndex) -> EdgeSelector<NodeIndex> {
            EdgeSelector::Between { source, target }
        }

        #[test]
        fn test_exact_selector_lights_only_its_own_parallel_edge() {
            let forward = red_cells(ports_by_edge_index, 2, exact(EdgePorts::default()));
            let detour = red_cells(ports_by_edge_index, 2, exact(EAST_TO_EAST));

            assert!(!forward.is_empty(), "the forward edge should light up");
            assert!(!detour.is_empty(), "the detouring edge should light up");
            assert!(
                !detour.is_subset(&forward) && !forward.is_subset(&detour),
                "each parallel edge should light cells the other does not"
            );
        }

        #[test]
        fn test_node_pair_lights_the_forward_edge_and_not_its_parallel_edges() {
            let forward = red_cells(ports_by_edge_index, 2, exact(EdgePorts::default()));
            let pair = red_cells(ports_by_edge_index, 2, between);

            assert_eq!(
                pair, forward,
                "a bare node pair should light the west-to-east edge alone"
            );
        }

        #[test]
        fn test_node_pair_lights_the_only_edge_when_none_is_west_to_east() {
            let only = red_cells(only_east_to_east, 1, exact(EAST_TO_EAST));
            let pair = red_cells(only_east_to_east, 1, between);

            assert!(!only.is_empty());
            assert_eq!(pair, only);
        }

        #[test]
        fn test_node_pair_lights_nothing_when_parallel_edges_are_all_non_default() {
            let pair = red_cells(both_sides_west, 2, between);

            assert!(
                pair.is_empty(),
                "should not guess between two non-default parallel edges"
            );
        }

        #[test]
        fn test_exact_selector_for_an_absent_edge_lights_nothing() {
            let missing = red_cells(ports_by_edge_index, 2, exact(WEST_TO_WEST));

            assert!(missing.is_empty());
        }
    }
}
