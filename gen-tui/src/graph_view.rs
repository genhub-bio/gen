use std::{collections::HashMap, hash::Hash};

use petgraph::{
    graph::NodeIndex,
    visit::{
        GraphBase, IntoEdgeReferences, IntoEdges, IntoNeighborsDirected, IntoNodeIdentifiers,
        NodeCount, NodeIndexable, Visitable,
    },
};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style},
    widgets::{Block, StatefulWidget, Widget},
};

use crate::{
    assembly::AssembledLayout,
    crawl::{EagerSource, GraphSource},
    edge_ports::EdgeSelector,
    frame_index::{Direction, FrameIndex},
    geometry::{Point, WorldPos, WorldRect},
    graph_painter::{Camera, HighlightKind, Highlights, RenderedWindow, WindowScene, snap_camera},
    highlight_style::PathStyle,
    key_event::{KeyCode, KeyEvent},
    layout::NodeRole,
    layout_compaction::GapPolicy,
    layout_engine::{BatchId, LayoutEngine},
    layout_mode::LayoutMode,
    navigator::{CursorOverlay, CursorState, Navigator},
    node_renderer::NodeRenderer,
    overlay_primitive::OverlayPrimitive,
    theme::current_theme,
};

const DEFAULT_HARD_ZONE: u16 = 2;

/// Everything a [`WindowScene`] depends on besides the camera: which build of which world,
/// the zoom step (standing in for its `GapPolicy`, whose function pointers can't be compared),
/// and the renderer's node sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SceneKey {
    world_revision: u64,
    zoom_index: usize,
    size_generation: u64,
    layout_mode: LayoutMode,
}

/// A domain node's Sugiyama rank (layer) within an already-assembled window, if it's present
/// as a `NodeRole::Data` node there. `probe.graph`'s own `pos.x` is a layer ordinal, not a
/// pixel column (see `AssembledLayout`'s doc comment), so callers that need real pixel widths
/// pair this with `rank_widths`/`content_width_left_of_rank` instead of reading `pos` directly.
fn node_rank_in_window<G>(probe: &AssembledLayout, graph: &G, node: G::NodeId) -> Option<i32>
where
    G: GraphBase + NodeIndexable,
{
    let node_index = NodeIndex::new(<G as NodeIndexable>::to_index(graph, node));
    // The left-most copy of a replicated node stands for it.
    probe
        .graph
        .node_weights()
        .filter(|layout_node| matches!(layout_node.role, NodeRole::Data(domain_index) if domain_index == node_index))
        .filter_map(|layout_node| layout_node.layer)
        .min()
}

/// The widest node's pixel width (a dummy's size, for routing roles) per Sugiyama rank
/// present in `probe`. Used to estimate real pixel-column widths from `probe`'s rank-only
/// `AssembledLayout` before the real routing/compaction pass has run - see
/// `content_width_left_of_rank`.
fn rank_widths<G, V>(probe: &AssembledLayout, graph: &G, visual: &V) -> HashMap<i32, u64>
where
    G: NodeIndexable,
    V: NodeRenderer<G>,
{
    let mut width_by_rank: HashMap<i32, u64> = HashMap::new();
    for node in probe.graph.node_weights() {
        let Some(rank) = node.layer else { continue };
        let node_id = match node.role {
            NodeRole::Data(node_index) => {
                Some(<G as NodeIndexable>::from_index(graph, node_index.index()))
                    .filter(|node_id| visual.is_visible(node_id))
            }
            _ => None,
        };
        let width = match node_id {
            Some(node_id) => visual.get_node_size(&node_id).0,
            None => visual.get_dummy_size().0,
        };
        width_by_rank
            .entry(rank)
            .and_modify(|current| *current = (*current).max(width))
            .or_insert(width);
    }
    width_by_rank
}

/// Estimate the pixel width of complete ranks before `target_rank`.
fn content_width_left_of_rank(
    width_by_rank: &HashMap<i32, u64>,
    min_rank: i32,
    target_rank: i32,
) -> i64 {
    (min_rank..target_rank)
        .map(|rank| width_by_rank.get(&rank).copied().unwrap_or(1) as i64 + 1)
        .sum()
}

/// Shift a target right just enough to avoid clipping its first partially visible preceding rank.
///
/// The shift is bounded to one rank so distant preceding content cannot push the target off-screen
/// (the caller also drops it when even one rank is wider than the viewport).
/// A target whose own node already starts left of the viewport is not shifted at all: the caller
/// asked for it at a specific column, and a node deeper than that column (or wider than the
/// viewport) can only honor the request by being clipped.
fn min_shift_to_avoid_left_clip(
    width_by_rank: &HashMap<i32, u64>,
    min_rank: i32,
    target_rank: i32,
    left_of_col_x: i64,
) -> i64 {
    if left_of_col_x < 0 {
        return 0;
    }
    let boundary = left_of_col_x;
    let mut shift = 0;
    let mut cumulative = 0i64;
    let mut rank = target_rank - 1;
    while rank >= min_rank {
        let width = width_by_rank.get(&rank).copied().unwrap_or(1) as i64 + 1;
        if cumulative + width > boundary {
            let hidden = cumulative + width - boundary;
            if hidden < width {
                shift += hidden;
            }
            break;
        }
        cumulative += width;
        rank -= 1;
    }
    shift
}

/// Navigation, camera, zoom, and highlighting state retained between renders.
///
/// `zoom_index` is an opaque position into whatever renderer/`GapPolicy` table the owning
/// application maintains - `gen-tui` has no notion of which concrete zoom levels
/// exist; it only tracks which position in that (external) table this view is currently
/// showing, and applies `gap_policy` as told.
#[derive(Clone)]
pub struct GraphViewState<N> {
    pub frame: FrameIndex<N>,
    pub cursor: CursorState<N>,
    pub camera: Option<Camera<N>>,
    /// How far `move_by_terminal` has panned `camera.anchor_screen` since `frame` was painted,
    /// in screen space. Maps a position on the next frame back onto `frame`, whose rects still
    /// sit where the last render put them.
    pan_since_render: (i64, i64),
    pub zoom_index: usize,
    /// Minimum inter-node gap for each axis - the current zoom level's target distance,
    /// enforced by compaction (see `layout_compaction::compact_layout_with_vertical_placement`).
    pub gap_policy: GapPolicy,
    /// How edges are routed and drawn. Changing it rebuilds the geometry on the next render.
    pub layout_mode: LayoutMode,
    /// Overlay primitives the last render left for the caller to draw, in cell units relative to the
    /// top-left of the buffer rendered into. Only the curved layout mode fills it; see
    /// [`OverlayPrimitive`].
    pub overlay_primitives: Vec<OverlayPrimitive>,
    pub highlights: Highlights<N>,
    /// The area passed to the most recent `GraphView::render` call. Used for click-to-world
    /// conversion and the `snap_camera` hard-zone boundary - facts knowable only from the
    /// last time this view was actually rendered, not a cached geometry.
    last_area: Rect,
    go_to_pending: bool,
    go_to_snap_left: bool,
    /// A snap-left go-to has framed the camera: draw the whole window against the left margin
    /// whenever it fits the area, so what precedes the target is not hidden for nothing. It is
    /// kept across renders because the area (a resized notebook output) and the routed scene
    /// (rectilinear text against curved PNG) both change what fits. Anything that moves the
    /// camera ends it.
    frames_whole_window: bool,
    /// Aim the camera at wherever the cursor snaps to on the next render; see
    /// `follow_cursor_after_snap`.
    camera_follows_cursor: bool,
    /// A node and column the cursor was deliberately put on even though the renderer lists it
    /// as no cursor stop (the ellipsis of a truncated node); see `rest_cursor_on_column`.
    cursor_rest: Option<(N, i64)>,
    /// Batch whose world produced `frame`.
    last_batch: Option<BatchId>,
    /// Cursor state restored if an explicit jump cannot construct its requested world.
    go_to_previous_cursor: Option<CursorState<N>>,
    /// Independent overview views center each newly observed active world.
    center_world_on_change: bool,
    /// The active world's routed geometry, reused until its key changes so panning, cursor
    /// moves, highlights, and resizes only re-place and repaint it.
    scene: Option<(SceneKey, WindowScene)>,
    /// How many scenes this view has built. See `geometry_revision`.
    geometry_revision: u64,
}

impl<N> Default for GraphViewState<N> {
    fn default() -> Self {
        Self {
            frame: FrameIndex::empty(),
            cursor: CursorState::default(),
            camera: None,
            pan_since_render: (0, 0),
            zoom_index: 0,
            gap_policy: GapPolicy::default(),
            layout_mode: LayoutMode::default(),
            overlay_primitives: Vec::new(),
            highlights: Highlights::default(),
            last_area: Rect::new(0, 0, 0, 0),
            go_to_pending: false,
            go_to_snap_left: false,
            frames_whole_window: false,
            camera_follows_cursor: false,
            cursor_rest: None,
            last_batch: None,
            go_to_previous_cursor: None,
            center_world_on_change: false,
            scene: None,
            geometry_revision: 0,
        }
    }
}

impl<N> GraphViewState<N> {
    pub fn new() -> Self {
        Self::default()
    }
}

impl<N: Copy + Eq + Hash + Ord> GraphViewState<N> {
    /// The area the most recent `GraphView::render` call drew the graph into, inside any block.
    pub const fn last_area(&self) -> Rect {
        self.last_area
    }

    /// The width of the area passed to the most recent `GraphView::render` call. Lets a caller
    /// outside `render()` compute the same fixed budget for an explicit world activation.
    pub fn last_area_width(&self) -> u16 {
        self.last_area.width
    }

    /// Changes exactly when a render routed and compacted the window anew: the active world,
    /// the zoom step, or the renderer's `size_generation` changed. Anything placed relative to
    /// the geometry rather than the camera only needs recomputing when this moves.
    #[cfg(test)]
    pub(crate) fn geometry_revision(&self) -> u64 {
        self.geometry_revision
    }

    /// Discard per-frame products so this state can be reused as an independent view of the
    /// layout engine's active world.
    #[cfg(test)]
    pub(crate) fn reset_render_state(&mut self) {
        self.frame = FrameIndex::empty();
        self.camera = None;
        self.pan_since_render = (0, 0);
        self.last_batch = None;
        self.center_world_on_change = true;
    }

    /// Returns true when the cursor is visible (keyboard-driven mode).
    pub fn is_cursor_visible(&self) -> bool {
        self.cursor.visible
    }

    /// Hide the cursor and let the camera move freely. The cursor still tracks its node so
    /// it is ready when switching back.
    pub fn hide_cursor(&mut self) {
        self.cursor.visible = false;
    }

    /// Show the cursor and re-enable camera-following.
    pub fn show_cursor(&mut self) {
        self.cursor.visible = true;
    }

    /// Jump to a specific node at a fractional offset within it. Shows the cursor and queues
    /// a one-shot viewport centering for the next render (see `GraphView::render`'s go-to
    /// handling).
    pub fn go_to_node(&mut self, node: N, offset: (f64, f64)) {
        if !self.go_to_pending {
            self.go_to_previous_cursor = Some(self.cursor);
        }
        self.cursor.set_node(node, offset);
        self.cursor.visible = true;
        self.go_to_pending = true;
    }

    /// Jump to the door from `boundary` to `target`, both of which belong to the layout engine's
    /// active world (`target` being the node beyond it), centering it on the next render. This is
    /// where a cursor lands after going through the door at the other end of that edge.
    pub fn go_to_door(&mut self, boundary: N, target: N) {
        if !self.go_to_pending {
            self.go_to_previous_cursor = Some(self.cursor);
        }
        self.cursor.set_door(boundary, target, (0.5, 0.5));
        self.cursor.visible = true;
        self.go_to_pending = true;
    }

    /// Request that the next pending go-to snap left rather than center. Call immediately after
    /// `go_to_node`.
    pub fn queue_snap_left(&mut self) {
        self.go_to_snap_left = true;
    }

    /// Keep a camera anchored on the cursor's node on the cursor's column once the next render
    /// has snapped the cursor onto the renderer's cursor columns. A zoom change places the
    /// cursor on the column its sequence offset maps to, which the renderer may then move; the
    /// camera follows so the cursor stays on the screen cell it was on.
    pub fn follow_cursor_after_snap(&mut self) {
        self.camera_follows_cursor = true;
    }

    /// Let the cursor stay on `column` of `node` even if the renderer lists it as no cursor
    /// stop. A go-to or zoom whose target sits in a truncated node's hidden middle aims at the
    /// ellipsis, and snapping the cursor to a neighboring base would put it somewhere else
    /// than the highlight on that target. Only as long as the cursor is still on that column,
    /// so any move releases it.
    pub fn rest_cursor_on_column(&mut self, node: N, column: i64) {
        self.cursor_rest = Some((node, column));
    }

    /// Whether the cursor is still where `rest_cursor_on_column` put it, within `rect`.
    fn cursor_rests_in(&mut self, rect: WorldRect) -> bool {
        let Some((node, column)) = self.cursor_rest else {
            return false;
        };
        let resting = self.cursor.node == Some(node)
            && rect.point_at_fraction(self.cursor.fractional).x - rect.left() == column;
        if !resting {
            self.cursor_rest = None;
        }
        resting
    }

    /// Pan the camera by a drag delta expressed in terminal coordinates, hiding the cursor
    /// (free-camera mode). The Y-axis flip (world Y+ is up, terminal Y+ is down) is handled
    /// here so callers can pass raw terminal deltas directly, matching `terminal_to_screen`
    /// (X unflipped, Y flipped). Applied immediately, no easing.
    pub fn move_by_terminal(&mut self, terminal_delta_x: i16, terminal_delta_y: i16) {
        self.hide_cursor();
        self.frames_whole_window = false;
        let world_delta_x = terminal_delta_x as i64;
        let world_delta_y = -(terminal_delta_y as i64);
        if let Some(camera) = &mut self.camera {
            camera.anchor_screen.0 += world_delta_x;
            camera.anchor_screen.1 += world_delta_y;
            self.pan_since_render.0 += world_delta_x;
            self.pan_since_render.1 += world_delta_y;
        }
    }

    /// Query (no mutation) whether a click at the given terminal coordinates hits a wormhole
    /// (`NodeRole::Wormhole`) stub, returning `(boundary_node, target_node)` if so - the local
    /// node the stub is attached to, and the off-screen domain node it leads to. Callers that
    /// want click-to-teleport should check this *before* `handle_click` - a hit here means the
    /// click needs engine-level handling (which world to load, forced inclusion, etc., none of
    /// which `GraphViewState` has access to) instead of ordinary cursor placement.
    pub fn wormhole_hit(&self, terminal_x: u16, terminal_y: u16) -> Option<(N, N)> {
        let screen = self.terminal_to_screen(terminal_x, terminal_y)?;
        let point = crate::geometry::Point::new(screen.0, screen.1);
        let area = WorldRect::from_coords(
            0,
            0,
            (self.last_area.width as i64).saturating_sub(1),
            (self.last_area.height as i64).saturating_sub(1),
        );
        self.frame.door_hit(point, area)
    }

    /// Query (without mutation) the domain node at the given terminal coordinates and the
    /// clicked fractional position within it. Coordinates are interpreted relative to this
    /// state's most recently rendered area.
    pub fn node_hit(&self, terminal_x: u16, terminal_y: u16) -> Option<(N, (f64, f64))> {
        let screen = self.terminal_to_screen(terminal_x, terminal_y)?;
        self.frame
            .hit(crate::geometry::Point::new(screen.0, screen.1))
    }

    /// Handle a click at the given terminal coordinates.
    ///
    /// - If a placed node occupies the clicked cell: places the cursor on that node (on its
    ///   cursor row when the renderer restricts it to one, whichever row was clicked),
    ///   switches to cursor-anchored mode, and returns `true`.
    /// - Otherwise: switches to free-camera mode and returns `false`.
    pub fn handle_click(&mut self, terminal_x: u16, terminal_y: u16) -> bool {
        let hit = self
            .terminal_to_screen(terminal_x, terminal_y)
            .and_then(|(x, y)| self.frame.hit_stop(Point::new(x, y)));
        match hit {
            Some((stop, frac)) => {
                self.cursor.set_stop(stop, frac);
                self.cursor.hold_to_cursor_content(&self.frame);
                self.show_cursor();
                self.rebase_camera_to_cursor();
                true
            }
            None => {
                self.hide_cursor();
                false
            }
        }
    }

    /// Rebase a free camera onto the closest visible node without moving the hidden cursor or
    /// the content, so a drag keeps the anchor on a node that is still on screen.
    ///
    /// `frame` still holds the last render's positions, so the camera's anchor pixel is looked
    /// up there by undoing the pan since that render. The closest node's nearest cell to it
    /// becomes the new anchor, pinned where the pan will draw that cell, which keeps the
    /// content moving exactly with the pointer however many drags arrive between renders.
    pub fn rebase_camera_to_closest_node(&mut self) {
        let Some(camera) = self.camera else {
            return;
        };
        let (pan_x, pan_y) = self.pan_since_render;
        let query = Point::new(
            camera.anchor_screen.0 - pan_x,
            camera.anchor_screen.1 - pan_y,
        );
        self.rebase_camera_near(query);
    }

    /// Rebase a camera whose anchor has been dragged off screen onto the cell of the node
    /// nearest the middle of the view, leaving the content where it is. A zoom change redraws
    /// nodes about the anchor, so an anchor far outside the view would carry what is being
    /// looked at away with it.
    pub fn keep_camera_anchor_on_screen(&mut self) {
        let Some(camera) = self.camera else {
            return;
        };
        let (pan_x, pan_y) = self.pan_since_render;
        let (anchor_x, anchor_y) = (
            camera.anchor_screen.0 - pan_x,
            camera.anchor_screen.1 - pan_y,
        );
        let on_screen = (0..self.last_area.width as i64).contains(&anchor_x)
            && (0..self.last_area.height as i64).contains(&anchor_y);
        if on_screen {
            return;
        }
        let query = Point::new(
            self.last_area.width as i64 / 2 - pan_x,
            self.last_area.height as i64 / 2 - pan_y,
        );
        self.rebase_camera_near(query);
    }

    /// Keep the camera's anchor at the same place relative to the area's middle when the area
    /// is resized between renders. The camera is only placed when it is created, so a notebook
    /// widget that renders at a default size and is then resized to fit its output would
    /// otherwise leave the graph pinned to the old row, mostly off screen. Screen y counts up
    /// from the bottom, so the anchor moves by the change in half the height. A camera framed
    /// from the left keeps its column; one that was centered stays centered.
    fn follow_area_resize(&mut self, previous: Rect, current: Rect) {
        let Some(camera) = &mut self.camera else {
            return;
        };
        if previous.height == 0 || previous.width == 0 {
            return;
        }
        camera.anchor_screen.1 += current.height as i64 / 2 - previous.height as i64 / 2;
        if camera.anchor_screen.0 == previous.width as i64 / 2 {
            camera.anchor_screen.0 = current.width as i64 / 2;
        }
    }

    /// Anchor the camera on the cell nearest `query` (a point of `frame`), pinned where the
    /// pan since that render draws it.
    fn rebase_camera_near(&mut self, query: Point<i64>) {
        let Some(camera) = self.camera else {
            return;
        };
        let (pan_x, pan_y) = self.pan_since_render;
        let Some(node) = self.frame.closest(query) else {
            return;
        };
        let Some(rect) = self.frame.rect_of(node) else {
            return;
        };
        let pinned = rect.find_closest_cell(query);
        self.camera = Some(Camera {
            anchor: node,
            anchor_door: None,
            anchor_fraction: rect.fraction_of(pinned),
            anchor_screen: (pinned.x + pan_x, pinned.y + pan_y),
            hard_zone: camera.hard_zone,
        });
    }

    /// Convert terminal coordinates to `frame`'s screen space (origin at `last_area`'s
    /// bottom-left, Y-up), the inverse of the flip `CursorOverlay`/the painter apply.
    fn terminal_to_screen(&self, terminal_x: u16, terminal_y: u16) -> Option<(i64, i64)> {
        let area = self.last_area;
        if area.width == 0
            || area.height == 0
            || terminal_x < area.x
            || terminal_x >= area.x + area.width
            || terminal_y < area.y
            || terminal_y >= area.y + area.height
        {
            return None;
        }
        let screen_x = (terminal_x - area.x) as i64;
        let screen_y = (area.height - 1 - (terminal_y - area.y)) as i64;
        Some((screen_x, screen_y))
    }

    /// Convert a position in `frame`'s screen space (origin at `last_area`'s bottom-left,
    /// Y-up) to terminal coordinates, the inverse of `terminal_to_screen`. Returns `None`
    /// when the position falls outside the area rendered on the last call to
    /// `GraphView::render`, matching `terminal_to_screen`'s bounds check.
    pub fn screen_to_terminal(&self, x: i64, y: i64) -> Option<(u16, u16)> {
        let area = self.last_area;
        if area.width == 0
            || area.height == 0
            || x < 0
            || y < 0
            || x >= area.width as i64
            || y >= area.height as i64
        {
            return None;
        }
        let terminal_x = area.x + x as u16;
        let terminal_y = area.y + (area.height - 1 - y as u16);
        Some((terminal_x, terminal_y))
    }

    /// The door the cursor sits on when `delta` (negative left, positive right) is the move that
    /// takes it through that door, as `(boundary, target)`: away from the boundary. Any other
    /// move leaves the door like it leaves a node.
    fn door_exit(&self, delta: i64) -> Option<(N, N)> {
        let (boundary, target) = self.cursor.door?;
        let door = self.frame.door(boundary, target)?;
        let exit = if delta > 0 {
            Direction::Right
        } else {
            Direction::Left
        };
        (door.exit_direction() == exit).then_some((boundary, target))
    }

    /// Handle keyboard events for graph navigation and control. Returns the wormhole reached
    /// by a navigation key, if any; the owning application performs the engine-level world
    /// activation because `GraphViewState` deliberately does not own a `LayoutEngine`.
    pub fn handle_key_event(&mut self, key: KeyEvent) -> Result<Option<(N, N)>, String> {
        match key.code {
            KeyCode::Left | KeyCode::Char('h') => {
                if let Some(wormhole) = self.door_exit(-1) {
                    return Ok(Some(wormhole));
                }
                Navigator::move_horizontal(&mut self.cursor, -1, &self.frame)?;
                self.rebase_camera_to_cursor();
            }
            KeyCode::Right | KeyCode::Char('l') => {
                if let Some(wormhole) = self.door_exit(1) {
                    return Ok(Some(wormhole));
                }
                Navigator::move_horizontal(&mut self.cursor, 1, &self.frame)?;
                self.rebase_camera_to_cursor();
            }
            // Note: in world/screen coordinates, Y increases upward.
            KeyCode::Up | KeyCode::Char('k') => {
                Navigator::move_vertical(&mut self.cursor, 1, &self.frame)?;
                self.rebase_camera_to_cursor();
            }
            KeyCode::Down | KeyCode::Char('j') => {
                Navigator::move_vertical(&mut self.cursor, -1, &self.frame)?;
                self.rebase_camera_to_cursor();
            }
            _ => (),
        }
        Ok(None)
    }

    /// Move the cursor to the next stop to its right (`forward`) or left, as listed per node
    /// by `stops` in columns from the node's left edge, and center the camera on it.
    /// See `Navigator::move_to_stop`. The search stays within the active batch: it does not
    /// pass through wormhole doors, so it fails and leaves the cursor in place when no
    /// placed node ahead has a stop.
    pub fn move_cursor_to_stop(
        &mut self,
        forward: bool,
        stops: impl Fn(N) -> Vec<i64>,
    ) -> Result<(), String> {
        let direction = if forward {
            Direction::Right
        } else {
            Direction::Left
        };
        Navigator::move_to_stop(&mut self.cursor, direction, &self.frame, stops)?;
        self.cursor.visible = true;
        self.anchor_camera_on_cursor((
            self.last_area.width as i64 / 2,
            self.last_area.height as i64 / 2,
        ));
        Ok(())
    }

    /// The cursor's cell in the last render's screen space, if its node was placed.
    fn cursor_screen_point(&self) -> Option<WorldPos> {
        let rect = self.frame.stop_rect(self.cursor.stop()?)?;
        Some(rect.point_at_fraction(self.cursor.fractional))
    }

    /// Rebase the camera's anchor onto the cursor's current node, pinning it at the screen
    /// position the cursor already occupies (so nothing visually jumps), then let
    /// `snap_camera` push it back if the cursor has crossed into the hard zone.
    fn rebase_camera_to_cursor(&mut self) {
        let Some(point) = self.cursor_screen_point() else {
            return;
        };
        let screen = (point.x, point.y);
        let hard_zone = self.hard_zone();
        self.anchor_camera_on_cursor(snap_camera(screen, self.last_area, screen, hard_zone));
    }

    fn hard_zone(&self) -> u16 {
        self.camera
            .map(|camera| camera.hard_zone)
            .unwrap_or(DEFAULT_HARD_ZONE)
    }

    /// Anchor the camera on the cursor's cell and draw that cell at `anchor_screen`.
    fn anchor_camera_on_cursor(&mut self, anchor_screen: (i64, i64)) {
        let (anchor, anchor_door) = match (self.cursor.node, self.cursor.door) {
            (Some(node), _) => (node, None),
            (None, Some((boundary, target))) => (boundary, Some(target)),
            (None, None) => return,
        };
        let hard_zone = self.hard_zone();
        let anchor_screen = if let Some(copy) = self.cursor.copy {
            let copy_rect = self
                .frame
                .stop_rect(crate::frame_index::Stop::Copy(anchor, copy));
            let representative = self.frame.rect_of(anchor);
            match (copy_rect, representative) {
                (Some(copy_rect), Some(representative)) => {
                    let copy_point = copy_rect.point_at_fraction(self.cursor.fractional);
                    let representative_point =
                        representative.point_at_fraction(self.cursor.fractional);
                    (
                        anchor_screen.0 - (copy_point.x - representative_point.x),
                        anchor_screen.1 - (copy_point.y - representative_point.y),
                    )
                }
                _ => anchor_screen,
            }
        } else {
            anchor_screen
        };
        self.frames_whole_window = false;
        self.pan_since_render = (0, 0);
        self.camera = Some(Camera {
            anchor,
            anchor_door,
            anchor_fraction: self.cursor.fractional,
            anchor_screen,
            hard_zone,
        });
    }

    /// Pick the next accent color from the theme (slots 0x08-0x0F), cycling sequentially
    /// after each call.
    pub fn next_accent_color(&self) -> Color {
        let theme = current_theme();
        const ACCENTS: [usize; 8] = [0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F];
        let accent_colors: Vec<Color> = ACCENTS.iter().map(|&slot| theme[slot]).collect();

        let last_index = self.highlights.styles.iter().rev().find_map(|(_, style)| {
            accent_colors
                .iter()
                .position(|&candidate| candidate == style.color)
        });

        let next_index = match last_index {
            None => 0,
            Some(last) => {
                let next = (last + 1) % 8;
                if next == 0 {
                    log::warn!("all 8 accent colors have been used; cycling back to the first");
                }
                next
            }
        };

        accent_colors[next_index]
    }

    pub fn set_node_highlight(&mut self, node: N, style: PathStyle) {
        self.highlights
            .styles
            .push((HighlightKind::Node(node), style));
    }

    /// Highlight one edge, named in full by an [`PortedEdge`](crate::edge_ports::PortedEdge) or, as a `(source, target)` pair, by
    /// its endpoints alone (see [`EdgeSelector`] for which edge that picks).
    pub fn set_edge_highlight(&mut self, edge: impl Into<EdgeSelector<N>>, style: PathStyle) {
        self.highlights
            .styles
            .push((HighlightKind::Edge(edge.into()), style));
    }

    pub fn set_cell_highlight(
        &mut self,
        node: N,
        first_cell: (i64, i64),
        last_cell: (i64, i64),
        style: PathStyle,
    ) {
        self.highlights.styles.push((
            HighlightKind::Cells {
                node,
                first_cell,
                last_cell,
            },
            style,
        ));
    }

    pub fn has_highlight(&self, style: &PathStyle) -> bool {
        self.highlights.styles.iter().any(|(_, s)| s == style)
    }

    pub fn clear_all_highlights(&mut self) {
        self.highlights.styles.clear();
    }

    pub fn dim_edge(&mut self, edge: (N, N)) {
        self.highlights.edge_lowlights.push(edge);
    }

    pub fn dim_node(&mut self, node: N) {
        self.highlights.node_lowlights.push(node);
    }
}

/// Callback that draws extra content over the buffer once the window is painted and placed.
type OverlayFn<'a, NodeId> = Box<dyn FnOnce(&mut Buffer, &FrameIndex<NodeId>) + 'a>;

/// The actual `StatefulWidget`: per-frame painting over the layout engine's active structural
/// world, building the window's geometry whenever zoom, node sizes or the layout mode change.
/// Applications hold `GraphViewState` and construct a fresh, borrowing `GraphView` for each
/// render call.
pub struct GraphView<'a, G, V, S = EagerSource>
where
    G: GraphBase,
{
    engine: &'a mut LayoutEngine<G, S>,
    visual: &'a V,
    block: Option<Block<'a>>,
    style: Style,
    overlay_fn: Option<OverlayFn<'a, G::NodeId>>,
}

impl<'a, G, V, S> GraphView<'a, G, V, S>
where
    G: GraphBase,
{
    pub fn new(engine: &'a mut LayoutEngine<G, S>, visual: &'a V) -> Self {
        Self {
            engine,
            visual,
            block: None,
            style: Style::default(),
            overlay_fn: None,
        }
    }

    pub fn block(mut self, block: Block<'a>) -> Self {
        self.block = Some(block);
        self
    }

    pub fn style(mut self, style: Style) -> Self {
        self.style = style;
        self
    }

    /// Paint into the render buffer after the graph and before the cursor overlay.
    pub fn overlay<F>(mut self, overlay_fn: F) -> Self
    where
        F: FnOnce(&mut Buffer, &FrameIndex<G::NodeId>) + 'a,
    {
        self.overlay_fn = Some(Box::new(overlay_fn));
        self
    }
}

impl<G, V, S> StatefulWidget for GraphView<'_, G, V, S>
where
    G: GraphBase + NodeIndexable + NodeCount + Visitable,
    G::NodeId: Copy + Eq + Hash + Ord + 'static,
    G::EdgeId: Clone,
    for<'b> &'b G: GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNodeIdentifiers<NodeId = G::NodeId>
        + IntoEdgeReferences<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNeighborsDirected<NodeId = G::NodeId>
        + IntoEdges,
    for<'b> &'b G::NodeId: Hash + Ord,
    for<'b> &'b G::EdgeId: Clone,
    V: NodeRenderer<G>,
    S: GraphSource<G>,
{
    type State = GraphViewState<G::NodeId>;

    fn render(self, area: Rect, buffer: &mut Buffer, state: &mut Self::State) {
        buffer.set_style(area, self.style);
        let inner_area = if let Some(block) = &self.block {
            let inner = block.inner(area);
            block.clone().render(area, buffer);
            inner
        } else {
            area
        };
        let previous_area = state.last_area;
        state.last_area = inner_area;
        state.follow_area_resize(previous_area, inner_area);
        // Every path below either repaints `frame` at the camera's current position or empties
        // it, so no pan is outstanding against it afterwards.
        state.pan_since_render = (0, 0);

        self.engine.set_layout_mode(state.layout_mode);
        let node_budget = self
            .engine
            .neighborhood_node_budget(inner_area.width as usize);

        let initial_batch = match self.engine.ensure_initial_world(inner_area.width as usize) {
            Ok(Some(key)) => key,
            Ok(None) => {
                state.frame = FrameIndex::empty();
                state.last_batch = None;
                return;
            }
            Err(error) => {
                log::error!("GraphView: initial world construction failed: {}", error);
                state.frame = FrameIndex::empty();
                return;
            }
        };

        // An ordinary go-to inside the active world only reframes the camera. A target outside
        // it is the one render-time operation allowed to switch batches, claiming a new one if
        // nothing owns the target yet.
        if state.go_to_pending
            && let Some(target) = state.cursor.node
            && !self.engine.active_contains(target)
            && let Err(error) = self.engine.activate_batch_containing(target, node_budget)
        {
            log::error!("GraphView: jump world construction failed: {}", error);
            if let Some(previous) = state.go_to_previous_cursor.take() {
                state.cursor = previous;
            }
            state.go_to_pending = false;
            state.go_to_snap_left = false;
        }

        let active_batch = self.engine.active_batch().unwrap_or(initial_batch);
        let had_rendered_world = state.last_batch.is_some();
        let world_changed = state.last_batch != Some(active_batch);
        if world_changed {
            state.frame = FrameIndex::empty();
            state.last_batch = Some(active_batch);
        }

        let Some(active_world) = self.engine.active_world() else {
            state.frame = FrameIndex::empty();
            return;
        };
        let window = active_world.layout();
        let world_revision = active_world.revision();
        let structural_anchor = active_world.anchor();
        let half_height = inner_area.height as i64 / 2;

        // The main view initially frames from the left; secondary views center the anchor.
        // A view framed from the rank estimates above, by a go-to or for a new world, may clip a
        // lane in front of the first rank, which the routed window alone can tell.
        let mut framing_new_view = false;
        if world_changed && !state.go_to_pending && (had_rendered_world || state.camera.is_none()) {
            framing_new_view = true;
            let use_main_initial_framing =
                state.cursor.node.is_none() && !state.center_world_on_change;
            if state.cursor.node.is_none()
                || !active_world.contains(state.cursor.node.unwrap_or(structural_anchor))
            {
                state.cursor.set_node(structural_anchor, (0.0, 0.5));
            }
            let (fraction, screen_x) = if use_main_initial_framing {
                let anchor_screen_x =
                    node_rank_in_window(window, self.engine.graph(), structural_anchor)
                        .and_then(|anchor_rank| {
                            let min_rank = window
                                .graph
                                .node_weights()
                                .filter_map(|node| node.layer)
                                .min()?;
                            let width_by_rank =
                                rank_widths(window, self.engine.graph(), self.visual);
                            Some(
                                DEFAULT_HARD_ZONE as i64
                                    + content_width_left_of_rank(
                                        &width_by_rank,
                                        min_rank,
                                        anchor_rank,
                                    ),
                            )
                        })
                        .unwrap_or(DEFAULT_HARD_ZONE as i64);
                ((0.0, 0.5), anchor_screen_x)
            } else {
                ((0.5, 0.5), inner_area.width as i64 / 2)
            };
            state.camera = Some(Camera {
                anchor: structural_anchor,
                anchor_door: None,
                anchor_fraction: fraction,
                anchor_screen: (screen_x, half_height),
                hard_zone: DEFAULT_HARD_ZONE,
            });
        } else if state.camera.is_none() {
            state.camera = Some(Camera {
                anchor: structural_anchor,
                anchor_door: None,
                anchor_fraction: (0.5, 0.5),
                anchor_screen: (inner_area.width as i64 / 2, half_height),
                hard_zone: DEFAULT_HARD_ZONE,
            });
        }

        // Go-tos, door entries, the initial placement and zoom changes all choose the cursor's
        // row without knowing how the renderer lays the node out; move it onto the renderer's
        // cursor row before a go-to frames it.
        if let Some(node) = state.cursor.node
            && self.visual.is_visible(&node)
            && let Some(row) = self.visual.cursor_row(&node)
        {
            let rect = self
                .visual
                .vertical_anchor(&node)
                .rect(WorldPos::ZERO, self.visual.get_node_size(&node));
            state.cursor.hold_to_row(rect, row);
        }
        if let Some(node) = state.cursor.node
            && let Some(columns) = self.visual.cursor_columns(&node)
        {
            let rect = self
                .visual
                .vertical_anchor(&node)
                .rect(WorldPos::ZERO, self.visual.get_node_size(&node));
            if !state.cursor_rests_in(rect) {
                state.cursor.hold_to_columns(rect, &columns);
            }
        }

        if std::mem::take(&mut state.camera_follows_cursor)
            && let (Some(camera), Some(node)) = (&mut state.camera, state.cursor.node)
            && camera.anchor == node
        {
            camera.anchor_fraction.0 = state.cursor.fractional.0;
        }

        // A pending go-to centers the cursor's screen position (or snaps it to the left edge) so
        // the anchor projection lands the target exactly at the requested spot. A door is its own
        // anchor: the cursor lands on the door, so the node it leads back to needs no extra room.
        framing_new_view |= state.go_to_pending;
        if state.go_to_pending {
            // Snapping left gives a long graph room to its right. When the whole window fits the
            // view that only hides what precedes the target, which the routed scene (not the
            // rank estimates above) can tell once it exists, so the scene decides below.
            state.frames_whole_window = state.go_to_snap_left && state.cursor.door.is_none();
            let col_x = if state.go_to_snap_left {
                state.go_to_snap_left = false;
                1
            } else {
                inner_area.width as i64 / 2
            };
            if let Some(camera) = &mut state.camera {
                if let Some((boundary, target)) = state.cursor.door {
                    camera.anchor = boundary;
                    camera.anchor_door = Some(target);
                    camera.anchor_fraction = state.cursor.fractional;
                    camera.anchor_screen = (col_x, half_height);
                } else if let Some(frame_node) = state.cursor.node {
                    // Rebase within the active world and avoid leaving one partially clipped
                    // rank at the viewport's left edge.
                    let frac_x = state.cursor.fractional.0;
                    let adjusted_col_x =
                        node_rank_in_window(window, self.engine.graph(), frame_node)
                            .and_then(|frame_rank| {
                                let min_rank = window
                                    .graph
                                    .node_weights()
                                    .filter_map(|node| node.layer)
                                    .min()?;
                                let width_by_rank =
                                    rank_widths(window, self.engine.graph(), self.visual);
                                let own_width =
                                    width_by_rank.get(&frame_rank).copied().unwrap_or(1) as i64;
                                let left_of_col_x =
                                    col_x - (frac_x * own_width as f64).round() as i64;
                                let shift = min_shift_to_avoid_left_clip(
                                    &width_by_rank,
                                    min_rank,
                                    frame_rank,
                                    left_of_col_x,
                                );
                                // A preceding node wider than the viewport would push the
                                // target off screen, so then it stays where it was asked for.
                                let shifted = col_x + shift;
                                Some(if shifted < inner_area.width as i64 {
                                    shifted
                                } else {
                                    col_x
                                })
                            })
                            .unwrap_or(col_x);

                    camera.anchor = frame_node;
                    camera.anchor_door = None;
                    camera.anchor_fraction = state.cursor.fractional;
                    camera.anchor_screen = (adjusted_col_x, half_height);
                }
            }
            state.go_to_pending = false;
            state.go_to_previous_cursor = None;
        }

        let Some(mut camera) = state.camera else {
            state.frame = FrameIndex::empty();
            state.overlay_primitives = Vec::new();
            return;
        };

        let graph = self.engine.graph();
        let key = SceneKey {
            world_revision,
            zoom_index: state.zoom_index,
            size_generation: self.visual.size_generation(),
            layout_mode: state.layout_mode,
        };
        let scene = match &mut state.scene {
            Some((cached_key, scene)) if *cached_key == key => scene,
            slot => {
                state.geometry_revision += 1;
                let scene = WindowScene::new(
                    window.clone(),
                    graph,
                    self.visual,
                    &state.gap_policy,
                    state.layout_mode,
                );
                &mut slot.insert((key, scene)).1
            }
        };
        if state.frames_whole_window
            && let Some(column) = scene.column_framing_whole_window(
                graph,
                &camera,
                inner_area.width as i64,
                DEFAULT_HARD_ZONE as i64,
            )
        {
            camera.anchor_screen.0 = column;
            state.camera = Some(camera);
        }
        if framing_new_view
            && !state.layout_mode.is_curved()
            && state.cursor.door.is_none()
            && !state.frames_whole_window
            && let Some(column) = scene.column_clearing_left_overhang(graph, &camera)
            && column < inner_area.width as i64
        {
            camera.anchor_screen.0 = column;
            state.camera = Some(camera);
        }
        let RenderedWindow {
            frame,
            overlay_primitives,
        } = scene.paint(
            graph,
            self.visual,
            inner_area,
            buffer,
            &camera,
            &state.highlights,
        );
        // A cursor sent to a door the painted window lacks has nothing to sit on. Rest it on the
        // node the door hangs off instead, and anchor the camera there too.
        if let Some((boundary, target)) = state.cursor.door
            && frame.door(boundary, target).is_none()
        {
            state.cursor.set_node(boundary, (0.5, 0.5));
            if let Some(camera) = &mut state.camera {
                camera.anchor_door = None;
            }
        }
        // A cursor sent to an invisible node (e.g. through a door whose target is a junction)
        // has nothing to sit on. Move it to the branch nearest the junction on the side it
        // entered toward, keeping the camera where the go-to framed it.
        if let Some(cursor_node) = state.cursor.node
            && frame.rect_of(cursor_node).is_none()
            && let Some(junction) = frame.junction_point(cursor_node)
        {
            let toward = match state.cursor.fractional.0 {
                fraction if fraction < 0.5 => Some(Direction::Right),
                fraction if fraction > 0.5 => Some(Direction::Left),
                _ => None,
            };
            if let Some(branch) = frame.closest_toward(junction, toward) {
                state.cursor.set_node(branch, state.cursor.fractional);
            }
        }
        if let Some(node) = state.cursor.node
            && let Some(rect) = state.cursor.stop().and_then(|stop| frame.stop_rect(stop))
        {
            if let Some(row) = frame.cursor_row(node) {
                state.cursor.hold_to_row(rect, row);
            }
            if let Some(columns) = frame.cursor_columns(node)
                && !state.cursor_rests_in(rect)
            {
                state.cursor.hold_to_columns(rect, columns);
            }
        }
        if let Some(overlay_fn) = self.overlay_fn {
            overlay_fn(buffer, &frame);
        }
        CursorOverlay::render(inner_area, buffer, &state.cursor, &frame);
        state.frame = frame;
        state.overlay_primitives = overlay_primitives;
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, collections::HashSet};

    use ratatui::layout::Rect;

    use super::*;
    use crate::{
        key_event::KeyModifiers,
        testing::mocks::{MockDomainGraph, TestGraphs},
        window_geometry::NODE_GLYPH,
    };

    #[derive(Clone)]
    struct FixedSizeVisual;

    impl NodeRenderer<MockDomainGraph> for FixedSizeVisual {
        fn get_node_size(&self, _node: &petgraph::graph::NodeIndex) -> (u64, u64) {
            (3, 1)
        }

        fn render_node(
            &self,
            buffer: &mut crate::world_buffer::WorldBuffer,
            area: crate::geometry::WorldRect,
            _node_id: &petgraph::graph::NodeIndex,
        ) {
            buffer.set_char_styled(area.center(), NODE_GLYPH, Style::default());
        }
    }

    #[test]
    fn test_first_render_initializes_cursor_and_camera() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();

        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        assert!(state.cursor.node.is_some());
        assert!(state.camera.is_some());
        assert!(!state.frame.is_empty());
    }

    #[test]
    fn test_render_twice_preserves_cursor_screen_position() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();

        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let node = state.cursor.node.expect("should have a cursor node");
        let first_rect = state.frame.rect_of(node).expect("should place the node");

        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let second_rect = state
            .frame
            .rect_of(node)
            .expect("should place the node again");

        assert_eq!(
            first_rect.center(),
            second_rect.center(),
            "anchor node should hold its screen position across an unchanged re-render"
        );
    }

    #[test]
    fn test_go_to_leaves_no_tint_on_the_target_node() {
        let domain_graph = TestGraphs::domain_simple_chain();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let entry = state.cursor.node.expect("should initialize the cursor");

        state.set_node_highlight(entry, PathStyle::new(Color::Red));
        state.go_to_node(entry, (0.0, 0.5));
        state.queue_snap_left();
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        state.hide_cursor();
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let center = state
            .frame
            .rect_of(entry)
            .expect("should place the framed node")
            .center();
        let terminal = state
            .screen_to_terminal(center.x, center.y)
            .expect("should keep the framed node visible");
        assert_eq!(buffer[terminal].fg, Color::Red);
    }

    #[test]
    fn test_navigate_right_moves_cursor_to_next_layer() {
        let domain_graph = TestGraphs::domain_simple_chain();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();

        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let first_node = state.cursor.node.expect("should have a cursor node");
        for _ in 0..5 {
            state
                .handle_key_event(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE))
                .expect("should navigate");
            if state.cursor.node != Some(first_node) {
                break;
            }
        }
        assert_ne!(state.cursor.node, Some(first_node));
    }

    #[test]
    fn test_go_to_node_centers_on_next_render() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();

        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let target = engine.default_anchor().expect("should have graph nodes");
        state.go_to_node(target, (0.5, 0.5));
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let rect = state
            .frame
            .rect_of(target)
            .expect("should place the target");
        assert_eq!(rect.center().x, (area.width as i64) / 2);
    }

    #[derive(Clone)]
    struct WideNodeVisual;

    impl NodeRenderer<MockDomainGraph> for WideNodeVisual {
        fn get_node_size(&self, _node: &petgraph::graph::NodeIndex) -> (u64, u64) {
            (200, 1)
        }

        fn render_node(
            &self,
            buffer: &mut crate::world_buffer::WorldBuffer,
            area: crate::geometry::WorldRect,
            _node_id: &petgraph::graph::NodeIndex,
        ) {
            buffer.set_char_styled(area.center(), NODE_GLYPH, Style::default());
        }
    }

    fn column_of_go_to_target_in_wide_node(snap_left: bool) -> i64 {
        let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
        let visual = WideNodeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let target = NodeIndex::new(1);
        state.go_to_node(target, (0.6, 0.5));
        if snap_left {
            state.queue_snap_left();
        }
        state.hide_cursor();
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        state
            .frame
            .rect_of(target)
            .expect("should place the target")
            .point_at_fraction(state.cursor.fractional)
            .x
    }

    #[test]
    fn test_snap_left_go_to_deep_in_a_wide_node_lands_on_column_one() {
        assert_eq!(column_of_go_to_target_in_wide_node(true), 1);
    }

    #[test]
    fn test_centered_go_to_deep_in_a_wide_node_lands_mid_screen() {
        assert_eq!(column_of_go_to_target_in_wide_node(false), 40 / 2);
    }

    /// The left edge of the first node of a three-node chain after a snap-left go-to to the last
    /// node, in an area `area_width` columns wide. Nodes are 3 columns wide.
    fn first_node_left_edge_after_snap_left_to_last(area_width: u16) -> i64 {
        let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, area_width, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        state.go_to_node(NodeIndex::new(2), (0.5, 0.5));
        state.queue_snap_left();
        state.hide_cursor();
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        state
            .frame
            .rect_of(NodeIndex::new(0))
            .expect("should place the first node")
            .min
            .x
    }

    #[test]
    fn test_snap_left_go_to_keeps_a_graph_that_fits_fully_on_screen() {
        assert!(first_node_left_edge_after_snap_left_to_last(60) >= 0);
    }

    #[test]
    fn test_snap_left_go_to_still_hides_what_precedes_it_when_the_graph_does_not_fit() {
        assert!(first_node_left_edge_after_snap_left_to_last(8) < 0);
    }

    /// Render the chain at `first_width` after a snap-left go-to to its last node, then again at
    /// `second_width` (a notebook output growing once its container size is known), and give
    /// the first node's left edge after `between_renders` has touched the state.
    fn first_node_left_edge_after_resize(
        first_width: u16,
        second_width: u16,
        between_renders: impl FnOnce(&mut GraphViewState<NodeIndex>),
    ) -> i64 {
        let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let first_area = Rect::new(0, 0, first_width, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(first_area);
        GraphView::new(&mut engine, &visual).render(first_area, &mut buffer, &mut state);

        state.go_to_node(NodeIndex::new(2), (0.5, 0.5));
        state.queue_snap_left();
        state.hide_cursor();
        GraphView::new(&mut engine, &visual).render(first_area, &mut buffer, &mut state);

        between_renders(&mut state);
        let second_area = Rect::new(0, 0, second_width, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(second_area);
        GraphView::new(&mut engine, &visual).render(second_area, &mut buffer, &mut state);

        state
            .frame
            .rect_of(NodeIndex::new(0))
            .expect("should place the first node")
            .min
            .x
    }

    #[test]
    fn test_snap_left_go_to_frames_the_whole_graph_once_the_area_grows_to_fit_it() {
        assert!(first_node_left_edge_after_resize(8, 60, |_| {}) >= 0);
    }

    #[test]
    fn test_panning_after_a_snap_left_go_to_keeps_the_camera_where_the_user_put_it() {
        let panned = first_node_left_edge_after_resize(8, 60, |state| {
            state.move_by_terminal(-3, 0);
        });
        assert!(panned < 0);
    }

    #[test]
    fn test_min_shift_to_avoid_left_clip_leaves_a_target_deeper_than_its_column_alone() {
        let width_by_rank = HashMap::from([(0, 5), (1, 200)]);
        assert_eq!(min_shift_to_avoid_left_clip(&width_by_rank, 0, 1, -119), 0);
    }

    #[test]
    fn test_node_hit_accounts_for_render_area_terminal_offset() {
        let domain_graph = TestGraphs::domain_extended_diamond();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();

        let area = Rect::new(7, 11, 40, 10);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let target = state.cursor.node.expect("should have a cursor node");
        let target_center = state
            .frame
            .rect_of(target)
            .expect("should place the target")
            .center();
        let terminal = state
            .screen_to_terminal(target_center.x, target_center.y)
            .expect("should keep the target center within the rendered area");
        let cursor_before = state.cursor;

        let hit = state
            .node_hit(terminal.0, terminal.1)
            .expect("should hit the target at the offset coordinate");

        assert_eq!(hit.0, target);
        assert_eq!(state.cursor.node, cursor_before.node);
        assert_eq!(state.cursor.fractional, cursor_before.fractional);
        assert_eq!(state.cursor.visible, cursor_before.visible);
    }

    #[test]
    fn test_repeated_render_preserves_complete_buffer_and_frame() {
        let domain_graph = TestGraphs::domain_complex_dag();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 60, 18);

        let mut first_buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut first_buffer, &mut state);
        let mut first_rects: Vec<_> = state
            .frame
            .ids()
            .filter_map(|node| state.frame.rect_of(node).map(|rect| (node, rect)))
            .collect();
        first_rects.sort_by_key(|(node, _)| node.index());

        let mut second_buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut second_buffer, &mut state);
        let mut second_rects: Vec<_> = state
            .frame
            .ids()
            .filter_map(|node| state.frame.rect_of(node).map(|rect| (node, rect)))
            .collect();
        second_rects.sort_by_key(|(node, _)| node.index());

        assert_eq!(first_buffer, second_buffer);
        assert_eq!(first_rects, second_rects);
        assert_eq!(engine.structural_build_counts().crawl, 1);
    }

    #[test]
    fn test_resizing_the_area_after_the_first_render_matches_a_fresh_render() {
        let visual = FixedSizeVisual;
        let small_area = Rect::new(0, 0, 40, 6);
        let tall_area = Rect::new(0, 0, 60, 24);

        let mut resized_engine = LayoutEngine::new(TestGraphs::domain_complex_dag());
        let mut resized_state = GraphViewState::default();
        let mut small_buffer = ratatui::buffer::Buffer::empty(small_area);
        GraphView::new(&mut resized_engine, &visual).render(
            small_area,
            &mut small_buffer,
            &mut resized_state,
        );
        let mut resized_buffer = ratatui::buffer::Buffer::empty(tall_area);
        GraphView::new(&mut resized_engine, &visual).render(
            tall_area,
            &mut resized_buffer,
            &mut resized_state,
        );

        let mut fresh_engine = LayoutEngine::new(TestGraphs::domain_complex_dag());
        let mut fresh_state = GraphViewState::default();
        let mut fresh_buffer = ratatui::buffer::Buffer::empty(tall_area);
        GraphView::new(&mut fresh_engine, &visual).render(
            tall_area,
            &mut fresh_buffer,
            &mut fresh_state,
        );

        let resized_camera = resized_state.camera.expect("should keep a camera");
        let fresh_camera = fresh_state.camera.expect("should create a camera");
        assert_eq!(resized_camera.anchor_screen.1, fresh_camera.anchor_screen.1);
        assert_eq!(resized_buffer, fresh_buffer);
    }

    #[test]
    fn test_two_view_states_share_one_structural_world() {
        let domain_graph = TestGraphs::domain_complex_dag();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut main_state = GraphViewState::default();
        let mut second_state = GraphViewState::default();
        second_state.reset_render_state();
        second_state.hide_cursor();
        let main_area = Rect::new(0, 0, 60, 18);
        let second_area = Rect::new(0, 0, 30, 8);

        let mut main_buffer = ratatui::buffer::Buffer::empty(main_area);
        GraphView::new(&mut engine, &visual).render(main_area, &mut main_buffer, &mut main_state);
        let key = engine.active_batch().expect("should have an active world");
        let membership: HashSet<_> = engine
            .active_world()
            .expect("should retain the active world")
            .members()
            .collect();
        let counts = engine.structural_build_counts();

        let mut second_buffer = ratatui::buffer::Buffer::empty(second_area);
        GraphView::new(&mut engine, &visual).render(
            second_area,
            &mut second_buffer,
            &mut second_state,
        );

        assert_eq!(engine.active_batch(), Some(key));
        assert_eq!(engine.structural_build_counts(), counts);
        let second_camera = second_state
            .camera
            .expect("should give the second view a camera");
        let anchor = engine
            .active_world()
            .expect("should retain the active world")
            .anchor();
        assert_eq!(second_camera.anchor, anchor);
        assert_eq!(second_camera.anchor_screen.0, second_area.width as i64 / 2);
        assert_eq!(
            engine
                .active_world()
                .expect("should retain the active world")
                .members()
                .collect::<HashSet<_>>(),
            membership
        );
        assert_eq!(main_state.frame.ids().collect::<HashSet<_>>(), membership);
        assert_eq!(second_state.frame.ids().collect::<HashSet<_>>(), membership);
    }

    #[test]
    fn test_interactions_and_resize_do_not_rebuild_active_world() {
        let domain_graph = TestGraphs::domain_complex_dag();
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 60, 18);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let key = engine.active_batch().expect("should have an active world");
        let counts = engine.structural_build_counts();
        let target = engine
            .active_world()
            .expect("should retain the active world")
            .members()
            .last()
            .expect("should have nodes in the world");

        state.go_to_node(target, (0.5, 0.5));
        state.move_by_terminal(2, -1);
        state.rebase_camera_to_closest_node();
        state.zoom_index += 1;
        state.gap_policy.data_data_x = |_| 2;
        state.set_node_highlight(target, PathStyle::new(Color::Red));
        let resized = Rect::new(0, 0, 42, 12);
        let mut resized_buffer = ratatui::buffer::Buffer::empty(resized);
        GraphView::new(&mut engine, &visual).render(resized, &mut resized_buffer, &mut state);

        assert_eq!(engine.active_batch(), Some(key));
        assert_eq!(engine.structural_build_counts(), counts);
    }

    /// Drag the view one cell at a time in `steps`, `drags_per_render` drag events per
    /// rendered frame (the event loops drain every pending event before drawing), and check
    /// that the initial cursor node follows the pointer exactly.
    fn assert_drag_follows_pointer(steps: &[(i16, i16)], drags_per_render: usize) {
        let mut engine = LayoutEngine::new(TestGraphs::domain_complex_dag());
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 60, 18);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let node = state.cursor.node.expect("should initialize the cursor");

        for (frame_number, frame_steps) in steps.chunks(drags_per_render).enumerate() {
            let before = state
                .frame
                .rect_of(node)
                .expect("should place the node")
                .center();
            for &(terminal_delta_x, terminal_delta_y) in frame_steps {
                state.move_by_terminal(terminal_delta_x, terminal_delta_y);
                state.rebase_camera_to_closest_node();
            }
            GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
            let after = state
                .frame
                .rect_of(node)
                .expect("should place the node")
                .center();

            let pointer_delta_x: i64 = frame_steps.iter().map(|step| step.0 as i64).sum();
            let pointer_delta_y: i64 = frame_steps.iter().map(|step| step.1 as i64).sum();
            // Terminal rows grow downward; screen space grows upward.
            assert_eq!(
                (after.x - before.x, after.y - before.y),
                (pointer_delta_x, -pointer_delta_y),
                "frame {frame_number}: content should move exactly as far as the pointer"
            );
        }
    }

    #[test]
    fn test_drag_moves_content_with_pointer() {
        let steps: Vec<(i16, i16)> = [(-1, 0); 15]
            .into_iter()
            .chain([(0, 1); 8])
            .chain([(1, 0); 20])
            .chain([(0, -1); 12])
            .collect();
        assert_drag_follows_pointer(&steps, 1);
    }

    #[test]
    fn test_drag_events_drained_before_one_render_move_content_with_pointer() {
        let steps: Vec<(i16, i16)> = [(-1, 0); 16]
            .into_iter()
            .chain([(1, 1); 8])
            .chain([(2, 0); 12])
            .collect();
        assert_drag_follows_pointer(&steps, 4);
    }

    /// Node widths follow a mutable generation, like a renderer whose annotation lanes change.
    struct GenerationalVisual {
        generation: Cell<u64>,
    }

    impl NodeRenderer<MockDomainGraph> for GenerationalVisual {
        fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
            (3 + self.generation.get(), 1)
        }

        fn render_node(
            &self,
            buffer: &mut crate::world_buffer::WorldBuffer,
            area: crate::geometry::WorldRect,
            _node_id: &NodeIndex,
        ) {
            buffer.set_string_styled(area.left_center(), "x", Style::default());
        }

        fn size_generation(&self) -> u64 {
            self.generation.get()
        }
    }

    #[test]
    fn test_pan_cursor_and_resize_reuse_geometry_until_zoom_or_sizes_change() {
        let mut engine = LayoutEngine::new(TestGraphs::domain_complex_dag());
        let visual = GenerationalVisual {
            generation: Cell::new(0),
        };
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 60, 18);
        let mut render = |state: &mut GraphViewState<NodeIndex>, area: Rect| {
            let mut buffer = ratatui::buffer::Buffer::empty(area);
            GraphView::new(&mut engine, &visual).render(area, &mut buffer, state);
        };
        render(&mut state, area);
        let first_revision = state.geometry_revision();

        state.show_cursor();
        let _ = state.handle_key_event(KeyEvent::from(KeyCode::Right));
        render(&mut state, area);
        state.move_by_terminal(3, -1);
        state.rebase_camera_to_closest_node();
        render(&mut state, area);
        if let Some(node) = state.cursor.node {
            state.set_node_highlight(node, PathStyle::new(Color::Red));
        }
        render(&mut state, Rect::new(0, 0, 42, 12));
        assert_eq!(state.geometry_revision(), first_revision);

        state.zoom_index += 1;
        render(&mut state, area);
        assert_eq!(state.geometry_revision(), first_revision + 1);
        render(&mut state, area);
        assert_eq!(state.geometry_revision(), first_revision + 1);

        visual.generation.set(1);
        render(&mut state, area);
        assert_eq!(state.geometry_revision(), first_revision + 2);

        state.layout_mode = LayoutMode::Curved;
        render(&mut state, area);
        assert_eq!(state.geometry_revision(), first_revision + 3);
    }

    #[test]
    fn test_go_to_outside_active_world_builds_once() {
        // Longer than a 30-column viewport's budget, so the far end starts outside the world.
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..100).map(|_| domain_graph.add_node(())).collect();
        for pair in nodes.windows(2) {
            domain_graph.add_edge(pair[0], pair[1], ());
        }
        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 30, 12);
        let mut buffer = ratatui::buffer::Buffer::empty(area);
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        assert!(!engine.active_contains(nodes[99]));

        state.go_to_node(nodes[99], (0.5, 0.5));
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let loaded_key = engine.active_batch().expect("should load the target world");
        assert_eq!(
            engine.active_world().map(|world| world.anchor()),
            Some(nodes[99])
        );
        assert!(engine.active_contains(nodes[99]));
        assert_eq!(engine.structural_build_counts().crawl, 2);

        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        assert_eq!(engine.active_batch(), Some(loaded_key));
        assert_eq!(engine.structural_build_counts().crawl, 2);
    }

    /// Rendering the same structural world must not depend on temporary hash-map order.
    #[test]
    fn test_render_is_stable_across_repeated_renders_of_an_unchanged_world() {
        let mut domain_graph = MockDomainGraph::new();
        // More nodes than a 24-column viewport's budget, so the world has a boundary.
        const LAYERS: usize = 20;
        const WIDTH: usize = 4;
        let mut layer_nodes: Vec<Vec<NodeIndex>> = Vec::new();
        for _ in 0..LAYERS {
            layer_nodes.push((0..WIDTH).map(|_| domain_graph.add_node(())).collect());
        }
        for layer in 0..LAYERS - 1 {
            for (index, &source) in layer_nodes[layer].iter().enumerate() {
                for offset in 0..2 {
                    let target = layer_nodes[layer + 1][(index + offset) % WIDTH];
                    domain_graph.add_edge(source, target, ());
                }
            }
        }

        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 24, 16);
        let mut buffer = ratatui::buffer::Buffer::empty(area);

        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let world_key = engine.active_batch().expect("should have an active world");
        assert!(
            !state.frame.doors().is_empty(),
            "test graph should be large enough that the node budget forces a wormhole boundary"
        );
        let first_rects: Vec<(usize, crate::geometry::WorldRect)> = state
            .frame
            .ids()
            .filter_map(|node| state.frame.rect_of(node).map(|rect| (node.index(), rect)))
            .collect();

        for _ in 0..5 {
            let mut repeat_buffer = ratatui::buffer::Buffer::empty(area);
            GraphView::new(&mut engine, &visual).render(area, &mut repeat_buffer, &mut state);
            assert_eq!(
                engine.active_batch(),
                Some(world_key),
                "an unchanged render loop must not rebuild the structural world"
            );
            let mut repeat_rects: Vec<(usize, crate::geometry::WorldRect)> = state
                .frame
                .ids()
                .filter_map(|node| state.frame.rect_of(node).map(|rect| (node.index(), rect)))
                .collect();
            repeat_rects.sort_by_key(|&(index, _)| index);
            let mut expected_rects = first_rects.clone();
            expected_rects.sort_by_key(|&(index, _)| index);
            assert_eq!(
                repeat_rects, expected_rects,
                "domain node positions must not change across renders of the same world"
            );
        }
    }

    #[test]
    fn test_rendered_wormhole_is_hit_testable_at_its_glyph() {
        // Longer than a 30-column viewport's budget, so the world ends in a door.
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..100).map(|_| domain_graph.add_node(())).collect();
        for pair in nodes.windows(2) {
            domain_graph.add_edge(pair[0], pair[1], ());
        }

        let mut engine = LayoutEngine::new(domain_graph);
        let visual = FixedSizeVisual;
        let mut state = GraphViewState::default();
        let area = Rect::new(7, 5, 30, 12);
        let mut buffer = ratatui::buffer::Buffer::empty(Rect::new(0, 0, 50, 25));

        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);
        let boundary = state
            .frame
            .doors()
            .first()
            .map(|door| door.boundary)
            .expect("should render a wormhole");
        state.go_to_node(boundary, (0.5, 0.5));
        GraphView::new(&mut engine, &visual).render(area, &mut buffer, &mut state);

        let (rect, boundary, target) = state
            .frame
            .doors()
            .iter()
            .map(|door| (door.rect, door.boundary, door.target))
            .find(|(rect, _, _)| {
                state
                    .screen_to_terminal(rect.center().x, rect.center().y)
                    .is_some()
            })
            .expect("should render a visible wormhole");
        let terminal = state
            .screen_to_terminal(rect.center().x, rect.center().y)
            .expect("should keep the wormhole center inside the view");

        assert_eq!(
            state.wormhole_hit(terminal.0, terminal.1),
            Some((boundary, target))
        );
        assert!(matches!(
            buffer.cell(terminal).map(|cell| cell.symbol()),
            Some("◁" | "▷")
        ));

        let door = state
            .frame
            .door(boundary, target)
            .expect("should place the door")
            .clone();
        let key = |direction| {
            KeyEvent::new(
                match direction {
                    crate::frame_index::Direction::Right => KeyCode::Right,
                    _ => KeyCode::Left,
                },
                KeyModifiers::NONE,
            )
        };
        let exit = door.exit_direction();
        let back = if exit == crate::frame_index::Direction::Right {
            crate::frame_index::Direction::Left
        } else {
            crate::frame_index::Direction::Right
        };

        // Reaching the door takes no jump; only the next press away from its boundary does.
        state.cursor.set_door(boundary, target, (0.5, 0.5));
        state.show_cursor();
        assert_eq!(
            state.handle_key_event(key(exit)),
            Ok(Some((boundary, target))),
            "pressing away from the boundary on a door should request wormhole activation"
        );
        assert_eq!(
            state.cursor.door,
            Some((boundary, target)),
            "the cursor stays"
        );
        assert_eq!(state.handle_key_event(key(back)), Ok(None));
        assert_eq!(
            state.cursor.node,
            Some(boundary),
            "pressing back from a door should return to its boundary"
        );
        assert_eq!(state.cursor.door, None);
    }

    mod invisible_nodes {
        use petgraph::graph::NodeIndex;
        use ratatui::{buffer::Buffer, layout::Rect, style::Color};

        use super::*;
        use crate::{
            key_event::KeyModifiers, testing::mocks::MockDomainGraph, window_geometry::NODE_GLYPH,
        };

        /// Draws every node 3x1 except `hidden`, which is left for its edges to meet at.
        struct HiddenNodeVisual {
            hidden: NodeIndex,
        }

        impl NodeRenderer<MockDomainGraph> for HiddenNodeVisual {
            fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
                (3, 1)
            }

            fn render_node(
                &self,
                buffer: &mut crate::world_buffer::WorldBuffer,
                area: crate::geometry::WorldRect,
                _node_id: &NodeIndex,
            ) {
                buffer.set_char_styled(area.center(), NODE_GLYPH, Style::default());
            }

            fn is_visible(&self, node: &NodeIndex) -> bool {
                *node != self.hidden
            }
        }

        /// `start -> junction -> branches`, returning the junction and its branches.
        fn fork(branch_count: usize) -> (MockDomainGraph, NodeIndex, NodeIndex, Vec<NodeIndex>) {
            let mut graph = MockDomainGraph::new();
            let start = graph.add_node(());
            let junction = graph.add_node(());
            graph.add_edge(start, junction, ());
            let branches = (0..branch_count)
                .map(|_| {
                    let branch = graph.add_node(());
                    graph.add_edge(junction, branch, ());
                    branch
                })
                .collect();
            (graph, start, junction, branches)
        }

        fn render(
            engine: &mut LayoutEngine<MockDomainGraph>,
            visual: &HiddenNodeVisual,
            state: &mut GraphViewState<NodeIndex>,
        ) -> Buffer {
            let area = Rect::new(0, 0, 60, 12);
            let mut buffer = Buffer::empty(area);
            GraphView::new(engine, visual).render(area, &mut buffer, state);
            buffer
        }

        fn cells_with_foreground(buffer: &Buffer, color: Color) -> usize {
            buffer
                .content()
                .iter()
                .filter(|cell| cell.fg == color)
                .count()
        }

        #[test]
        fn test_invisible_node_is_drawn_as_the_junction_of_its_edges() {
            let (graph, start, junction, branches) = fork(1);
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);
            let mut state = GraphViewState::default();

            let buffer = render(&mut engine, &visual, &mut state);

            assert!(state.frame.rect_of(start).is_some());
            assert!(state.frame.rect_of(branches[0]).is_some());
            assert!(
                state.frame.rect_of(junction).is_none(),
                "an invisible node should not be placed as a selectable node"
            );
            assert!(state.frame.junction_point(junction).is_some());
            let drawn_nodes = buffer
                .content()
                .iter()
                .filter(|cell| cell.symbol() == NODE_GLYPH.to_string())
                .count();
            assert_eq!(drawn_nodes, 2, "only the visible nodes should be drawn");
        }

        #[test]
        fn test_edges_on_both_sides_of_an_invisible_node_keep_their_highlights() {
            let (graph, start, junction, branches) = fork(1);
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);

            let mut state = GraphViewState::default();
            state.set_edge_highlight((start, junction), PathStyle::new(Color::Red));
            let buffer = render(&mut engine, &visual, &mut state);
            assert!(cells_with_foreground(&buffer, Color::Red) > 0);

            let mut state = GraphViewState::default();
            state.set_edge_highlight((junction, branches[0]), PathStyle::new(Color::Blue));
            let buffer = render(&mut engine, &visual, &mut state);
            assert!(cells_with_foreground(&buffer, Color::Blue) > 0);
        }

        #[test]
        fn test_cursor_sent_to_an_invisible_node_moves_to_its_nearest_branch() {
            let (graph, start, junction, branches) = fork(3);
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);
            let mut state = GraphViewState::default();
            render(&mut engine, &visual, &mut state);

            // Entering from the left continues onto whichever branch is nearest.
            state.go_to_node(junction, (0.0, 0.5));
            render(&mut engine, &visual, &mut state);
            let cursor_node = state.cursor.node.expect("should keep a cursor");
            assert!(branches.contains(&cursor_node));
            let junction_point = state
                .frame
                .junction_point(junction)
                .expect("should place the junction");
            let distance_to = |node: NodeIndex| {
                let rect = state
                    .frame
                    .rect_of(node)
                    .expect("should place every branch");
                let cell = rect.find_closest_cell(junction_point);
                (cell.x - junction_point.x).pow(2) + (cell.y - junction_point.y).pow(2)
            };
            assert!(
                branches
                    .iter()
                    .all(|&branch| distance_to(cursor_node) <= distance_to(branch)),
                "the cursor should land on the branch nearest the junction"
            );

            // Entering from the right continues back onto the node before it.
            state.go_to_node(junction, (1.0, 0.5));
            render(&mut engine, &visual, &mut state);
            assert_eq!(state.cursor.node, Some(start));
        }

        #[test]
        fn test_camera_can_anchor_on_an_invisible_node() {
            let (graph, _, junction, _) = fork(2);
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);
            engine.set_preferred_initial_anchor(junction);
            let mut state = GraphViewState::default();

            render(&mut engine, &visual, &mut state);

            let junction_point = state
                .frame
                .junction_point(junction)
                .expect("should place the junction");
            assert!(
                (0..60).contains(&junction_point.x) && (0..12).contains(&junction_point.y),
                "the anchoring junction should be framed on screen, got {junction_point:?}"
            );
        }

        #[test]
        fn test_door_into_an_invisible_node_lands_on_one_of_its_branches() {
            let mut graph = MockDomainGraph::new();
            let chain: Vec<NodeIndex> = (0..12).map(|_| graph.add_node(())).collect();
            for pair in chain.windows(2) {
                graph.add_edge(pair[0], pair[1], ());
            }
            let junction = graph.add_node(());
            graph.add_edge(chain[11], junction, ());
            let branches: Vec<NodeIndex> = (0..3)
                .map(|_| {
                    let branch = graph.add_node(());
                    graph.add_edge(junction, branch, ());
                    branch
                })
                .collect();
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);
            engine
                .activate_batch_containing(chain[0], 4)
                .expect("should claim the first batch");
            assert_ne!(engine.batch_of(junction), engine.batch_of(chain[0]));

            // The same steps `teleport_through_wormhole` takes through a door toward a successor.
            engine
                .activate_batch_containing(junction, 4)
                .expect("should claim the junction's batch");
            let mut state = GraphViewState::default();
            state.go_to_node(junction, (0.0, 0.5));
            render(&mut engine, &visual, &mut state);

            let cursor_node = state.cursor.node.expect("should keep a cursor");
            assert!(
                branches.contains(&cursor_node),
                "the cursor should land on one of the junction's branches, got {cursor_node:?}"
            );
            assert!(state.frame.rect_of(cursor_node).is_some());
        }

        #[test]
        fn test_keyboard_reaches_a_door_hanging_off_an_invisible_node() {
            let mut graph = MockDomainGraph::new();
            let chain: Vec<NodeIndex> = (0..4).map(|_| graph.add_node(())).collect();
            for pair in chain.windows(2) {
                graph.add_edge(pair[0], pair[1], ());
            }
            let junction = graph.add_node(());
            graph.add_edge(chain[3], junction, ());
            let branches: Vec<NodeIndex> = (0..2)
                .map(|_| {
                    let branch = graph.add_node(());
                    graph.add_edge(junction, branch, ());
                    branch
                })
                .collect();
            let visual = HiddenNodeVisual { hidden: junction };
            let mut engine = LayoutEngine::new(graph);
            engine
                .activate_batch_containing(chain[0], 5)
                .expect("should claim the chain's batch");
            let chain_batch = engine.batch_of(chain[0]);
            assert_eq!(engine.batch_of(junction), chain_batch);
            assert!(
                branches
                    .iter()
                    .all(|&branch| engine.batch_of(branch) != chain_batch),
                "the branches should lie behind the junction's doors"
            );

            let mut state = GraphViewState::default();
            render(&mut engine, &visual, &mut state);
            state.go_to_node(chain[3], (1.0, 0.5));
            render(&mut engine, &visual, &mut state);

            let right = KeyEvent::new(KeyCode::Right, KeyModifiers::NONE);
            let mut reached = None;
            for _ in 0..20 {
                match state.handle_key_event(right) {
                    Ok(Some(wormhole)) => {
                        reached = Some(wormhole);
                        break;
                    }
                    Ok(None) => {
                        render(&mut engine, &visual, &mut state);
                    }
                    Err(error) => panic!("moving right should reach the junction's door: {error}"),
                }
            }
            let (boundary, target) = reached.expect("should reach a door within 20 presses");
            assert_eq!(boundary, junction);
            assert!(branches.contains(&target));
        }
    }

    mod cursor_rows {
        use petgraph::graph::NodeIndex;
        use ratatui::{buffer::Buffer, layout::Rect};

        use super::*;
        use crate::{
            key_event::{KeyCode, KeyEvent, KeyModifiers},
            node_renderer::CursorColumns,
            testing::mocks::{MockDomainGraph, TestGraphs},
            window_geometry::NODE_GLYPH,
            world_buffer::WorldBuffer,
        };

        /// The row `RowHoldingVisual` holds the cursor to, off-center so it can't be mistaken
        /// for the middle row the cursor defaults to.
        const CURSOR_ROW: u64 = 3;

        /// Draws every node 5x5 with decoration rows around the one row a cursor may sit on,
        /// like a sequence row between annotation lanes.
        struct RowHoldingVisual;

        impl NodeRenderer<MockDomainGraph> for RowHoldingVisual {
            fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
                (5, 5)
            }

            fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, _node_id: &NodeIndex) {
                buffer.set_char_styled(area.center(), NODE_GLYPH, Style::default());
            }

            fn cursor_columns(&self, _node: &NodeIndex) -> Option<CursorColumns> {
                Some(CursorColumns::Range(1, 3))
            }

            fn cursor_row(&self, _node: &NodeIndex) -> Option<u64> {
                Some(CURSOR_ROW)
            }
        }

        const AREA: Rect = Rect::new(0, 0, 60, 30);

        fn render(
            engine: &mut LayoutEngine<MockDomainGraph>,
            state: &mut GraphViewState<NodeIndex>,
        ) -> Buffer {
            let mut buffer = Buffer::empty(AREA);
            GraphView::new(engine, &RowHoldingVisual).render(AREA, &mut buffer, state);
            buffer
        }

        /// The cursor's row within its node, counted up from the node's bottom.
        fn cursor_row(state: &GraphViewState<NodeIndex>) -> i64 {
            let node = state.cursor.node.expect("should have a cursor node");
            let rect = state
                .frame
                .rect_of(node)
                .expect("should place the cursor node");
            rect.point_at_fraction(state.cursor.fractional).y - rect.bottom()
        }

        fn press(state: &mut GraphViewState<NodeIndex>, code: KeyCode) {
            state
                .handle_key_event(KeyEvent::new(code, KeyModifiers::NONE))
                .expect("should move the cursor");
        }

        #[test]
        fn test_vertical_moves_jump_to_the_cursor_row_of_the_next_node() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_diamond());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            let branch = NodeIndex::new(1);
            state.go_to_node(branch, (0.5, 0.5));
            render(&mut engine, &mut state);

            let (key, other_branch) = match state.frame.neighbor(branch, Direction::Up) {
                Some(above) => (KeyCode::Up, above),
                None => (
                    KeyCode::Down,
                    state
                        .frame
                        .neighbor(branch, Direction::Down)
                        .expect("should stack the diamond's branches"),
                ),
            };
            press(&mut state, key);
            assert_eq!(
                state.cursor.node,
                Some(other_branch),
                "one press should leave the node instead of moving onto its decoration rows"
            );
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);

            let back = if key == KeyCode::Up {
                KeyCode::Down
            } else {
                KeyCode::Up
            };
            press(&mut state, back);
            assert_eq!(state.cursor.node, Some(branch));
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);
        }

        #[test]
        fn test_horizontal_moves_stay_on_the_cursor_row() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            let first = NodeIndex::new(0);
            state.go_to_node(first, (0.0, 0.5));
            render(&mut engine, &mut state);
            // A cursor left on a decoration row (e.g. by a caller writing its fraction) is
            // moved back onto the cursor row by the next move.
            state.cursor.fractional.1 = 0.0;

            press(&mut state, KeyCode::Right);
            assert_eq!(state.cursor.node, Some(first));
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);

            for _ in 0..10 {
                press(&mut state, KeyCode::Right);
                if state.cursor.node != Some(first) {
                    break;
                }
            }
            assert_eq!(state.cursor.node, Some(NodeIndex::new(1)));
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);
        }

        #[test]
        fn test_click_on_a_decoration_row_selects_the_cursor_row() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            let target = NodeIndex::new(1);
            let rect = state
                .frame
                .rect_of(target)
                .expect("should place the target");
            let (column, row) = state
                .screen_to_terminal(rect.left() + 1, rect.bottom())
                .expect("should draw the target's bottom row on screen");

            assert!(state.handle_click(column, row));
            assert_eq!(state.cursor.node, Some(target));
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);
            let clicked_column = rect.point_at_fraction(state.cursor.fractional).x;
            assert_eq!(
                clicked_column,
                rect.left() + 1,
                "should keep the clicked column"
            );
        }

        #[test]
        fn test_highlights_and_dimming_preserve_padding_cells() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            state.cursor.visible = false;
            let target = NodeIndex::new(1);
            let baseline = render(&mut engine, &mut state);
            let rect = state.frame.rect_of(target).expect("should place target");
            let padding = [
                rect.min,
                rect.max,
                WorldPos::new(rect.left(), rect.bottom() + CURSOR_ROW as i64),
            ];
            for decoration in 0..3 {
                if decoration == 0 {
                    state.dim_node(target);
                }
                if decoration == 1 {
                    state.set_node_highlight(target, PathStyle::new(Color::Red));
                }
                if decoration == 2 {
                    state.set_cell_highlight(target, (0, 0), (4, 4), PathStyle::new(Color::Blue));
                }
                let decorated = render(&mut engine, &mut state);
                for position in padding {
                    let cell = state
                        .screen_to_terminal(position.x, position.y)
                        .expect("should show padding");
                    assert_eq!(decorated[cell], baseline[cell]);
                }
                let cell = state
                    .screen_to_terminal(rect.left() + 1, rect.bottom() + CURSOR_ROW as i64)
                    .expect("should show content");
                assert_ne!(decorated[cell].bg, baseline[cell].bg);
            }
        }

        #[test]
        fn test_click_and_go_to_padding_land_on_sequence_columns() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            let target = NodeIndex::new(1);
            state.go_to_node(target, (0.0, 0.0));
            render(&mut engine, &mut state);
            let rect = state.frame.rect_of(target).expect("should place target");
            assert_eq!(
                rect.point_at_fraction(state.cursor.fractional).x,
                rect.left() + 1
            );
            let (column, row) = state
                .screen_to_terminal(rect.right(), rect.top())
                .expect("should show padding");
            assert!(state.handle_click(column, row));
            assert_eq!(
                rect.point_at_fraction(state.cursor.fractional),
                WorldPos::new(rect.left() + 3, rect.bottom() + CURSOR_ROW as i64)
            );
        }

        #[test]
        fn test_go_to_lands_and_draws_on_the_cursor_row() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_simple_chain());
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            let target = NodeIndex::new(2);
            // Door entries and go-tos ask for the middle or an edge row without knowing how the
            // renderer lays a node out.
            state.go_to_node(target, (0.5, 0.0));
            let buffer = render(&mut engine, &mut state);

            assert_eq!(state.cursor.node, Some(target));
            assert_eq!(cursor_row(&state), CURSOR_ROW as i64);
            let rect = state
                .frame
                .rect_of(target)
                .expect("should place the target");
            let cursor = rect.point_at_fraction(state.cursor.fractional);
            let cursor_cell = state
                .screen_to_terminal(cursor.x, cursor.y)
                .expect("should draw the cursor on screen");
            assert_ne!(buffer[cursor_cell].symbol(), "⌃");
            assert_eq!(
                state.camera.map(|camera| camera.anchor_screen.1),
                Some(cursor.y),
                "the go-to should frame the cursor row itself"
            );
        }
    }

    mod stop_and_door_framing {
        use petgraph::graph::NodeIndex;
        use ratatui::{buffer::Buffer, layout::Rect, widgets::StatefulWidget as _};

        use super::FixedSizeVisual;
        use crate::{
            geometry::WorldPos,
            graph_view::{GraphView, GraphViewState},
            key_event::{KeyCode, KeyEvent, KeyModifiers},
            layout_engine::LayoutEngine,
            testing::mocks::{MockDomainGraph, TestGraphs},
        };

        const AREA: Rect = Rect::new(0, 0, 30, 10);

        fn render(
            engine: &mut LayoutEngine<MockDomainGraph>,
            state: &mut GraphViewState<NodeIndex>,
        ) {
            let mut buffer = Buffer::empty(AREA);
            GraphView::new(engine, &FixedSizeVisual).render(AREA, &mut buffer, state);
        }

        fn cursor_point(state: &GraphViewState<NodeIndex>) -> WorldPos {
            state
                .cursor_screen_point()
                .expect("should place the cursor node")
        }

        fn is_on_screen(point: WorldPos) -> bool {
            (0..AREA.width as i64).contains(&point.x) && (0..AREA.height as i64).contains(&point.y)
        }

        /// A long chain rendered with its cursor on a visible node near the left of the screen.
        fn chain_with_cursor() -> (LayoutEngine<MockDomainGraph>, GraphViewState<NodeIndex>) {
            let mut engine = LayoutEngine::new(TestGraphs::domain_long_chain(40));
            let mut state = GraphViewState::default();
            render(&mut engine, &mut state);
            state.go_to_node(NodeIndex::new(1), (0.0, 0.5));
            state.queue_snap_left();
            render(&mut engine, &mut state);
            (engine, state)
        }

        /// The first chain node past the cursor whose stop column (its left edge) is on screen
        /// or off screen, as asked.
        fn stop_node(state: &GraphViewState<NodeIndex>, on_screen: bool) -> NodeIndex {
            (2..40)
                .map(NodeIndex::new)
                .find(|&node| {
                    state.frame.rect_of(node).is_some_and(|rect| {
                        is_on_screen(WorldPos::new(rect.left(), rect.bottom())) == on_screen
                    })
                })
                .expect("should place a node with a stop in the wanted place")
        }

        #[test]
        fn test_stop_off_screen_centers_the_cursor() {
            let (mut engine, mut state) = chain_with_cursor();
            let target = stop_node(&state, false);

            state
                .move_cursor_to_stop(true, |node| if node == target { vec![0] } else { vec![] })
                .expect("should find the stop");
            render(&mut engine, &mut state);

            assert_eq!(state.cursor.node, Some(target));
            assert_eq!(cursor_point(&state), WorldPos::new(15, 5));
        }

        #[test]
        fn test_stop_on_screen_centers_the_cursor() {
            let (mut engine, mut state) = chain_with_cursor();
            let target = stop_node(&state, true);

            state
                .move_cursor_to_stop(true, |node| if node == target { vec![0] } else { vec![] })
                .expect("should find the stop");
            render(&mut engine, &mut state);

            assert_eq!(state.cursor.node, Some(target));
            assert_eq!(cursor_point(&state), WorldPos::new(15, 5));
        }

        /// Step through the first door of the rendered world that leads to a successor
        /// (`forward`) or a predecessor, the way `teleport_through_wormhole` does, landing on the
        /// door that leads back, and render. Returns the door that was entered, as
        /// `(boundary, target)` of the world left behind.
        fn enter_door(
            engine: &mut LayoutEngine<MockDomainGraph>,
            state: &mut GraphViewState<NodeIndex>,
            forward: bool,
        ) -> (NodeIndex, NodeIndex) {
            let (boundary, target) = state
                .frame
                .doors()
                .iter()
                .map(|door| (door.boundary, door.target))
                .find(|&(boundary, target)| (target.index() > boundary.index()) == forward)
                .expect("should render a door in that direction");
            engine
                .activate_batch_containing(target, 4)
                .expect("should claim the target's batch");
            state.go_to_door(target, boundary);
            render(engine, state);
            (boundary, target)
        }

        #[test]
        fn test_door_entry_lands_on_the_door_back() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_long_chain(40));
            engine
                .activate_batch_containing(NodeIndex::new(0), 4)
                .expect("should claim the first batch");
            let mut state = GraphViewState::default();
            state.show_cursor();
            render(&mut engine, &mut state);

            let (boundary, target) = enter_door(&mut engine, &mut state, true);
            assert_eq!(state.cursor.door, Some((target, boundary)));
            assert_eq!(state.cursor.node, None);
            assert_eq!(cursor_point(&state).x, AREA.width as i64 / 2);
            assert!(state.frame.door(target, boundary).is_some());

            let (boundary, target) = enter_door(&mut engine, &mut state, false);
            assert_eq!(state.cursor.door, Some((target, boundary)));
            assert_eq!(cursor_point(&state).x, AREA.width as i64 / 2);
        }

        #[test]
        fn test_door_entry_returns_the_way_it_came_and_leaves_the_other_ways() {
            let mut engine = LayoutEngine::new(TestGraphs::domain_long_chain(40));
            engine
                .activate_batch_containing(NodeIndex::new(0), 4)
                .expect("should claim the first batch");
            let mut state = GraphViewState::default();
            state.show_cursor();
            render(&mut engine, &mut state);
            let (boundary, target) = enter_door(&mut engine, &mut state, true);

            // Entered going right, so left is the way back through the door.
            assert_eq!(
                state.handle_key_event(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE)),
                Ok(Some((target, boundary)))
            );
            // Any other arrow leaves the door for the node it hangs off.
            assert_eq!(
                state.handle_key_event(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE)),
                Ok(None)
            );
            assert_eq!(state.cursor.node, Some(target));
        }
    }
}
