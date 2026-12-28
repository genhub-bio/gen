use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{Arc, Mutex},
};

use gen_core::{HashId, Strand, Workspace, is_end_node, is_start_node, is_terminal};
use gen_graph::{GenGraph, GraphNode, GraphNodeSlice};
use gen_models::{db::GraphConnection, locus::GraphLocus, node::Node, sequence::SequenceError};
use gen_tui::{
    crawl::{EagerSource, GraphSource},
    edge_ports::{EdgePorts, NodeSide, PortedEdge},
    frame_index::FrameIndex,
    geometry::{WorldPos, WorldRect, floor_half},
    graph_view::GraphViewState,
    highlight_style::PathStyle,
    layout::{VerticalAnchor, VisualDetail},
    layout_compaction::GapPolicy,
    layout_engine::{BatchId, LayoutEngine},
    node_renderer::{ColumnRun, CursorColumns, Endcap, NodeRenderer},
    theme::current_theme,
    window_geometry::NODE_GLYPH,
    world_buffer::WorldBuffer,
};
use petgraph::graphmap::DiGraphMap;
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style},
};

use crate::views::{
    annotation_track::{
        AnnotationSpan, LoadedNodeSlices, graph_locus_from_annotation_span, span_covered_by_later,
        span_label_text,
    },
    compact_annotations::{
        AnnotationDetail, AnnotationPiece, NodeAnnotationLayout, VisibleColumns,
        build_layouts_for_detail, pack_pieces, piece_glyph, piece_label_start, replaces_glyph,
        visible_label_start,
    },
    graph_database::{SharedGraphConnection, ViewerConnection},
    graph_dimming::GraphDimming,
    graph_overlay::{AnnotationColorCache, GraphOverlay, OverlaySource, PathMembership},
    inline_label_placement::draw_label_near_pos,
    junction_projection::{DisplayEdge, ProjectedGraph},
    mirror_edges::collapse_mirror_edges,
    multigraph::MultiEdgeId,
};

/// Ordered `+`/`-` zoom steps' gap policies, tightest to loosest, paired with a `NodeRenderer` in
/// [`build_zoom_levels`] to form the actual zoom table. Graph-agnostic - kept separate from
/// the renderer so tests can pair the same gap progression with mock renderers.
///
/// The first step uses minimal/near-zero gaps (matched with the glyph-only renderer, which
/// has nothing to protect). The rest floor `data_data_y` at the layout's own suggested
/// gap (`y.max(1)`) in balanced layouts. Tight placement passes zero incoming Y gap to this
/// table, allowing vertical compaction while retaining the zoom level's minimum gap. All steps
/// fix `data_data_x` to a flat constant rather than
/// flooring the suggested gap - the x-axis suggestion from the upstream Brandes-Köpf pass carries
/// averaging artifacts/dead space (see the module doc) that a floor alone can't compact
/// away, since it can only ever push a small value up, never a large one down. The two
/// widest steps use odd multiples (`×3`, `×5`) rather than `×2`/`×4`: doubling an odd base
/// flips it even, which throws off `halves`' asymmetric lo/hi split and visibly unbalances
/// node centering - odd multiples of an odd base stay odd.
///
/// Lives outside gen-tui deliberately: gen-tui only exposes the primitives (the public
/// `gap_policy` field, `zoom_index`) and has no notion of which concrete levels exist or their
/// gaps - that policy belongs to the widget.
pub const ZOOM_GAP_POLICIES: [GapPolicy; 5] = [
    GapPolicy {
        data_data_x: |_| 1,
        data_data_y: |_| 0,
        data_routing_x: |_| 1,
        data_routing_y: |_| 1,
        routing_routing_x: |_| 0,
        routing_routing_y: |_| 0,
    },
    GapPolicy {
        data_data_x: |_| 2,
        data_data_y: |y| y.max(1),
        data_routing_x: |_| 1,
        data_routing_y: |y| y,
        routing_routing_x: |_| 0,
        routing_routing_y: |y| y,
    },
    GapPolicy {
        data_data_x: |_| 2,
        data_data_y: |y| y.max(1),
        data_routing_x: |_| 1,
        data_routing_y: |y| y,
        routing_routing_x: |_| 0,
        routing_routing_y: |y| y,
    },
    GapPolicy {
        data_data_x: |_| 5,
        data_data_y: |y| 3 * y.max(1),
        data_routing_x: |_| 1,
        data_routing_y: |y| y,
        routing_routing_x: |_| 0,
        routing_routing_y: |y| y,
    },
    GapPolicy {
        data_data_x: |_| 9,
        data_data_y: |y| 5 * y.max(1),
        data_routing_x: |_| 1,
        data_routing_y: |y| y,
        routing_routing_x: |_| 0,
        routing_routing_y: |y| y,
    },
];

/// Index of the `Minimal` step, the most zoomed-out level.
pub const MINIMAL_ZOOM_LEVEL: usize = 0;

/// Index of the `Truncated` step, the level every viewer opens at unless the caller picks one.
/// Even without annotations it shows the topology of the graph while keeping the sequence
/// readable.
pub const TRUNCATED_ZOOM_LEVEL: usize = 1;

/// Index of the first `Full` step.
pub const FULL_ZOOM_LEVEL: usize = 2;

/// A widget/event-loop-owned table of `(renderer, gap policy)` pairs, one per zoom step.
/// `GraphViewState::zoom_index` is an index into this table; nothing about which renderer
/// is active lives on the widget, the controller, or the renderer itself. [`VisualDetail`]
/// here is inert per-entry metadata (not renderer state) used only by column-clamping code
/// ([`clamp_col`]) that needs to know how a node's interior columns map at this zoom step.
///
/// Bounded by `'a`, not `Send + Sync + 'static`: the common case (TUI, R bindings) builds
/// this from a borrowed `&GraphConnection`, which is neither `Send` nor `Sync` and never
/// outlives the caller's scope. See [`SendSyncZoomLevels`] for the one caller (the Jupyter
/// widget) that needs the stronger bound.
pub type ZoomLevels<'a> = Vec<(
    VisualDetail,
    Arc<dyn NodeRenderer<ProjectedGraph> + 'a>,
    GapPolicy,
)>;

/// The five `(VisualDetail, GapPolicy)` zoom steps paired with fresh renderer instances,
/// tightest to loosest - shared by [`build_zoom_levels`] and [`build_send_sync_zoom_levels`].
/// The truncated and full renderers each get their own instance (sharing one sequence cache
/// across the three full-detail entries via `Arc`, not cloning it) so a cache warmed at one
/// gap policy stays warm when the user only changes spacing.
macro_rules! zoom_entries {
    ($minimal:expr, $truncated:expr, $full:expr) => {
        vec![
            (VisualDetail::Minimal, $minimal, ZOOM_GAP_POLICIES[0]),
            (VisualDetail::Truncated, $truncated, ZOOM_GAP_POLICIES[1]),
            (VisualDetail::Full, $full.clone(), ZOOM_GAP_POLICIES[2]),
            (VisualDetail::Full, $full.clone(), ZOOM_GAP_POLICIES[3]),
            (VisualDetail::Full, $full, ZOOM_GAP_POLICIES[4]),
        ]
    };
}

/// Build the standard five-step zoom table for a GenGraph sequence source: one minimal-glyph
/// step, one truncated-sequence step, and three full-sequence steps at increasing gaps.
pub fn build_zoom_levels<'a, S>(source: S) -> ZoomLevels<'a>
where
    S: SequenceSource + Clone + 'a,
{
    let minimal: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> = Arc::new(GenGraphMinimalRenderer);
    let truncated: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> =
        Arc::new(GenGraphTruncatedRenderer::new(source.clone()));
    let full: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> =
        Arc::new(GenGraphFullRenderer::new(source));
    zoom_entries!(minimal, truncated, full)
}

/// Like [`build_zoom_levels`], but with [`GenGraphAnnotatedRenderer`] at the three
/// full-detail steps, drawing whatever `layer` currently holds under each node.
pub fn build_annotated_zoom_levels<'a, S>(source: S, layer: NodeAnnotationLayer) -> ZoomLevels<'a>
where
    S: SequenceSource + Clone + 'a,
{
    let minimal: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> = Arc::new(GenGraphMinimalRenderer);
    let truncated: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> = Arc::new(
        GenGraphTruncatedRenderer::with_layer(source.clone(), layer.clone()),
    );
    let full: Arc<dyn NodeRenderer<ProjectedGraph> + 'a> =
        Arc::new(GenGraphAnnotatedRenderer::new(source, layer));
    zoom_entries!(minimal, truncated, full)
}

/// A [`ZoomLevels`] table whose renderers are `Send + Sync + 'static`, for callers (the
/// Jupyter widget's `#[pyclass]`) that must store the table as a field of a type pyo3
/// requires to be `Send + Sync`.
pub type SendSyncZoomLevels = Vec<(
    VisualDetail,
    Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync>,
    GapPolicy,
)>;

/// Like [`build_zoom_levels`], but for a `Send + Sync + 'static` sequence source (e.g.
/// `PathSequenceSource`), producing a table that itself is `Send + Sync`.
pub fn build_send_sync_zoom_levels<S>(source: S) -> SendSyncZoomLevels
where
    S: SequenceSource + Clone + Send + Sync + 'static,
{
    let minimal: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
        Arc::new(GenGraphMinimalRenderer);
    let truncated: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
        Arc::new(GenGraphTruncatedRenderer::new(source.clone()));
    let full: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
        Arc::new(GenGraphFullRenderer::new(source));
    zoom_entries!(minimal, truncated, full)
}

/// Build thread-safe zoom levels with annotation flags at full detail for Jupyter.
pub fn build_send_sync_annotated_zoom_levels<S>(
    source: S,
    layer: NodeAnnotationLayer,
) -> SendSyncZoomLevels
where
    S: SequenceSource + Clone + Send + Sync + 'static,
{
    let minimal: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
        Arc::new(GenGraphMinimalRenderer);
    let truncated: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> = Arc::new(
        GenGraphTruncatedRenderer::with_layer(source.clone(), layer.clone()),
    );
    let full: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
        Arc::new(GenGraphAnnotatedRenderer::new(source, layer));
    zoom_entries!(minimal, truncated, full)
}

/// The reference path whose graph nodes a viewer aligns on y = 0, shared between the viewer
/// that picks it and the [`PathAlignmentRenderer`]s inside its zoom table. Membership comes from
/// the path's own edges (see [`PathMembership::covers`]), so it never needs the edges of the
/// block group the path lives in.
#[derive(Clone, Debug, Default)]
pub struct AlignedPath {
    membership: Arc<Mutex<Option<Arc<PathMembership>>>>,
    /// Bumped whenever `set` changes which nodes are aligned, so views re-route their geometry.
    generation: Arc<AtomicU64>,
}

impl AlignedPath {
    pub fn new() -> Self {
        Self::default()
    }

    /// Align the nodes on `path`, or nothing when `None`.
    pub fn set(&self, path: Option<PathMembership>) {
        let mut current = self.lock();
        if current.is_some() || path.is_some() {
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
        *current = path.map(Arc::new);
    }

    /// A handle with its own state, holding the same path as this one.
    pub fn detached_copy(&self) -> Self {
        let copy = Self::new();
        *copy.lock() = self.lock().clone();
        copy
    }

    /// Whether the layout places `node` on the y = 0 row: nodes on the aligned path, and the
    /// start and end nodes that bracket it. With no path set nothing is aligned.
    fn is_aligned(&self, node: &GraphNode) -> bool {
        self.lock().as_ref().is_some_and(|membership| {
            is_terminal(node.node_id)
                || membership.covers(node.node_id, node.sequence_start, node.sequence_end)
        })
    }

    /// Where along the aligned path the first base of `node` sits, or `None` when no path is
    /// set or the path doesn't run through `node`.
    pub fn path_position(&self, node: &GraphNode) -> Option<i64> {
        self.lock().as_ref().and_then(|membership| {
            membership.path_position(node.node_id, node.sequence_start, node.sequence_end)
        })
    }

    /// The path currently set, if any.
    pub fn membership(&self) -> Option<PathMembership> {
        self.lock().as_deref().cloned()
    }

    /// Whether a path is set, so a viewer knows to draw a position scale for it.
    pub fn is_set(&self) -> bool {
        self.lock().is_some()
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Arc<PathMembership>>> {
        self.membership
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Wraps a renderer to mark the nodes on an [`AlignedPath`] as aligned, leaving sizing and
/// painting to the wrapped renderer.
pub struct PathAlignmentRenderer<R: ?Sized> {
    aligned_path: AlignedPath,
    inner: Arc<R>,
}

impl<R: ?Sized> PathAlignmentRenderer<R> {
    pub fn new(inner: Arc<R>, aligned_path: AlignedPath) -> Self {
        Self {
            aligned_path,
            inner,
        }
    }
}

impl<R> NodeRenderer<ProjectedGraph> for PathAlignmentRenderer<R>
where
    R: NodeRenderer<ProjectedGraph> + ?Sized,
{
    fn get_node_size(&self, node: &GraphNode) -> (u64, u64) {
        self.inner.get_node_size(node)
    }

    fn vertical_anchor(&self, node: &GraphNode) -> VerticalAnchor {
        self.inner.vertical_anchor(node)
    }

    fn get_dummy_size(&self) -> (u64, u64) {
        self.inner.get_dummy_size()
    }

    fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) {
        self.inner.render_node(buffer, area, node_id);
    }

    fn is_visible(&self, node: &GraphNode) -> bool {
        self.inner.is_visible(node)
    }

    fn endcap(&self, node: &GraphNode) -> Option<Endcap> {
        self.inner.endcap(node)
    }

    fn cursor_row(&self, node: &GraphNode) -> Option<u64> {
        self.inner.cursor_row(node)
    }

    fn map_column(&self, node: &GraphNode, raw: i64) -> i64 {
        self.inner.map_column(node, raw)
    }

    fn cursor_columns(&self, node: &GraphNode) -> Option<CursorColumns> {
        self.inner.cursor_columns(node)
    }

    fn content_rect(&self, node: &GraphNode) -> WorldRect {
        self.inner.content_rect(node)
    }

    fn raw_column(&self, node: &GraphNode, column: i64) -> i64 {
        self.inner.raw_column(node, column)
    }

    fn column_runs(&self, node: &GraphNode) -> Option<Vec<ColumnRun>> {
        self.inner.column_runs(node)
    }

    fn is_aligned(&self, node: &GraphNode) -> bool {
        self.aligned_path.is_aligned(node)
    }

    /// Path alignment moves nodes, so a change to it invalidates routed geometry like a resize.
    fn size_generation(&self) -> u64 {
        self.inner.size_generation() + self.aligned_path.generation()
    }
}

/// Wrap every renderer of a zoom table so it aligns nodes on the selected path.
pub fn align_zoom_levels(
    levels: SendSyncZoomLevels,
    aligned_path: &AlignedPath,
) -> SendSyncZoomLevels {
    levels
        .into_iter()
        .map(|(detail, inner, gap_policy)| {
            let renderer: Arc<dyn NodeRenderer<ProjectedGraph> + Send + Sync> =
                Arc::new(PathAlignmentRenderer::new(inner, aligned_path.clone()));
            (detail, renderer, gap_policy)
        })
        .collect()
}

/// Apply `levels[index]` (clamped in range) to a view state's zoom index and gaps. Generic
/// over the renderer's trait-object bound so it works for both [`ZoomLevels`] and
/// [`SendSyncZoomLevels`] - it only ever reads the `GapPolicy` element.
pub fn apply_zoom_level<R>(
    view_state: &mut GraphViewState<GraphNode>,
    index: usize,
    levels: &[(VisualDetail, R, GapPolicy)],
) {
    let index = index.min(levels.len() - 1);
    view_state.zoom_index = index;
    view_state.gap_policy = levels[index].2;
}

/// Step one zoom level in (more detail / more spread). No-op at the last level.
pub fn zoom_in<R>(
    view_state: &mut GraphViewState<GraphNode>,
    levels: &[(VisualDetail, R, GapPolicy)],
) {
    apply_zoom_level(view_state, view_state.zoom_index + 1, levels);
}

/// Step one zoom level out (less detail / tighter packing). No-op at the first level.
pub fn zoom_out<R>(
    view_state: &mut GraphViewState<GraphNode>,
    levels: &[(VisualDetail, R, GapPolicy)],
) {
    apply_zoom_level(view_state, view_state.zoom_index.saturating_sub(1), levels);
}

/// Labels for special start/end nodes
pub mod label {
    pub const START: &str = "╟";
    pub const END: &str = "╢";
}

/// Where a `GenGraphNodeRenderer` fetches genomic sequence data from. Implemented for a
/// live `&GraphConnection` (a session-long connection, e.g. the TUI and R bindings,
/// where the visual and the connection share one thread for the widget's lifetime) and
/// for `PathSequenceSource` (a lazily-opened, reused connection, e.g. the Jupyter widget,
/// whose controller is `Send` and moved between the ipykernel executor thread and the
/// asyncio thread, so it cannot hold a live connection at construction time, but can
/// still own one once opened — `rusqlite::Connection` is `Send`, just not `Sync`).
pub trait SequenceSource {
    fn get_node_sequence(
        &self,
        node_id: HashId,
        start: i64,
        end: i64,
    ) -> Result<String, SequenceError>;
}

impl SequenceSource for &GraphConnection {
    fn get_node_sequence(
        &self,
        node_id: HashId,
        start: i64,
        end: i64,
    ) -> Result<String, SequenceError> {
        let database_path = self
            .path()
            .map(PathBuf::from)
            .ok_or_else(|| SequenceError::Io("graph database has no file path".to_string()))?;
        let workspace_path = database_path
            .parent()
            .and_then(|path| path.parent())
            .ok_or_else(|| {
                SequenceError::Io("graph database is not inside a workspace".to_string())
            })?;
        let workspace = Workspace::new(workspace_path);
        (*self, &workspace).get_node_sequence(node_id, start, end)
    }
}

impl<'a> SequenceSource for (&'a GraphConnection, &'a Workspace) {
    fn get_node_sequence(
        &self,
        node_id: HashId,
        start: i64,
        end: i64,
    ) -> Result<String, SequenceError> {
        Ok(
            Node::get_sequence_range(self.0, self.1, node_id, start, end)?
                .unwrap_or_else(|| "?".repeat((end - start).max(0) as usize)),
        )
    }
}

/// A `SequenceSource` that opens its `GraphConnection` lazily on first use and then
/// reuses it for the rest of its life, instead of reopening (and re-running migrations)
/// on every cache-missed node. The connection is wrapped in a `Mutex` both to make this
/// type `Sync` (`pyo3`'s `#[pyclass]` requires it, and `rusqlite::Connection` is `Send`
/// but not `Sync`) and to provide interior mutability for lazy-open under `&self`.
/// Cloning drops the cached connection rather than trying to duplicate a live one
/// (`Connection` isn't `Clone`); the clone reopens lazily on its own first use.
pub struct PathSequenceSource {
    conn: Mutex<Option<SharedGraphConnection>>,
    viewer_connection: ViewerConnection,
}

impl PathSequenceSource {
    pub fn new(db_path: PathBuf) -> Self {
        Self::for_database(ViewerConnection::for_path(db_path))
    }

    pub(super) fn for_database(viewer_connection: ViewerConnection) -> Self {
        Self {
            conn: Mutex::new(None),
            viewer_connection,
        }
    }

    /// Open this source's connection on `branch` rather than the default branch.
    pub fn with_branch(self, branch: Option<String>) -> Self {
        Self {
            viewer_connection: self.viewer_connection.with_branch(branch),
            ..self
        }
    }
}

impl Clone for PathSequenceSource {
    fn clone(&self) -> Self {
        Self::for_database(self.viewer_connection.clone())
    }
}

impl SequenceSource for PathSequenceSource {
    fn get_node_sequence(
        &self,
        node_id: HashId,
        start: i64,
        end: i64,
    ) -> Result<String, SequenceError> {
        if self.conn.is_poisoned() {
            self.conn.clear_poison();
        }
        let mut conn = self
            .conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if conn.is_none() {
            *conn = Some(
                self.viewer_connection
                    .open()
                    .map_err(|error| SequenceError::Io(error.to_string()))?,
            );
        }
        let connection = conn
            .as_ref()
            .expect("should have opened the viewer connection")
            .lock();
        let connection = &*connection;
        if let Some(workspace) = self.viewer_connection.workspace() {
            // An operation on another branch can introduce nodes absent from the checkout.
            // Keep the chunked read for local nodes and consult history only on a miss.
            if let Some(sequence) =
                Node::get_sequence_range(connection, workspace, node_id, start, end)?
            {
                return Ok(sequence);
            }
            for revision in &self.viewer_connection.sequence_revisions {
                if let Some(sequence) = Node::get_sequences_by_node_ids(
                    connection,
                    workspace,
                    &[node_id],
                    Some(revision),
                )
                .get(&node_id)
                {
                    return sequence.get_sequence(start, end);
                }
            }
            Ok("?".repeat((end - start).max(0) as usize))
        } else {
            connection.get_node_sequence(node_id, start, end)
        }
    }
}

/// Fetch a node's sequence through `source`, caching the result in `cache`. Shared by
/// the full and compact renderers. Cached strings are shared so repainting a genome-length
/// node does not copy its sequence.
fn fetch_cached_sequence<S: SequenceSource>(
    source: &S,
    cache: &Mutex<HashMap<GraphNode, Arc<str>>>,
    node_key: &GraphNode,
) -> Result<Arc<str>, SequenceError> {
    let mut cache = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(cached) = cache.get(node_key) {
        return Ok(Arc::clone(cached));
    }

    let sequence = Arc::<str>::from(source.get_node_sequence(
        node_key.node_id,
        node_key.sequence_start,
        node_key.sequence_end,
    )?);

    cache.insert(*node_key, Arc::clone(&sequence));
    Ok(sequence)
}

/// Render start/end nodes with their fixed label, or fall through to `render_glyph`/
/// `render_sequence` for ordinary nodes. Shared sizing/rendering shape for all three
/// GenGraph renderer levels - only the ordinary-node behavior differs between them.
fn start_end_node_size(node: &GraphNode) -> Option<(u64, u64)> {
    if is_start_node(node.node_id) {
        return Some((label::START.chars().count() as u64, 1u64));
    }
    if is_end_node(node.node_id) {
        return Some((label::END.chars().count() as u64, 1u64));
    }
    None
}

/// Whether a node is drawn. A zero-length slice is where an edit meets a node (a junction), so it
/// is left for its edges to meet at instead; the zero-length start and end sentinels are drawn
/// with their labels.
fn is_drawn_node(node: &GraphNode) -> bool {
    node.length() > 0 || is_start_node(node.node_id) || is_end_node(node.node_id)
}

/// Which end of the path a start or end sentinel is, so curved layouts can draw it as two vertical
/// lines in place of its label glyph.
fn sentinel_endcap(node: &GraphNode) -> Option<Endcap> {
    if is_start_node(node.node_id) {
        return Some(Endcap::Start);
    }
    is_end_node(node.node_id).then_some(Endcap::End)
}

/// Render start/end nodes with their fixed label; returns `true` if it did (nothing further
/// to render for this node).
fn render_start_end_node(buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) -> bool {
    let theme = current_theme();
    if is_start_node(node_id.node_id) {
        let sentinel_style = Style::default().bg(theme[0x00]).fg(theme[0x05]);
        buffer.set_string_styled(area.left_center(), label::START, sentinel_style);
        return true;
    }
    if is_end_node(node_id.node_id) {
        let sentinel_style = Style::default().bg(theme[0x00]).fg(theme[0x05]);
        buffer.set_string_styled(area.left_center(), label::END, sentinel_style);
        return true;
    }
    false
}

/// `NodeRenderer` for the lowest GenGraph zoom level: every ordinary node collapses to a
/// single glyph. Needs no sequence source, so it carries no data at all.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenGraphMinimalRenderer;

impl NodeRenderer<ProjectedGraph> for GenGraphMinimalRenderer {
    fn get_node_size(&self, node: &GraphNode) -> (u64, u64) {
        start_end_node_size(node).unwrap_or((1, 1))
    }

    fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) {
        let theme = current_theme();
        let background_style = Style::default().bg(theme[0x05]);

        buffer.set_char_styled(area.left_center(), ' ', background_style);

        if render_start_end_node(buffer, area, node_id) {
            return;
        }
        let text_style = Style::default().fg(theme[0x05]).bg(theme[0x00]);
        buffer.set_string_styled(area.left_center(), &NODE_GLYPH.to_string(), text_style);
    }

    fn is_visible(&self, node: &GraphNode) -> bool {
        is_drawn_node(node)
    }

    fn endcap(&self, node: &GraphNode) -> Option<Endcap> {
        sentinel_endcap(node)
    }
}

/// Compact sequence context and ordered annotation ends at truncated detail. Standalone views retain
/// the older sequence preview.
pub struct GenGraphTruncatedRenderer<S> {
    source: S,
    cache: Mutex<HashMap<GraphNode, Arc<str>>>,
    layer: Option<NodeAnnotationLayer>,
}

impl<S: SequenceSource> GenGraphTruncatedRenderer<S> {
    pub fn new(source: S) -> Self {
        Self {
            source,
            cache: Mutex::new(HashMap::new()),
            layer: None,
        }
    }

    pub fn with_layer(source: S, layer: NodeAnnotationLayer) -> Self {
        Self {
            source,
            cache: Mutex::new(HashMap::new()),
            layer: Some(layer),
        }
    }
}

impl<S: SequenceSource> NodeRenderer<ProjectedGraph> for GenGraphTruncatedRenderer<S> {
    fn get_node_size(&self, node: &GraphNode) -> (u64, u64) {
        start_end_node_size(node).unwrap_or_else(|| {
            if let Some(layer) = &self.layer {
                let layout = layer.compact(node);
                (layout.width as u64, layer.rendered_height(layout.height))
            } else {
                (node.length().min(13) as u64, 1)
            }
        })
    }

    fn vertical_anchor(&self, _node: &GraphNode) -> VerticalAnchor {
        self.layer
            .as_ref()
            .map_or(VerticalAnchor::Center, NodeAnnotationLayer::vertical_anchor)
    }

    fn size_generation(&self) -> u64 {
        self.layer
            .as_ref()
            .map_or(0, NodeAnnotationLayer::size_generation)
    }

    fn map_column(&self, node: &GraphNode, raw: i64) -> i64 {
        self.layer.as_ref().map_or_else(
            || clamp_col(raw, node.length(), VisualDetail::Truncated),
            |layer| layer.compact(node).map_column(raw),
        )
    }

    fn raw_column(&self, node: &GraphNode, column: i64) -> i64 {
        self.layer
            .as_ref()
            .map_or(column, |layer| layer.compact(node).raw_column(column))
    }

    fn column_runs(&self, node: &GraphNode) -> Option<Vec<ColumnRun>> {
        self.layer
            .as_ref()
            .map(|layer| layer.compact(node).column_runs())
    }

    fn cursor_columns(&self, node: &GraphNode) -> Option<CursorColumns> {
        self.layer.as_ref().map(|layer| {
            let layout = layer.compact(node);
            CursorColumns::Positions(
                layout
                    .columns
                    .iter()
                    .map(|column| layout.left_padding + column)
                    .collect(),
            )
        })
    }

    fn cursor_row(&self, node: &GraphNode) -> Option<u64> {
        let height = self.get_node_size(node).1;
        Some(match self.vertical_anchor(node) {
            VerticalAnchor::Center => floor_half(height as i64) as u64,
            VerticalAnchor::Top => height.saturating_sub(1),
        })
    }

    fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) {
        let theme = current_theme();
        let body_style = Style::default().bg(theme[0x05]).fg(theme[0x00]);
        if render_start_end_node(buffer, area, node_id) {
            return;
        }
        let Some(layer) = &self.layer else {
            let sequence = fetch_cached_sequence(&self.source, &self.cache, node_id)
                .unwrap_or_else(|_| Arc::from("Unknown Sequence"));
            let truncated = inner_truncation(&sequence, 13);
            buffer.set_string_styled(area.left_center(), &truncated, body_style);
            return;
        };
        let layout = layer.compact(node_id);
        let node_row = layer.sequence_row(area);
        let sequence_start = area.min.x + layout.left_padding;
        let sequence_end = sequence_start + layout.columns.last().copied().unwrap_or(0);
        let sequence = fetch_cached_sequence(&self.source, &self.cache, node_id).ok();
        // Only sequence cells receive a background; padding leaves underlying edges visible.
        for column in sequence_start..=sequence_end {
            buffer.set_char_styled(WorldPos::new(column, node_row), '…', body_style);
        }
        let sequence_text = sequence.as_deref().unwrap_or_default();
        // Skipped stretches can span millions of bases, so ASCII sequences are indexed directly
        // instead of walking their characters.
        let is_ascii = sequence_text.is_ascii();
        let mut bases = sequence_text.chars();
        let mut next_raw = 0;
        for (raw, column) in layout.events.iter().zip(&layout.columns) {
            let base = if is_ascii {
                sequence_text
                    .as_bytes()
                    .get(*raw as usize)
                    .map(|byte| char::from(*byte))
            } else {
                bases.nth((*raw - next_raw) as usize)
            }
            .unwrap_or('.');
            next_raw = raw + 1;
            buffer.set_char_styled(
                WorldPos::new(area.min.x + layout.left_padding + column, node_row),
                base,
                body_style,
            );
        }
        render_annotation_pieces(buffer, area, &layout, node_row);
    }

    fn is_visible(&self, node: &GraphNode) -> bool {
        is_drawn_node(node)
    }

    fn endcap(&self, node: &GraphNode) -> Option<Endcap> {
        sentinel_endcap(node)
    }
}

fn render_annotation_pieces(
    buffer: &mut WorldBuffer,
    area: WorldRect,
    layout: &NodeAnnotationLayout,
    node_row: i64,
) {
    let theme = current_theme();
    // Labels follow their flag across the viewport edge, so only draw time knows where they go.
    let visible_world = buffer.visible_world_area();
    let visible = VisibleColumns {
        left: visible_world.min.x - area.min.x,
        right: visible_world.max.x - area.min.x,
    };
    // Pieces on one row never share a cell today, but a bar must still never hide a cap, so
    // cells are resolved before anything is drawn.
    let mut cells: HashMap<(i64, i64), (char, Style)> = HashMap::new();
    for piece in &layout.pieces {
        let row = node_row - 1 - piece.row as i64;
        let style = Style::default().fg(piece.color).bg(theme[0x00]);
        for column in piece.left..=piece.right {
            let glyph = piece_glyph(piece, column);
            cells
                .entry((column, row))
                .and_modify(|(existing, existing_style)| {
                    if replaces_glyph(*existing, glyph) {
                        (*existing, *existing_style) = (glyph, style);
                    }
                })
                .or_insert((glyph, style));
        }
    }
    for ((column, row), (glyph, style)) in cells {
        buffer.set_char_styled(WorldPos::new(area.min.x + column, row), glyph, style);
    }
    for piece in &layout.pieces {
        let row = node_row - 1 - piece.row as i64;
        let style = Style::default().fg(piece.color).bg(theme[0x00]);
        if let Some(label) = &piece.label {
            let width = piece.label_width();
            let label_row = row - i64::from(piece.label_below);
            buffer.set_graphemes_styled(
                WorldPos::new(
                    area.min.x + visible_label_start(piece, width, visible),
                    label_row,
                ),
                label,
                style,
            );
        }
    }
}

/// `NodeRenderer` for the highest GenGraph zoom levels: nodes show their complete genomic
/// sequence (clipped only by the viewport, not truncated).
pub struct GenGraphFullRenderer<S> {
    source: S,
    cache: Mutex<HashMap<GraphNode, Arc<str>>>,
}

impl<S: SequenceSource> GenGraphFullRenderer<S> {
    pub fn new(source: S) -> Self {
        Self {
            source,
            cache: Mutex::new(HashMap::new()),
        }
    }
}

impl<S: SequenceSource> NodeRenderer<ProjectedGraph> for GenGraphFullRenderer<S> {
    fn get_node_size(&self, node: &GraphNode) -> (u64, u64) {
        start_end_node_size(node)
            .unwrap_or(((node.sequence_end - node.sequence_start) as u64, 1u64))
    }

    fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) {
        let theme = current_theme();
        let background_style = Style::default().bg(theme[0x05]);
        let text_style = Style::default().bg(theme[0x05]).fg(theme[0x00]);

        buffer.set_char_styled(area.left_center(), ' ', background_style);

        if render_start_end_node(buffer, area, node_id) {
            return;
        }
        let sequence = fetch_cached_sequence(&self.source, &self.cache, node_id)
            .unwrap_or_else(|_| Arc::from("Unknown Sequence"));
        buffer.set_string_styled(area.left_center(), &sequence, text_style);
    }

    fn is_visible(&self, node: &GraphNode) -> bool {
        is_drawn_node(node)
    }

    fn endcap(&self, node: &GraphNode) -> Option<Endcap> {
        sentinel_endcap(node)
    }
}

/// Where an [`AnnotationFlag`]'s name is drawn relative to its bar, decided by
/// [`pack_annotation_flags`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelPlacement {
    /// Inside the bar, breaking the line but never covering the bar's first or last cell.
    Inside,
    /// Immediately to the left of the bar, starting at this node-local column.
    Beside(i64),
    /// Centered under the bar on its own row, for a name wider than the node.
    Below,
}

/// One annotation's presence on one node, in that node's local column space, as drawn by
/// [`GenGraphAnnotatedRenderer`]: a bar over `bar_start..bar_end` with a direction cap on
/// whichever end is the feature's true end, plus its name. `lane` and `label` are filled in
/// by [`pack_annotation_flags`]; lane 0 is the row directly under the sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotationFlag {
    /// The annotation this piece belongs to; pieces of one span on different nodes share it.
    pub id: HashId,
    /// Position of this piece among the span's pieces, in path order.
    pub piece: usize,
    pub name: String,
    pub color: Color,
    pub strand: Strand,
    /// First node-local column the bar covers (inclusive).
    pub bar_start: i64,
    /// Node-local column just past the bar (exclusive).
    pub bar_end: i64,
    /// The annotation continues on a preceding node, so this bar has no start cap.
    pub continues_left: bool,
    /// The annotation continues on a following node, so this bar has no end cap.
    pub continues_right: bool,
    /// Whether this piece carries the name. A span split over several nodes names only its
    /// widest piece, so a sliver of it on a short node is just a bar.
    pub show_label: bool,
    pub label: LabelPlacement,
    pub lane: usize,
}

/// Flags are drawn as a double line so they cannot be mistaken for a graph edge (single
/// line) or a node (solid block), capped with `<` or `>` on the feature's directional end.
pub(crate) const ANNOTATION_BAR: char = '═';
pub(crate) const ANNOTATION_FORWARD_CAP: char = '>';
pub(crate) const ANNOTATION_REVERSE_CAP: char = '<';
/// Stands in for both ends of an undirected feature that fits in one cell.
pub(crate) const ANNOTATION_SINGLE_BASE_MARK: char = '|';

/// Pack arrows and labels as rigid units. Names wider than the node occupy a row below
/// their bar. The returned height counts occupied rows.
pub fn pack_annotation_flags(flags: &mut [AnnotationFlag], node_width: i64) -> usize {
    flags.sort_by_key(|flag| (flag.bar_start, flag.id, flag.piece));
    let mut pieces: Vec<_> = flags
        .iter()
        .map(|flag| {
            AnnotationPiece::new(
                flag,
                flag.bar_start,
                flag.bar_end - 1,
                flag.show_label.then(|| flag.name.clone()),
                node_width,
            )
        })
        .collect();
    let rows = pack_pieces(&mut pieces, &mut HashMap::new());
    for (flag, piece) in flags.iter_mut().zip(pieces) {
        flag.lane = piece.row;
        flag.label = if piece.label_below {
            LabelPlacement::Below
        } else if piece.label_left {
            LabelPlacement::Beside(piece_label_start(&piece, piece.label_width()))
        } else {
            LabelPlacement::Inside
        };
    }
    rows
}

#[derive(Clone, Debug, Default)]
struct PackedAnnotations {
    // Keep source names intact so changing the name limit can rebuild both layouts.
    flags: Vec<AnnotationFlag>,
    compact: Arc<NodeAnnotationLayout>,
    full: Arc<NodeAnnotationLayout>,
}

/// The per-node annotation flags a [`GenGraphAnnotatedRenderer`] draws, shared between the
/// renderer (which only ever holds an `Arc<dyn NodeRenderer>` inside a zoom table) and the
/// viewer that owns the overlays. The viewer refills it with [`update_node_annotations`]
/// whenever its overlays change; the renderer reads it on every size query and paint.
#[derive(Clone, Debug)]
pub struct NodeAnnotationLayer {
    packed: Arc<Mutex<HashMap<GraphNode, PackedAnnotations>>>,
    /// Bumped when full-detail lanes or compact dimensions change, so views re-route.
    size_generation: Arc<AtomicU64>,
    name_limit: Arc<AtomicUsize>,
    /// Whether truncated nodes carry annotation names. Full-detail nodes always do.
    compact_names: Arc<AtomicBool>,
    aligned_path: AlignedPath,
}

impl Default for NodeAnnotationLayer {
    fn default() -> Self {
        Self {
            packed: Arc::new(Mutex::new(HashMap::new())),
            size_generation: Arc::new(AtomicU64::new(0)),
            name_limit: Arc::new(AtomicUsize::new(usize::MAX)),
            compact_names: Arc::new(AtomicBool::new(true)),
            aligned_path: AlignedPath::new(),
        }
    }
}

impl NodeAnnotationLayer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Share the viewer's y = 0 path selection for annotation lane pinning.
    pub fn with_aligned_path(aligned_path: AlignedPath) -> Self {
        Self {
            aligned_path,
            ..Self::default()
        }
    }

    fn vertical_anchor(&self) -> VerticalAnchor {
        VerticalAnchor::Top
    }

    fn rendered_height(&self, symmetric_height: usize) -> u64 {
        // The packed layout stores 2 * lanes + 1; a top-anchored node occupies lanes + 1.
        symmetric_height.div_ceil(2) as u64
    }

    fn sequence_row(&self, area: WorldRect) -> i64 {
        area.max.y
    }

    /// Set the maximum terminal cells in annotation names at both detail levels.
    /// Names are unabridged by default.
    pub fn set_name_limit(&self, limit: usize) {
        if self.name_limit.swap(limit, Ordering::Relaxed) != limit {
            self.repack();
        }
    }

    /// Show or hide annotation names at truncated detail, where long names stretch nodes and
    /// crowd the screen. Hidden, a truncated node keeps only the bar and its end caps. Full
    /// detail keeps its names either way, since it is easy to lose your place there. Shown by
    /// default.
    pub fn set_compact_names(&self, shown: bool) {
        if self.compact_names.swap(shown, Ordering::Relaxed) != shown {
            self.repack();
        }
    }

    pub fn compact_names(&self) -> bool {
        self.compact_names.load(Ordering::Relaxed)
    }

    fn repack(&self) {
        let flags = self
            .lock()
            .iter()
            .map(|(node, packed)| (*node, packed.flags.clone()))
            .collect();
        self.replace(flags);
    }

    fn compact(&self, node: &GraphNode) -> Arc<NodeAnnotationLayout> {
        self.lock().get(node).map_or_else(
            || Arc::new(NodeAnnotationLayout::empty(node.length())),
            |packed| Arc::clone(&packed.compact),
        )
    }

    fn full(&self, node: &GraphNode) -> Arc<NodeAnnotationLayout> {
        self.lock().get(node).map_or_else(
            || {
                Arc::new(NodeAnnotationLayout {
                    width: node.length(),
                    height: 1,
                    ..NodeAnnotationLayout::default()
                })
            },
            |packed| Arc::clone(&packed.full),
        )
    }

    /// Pack `flags` per node and make them the layer's contents. Annotations keep their row
    /// across consecutive nodes on the aligned path, since the layout puts those nodes on the
    /// y = 0 row whatever their height, where nodes off it sit at a y that depends on the
    /// heights of the nodes beside them.
    pub fn replace(&self, flags_by_node: HashMap<GraphNode, Vec<AnnotationFlag>>) {
        let name_limit = self.name_limit.load(Ordering::Relaxed);
        let compact_name_limit = if self.compact_names() { name_limit } else { 0 };
        let centered_nodes: HashSet<GraphNode> = flags_by_node
            .keys()
            .filter(|node| self.aligned_path.is_aligned(node))
            .copied()
            .collect();
        let mut full = build_layouts_for_detail(
            &flags_by_node,
            name_limit,
            AnnotationDetail::Full,
            &centered_nodes,
        );
        let mut compact = build_layouts_for_detail(
            &flags_by_node,
            compact_name_limit,
            AnnotationDetail::Compact,
            &centered_nodes,
        );
        let packed: HashMap<GraphNode, PackedAnnotations> = flags_by_node
            .into_iter()
            .map(|(node, flags)| {
                let full_layout = full
                    .remove(&node)
                    .expect("should have full annotation layout");
                (
                    node,
                    PackedAnnotations {
                        flags,
                        full: Arc::new(full_layout),
                        compact: Arc::new(
                            compact
                                .remove(&node)
                                .expect("should have compact annotation layout"),
                        ),
                    },
                )
            })
            .collect();
        let mut current = self.lock();
        let geometry = |contents: &HashMap<GraphNode, PackedAnnotations>, node: &GraphNode| {
            contents.get(node).map_or((1, 1, 1, 1), |packed| {
                (
                    packed.compact.width,
                    packed.compact.height,
                    packed.full.width,
                    packed.full.height,
                )
            })
        };
        let sizes_changed = packed
            .keys()
            .chain(current.keys())
            .any(|node| geometry(&current, node) != geometry(&packed, node));
        *current = packed;
        if sizes_changed {
            self.size_generation.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Changes when a node's full-detail lanes or compact dimensions change. See
    /// [`NodeRenderer::size_generation`].
    pub fn size_generation(&self) -> u64 {
        self.size_generation.load(Ordering::Relaxed) + self.aligned_path.generation()
    }

    /// Rows of annotation lanes `node` needs under its sequence.
    pub fn lanes(&self, node: &GraphNode) -> usize {
        self.lock()
            .get(node)
            .map_or(0, |packed| (packed.full.height - 1) / 2)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<GraphNode, PackedAnnotations>> {
        self.packed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Where annotations start and end on each loaded node, whether or not their flags are drawn:
/// the stops the viewers' `w`/`b`/`e` keys move the cursor between. Built from the overlays against
/// the loaded graph, the same way [`update_node_annotations`] builds the flags, so every loaded
/// node of the active batch has its stops, on screen or not.
#[derive(Clone, Debug, Default)]
pub struct AnnotationStarts {
    starts: HashMap<GraphNode, Vec<i64>>,
    ends: HashMap<GraphNode, Vec<i64>>,
}

impl AnnotationStarts {
    pub fn new<S: GraphSource<ProjectedGraph>>(
        engine: &LayoutEngine<ProjectedGraph, S>,
        overlays: &[GraphOverlay],
    ) -> Self {
        let flags = annotation_flags_by_node(engine, overlays);
        Self {
            starts: flags
                .iter()
                .map(|(node, flags)| (*node, flag_starts(flags)))
                .collect(),
            ends: flags
                .iter()
                .map(|(node, flags)| (*node, flag_ends(flags)))
                .collect(),
        }
    }

    /// Node-local columns of the left border of each annotation on `node`, for the `w`/`b`
    /// jumps. Like vim's word motions these are screen-oriented: strand does not matter.
    pub fn on(&self, node: &GraphNode) -> Vec<i64> {
        self.starts.get(node).cloned().unwrap_or_default()
    }

    /// Node-local columns of the right border of each annotation on `node`, for the `e` jump,
    /// whatever the strand.
    pub fn ends_on(&self, node: &GraphNode) -> Vec<i64> {
        self.ends.get(node).cloned().unwrap_or_default()
    }
}

/// The sorted, distinct left-border columns of one node's flags, whatever their strand; see [`AnnotationStarts::on`].
fn flag_starts(flags: &[AnnotationFlag]) -> Vec<i64> {
    let mut starts: Vec<i64> = flags
        .iter()
        .filter_map(|flag| (!flag.continues_left).then_some(flag.bar_start))
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// The sorted, distinct right-border columns of one node's flags, whatever their strand: a
/// forward annotation's end or a reverse one's start. See [`AnnotationStarts::ends_on`].
fn flag_ends(flags: &[AnnotationFlag]) -> Vec<i64> {
    let mut ends: Vec<i64> = flags
        .iter()
        .filter_map(|flag| (!flag.continues_right).then_some(flag.bar_end - 1))
        .collect();
    ends.sort_unstable();
    ends.dedup();
    ends
}

/// Refill `layer` from the span overlays, using the colors [`reapply_overlays`] settled on
/// (so call it after that pass). Names wider than their node sit below the flag; other names
/// occupy the flag or space just left of it.
pub fn update_node_annotations<S: GraphSource<ProjectedGraph>>(
    layer: &NodeAnnotationLayer,
    engine: &LayoutEngine<ProjectedGraph, S>,
    overlays: &[GraphOverlay],
) {
    layer.replace(annotation_flags_by_node(engine, overlays));
}

/// Order a locus's slices left to right along their stored sequence, which is the order the
/// caps are assigned in: the first slice carries the left cap and the last the right cap. A
/// feature's segments arrive in whatever order its source listed them (a CDS in GFF line order,
/// a split mRNA in path order), so position is the only order every feature shares. Slices of
/// different stored nodes have no common coordinates and stay grouped in the order their
/// node first appeared.
fn order_slices_by_position(slices: &[GraphNodeSlice]) -> Vec<GraphNodeSlice> {
    let mut first_appearance: Vec<HashId> = Vec::new();
    for slice in slices {
        if !first_appearance.contains(&slice.block.node_id) {
            first_appearance.push(slice.block.node_id);
        }
    }
    let mut ordered = slices.to_vec();
    ordered.sort_by_key(|slice| {
        let group = first_appearance
            .iter()
            .position(|node_id| *node_id == slice.block.node_id);
        (group, slice.block.sequence_start + slice.start as i64)
    });
    ordered
}

/// Join consecutive slices of a locus that continue each other on the same node, such as the
/// parts of a GenBank `join(541..546,547..564)` location, so they are drawn as one bar. Slices
/// must already be in position order; see [`order_slices_by_position`]. Parts that don't meet
/// stay separate.
fn join_touching_slices(slices: &[GraphNodeSlice]) -> Vec<GraphNodeSlice> {
    let mut joined: Vec<GraphNodeSlice> = Vec::with_capacity(slices.len());
    for slice in slices {
        if let Some(previous) = joined.last_mut()
            && previous.block == slice.block
            && previous.strand == slice.strand
            && previous.end == slice.start
        {
            previous.end = slice.end;
            continue;
        }
        joined.push(*slice);
    }
    joined
}

/// Every span overlay's flags, unpacked, on the loaded nodes it covers. Every piece of a span
/// (its segments in position order, with touching ones joined by [`join_touching_slices`])
/// becomes a flag on its own node; the caps are drawn on the first and last piece that is
/// loaded, which is what `continues_left`/`continues_right` record. When only part of a feature
/// is loaded those are the edges of the loaded neighborhood, not the feature's true ends.
fn annotation_flags_by_node<S: GraphSource<ProjectedGraph>>(
    engine: &LayoutEngine<ProjectedGraph, S>,
    overlays: &[GraphOverlay],
) -> HashMap<GraphNode, Vec<AnnotationFlag>> {
    let theme = current_theme();
    let loaded = LoadedNodeSlices::new(engine.graph());
    let mut flags_by_node: HashMap<GraphNode, Vec<AnnotationFlag>> = HashMap::new();
    for overlay in overlays {
        let Some(span) = overlay.span().filter(|span| !span.name.is_empty()) else {
            continue;
        };
        let Some(locus) = graph_locus_from_annotation_span(span, &loaded) else {
            continue;
        };
        let color = match overlay.style.color {
            Color::Reset => theme[0x06],
            other => other,
        };
        let slices = join_touching_slices(&order_slices_by_position(&locus.slices));
        let last = slices.len().saturating_sub(1);
        let widest = slices
            .iter()
            .enumerate()
            .max_by_key(|(index, slice)| (slice.end - slice.start, -(*index as i64)))
            .map_or(0, |(index, _)| index);
        for (index, slice) in slices.iter().enumerate() {
            let width = slice.block.length();
            let bar_start = (slice.start as i64).clamp(0, width);
            let bar_end = (slice.end as i64).clamp(0, width);
            if bar_end <= bar_start {
                continue;
            }
            flags_by_node
                .entry(slice.block)
                .or_default()
                .push(AnnotationFlag {
                    id: span.id,
                    piece: index,
                    name: span.name.clone(),
                    color,
                    strand: slice.strand,
                    bar_start,
                    bar_end,
                    continues_left: index > 0,
                    continues_right: index < last,
                    show_label: index == widest,
                    label: LabelPlacement::Inside,
                    lane: 0,
                });
        }
    }
    flags_by_node
}

/// Use the renderer's recorded sequence row for overlays in either anchoring mode.
fn placed_sequence_row(frame: &FrameIndex<GraphNode>, node: GraphNode, rect: WorldRect) -> i64 {
    frame
        .cursor_row(node)
        .map_or_else(|| sequence_row(rect), |row| rect.min.y + row as i64)
}

/// The sequence row in a symmetric layout. Path-aware annotation layers use `area.max.y`.
/// In symmetric mode the layout's center row is where
/// edges attach. Everything below it is annotation
/// lanes. The layout centers a node on its position with `WorldRect::from_center_and_size`,
/// which puts `floor_half(rows)` rows below the center and the rest above (the extra row of
/// an even height goes above), so an annotated node asks for an odd height: `2 × lanes + 1`
/// rows leave exactly `lanes` rows under the sequence, mirrored by as many blank rows above
/// it that keep the sequence on the row the layout routes edges to.
fn sequence_row(area: WorldRect) -> i64 {
    let rows = area.max.y - area.min.y + 1;
    area.min.y + floor_half(rows)
}

/// `NodeRenderer` for the highest GenGraph zoom levels with annotations drawn under each
/// node as packed flags: a bar over the feature's columns, a `<` or `>` cap on its
/// directional end, and a name inside it or immediately to its left. The layout reserves
/// annotation rows and transparent padding so neighbors cannot overdraw labels while
/// edges remain visible through the padding.
pub struct GenGraphAnnotatedRenderer<S> {
    source: S,
    cache: Mutex<HashMap<GraphNode, Arc<str>>>,
    layer: NodeAnnotationLayer,
}

impl<S: SequenceSource> GenGraphAnnotatedRenderer<S> {
    pub fn new(source: S, layer: NodeAnnotationLayer) -> Self {
        Self {
            source,
            cache: Mutex::new(HashMap::new()),
            layer,
        }
    }
}

impl<S: SequenceSource> NodeRenderer<ProjectedGraph> for GenGraphAnnotatedRenderer<S> {
    fn get_node_size(&self, node: &GraphNode) -> (u64, u64) {
        start_end_node_size(node).unwrap_or_else(|| {
            let layout = self.layer.full(node);
            (
                layout.width as u64,
                self.layer.rendered_height(layout.height),
            )
        })
    }

    fn vertical_anchor(&self, _node: &GraphNode) -> VerticalAnchor {
        self.layer.vertical_anchor()
    }

    fn size_generation(&self) -> u64 {
        self.layer.size_generation()
    }

    fn map_column(&self, node: &GraphNode, raw: i64) -> i64 {
        self.layer.full(node).left_padding + raw
    }

    fn raw_column(&self, node: &GraphNode, column: i64) -> i64 {
        (column - self.layer.full(node).left_padding).clamp(0, (node.length() - 1).max(0))
    }

    fn cursor_columns(&self, node: &GraphNode) -> Option<CursorColumns> {
        let left_padding = self.layer.full(node).left_padding;
        Some(CursorColumns::Range(
            left_padding,
            left_padding + node.length().max(1) - 1,
        ))
    }

    /// The sequence row (see [`sequence_row`]); the flag lanes around it are only decoration.
    fn cursor_row(&self, node: &GraphNode) -> Option<u64> {
        let height = self.get_node_size(node).1;
        Some(match self.vertical_anchor(node) {
            VerticalAnchor::Center => floor_half(height as i64) as u64,
            VerticalAnchor::Top => height.saturating_sub(1),
        })
    }

    fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &GraphNode) {
        if render_start_end_node(buffer, area, node_id) {
            return;
        }
        let theme = current_theme();
        let background_style = Style::default().bg(theme[0x05]);
        let text_style = Style::default().bg(theme[0x05]).fg(theme[0x00]);

        let sequence_y = self.layer.sequence_row(area);
        let layout = self.layer.full(node_id);
        let sequence_pos = WorldPos::new(area.min.x + layout.left_padding, sequence_y);
        buffer.fill_rect_styled(
            WorldRect::from_coords(
                sequence_pos.x,
                sequence_y,
                sequence_pos.x + node_id.length().max(1) - 1,
                sequence_y,
            ),
            ' ',
            background_style,
        );

        let sequence = fetch_cached_sequence(&self.source, &self.cache, node_id)
            .unwrap_or_else(|_| Arc::from("Unknown Sequence"));
        buffer.set_string_styled(sequence_pos, &sequence, text_style);

        render_annotation_pieces(buffer, area, &layout, sequence_y);
    }

    fn is_visible(&self, node: &GraphNode) -> bool {
        is_drawn_node(node)
    }

    fn endcap(&self, node: &GraphNode) -> Option<Endcap> {
        sentinel_endcap(node)
    }
}

/// Truncate a genomic sequence from the inside, keeping the beginning and end.
///
/// # Arguments
/// * `s` - The sequence string to truncate
/// * `target_length` - Maximum length for the output string
///
/// # Returns
/// A string showing beginning.end if truncation needed, or original if short enough.
pub fn inner_truncation(s: &str, target_length: u32) -> String {
    if s.len() <= target_length as usize {
        return s.to_string();
    } else if target_length < 5 {
        return NODE_GLYPH.to_string(); // ⏺ is U+23FA
    }
    // Reserve one cell for the ellipsis marking the skipped middle.
    let left_len = (target_length - 1) / 2 + ((target_length - 1) % 2);
    let right_len = (target_length - 1) / 2;

    let left = &s[..left_len as usize];
    let right = &s[(s.len() - right_len as usize)..];

    format!("{}…{}", left, right)
}

/// Create a `LayoutEngine`/`ZoomLevels`/`GraphViewState` triple for a GenGraph with the
/// standard theme and settings.
///
/// This is the standard way to initialize a `GraphView` for GenGraph visualization: it dims
/// pruned edges and the nodes only they lead into (see [`GraphDimming`]), starts at
/// [`TRUNCATED_ZOOM_LEVEL`], and starts in free-camera mode (cursor hidden until the
/// user clicks a node or uses keyboard nav).
///
/// # Arguments
/// * `graph` - The GenGraph to visualize
/// * `source` - Sequence source the renderers use for sequence fetching (a live
///   `&GraphConnection`, or a `PathBuf` for callers that cannot hold one)
///
/// # Returns
/// The engine, zoom table, and view state ready to be passed to `GraphView::new`/rendered.
pub fn create_gen_graph_engine<'a, S: SequenceSource + Clone + 'a>(
    graph: GenGraph,
    source: S,
) -> (
    LayoutEngine<ProjectedGraph>,
    ZoomLevels<'a>,
    GraphViewState<GraphNode>,
) {
    build_gen_graph_engine(graph, build_zoom_levels(source))
}

/// Like [`create_gen_graph_engine`], but with annotation flags drawn under nodes at the
/// full-detail zoom steps from `layer` - see [`build_annotated_zoom_levels`].
pub fn create_annotated_gen_graph_engine<'a, S: SequenceSource + Clone + 'a>(
    graph: GenGraph,
    source: S,
    layer: NodeAnnotationLayer,
) -> (
    LayoutEngine<ProjectedGraph>,
    ZoomLevels<'a>,
    GraphViewState<GraphNode>,
) {
    build_gen_graph_engine(graph, build_annotated_zoom_levels(source, layer))
}

/// Like [`create_gen_graph_engine`], but for a `Send + Sync + 'static` sequence source
/// (e.g. `PathSequenceSource`), producing a zoom table that itself is `Send + Sync` - for
/// callers (the Jupyter widget's `#[pyclass]`) that must store the table as a field of a
/// type pyo3 requires to be `Send + Sync`.
pub fn create_send_sync_gen_graph_engine<S: SequenceSource + Clone + Send + Sync + 'static>(
    graph: GenGraph,
    source: S,
) -> (
    LayoutEngine<ProjectedGraph>,
    SendSyncZoomLevels,
    GraphViewState<GraphNode>,
) {
    build_gen_graph_engine(graph, build_send_sync_zoom_levels(source))
}

/// Create a thread-safe graph engine with annotation flags at full detail for Jupyter.
pub fn create_send_sync_annotated_gen_graph_engine<S>(
    graph: GenGraph,
    source: S,
    layer: NodeAnnotationLayer,
) -> (
    LayoutEngine<ProjectedGraph>,
    SendSyncZoomLevels,
    GraphViewState<GraphNode>,
)
where
    S: SequenceSource + Clone + Send + Sync + 'static,
{
    build_gen_graph_engine(graph, build_send_sync_annotated_zoom_levels(source, layer))
}

type GraphEngineSetup<R> = (
    LayoutEngine<ProjectedGraph>,
    Vec<(VisualDetail, R, GapPolicy)>,
    GraphViewState<GraphNode>,
);

/// The sides of its nodes an edge with these strands attaches to. A forward strand leaves the
/// end of its source and enters the start of its target, so a reverse strand does the opposite:
/// reading a node backwards leaves from its start and enters at its end. Unknown strands are
/// drawn like forward ones.
pub fn strand_ports(source_strand: Strand, target_strand: Strand) -> EdgePorts {
    EdgePorts::new(
        if source_strand == Strand::Reverse {
            NodeSide::West
        } else {
            NodeSide::East
        },
        if target_strand == Strand::Reverse {
            NodeSide::East
        } else {
            NodeSide::West
        },
    )
}

/// The sides of its endpoint nodes a projected edge attaches to.
pub fn edge_ports(graph: &ProjectedGraph, edge: &MultiEdgeId<GraphNode, HashId>) -> EdgePorts {
    let payload = graph
        .edge_weight(edge.source, edge.target)
        .and_then(|bundle| {
            bundle
                .iter()
                .find(|route| route.fingerprint() == edge.weight)
        })
        .expect("should find the projected edge in the graph that yielded its ID");
    let (source_strand, target_strand) = payload.strands();
    strand_ports(source_strand, target_strand)
}

/// Name a stored edge in full for highlighting: its two nodes and its strands, so a highlight
/// lands on this edge and not on a parallel edge with other strands.
pub fn stored_ported_edge(
    source: GraphNode,
    target: GraphNode,
    edge: &impl DisplayEdge,
) -> PortedEdge<GraphNode> {
    let (source_strand, target_strand) = edge.strands();
    PortedEdge::new(source, target, strand_ports(source_strand, target_strand))
}

/// The stored edge a walk crosses when it reads `from` and then `to`, each in the orientation
/// its slice carries.
///
/// A graph stores each physical edge once, in one reading direction. A walk reading with the
/// stored direction crosses `from -> to` with the slices' strands. A walk reading the other way
/// crosses the same edge as its reverse-complement twin, `to -> from` with both strands
/// complemented, and that stored edge is the one named. `None` when the graph holds neither
/// (the slices are not adjacent, or the edge is not loaded).
pub fn walk_hop_ported_edge(
    graph: &DiGraphMap<GraphNode, Vec<impl DisplayEdge>>,
    from: &GraphNodeSlice,
    to: &GraphNodeSlice,
) -> Option<PortedEdge<GraphNode>> {
    let stores = |source: GraphNode, target: GraphNode, ports: EdgePorts| {
        graph.edge_weight(source, target).is_some_and(|edges| {
            edges.iter().any(|edge| {
                let (source, target) = edge.strands();
                strand_ports(source, target) == ports
            })
        })
    };
    let read_forward = strand_ports(from.strand, to.strand);
    if stores(from.block, to.block, read_forward) {
        return Some(PortedEdge::new(from.block, to.block, read_forward));
    }
    let read_backward = strand_ports(to.strand.complement(), from.strand.complement());
    stores(to.block, from.block, read_backward)
        .then(|| PortedEdge::new(to.block, from.block, read_backward))
}

/// Shared body of [`create_gen_graph_engine`]/[`create_send_sync_gen_graph_engine`]: dims
/// pruned edges and the nodes only they lead into, starts at [`TRUNCATED_ZOOM_LEVEL`], and
/// starts in free-camera mode (cursor hidden until the user clicks a node or uses
/// keyboard nav).
///
/// Cycle safety (including a circular genome's `PATH_END -> PATH_START` closure) is left
/// entirely to `LayoutEngine`'s own per-window cycle detection (`crawl::build_window_graph`)
/// rather than a whole-graph pre-pass here - for the whole-graph-as-one-window case this is
/// today's only caller, that detects exactly the same cycles a dedicated whole-graph DFS would.
/// Reverse-complement link collapsing (redundant `A+ -> B+` / `B- -> A-` GFA pairs) is not
/// performed here either; that GFA-import cleanup is deferred for now.
fn build_gen_graph_engine<R>(
    graph: GenGraph,
    levels: Vec<(VisualDetail, R, GapPolicy)>,
) -> GraphEngineSetup<R> {
    let projection = crate::views::junction_projection::project_junctions(&graph);
    let mut graph = projection.graph;
    collapse_mirror_edges(&mut graph, Some(&projection.surviving_routes));
    let start_node = graph.nodes().find(|node| is_start_node(node.node_id));
    let mut view_state = GraphViewState::default();
    // The graph never grows, so one sync decides all of its dimming.
    GraphDimming::default().sync_with_routes(
        &graph,
        &EagerSource,
        Some(&projection.surviving_routes),
        &mut view_state,
    );
    apply_zoom_level(&mut view_state, TRUNCATED_ZOOM_LEVEL, &levels);
    let mut engine = LayoutEngine::new(graph);
    engine.set_edge_ports(edge_ports);
    if let Some(start_node) = start_node {
        engine.set_preferred_initial_anchor(start_node);
    }

    view_state.hide_cursor();

    (engine, levels, view_state)
}

type GraphEngineSetupLazy<R, S> = (
    LayoutEngine<ProjectedGraph, S>,
    Vec<(VisualDetail, R, GapPolicy)>,
    GraphViewState<GraphNode>,
);

/// Like [`build_gen_graph_engine`], but for a `graph` that is only seeded (e.g. just its
/// starting anchor) and grows lazily through `source` as the crawl reaches unloaded nodes -
/// see [`crate::views::lazy_graph_source::ProjectedGraphSource`]. The caller picks `zoom_index`
/// (see [`TRUNCATED_ZOOM_LEVEL`]). The view
/// state starts undimmed: callers keep a [`GraphDimming`] and sync it whenever the crawl may
/// have grown `engine.graph()`, which any render can do.
fn build_gen_graph_engine_lazy<R, S>(
    graph: ProjectedGraph,
    source: S,
    levels: Vec<(VisualDetail, R, GapPolicy)>,
    zoom_index: usize,
) -> GraphEngineSetupLazy<R, S>
where
    S: crate::views::lazy_graph_source::ProjectedBatchSource,
{
    let start_node = graph.nodes().find(|node| is_start_node(node.node_id));
    let mut view_state = GraphViewState::default();
    let mut engine = LayoutEngine::new_with_source(graph, source);
    engine.set_edge_ports(edge_ports);
    engine.set_batch_preparer(crate::views::lazy_graph_source::prepare_projected_batch::<S>);
    if let Some(start_node) = start_node {
        engine.set_preferred_initial_anchor(start_node);
    }
    // Show the start and end sentinels once per path leading to or from them.
    engine
        .set_replicate_nodes(Some(Arc::new(|node: GraphNode| is_terminal(node.node_id))))
        .expect("should have no world to rebuild before the first render");

    apply_zoom_level(&mut view_state, zoom_index, &levels);
    view_state.hide_cursor();

    (engine, levels, view_state)
}

/// Like [`create_annotated_gen_graph_engine`], but for a lazily-loaded `graph`/`source` pair
/// opened at `zoom_index` - see [`build_gen_graph_engine_lazy`], including how the caller keeps
/// it dimmed.
pub fn create_annotated_gen_graph_engine_lazy<'a, Src, Seq>(
    graph: ProjectedGraph,
    source: Src,
    sequence_source: Seq,
    layer: NodeAnnotationLayer,
    zoom_index: usize,
) -> (
    LayoutEngine<ProjectedGraph, Src>,
    ZoomLevels<'a>,
    GraphViewState<GraphNode>,
)
where
    Src: crate::views::lazy_graph_source::ProjectedBatchSource,
    Seq: SequenceSource + Clone + 'a,
{
    build_gen_graph_engine_lazy(
        graph,
        source,
        build_annotated_zoom_levels(sequence_source, layer),
        zoom_index,
    )
}

/// Like [`create_send_sync_annotated_gen_graph_engine`], but for a lazily-loaded `graph`/`source`
/// pair opened at `zoom_index` - see [`build_gen_graph_engine_lazy`], including how the caller
/// keeps it dimmed.
pub fn create_send_sync_annotated_gen_graph_engine_lazy<Src, Seq>(
    graph: ProjectedGraph,
    source: Src,
    sequence_source: Seq,
    layer: NodeAnnotationLayer,
    zoom_index: usize,
) -> (
    LayoutEngine<ProjectedGraph, Src>,
    SendSyncZoomLevels,
    GraphViewState<GraphNode>,
)
where
    Src: crate::views::lazy_graph_source::ProjectedBatchSource,
    Seq: SequenceSource + Clone + Send + Sync + 'static,
{
    build_gen_graph_engine_lazy(
        graph,
        source,
        build_send_sync_annotated_zoom_levels(sequence_source, layer),
        zoom_index,
    )
}

/// Compute the screen-space bounding corners of the matched region in a `GraphLocus`,
/// against the placed-node rects of the most recently rendered `GraphView` frame.
///
/// Returns `(left_pos, right_pos)` where:
/// - `left_pos` is the screen position of the first matched column in `blocks[0]`,
///   with the minimum y across all blocks
/// - `right_pos` is the screen position of the last matched column in `blocks[last]`,
///   with the maximum y across all blocks
///
/// Column offsets are clamped with `clamp_col` so they map correctly in every
/// detail level (e.g. truncated nodes collapse interior columns to the `…` cell).
///
/// Returns `None` if no block in the locus was placed by that render (all off-screen).
pub fn locus_label_bounds(
    locus: &GraphLocus,
    frame: &FrameIndex<GraphNode>,
    detail_level: VisualDetail,
) -> Option<(WorldPos, WorldPos)> {
    locus_label_bounds_mapped(locus, frame, |block, raw| {
        clamp_col(raw, block.length(), detail_level)
    })
}

fn locus_label_bounds_mapped(
    locus: &GraphLocus,
    frame: &FrameIndex<GraphNode>,
    map_column: impl Fn(GraphNode, i64) -> i64,
) -> Option<(WorldPos, WorldPos)> {
    let block_screen_pos = |block: GraphNode, col_raw: i64| -> Option<WorldPos> {
        let rect = frame.rect_of(block)?;
        let column = map_column(block, col_raw);
        Some(WorldPos::new(
            rect.min.x + column,
            placed_sequence_row(frame, block, rect),
        ))
    };

    let last = locus.slices.len() - 1;

    let left_pos = locus
        .slices
        .iter()
        .enumerate()
        .find_map(|(slice_index, slice)| {
            let col_raw = if slice_index == 0 {
                slice.start as i64
            } else {
                0
            };
            block_screen_pos(slice.block, col_raw)
        })?;

    let right_pos = locus
        .slices
        .iter()
        .enumerate()
        .rev()
        .find_map(|(slice_index, slice)| {
            let col_raw = if slice_index == last {
                slice.end.saturating_sub(1) as i64
            } else {
                slice.block.length() - 1
            };
            block_screen_pos(slice.block, col_raw)
        })?;

    let mut y_min = i64::MAX;
    let mut y_max = i64::MIN;
    for s in &locus.slices {
        let Some(rect) = frame.rect_of(s.block) else {
            continue;
        };
        let row = placed_sequence_row(frame, s.block, rect);
        y_min = y_min.min(row);
        y_max = y_max.max(row);
    }

    if y_min == i64::MAX {
        return None;
    }

    let left_pos = WorldPos::new(left_pos.x, y_max);
    let right_pos = WorldPos::new(right_pos.x, y_min);

    Some((left_pos, right_pos))
}

/// Apply detail-level clamping to a raw column offset.
///
/// In `Truncated` mode, interior columns of long nodes map to the `…` cell.
fn clamp_col(col_raw: i64, block_seq_len: i64, detail_level: VisualDetail) -> i64 {
    match detail_level {
        VisualDetail::Minimal => 0,
        VisualDetail::Truncated if block_seq_len > 13 => {
            clamp_truncated_col(col_raw, block_seq_len)
        }
        _ => col_raw,
    }
}

/// Map a sequence offset to a visual cell column inside a 13-cell truncated node.
///
/// Display layout: `AAAAAA…BBBBBB` — first 6 bases (cells 0-5), an ellipsis (cell 6),
/// and last 6 bases (cells 7-12). Skipped interior positions clamp to cell 6.
fn clamp_truncated_col(value: i64, block_seq_len: i64) -> i64 {
    if value < 6 {
        value
    } else if block_seq_len - value <= 6 {
        13 - (block_seq_len - value)
    } else {
        6
    }
}

/// Highlight only the matched bytes of a `GraphLocus`, using sub-rect tinting.
///
/// - Start node: tinted from `start_offset` to its right edge.
/// - Middle nodes: fully tinted.
/// - End node: tinted from its left edge to `end_offset` (exclusive).
///
/// The active renderer maps raw offsets to its displayed columns, including endpoint
/// columns at truncated detail.
pub fn highlight_match_range<R>(
    view_state: &mut GraphViewState<GraphNode>,
    levels: &[(VisualDetail, R, GapPolicy)],
    graph: &DiGraphMap<GraphNode, Vec<impl DisplayEdge>>,
    m: &GraphLocus,
    style: PathStyle,
) where
    R: NodeRenderer<ProjectedGraph>,
{
    let (_, renderer, _) = &levels[view_state.zoom_index.min(levels.len() - 1)];

    highlight_locus_cells(view_state, renderer, m, style);
    highlight_locus_edges(view_state, graph, m, style);
}

/// Light the edges a locus walks across, one per hop between consecutive slices. Each hop names
/// the stored edge with the walk's strands, so an inversion hop lights the strand-changing edge
/// and not its forward neighbor, and a walk that repeats a hop around a cycle lights it once.
fn highlight_locus_edges(
    view_state: &mut GraphViewState<GraphNode>,
    graph: &DiGraphMap<GraphNode, Vec<impl DisplayEdge>>,
    locus: &GraphLocus,
    style: PathStyle,
) {
    let mut lit: HashSet<PortedEdge<GraphNode>> = HashSet::new();
    for (from, to) in locus.slices.iter().zip(locus.slices.iter().skip(1)) {
        if let Some(ported_edge) = walk_hop_ported_edge(graph, from, to)
            && lit.insert(ported_edge)
        {
            view_state.set_edge_highlight(ported_edge, style);
        }
    }
}

/// Tint the sequence cells covered by a locus, leaving annotation lanes and edges alone.
fn highlight_locus_cells<R: NodeRenderer<ProjectedGraph>>(
    view_state: &mut GraphViewState<GraphNode>,
    renderer: &R,
    locus: &GraphLocus,
    style: PathStyle,
) {
    for slice in &locus.slices {
        let col_start_raw = slice.start as i64;
        let col_end_raw = slice.end.saturating_sub(1) as i64;
        // A node drawn narrower than its sequence (the single glyph of minimal detail) keeps
        // the highlight on the cells it does have.
        let last_column = (renderer.get_node_size(&slice.block).0 as i64 - 1).max(0);
        let (col_start, col_end) = (
            renderer
                .map_column(&slice.block, col_start_raw)
                .min(last_column),
            renderer
                .map_column(&slice.block, col_end_raw)
                .min(last_column),
        );
        let row = renderer.cursor_row(&slice.block).map_or_else(
            || floor_half(renderer.get_node_size(&slice.block).1 as i64),
            |row| row as i64,
        );
        view_state.set_cell_highlight(slice.block, (col_start, row), (col_end, row), style);
    }
}

/// Tint the sequence a reader asked to see (a `show()` target or a region search result), which
/// annotation flags alone would not mark. Apply after the flags have updated node heights.
pub fn highlight_target_loci<R: NodeRenderer<ProjectedGraph>>(
    graph: &DiGraphMap<GraphNode, Vec<impl DisplayEdge>>,
    view_state: &mut GraphViewState<GraphNode>,
    levels: &[(VisualDetail, R, GapPolicy)],
    overlays: &[GraphOverlay],
) {
    let loaded = LoadedNodeSlices::new(graph);
    for overlay in overlays {
        if !matches!(overlay.source, OverlaySource::Adhoc | OverlaySource::Search) {
            continue;
        }
        if let Some(locus) = overlay
            .span()
            .and_then(|span| graph_locus_from_annotation_span(span, &loaded))
        {
            highlight_match_range(view_state, levels, graph, &locus, overlay.style);
        }
    }
}

/// A mapped cell rectangle: the node it's on, and its top-left/bottom-right columns.
type CellRegion = (GraphNode, (i64, i64), (i64, i64));

/// A slice's occupied range for choosing distinct annotation colors. Compact flags
/// preserve endpoint order, so raw overlap is stable before their layout is rebuilt.
fn slice_region<R: NodeRenderer<ProjectedGraph>>(
    detail: VisualDetail,
    renderer: &R,
    slice: &GraphNodeSlice,
) -> CellRegion {
    let col_start = slice.start as i64;
    let col_end = slice.end.saturating_sub(1) as i64;
    let (start, end) = if detail == VisualDetail::Truncated {
        (col_start, col_end)
    } else {
        (
            renderer.map_column(&slice.block, col_start),
            renderer.map_column(&slice.block, col_end),
        )
    };
    let first_cell = (start, 0);
    let last_cell = (end, 0);
    (slice.block, first_cell, last_cell)
}

/// Whether two mapped cell regions occupy any of the same cells.
fn regions_overlap(a: &CellRegion, b: &CellRegion) -> bool {
    a.0 == b.0 && a.1.0 <= b.2.0 && b.1.0 <= a.2.0
}

/// The 8 theme accent slots annotation colors and `AnnotationColorCache::next_color` are
/// drawn from.
fn accent_colors() -> [Color; 8] {
    let theme = current_theme();
    [
        theme[0x08],
        theme[0x09],
        theme[0x0A],
        theme[0x0B],
        theme[0x0C],
        theme[0x0D],
        theme[0x0E],
        theme[0x0F],
    ]
}

/// Assign annotation colors and replace the path highlights on `view_state`.
///
/// Span overlays are processed longest-first. Each span's color
/// is chosen greedily: its color from a previous pass (`color_cache`) if it's still
/// conflict-free, or else the next color in rotation, so spans that never conflict with
/// anything still get spread across distinct colors instead of colors reshuffling across
/// frames or collapsing onto one repeated color. Only hunts for a different free accent
/// slot when the preferred color is actually taken by a previously-processed span whose
/// mapped cell range overlaps this one; only gives up and accepts a collision if every slot
/// is already taken by a genuine neighbor - with only 8 slots, a dense pile of
/// mutually-overlapping annotations can still collide, but this makes collisions the
/// exception rather than the default.
///
/// Spans whose id is pinned in `color_cache` (explicit `show(color=…)` / `plot(colors=…)`
/// choices) keep their pinned color verbatim and are never shifted for collision
/// avoidance, while still occupying their cells so automatic colors steer clear of them.
///
/// `overlays` is written back with the colors used by annotation bars and
/// labels. Annotation spans leave sequence cells and graph edges in their normal colors;
/// callers can apply ad hoc `show()` sequence highlights after updating flag layout.
/// Callers run this after zoom or detail changes, or every frame in the live TUI viewers
/// because the overlay set changes with scrolling.
pub fn reapply_overlays<R, S>(
    engine: &LayoutEngine<ProjectedGraph, S>,
    view_state: &mut GraphViewState<GraphNode>,
    levels: &[(VisualDetail, R, GapPolicy)],
    overlays: &mut [GraphOverlay],
    color_cache: &mut AnnotationColorCache,
) where
    R: NodeRenderer<ProjectedGraph>,
    S: GraphSource<ProjectedGraph>,
{
    let detail_level = levels[view_state.zoom_index.min(levels.len() - 1)].0;
    let graph = engine.graph();
    let loaded = LoadedNodeSlices::new(graph);

    // Only spans drawn at this detail level take part in coloring, the same ones the labels
    // below draw.
    let mut span_indices: Vec<usize> = overlays
        .iter()
        .enumerate()
        .filter(|(_, overlay)| overlay_shows_at(overlay, detail_level))
        .filter_map(|(index, overlay)| overlay.span().map(|_| index))
        .collect();
    span_indices.sort_by_key(|&index| {
        let span = overlays[index]
            .span()
            .expect("filtered to span overlays above");
        -(span
            .segments
            .iter()
            .map(|segment| segment.range.end - segment.range.start)
            .sum::<i64>())
    });

    // Use mapped span extents to keep overlapping annotation colors distinct.
    let accents = accent_colors();
    let mut occupied: Vec<(CellRegion, Color)> = Vec::new();
    // Resolve regions first so pinned spans occupy their cells before any automatic color is
    // chosen; otherwise an automatic span earlier in longest-first order could claim the
    // accent a later pinned span needs.
    let mut prepared: Vec<(usize, HashId, Vec<CellRegion>, Option<Color>)> = Vec::new();
    for index in span_indices {
        let span = overlays[index]
            .span()
            .expect("filtered to span overlays above");
        let Some(locus) = graph_locus_from_annotation_span(span, &loaded) else {
            continue;
        };
        let regions: Vec<CellRegion> = locus
            .slices
            .iter()
            .map(|slice| {
                slice_region(
                    detail_level,
                    &levels[view_state.zoom_index.min(levels.len() - 1)].1,
                    slice,
                )
            })
            .collect();
        let pinned = color_cache.pinned_color(&span.id);
        if let Some(pinned_color) = pinned {
            occupied.extend(regions.iter().map(|region| (*region, pinned_color)));
        }
        prepared.push((index, span.id, regions, pinned));
    }
    for (index, span_id, regions, pinned) in prepared {
        if let Some(pinned_color) = pinned {
            overlays[index].style.color = pinned_color;
            continue;
        }
        let used: Vec<Color> = occupied
            .iter()
            .filter(|(placed, _)| regions.iter().any(|region| regions_overlap(placed, region)))
            .map(|(_, color)| *color)
            .collect();

        // Prefer this span's previous color, or, the first time it's seen, the next color
        // in rotation, so spans that never conflict with anything still get spread across
        // distinct colors instead of repeatedly landing on the same one. Only hunt for a
        // different free accent slot when the preferred color is actually taken by
        // something this span overlaps; only give up and accept a collision if every slot
        // is taken.
        let preferred = color_cache
            .get(&span_id)
            .unwrap_or_else(|| color_cache.next_color(&accents));
        let color = if used.contains(&preferred) {
            accents
                .into_iter()
                .find(|candidate| !used.contains(candidate))
                .unwrap_or(preferred)
        } else {
            preferred
        };
        color_cache.set(span_id, color);

        for region in regions {
            occupied.push((region, color));
        }
        overlays[index].style.color = color;
    }

    // A path is resolved against whatever is loaded right now, so a batch the crawl adds
    // later picks up its share of the highlight on the next reapply.
    view_state.clear_all_highlights();
    for overlay in overlays.iter() {
        if let Some(path) = overlay.path() {
            let route = path.loaded_route(graph);
            for node in route.nodes {
                view_state.set_node_highlight(node, overlay.style);
            }
            for edge in route.edges {
                view_state.set_edge_highlight(edge, overlay.style);
            }
        }
    }
}

/// Everything besides the overlays themselves that highlights, annotation flags, and search
/// and path labels are resolved against: the zoom step (which picks the detail level) and the loaded
/// graph, identified by the active batch and how many nodes have been crawled in. Viewers
/// rebuild that overlay-derived state only when this or their overlays change, instead of on
/// every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayInputs {
    zoom_index: usize,
    active_batch: Option<BatchId>,
    loaded_nodes: usize,
}

impl OverlayInputs {
    pub fn current<S: GraphSource<ProjectedGraph>>(
        engine: &LayoutEngine<ProjectedGraph, S>,
        view_state: &GraphViewState<GraphNode>,
    ) -> Self {
        Self {
            zoom_index: view_state.zoom_index,
            active_batch: engine.active_batch(),
            loaded_nodes: engine.graph().node_count(),
        }
    }
}

/// One search or path label resolved against the loaded graph, waiting only for a camera to place it.
#[derive(Clone)]
struct PendingLabel {
    locus: GraphLocus,
    text: String,
    color: Color,
}

/// The floating search and path labels for a set of overlays at one detail level, mapped onto the loaded graph
/// and with covered spans already dropped. Only placement depends on the camera, so a viewer
/// rebuilds this when its overlays, zoom level, or loaded batch change and hands it to
/// [`draw_annotation_labels`] every frame.
#[derive(Clone)]
pub struct AnnotationLabels {
    detail_level: VisualDetail,
    labels: Vec<PendingLabel>,
    compact: Option<NodeAnnotationLayer>,
}

impl Default for AnnotationLabels {
    fn default() -> Self {
        Self {
            detail_level: VisualDetail::Minimal,
            labels: Vec::new(),
            compact: None,
        }
    }
}

impl AnnotationLabels {
    /// Use endpoint columns for floating search labels at truncated detail.
    pub fn with_compact_layout(mut self, layer: NodeAnnotationLayer) -> Self {
        self.compact = Some(layer);
        self
    }

    /// Resolve the labels of `overlays` at `detail_level` against `graph`.
    ///
    /// Overlays are labelled longest-first so the covered-by-later check matches highlight
    /// paint order. A label is dropped when its span is fully covered by a shorter overlay on
    /// top. Annotation names are drawn by the node renderers as part of their flags, so callers
    /// pass only search and path overlays; the annotation handling stays for viewers that
    /// draw without node annotation flags (the R widget).
    pub fn new(
        graph: &DiGraphMap<GraphNode, Vec<impl DisplayEdge>>,
        detail_level: VisualDetail,
        overlays: &[GraphOverlay],
    ) -> Self {
        let mut labeled: Vec<(&AnnotationSpan, PathStyle)> = overlays
            .iter()
            .filter(|overlay| overlay_shows_at(overlay, detail_level))
            .filter(|overlay| {
                detail_level != VisualDetail::Truncated || !overlay.source.is_annotation()
            })
            .filter_map(|overlay| {
                overlay
                    .span()
                    .filter(|span| !span.name.is_empty())
                    .map(|span| (span, overlay.style))
            })
            .collect();
        let mut result = Self {
            detail_level,
            ..Self::default()
        };
        if labeled.is_empty() {
            return result;
        }
        labeled.sort_by_key(|(span, _)| {
            -(span
                .segments
                .iter()
                .map(|segment| segment.range.end - segment.range.start)
                .sum::<i64>())
        });

        let span_refs: Vec<&AnnotationSpan> = labeled.iter().map(|(span, _)| *span).collect();
        let theme = current_theme();
        let loaded = LoadedNodeSlices::new(graph);
        for (index, (span, style)) in labeled.iter().enumerate() {
            let Some(locus) = graph_locus_from_annotation_span(span, &loaded) else {
                continue;
            };
            if span_covered_by_later(span, index, &span_refs) {
                continue;
            }
            let color = match style.color {
                Color::Reset => theme[0x06],
                other => other,
            };
            result.labels.push(PendingLabel {
                locus,
                text: span_label_text(span),
                color,
            });
        }
        result
    }
}

/// Whether `overlay` participates at `detail_level`. Annotation tracks are hidden at
/// minimal detail; truncated detail uses them for compact flags and color assignment.
fn overlay_shows_at(overlay: &GraphOverlay, detail_level: VisualDetail) -> bool {
    match detail_level {
        VisualDetail::Minimal => !matches!(overlay.source, OverlaySource::Track(_)),
        VisualDetail::Truncated => true,
        VisualDetail::Full => true,
    }
}

/// Draw `labels` near their spans after the graph has been rendered into `buffer`. A label with
/// no free cell near its span is left out.
pub fn draw_annotation_labels(
    buffer: &mut Buffer,
    area: Rect,
    view_state: &GraphViewState<GraphNode>,
    labels: &AnnotationLabels,
) {
    let max_distance = if labels.detail_level == VisualDetail::Minimal {
        10
    } else {
        5
    };
    for label in &labels.labels {
        let bounds = if labels.detail_level != VisualDetail::Minimal {
            labels
                .compact
                .as_ref()
                .and_then(|layer| {
                    locus_label_bounds_mapped(&label.locus, &view_state.frame, |node, raw| {
                        if labels.detail_level == VisualDetail::Full {
                            layer.full(&node).left_padding + raw
                        } else {
                            layer.compact(&node).map_column(raw)
                        }
                    })
                })
                .or_else(|| {
                    locus_label_bounds(&label.locus, &view_state.frame, labels.detail_level)
                })
        } else {
            locus_label_bounds(&label.locus, &view_state.frame, labels.detail_level)
        };
        let Some(bounds) = bounds else {
            continue;
        };
        draw_label_near_pos(
            buffer,
            area,
            bounds,
            &label.text,
            label.color,
            view_state,
            max_distance,
        );
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use gen_annotations::projection::AnnotationSegment;
    use gen_core::{PATH_END_NODE_ID, PATH_START_NODE_ID, Strand, range::Range};
    use gen_graph::GraphEdge;
    use gen_models::{block_group::BlockGroup, edge::Edge, sample::Sample};
    use gen_tui::{
        geometry::{WorldPos, WorldRect},
        graph_view::GraphView,
        highlight_style::LineStyle,
        testing::{TestGraphs, create_test_terminal, draw_graph, mocks::MockDomainGraph},
        world_buffer::{WorldBuffer, WorldViewport},
    };
    use petgraph::graph::NodeIndex;
    use ratatui::{backend::TestBackend, widgets::StatefulWidget as _};

    use super::*;
    use crate::{
        imports::{fasta::import_fasta, gfa::import_gfa},
        test_helpers::{setup_gen, setup_gen_on_disk},
        updates::vcf::update_with_vcf,
        views::{
            graph_overlay::OverlayContent,
            lazy_graph_source::{ProjectedGraphSource, seed_block_group_graph},
        },
    };

    const ZOOM_SNAPSHOT_SEQUENCES: [&str; 10] = [
        "A",
        "CG",
        "GAT",
        "TTAC",
        "ACGTA",
        "GATTACA",
        "CCGTAAGCT",
        "TTAACCGGATC",
        "ACGTTGCAACGTAGC",
        "GCTAACGTTAGGCCATGTA",
    ];

    #[derive(Clone, Copy)]
    struct SyntheticSequenceSource;

    impl SequenceSource for SyntheticSequenceSource {
        fn get_node_sequence(
            &self,
            _node_id: HashId,
            start: i64,
            end: i64,
        ) -> Result<String, SequenceError> {
            Ok("ACGTACGTAC"[start as usize..end as usize].to_string())
        }
    }

    struct ZoomSnapshotMinimal;

    impl NodeRenderer<MockDomainGraph> for ZoomSnapshotMinimal {
        fn get_node_size(&self, _node_id: &NodeIndex) -> (u64, u64) {
            (1, 1)
        }

        fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, _node_id: &NodeIndex) {
            buffer.set_char(area.left_center(), NODE_GLYPH);
        }
    }

    struct ZoomSnapshotTruncated;

    impl ZoomSnapshotTruncated {
        fn sequence(node_id: NodeIndex) -> &'static str {
            ZOOM_SNAPSHOT_SEQUENCES[node_id.index()]
        }
    }

    impl NodeRenderer<MockDomainGraph> for ZoomSnapshotTruncated {
        fn get_node_size(&self, node_id: &NodeIndex) -> (u64, u64) {
            (Self::sequence(*node_id).len().min(13) as u64, 1)
        }

        fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &NodeIndex) {
            let sequence = inner_truncation(Self::sequence(*node_id), 13);
            buffer.set_string_styled(area.left_center(), &sequence, Style::default());
        }
    }

    struct ZoomSnapshotFull;

    impl ZoomSnapshotFull {
        fn sequence(node_id: NodeIndex) -> &'static str {
            ZOOM_SNAPSHOT_SEQUENCES[node_id.index()]
        }
    }

    impl NodeRenderer<MockDomainGraph> for ZoomSnapshotFull {
        fn get_node_size(&self, node_id: &NodeIndex) -> (u64, u64) {
            (Self::sequence(*node_id).len() as u64, 1)
        }

        fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, node_id: &NodeIndex) {
            buffer.set_string_styled(
                area.left_center(),
                Self::sequence(*node_id),
                Style::default(),
            );
        }
    }

    /// Mirrors [`ZOOM_GAP_POLICIES`] paired with the mock renderers above, so
    /// `complex_dag_at_each_zoom_level` exercises the same five-step progression the
    /// production `build_zoom_levels` builds for a real GenGraph.
    fn zoom_snapshot_table() -> Vec<(Box<dyn NodeRenderer<MockDomainGraph>>, GapPolicy)> {
        vec![
            (Box::new(ZoomSnapshotMinimal), ZOOM_GAP_POLICIES[0]),
            (Box::new(ZoomSnapshotTruncated), ZOOM_GAP_POLICIES[1]),
            (Box::new(ZoomSnapshotFull), ZOOM_GAP_POLICIES[2]),
            (Box::new(ZoomSnapshotFull), ZOOM_GAP_POLICIES[3]),
            (Box::new(ZoomSnapshotFull), ZOOM_GAP_POLICIES[4]),
        ]
    }

    #[test]
    fn test_complex_dag_at_each_zoom_level() {
        let graph = TestGraphs::domain_complex_dag();

        for (level, (visual, gap_policy)) in zoom_snapshot_table().into_iter().enumerate() {
            let mut terminal = create_test_terminal(120, 40);
            let mut engine = LayoutEngine::new(graph.clone());
            let mut view_state = GraphViewState::default();
            view_state.zoom_index = level;
            view_state.gap_policy = gap_policy;

            draw_graph(&mut terminal, &mut engine, &visual, &mut view_state);

            insta::assert_snapshot!(format!("complex_dag_zoom_{level}"), terminal.backend());
        }
    }

    /// Importing a GFA cycle (no explicit path covering it) should not crash
    /// `create_gen_graph_engine`. All back edges in the graph (the GFA link cycle plus
    /// the synthetic `PATH_END -> PATH_START` edge added by import) must be detected and
    /// laid out backward so toposort sees an acyclic graph.
    #[test]
    fn test_create_gen_graph_engine_handles_circular_genome() {
        let mut gfa_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        gfa_path.push("fixtures/gfa/cycle_no_path.gfa");
        let collection_name = "cycle".to_string();
        let context = setup_gen();
        let conn = context.graph().conn();

        import_gfa(&context, &gfa_path, &collection_name, Sample::DEFAULT_NAME).unwrap();

        let block_group_id = BlockGroup::get_id(&collection_name, Sample::DEFAULT_NAME, "", None);
        let graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group_id, None).unwrap();
        let (mut engine, _visual, _view_state) =
            create_gen_graph_engine(graph, (conn, context.workspace()));
        let anchor = engine
            .default_anchor()
            .expect("circular genome graph should have nodes");
        let node_budget = engine.neighborhood_node_budget(80);
        engine
            .window_for(anchor, node_budget)
            .expect("layout should succeed on a circular genome instead of panicking in toposort");
    }

    #[test]
    fn test_create_gen_graph_engine_handles_multiple_cycles() {
        let gfa_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/gfa/multiple_cycles_no_path.gfa");
        let collection_name = "multiple-cycles".to_string();
        let context = setup_gen();
        let conn = context.graph().conn();

        import_gfa(&context, &gfa_path, &collection_name, Sample::DEFAULT_NAME).unwrap();

        let block_group_id = BlockGroup::get_id(&collection_name, Sample::DEFAULT_NAME, "", None);
        let graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group_id, None).unwrap();
        let (mut engine, _visual, _view_state) =
            create_gen_graph_engine(graph, (conn, context.workspace()));
        let anchor = engine
            .default_anchor()
            .expect("multiple-cycle graph should have nodes");
        let node_budget = engine.neighborhood_node_budget(80);
        engine.window_for(anchor, node_budget).expect(
            "layout should detect every cycle instead of excluding only the synthetic edge",
        );
    }

    /// Test coordinate handling for very large genomic sequences
    ///
    /// Genomic sequences can span hundreds of thousands of base pairs, creating
    /// world coordinates that exceed u16::MAX (65,535) when rendered. This test
    /// verifies that the coordinate conversion system handles such large values
    /// correctly without integer overflow or wraparound artifacts.
    #[test]
    fn test_coordinate_overflow_with_large_genomic_sequences() {
        // Set up a viewport for rendering genomic data
        let mut world_viewport = WorldViewport::new();
        world_viewport.viewport_bounds = ratatui::layout::Rect::new(0, 0, 80, 20);

        // Position camera to simulate viewing a region of a large genome
        // where sequence coordinates naturally reach high values
        let camera_center = WorldPos::new(40000, 0);
        world_viewport.camera_current = camera_center;

        let backend = TestBackend::new(80, 20);
        let mut terminal = ratatui::Terminal::new(backend).unwrap();
        let mut buffer = terminal.current_buffer_mut().clone();
        let world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);

        // Test a coordinate representing the end of a 100K base pair genomic sequence
        // Such large sequences are common in genomics (genes, regulatory regions, etc.)
        let large_genomic_pos = WorldPos::new(camera_center.x + 70000, 0); // ~110K coordinate

        // The coordinate conversion should handle large values gracefully:
        // - Return None if outside viewport (correct behavior)
        // - Never wrap around due to u16 overflow (incorrect behavior)
        let result = world_buffer.world_to_viewport(large_genomic_pos);

        assert!(
            result.is_none(),
            "Large genomic coordinates outside viewport should return None, not wrap around"
        );

        // Verify that normal-sized coordinates still work correctly
        let normal_pos = WorldPos::new(camera_center.x, camera_center.y);
        assert!(
            world_buffer.world_to_viewport(normal_pos).is_some(),
            "Coordinates within normal range should convert successfully"
        );
    }

    #[test]
    fn test_inner_truncation_no_truncation_needed() {
        let s = "hello";
        let truncated = inner_truncation(s, 10);
        assert_eq!(truncated, "hello");
    }

    #[test]
    fn test_inner_truncation_truncate_to_odd_length() {
        let s = "hello world";
        let truncated = inner_truncation(s, 7);
        assert_eq!(truncated, "hel…rld");
    }

    #[test]
    fn test_inner_truncation_truncate_to_even_length() {
        let s = "hello world";
        let truncated = inner_truncation(s, 8);
        assert_eq!(truncated, "hell…rld");
    }

    #[test]
    fn test_inner_truncation_empty_string() {
        let s = "";
        let truncated = inner_truncation(s, 5);
        assert_eq!(truncated, "");
    }

    #[test]
    fn test_inner_truncation_short_target() {
        let s = "hello world";
        let truncated = inner_truncation(s, 3);
        assert_eq!(truncated, NODE_GLYPH.to_string());
    }

    #[test]
    fn test_snapshot_zygosity_pruned_edges() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();

        let collection = "test";
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple.fa")
            .to_str()
            .unwrap()
            .to_string();
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple_zygosity.vcf")
            .to_str()
            .unwrap()
            .to_string();

        import_fasta(
            &context,
            &fasta_path,
            collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &vcf_path,
            collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        let gen_graph =
            Sample::get_graph(conn, context.workspace(), collection, "SAMPLE1", None).unwrap();
        let (mut engine, zoom_levels, mut view_state) =
            create_gen_graph_engine(gen_graph, (conn, context.workspace()));
        apply_zoom_level(&mut view_state, TRUNCATED_ZOOM_LEVEL, &zoom_levels);
        let centered = AlignedPath::new();
        let visual = PathAlignmentRenderer::new(
            Arc::clone(&zoom_levels[view_state.zoom_index].1),
            centered.clone(),
        );

        let mut terminal = create_test_terminal(132, 43);
        let snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut view_state);
        insta::assert_snapshot!("zygosity_pruned_edges", snapshot);

        // Centering the default sample's reference path re-lays out the same graph.
        let reference_block_group =
            Sample::get_block_groups(conn, collection, Sample::DEFAULT_NAME, None).remove(0);
        let reference_path =
            BlockGroup::get_current_path(conn, &reference_block_group.id, None).unwrap();
        centered.set(Some(PathMembership::load(conn, &reference_path.id, None)));
        let snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut view_state);
        insta::assert_snapshot!("zygosity_centered_on_reference_path", snapshot);
    }

    /// Renders through `ProjectedGraphSource` (the same lazy-crawl path the live TUI viewer uses for
    /// every non-historical block group - see `views::block_group::load_block_group_graph`),
    /// not the eager `BlockGroup::get_graph`, which the viewers no longer use for this case.
    fn render_gfa_snapshot(gfa_fixture: &str, collection_name: &str) -> String {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();

        let gfa_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(gfa_fixture);
        import_gfa(&context, &gfa_path, collection_name, Sample::DEFAULT_NAME).unwrap();

        let block_group_id = BlockGroup::get_id(collection_name, Sample::DEFAULT_NAME, "", None);
        let db_path = PathBuf::from(conn.path().expect("graph database has no file path"));
        let source = ProjectedGraphSource::new(db_path, block_group_id);
        let seed = seed_block_group_graph(conn, &block_group_id);
        let (mut engine, zoom_levels, mut view_state) = create_annotated_gen_graph_engine_lazy(
            crate::views::junction_projection::project_seed(&seed),
            source,
            (conn, context.workspace()),
            NodeAnnotationLayer::new(),
            FULL_ZOOM_LEVEL,
        );
        let visual = &zoom_levels[view_state.zoom_index].1;

        let mut terminal = create_test_terminal(132, 43);
        draw_graph(&mut terminal, &mut engine, visual, &mut view_state)
    }

    #[test]
    fn test_snapshot_gfa_cycle_no_path() {
        let snapshot = render_gfa_snapshot("fixtures/gfa/cycle_no_path.gfa", "cycle_no_path");
        insta::assert_snapshot!("gfa_cycle_no_path", snapshot);
    }

    #[test]
    fn test_snapshot_gfa_cycle_with_path() {
        let snapshot = render_gfa_snapshot("fixtures/gfa/cycle_with_path.gfa", "cycle_with_path");
        insta::assert_snapshot!("gfa_cycle_with_path", snapshot);
    }

    fn flag(name: &str, bar_start: i64, bar_end: i64, strand: Strand) -> AnnotationFlag {
        AnnotationFlag {
            id: HashId::convert_str(name),
            piece: 0,
            name: name.to_string(),
            color: Color::Red,
            strand,
            bar_start,
            bar_end,
            continues_left: false,
            continues_right: false,
            show_label: true,
            label: LabelPlacement::Inside,
            lane: 0,
        }
    }

    #[test]
    fn test_flag_starts_are_left_borders_for_every_strand() {
        let flags = [
            flag("forward", 2, 5, Strand::Forward),
            flag("reverse", 7, 10, Strand::Reverse),
        ];
        assert_eq!(flag_starts(&flags), vec![2, 7]);
    }

    #[test]
    fn test_flag_ends_are_right_borders_for_every_strand() {
        let flags = [
            flag("forward", 2, 5, Strand::Forward),
            flag("reverse", 7, 10, Strand::Reverse),
        ];
        assert_eq!(flag_ends(&flags), vec![4, 9]);
    }

    fn placement_of<'a>(flags: &'a [AnnotationFlag], name: &str) -> &'a AnnotationFlag {
        flags
            .iter()
            .find(|flag| flag.name == name)
            .expect("should contain the named flag")
    }

    #[test]
    fn test_pack_annotation_flags_places_names_inside_or_left() {
        let mut flags = vec![
            flag("AmpR", 10, 20, Strand::Forward),
            flag("snug", 14, 18, Strand::Forward),
            flag("long name here", 20, 24, Strand::Unknown),
            flag("promoter", 0, 4, Strand::Forward),
            flag("no room for this name", 5, 9, Strand::Reverse),
        ];
        pack_annotation_flags(&mut flags, 25);

        assert_eq!(placement_of(&flags, "AmpR").label, LabelPlacement::Inside);
        assert_eq!(
            placement_of(&flags, "snug").label,
            LabelPlacement::Beside(10),
            "a name as wide as its bar would cover the bar's ends, so it goes left"
        );
        assert_eq!(
            placement_of(&flags, "long name here").label,
            LabelPlacement::Beside(6),
            "a wider name uses existing room left of its bar"
        );
        assert_eq!(
            placement_of(&flags, "promoter").label,
            LabelPlacement::Beside(-8),
            "the node will reserve padding for label overhang"
        );
        assert_eq!(
            placement_of(&flags, "no room for this name").label,
            LabelPlacement::Beside(-16),
            "long names use left placement with transparent padding"
        );
    }

    #[test]
    fn test_pack_annotation_flags_shares_lanes_for_disjoint_extents() {
        let mut flags = vec![
            flag("a", 0, 5, Strand::Forward),
            flag("b", 6, 10, Strand::Forward),
            flag("c", 12, 30, Strand::Reverse),
        ];
        assert_eq!(pack_annotation_flags(&mut flags, 40), 1);
        assert!(flags.iter().all(|flag| flag.lane == 0));

        // Bars end to end share a lane, so a run of touching annotations stays in one row.
        let mut flags = vec![
            flag("a", 0, 5, Strand::Forward),
            flag("b", 5, 10, Strand::Forward),
        ];
        assert_eq!(pack_annotation_flags(&mut flags, 40), 1);

        // Labels to the left count as part of the arrow for row packing.
        let mut flags = vec![
            flag("z", 2, 4, Strand::Unknown),
            flag("abcdef", 10, 12, Strand::Unknown),
        ];
        assert_eq!(pack_annotation_flags(&mut flags, 40), 1);
        assert_eq!(
            placement_of(&flags, "abcdef").label,
            LabelPlacement::Beside(4)
        );

        // Three mutually overlapping bars need three lanes; a fourth disjoint one reuses
        // the first.
        let mut flags = vec![
            flag("a", 0, 20, Strand::Forward),
            flag("b", 5, 25, Strand::Forward),
            flag("c", 10, 30, Strand::Forward),
            flag("d", 22, 30, Strand::Forward),
        ];
        assert_eq!(pack_annotation_flags(&mut flags, 40), 3);
        assert_eq!(placement_of(&flags, "d").lane, 0);
    }

    #[test]
    fn test_pack_annotation_flags_stacks_overlapping_labels_wider_than_node() {
        let mut flags = vec![
            flag("first long feature", 1, 3, Strand::Forward),
            flag("second long feature", 2, 4, Strand::Reverse),
        ];
        assert_eq!(pack_annotation_flags(&mut flags, 5), 4);
        assert!(flags.iter().all(|flag| flag.label == LabelPlacement::Below));
        assert_eq!(placement_of(&flags, "first long feature").lane, 0);
        assert_eq!(placement_of(&flags, "second long feature").lane, 2);
    }

    #[test]
    fn test_annotation_renderers_keep_top_row_with_or_without_path() {
        let node = GraphNode {
            node_id: HashId::convert_str("top anchored"),
            sequence_start: 0,
            sequence_end: 40,
        };
        let path = AlignedPath::new();
        let layer = NodeAnnotationLayer::with_aligned_path(path.clone());
        layer.replace(HashMap::from([(
            node,
            vec![
                flag("a", 0, 10, Strand::Forward),
                flag("b", 5, 15, Strand::Forward),
            ],
        )]));
        let renderers: Vec<Box<dyn NodeRenderer<ProjectedGraph>>> = vec![
            Box::new(GenGraphAnnotatedRenderer::new(
                RepeatingSequenceSource,
                layer.clone(),
            )),
            Box::new(GenGraphTruncatedRenderer::with_layer(
                RepeatingSequenceSource,
                layer,
            )),
        ];
        for renderer in renderers {
            let initial_size = renderer.get_node_size(&node);
            let generation = renderer.size_generation();
            assert_eq!(renderer.vertical_anchor(&node), VerticalAnchor::Top);
            path.set(Some(PathMembership::default()));
            let size = renderer.get_node_size(&node);
            assert_eq!(size, initial_size);
            assert_eq!(renderer.vertical_anchor(&node), VerticalAnchor::Top);
            assert_eq!(renderer.cursor_row(&node), Some(size.1 - 1));
            assert_ne!(renderer.size_generation(), generation);
            let area = VerticalAnchor::Top.rect(WorldPos::new(30, 10), size);
            let mut buffer = Buffer::empty(Rect::new(0, 0, 80, 20));
            let mut viewport = WorldViewport::new();
            viewport.camera_current = WorldPos::new(40, 10);
            viewport.viewport_bounds = buffer.area;
            let mut world = WorldBuffer::new(&mut buffer, &viewport);
            renderer.render_node(&mut world, area, &node);
            let sequence_x = area.min.x + renderer.map_column(&node, 0);
            assert_eq!(
                world
                    .get_char_styled(WorldPos::new(sequence_x, area.max.y))
                    .map(|cell| cell.0),
                Some('A')
            );
            assert_eq!(renderer.content_rect(&node).max.y, size.1 as i64 - 1);
            path.set(None);
            assert_eq!(renderer.get_node_size(&node), initial_size);
            assert_eq!(renderer.vertical_anchor(&node), VerticalAnchor::Top);
        }
    }

    #[test]
    fn test_annotated_renderer_size_grows_with_lanes() {
        let node = GraphNode {
            node_id: HashId::convert_str("annotated"),
            sequence_start: 0,
            sequence_end: 40,
        };
        let layer = NodeAnnotationLayer::new();
        let renderer = GenGraphAnnotatedRenderer::new(SyntheticSequenceSource, layer.clone());
        assert_eq!(renderer.get_node_size(&node), (40, 1));

        layer.replace(HashMap::from([(
            node,
            vec![flag("a", 0, 10, Strand::Forward)],
        )]));
        assert_eq!(renderer.get_node_size(&node), (40, 2));

        layer.replace(HashMap::from([(
            node,
            vec![
                flag("a", 0, 10, Strand::Forward),
                flag("b", 5, 15, Strand::Forward),
            ],
        )]));
        assert_eq!(
            renderer.get_node_size(&node),
            (40, 3),
            "two lanes under the sequence need three rows including its top sequence row"
        );
    }

    #[test]
    fn test_full_annotation_label_below_preserves_nucleotide_mapping() {
        let node = GraphNode {
            node_id: HashId::convert_str("padded sequence"),
            sequence_start: 2,
            sequence_end: 6,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("long feature name", 0, 4, Strand::Forward)],
        )]));
        let renderer = GenGraphAnnotatedRenderer::new(SyntheticSequenceSource, layer.clone());
        let layout = layer.full(&node);
        assert_eq!(renderer.get_node_size(&node), (17, 3));
        assert!(layout.pieces[0].label_below);
        assert_eq!(layout.left_padding, 7);
        for raw in 0..node.length() {
            assert_eq!(renderer.map_column(&node, raw), layout.left_padding + raw);
            assert_eq!(
                renderer.raw_column(&node, renderer.map_column(&node, raw)),
                raw
            );
        }
        assert_eq!(renderer.raw_column(&node, 0), 0);
        assert_eq!(renderer.raw_column(&node, layout.width - 1), 3);
        assert_eq!(layout.pieces[0].left, renderer.map_column(&node, 0));
        assert_eq!(layout.pieces[0].right, renderer.map_column(&node, 3));
    }

    #[test]
    fn test_annotation_label_below_renders_inside_the_widened_node() {
        let node = GraphNode {
            node_id: HashId::convert_str("transparent padding"),
            sequence_start: 0,
            sequence_end: 4,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("long feature name", 0, 4, Strand::Forward)],
        )]));
        let renderers: Vec<Box<dyn NodeRenderer<ProjectedGraph>>> = vec![
            Box::new(GenGraphAnnotatedRenderer::new(
                RepeatingSequenceSource,
                layer.clone(),
            )),
            Box::new(GenGraphTruncatedRenderer::with_layer(
                RepeatingSequenceSource,
                layer,
            )),
        ];
        for renderer in renderers {
            let (width, height) = renderer.get_node_size(&node);
            assert_eq!(width, 17);
            assert_eq!(height, 3);
            let area = WorldRect::from_coords(25, 2, 25 + width as i64 - 1, 4);
            let mut viewport = WorldViewport::new();
            viewport.viewport_bounds = Rect::new(0, 0, 100, 20);
            viewport.camera_current = WorldPos::new(50, 10);
            let mut buffer = Buffer::empty(viewport.viewport_bounds);
            let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
            renderer.render_node(&mut world_buffer, area, &node);
            assert_eq!(
                world_buffer
                    .get_char_styled(WorldPos::new(32, 3))
                    .map(|cell| cell.0),
                Some('[')
            );
            assert_eq!(
                world_buffer
                    .get_char_styled(WorldPos::new(25, 2))
                    .map(|cell| cell.0),
                Some('l')
            );
        }
    }

    fn cell_piece(name: &str, left_glyph: char, right_glyph: char) -> AnnotationPiece {
        AnnotationPiece {
            id: HashId::convert_str(name),
            piece: 0,
            color: Color::Green,
            row: 0,
            pinned_row: None,
            label_left: false,
            label_below: false,
            left: 3,
            right: 3,
            label: None,
            left_glyph,
            right_glyph,
        }
    }

    fn glyph_after_drawing(pieces: Vec<AnnotationPiece>) -> Option<char> {
        let layout = NodeAnnotationLayout {
            pieces,
            ..NodeAnnotationLayout::default()
        };
        let area = WorldRect::from_coords(2, 2, 12, 8);
        let mut viewport = WorldViewport::new();
        viewport.viewport_bounds = Rect::new(0, 0, 100, 20);
        viewport.camera_current = WorldPos::new(50, 10);
        let mut buffer = Buffer::empty(viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
        render_annotation_pieces(&mut world_buffer, area, &layout, 5);
        world_buffer.get_char(WorldPos::new(area.min.x + 3, 4))
    }

    #[test]
    fn test_one_cell_start_cap_is_not_overdrawn_by_the_continuation_glyph() {
        assert_eq!(
            glyph_after_drawing(vec![cell_piece("forward", '[', ANNOTATION_BAR)]),
            Some('[')
        );
        assert_eq!(
            glyph_after_drawing(vec![cell_piece(
                "reverse",
                ANNOTATION_REVERSE_CAP,
                ANNOTATION_BAR
            )]),
            Some(ANNOTATION_REVERSE_CAP)
        );
    }

    #[test]
    fn test_one_cell_end_cap_is_not_overdrawn_by_the_continuation_glyph() {
        assert_eq!(
            glyph_after_drawing(vec![cell_piece(
                "forward",
                ANNOTATION_BAR,
                ANNOTATION_FORWARD_CAP
            )]),
            Some(ANNOTATION_FORWARD_CAP)
        );
        assert_eq!(
            glyph_after_drawing(vec![cell_piece("reverse", ANNOTATION_BAR, ']')]),
            Some(']')
        );
    }

    #[test]
    fn test_one_cell_feature_keeps_its_directional_cap() {
        assert_eq!(
            glyph_after_drawing(vec![cell_piece("forward", '[', ANNOTATION_FORWARD_CAP)]),
            Some(ANNOTATION_FORWARD_CAP)
        );
        assert_eq!(
            glyph_after_drawing(vec![cell_piece("reverse", ANNOTATION_REVERSE_CAP, ']')]),
            Some(ANNOTATION_REVERSE_CAP)
        );
        assert_eq!(
            glyph_after_drawing(vec![cell_piece("unknown", '[', ']')]),
            Some(ANNOTATION_SINGLE_BASE_MARK)
        );
    }

    #[test]
    fn test_stacked_pieces_never_hide_a_cap_under_a_bar() {
        let cap = cell_piece("capped", '[', ANNOTATION_BAR);
        let bar = cell_piece("continuing", ANNOTATION_BAR, ANNOTATION_BAR);
        assert_eq!(
            glyph_after_drawing(vec![cap.clone(), bar.clone()]),
            Some('[')
        );
        assert_eq!(glyph_after_drawing(vec![bar, cap]), Some('['));
    }

    fn continuing_flag(name: &str, piece: usize, bar_start: i64, bar_end: i64) -> AnnotationFlag {
        AnnotationFlag {
            piece,
            continues_left: true,
            ..flag(name, bar_start, bar_end, Strand::Forward)
        }
    }

    fn path_edge(name: &str, source: (HashId, i64), target: (HashId, i64)) -> Edge {
        Edge {
            id: HashId::convert_str(name),
            source_node_id: source.0,
            source_coordinate: source.1,
            source_strand: Strand::Forward,
            target_node_id: target.0,
            target_coordinate: target.1,
            target_strand: Strand::Forward,
        }
    }

    fn annotation_row(layer: &NodeAnnotationLayer, node: &GraphNode, name: &str) -> usize {
        layer
            .compact(node)
            .pieces
            .iter()
            .find(|piece| piece.id == HashId::convert_str(name))
            .map(|piece| piece.row)
            .expect("should have the annotation piece")
    }

    /// Alleles of a bubble sit above the centered row, so only the nodes on the centered path
    /// keep an annotation's row from one node to the next.
    #[test]
    fn test_annotation_rows_are_held_between_nodes_on_the_aligned_path() {
        let [before, after, allele] = ["before", "after", "allele"].map(HashId::convert_str);
        let node = |node_id: HashId| GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 20,
        };
        let flags_for = |second: GraphNode| {
            HashMap::from([
                (node(before), vec![flag("A", 2, 10, Strand::Forward)]),
                (
                    second,
                    vec![
                        flag("C", 0, 10, Strand::Forward),
                        continuing_flag("A", 1, 2, 10),
                    ],
                ),
            ])
        };
        let membership = PathMembership::from_edges(&[
            path_edge("start", (PATH_START_NODE_ID, 0), (before, 0)),
            path_edge("join", (before, 20), (after, 0)),
            path_edge("end", (after, 20), (PATH_END_NODE_ID, 0)),
        ]);
        let centered = AlignedPath::new();
        centered.set(Some(membership));
        let layer = NodeAnnotationLayer::with_aligned_path(centered);

        layer.replace(flags_for(node(after)));
        assert_eq!(annotation_row(&layer, &node(after), "A"), 0);

        layer.replace(flags_for(node(allele)));
        assert_eq!(annotation_row(&layer, &node(allele), "A"), 1);
    }

    #[test]
    fn test_compact_name_limit_rebuilds_node_geometry() {
        let node = GraphNode {
            node_id: HashId::convert_str("named"),
            sequence_start: 0,
            sequence_end: 40,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("abcdefghijklmnopqrstuvwxyz", 5, 6, Strand::Forward)],
        )]));
        let original_width = layer.compact(&node).width;
        assert_eq!(
            layer.compact(&node).pieces[0].label.as_deref(),
            Some("abcdefghijklmnopqrstuvwxyz")
        );
        let generation = layer.size_generation();
        layer.set_name_limit(4);
        let compact = layer.compact(&node);
        assert_eq!(compact.pieces[0].label.as_deref(), Some("abc."));
        assert!(compact.width < original_width);
        assert_ne!(layer.size_generation(), generation);
    }

    #[test]
    fn test_hiding_compact_names_keeps_full_detail_names() {
        let node = GraphNode {
            node_id: HashId::convert_str("hidden compact names"),
            sequence_start: 0,
            sequence_end: 40,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("abcdefghijklmnopqrstuvwxyz", 5, 6, Strand::Forward)],
        )]));
        let shown_width = layer.compact(&node).width;
        let generation = layer.size_generation();
        layer.set_compact_names(false);
        let compact = layer.compact(&node);
        assert_eq!(compact.pieces[0].label, None);
        assert!(compact.width < shown_width);
        assert_ne!(layer.size_generation(), generation);
        assert_eq!(
            layer.full(&node).pieces[0].label.as_deref(),
            Some("abcdefghijklmnopqrstuvwxyz")
        );
        layer.set_compact_names(true);
        assert_eq!(layer.compact(&node).width, shown_width);
    }

    #[test]
    fn test_compact_label_expansion_exposes_only_retained_nucleotide_columns() {
        let node = GraphNode {
            node_id: HashId::convert_str("expanded cursor sequence"),
            sequence_start: 100,
            sequence_end: 120,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("feature", 0, 20, Strand::Forward)],
        )]));
        let renderer =
            GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer.clone());
        assert_eq!(renderer.get_node_size(&node), (9, 2));
        let Some(CursorColumns::Positions(columns)) = renderer.cursor_columns(&node) else {
            panic!("should expose discrete nucleotide columns");
        };
        assert_eq!(columns, [0, 1, 2, 3, 5, 6, 7, 8]);
        let layout = layer.compact(&node);
        assert!(!layout.pieces[0].label_left);
        for raw in layout.events.iter().copied() {
            assert_eq!(
                renderer.raw_column(&node, renderer.map_column(&node, raw)),
                raw
            );
        }
        assert_eq!(renderer.map_column(&node, 19), 8);
    }

    #[test]
    fn test_compact_node_shows_sequence_anchors_and_annotation_endpoints() {
        let node = GraphNode {
            node_id: HashId::convert_str("compact bar"),
            sequence_start: 0,
            sequence_end: 20,
        };
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([(
            node,
            vec![flag("feature", 2, 10, Strand::Forward)],
        )]));
        let layout = layer.compact(&node);
        let renderer = GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer);
        let (width, height) = renderer.get_node_size(&node);
        let area = WorldRect::from_coords(2, 2, width as i64 + 1, height as i64 + 1);
        let mut viewport = WorldViewport::new();
        viewport.viewport_bounds = Rect::new(0, 0, 40, 12);
        viewport.camera_current = WorldPos::new(20, 6);
        let mut buffer = Buffer::empty(viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
        renderer.render_node(&mut world_buffer, area, &node);

        let theme = current_theme();
        let bar_row = area.max.y;
        let above = world_buffer
            .get_char_styled(WorldPos::new(area.min.x, bar_row + 1))
            .expect("should paint the row above the bar");
        let annotation = world_buffer
            .get_char_styled(WorldPos::new(area.min.x, bar_row - 1))
            .expect("should paint the annotation row");
        assert_eq!(above.1.bg, Some(Color::Reset));
        for column in area.min.x + layout.left_padding
            ..=area.min.x + layout.left_padding + layout.columns.last().copied().unwrap_or(0)
        {
            let bar = world_buffer
                .get_char_styled(WorldPos::new(column, bar_row))
                .expect("should paint the sequence row across its width");
            let local = column - area.min.x;
            let expected = layout
                .events
                .iter()
                .zip(&layout.columns)
                .find(|(_, event_column)| layout.left_padding + **event_column == local)
                .map_or('…', |(raw, _)| {
                    "ACGT".chars().nth(*raw as usize % 4).unwrap()
                });
            assert_eq!(bar.0, expected);
            assert_eq!(bar.1.fg, Some(theme[0x00]));
            assert_eq!(bar.1.bg, Some(theme[0x05]));
        }
        assert_eq!(annotation.1.bg, Some(theme[0x00]));
    }

    #[test]
    fn test_short_compact_nodes_show_every_base_with_and_without_labels() {
        for length in 1..=3 {
            for annotated in [false, true] {
                let node = GraphNode {
                    node_id: HashId::convert_str("short sequence"),
                    sequence_start: 100,
                    sequence_end: 100 + length,
                };
                let layer = NodeAnnotationLayer::new();
                if annotated {
                    layer.replace(HashMap::from([(
                        node,
                        vec![flag("feature", 0, length, Strand::Forward)],
                    )]));
                }
                let layout = layer.compact(&node);
                let renderer =
                    GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer);
                let (width, height) = renderer.get_node_size(&node);
                assert!(width >= length as u64);
                let area = WorldRect::from_coords(2, 2, width as i64 + 1, height as i64 + 1);
                let mut viewport = WorldViewport::new();
                viewport.viewport_bounds = Rect::new(0, 0, 40, 12);
                viewport.camera_current = WorldPos::new(20, 6);
                let mut buffer = Buffer::empty(viewport.viewport_bounds);
                let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
                renderer.render_node(&mut world_buffer, area, &node);
                for raw in 0..length {
                    let column = renderer.map_column(&node, raw);
                    assert_eq!(renderer.raw_column(&node, column), raw);
                    let cell = world_buffer
                        .get_char_styled(WorldPos::new(area.min.x + column, area.max.y))
                        .expect("should render each short-node base");
                    assert_eq!(cell.0, "ACG".chars().nth(raw as usize).unwrap());
                }
                assert_eq!(layout.events.len(), length as usize);
            }
        }
    }

    #[test]
    fn test_two_base_continuation_renders_sequence_and_stacked_internal_markers() {
        let short_node = GraphNode {
            node_id: HashId::convert_str("two base continuation render"),
            sequence_start: 10,
            sequence_end: 12,
        };
        let first_host = GraphNode {
            node_id: HashId::convert_str("first label host"),
            sequence_start: 0,
            sequence_end: 20,
        };
        let second_host = GraphNode {
            node_id: HashId::convert_str("second label host"),
            sequence_start: 0,
            sequence_end: 20,
        };
        let mut first = flag("first", 0, 2, Strand::Forward);
        first.piece = 1;
        first.continues_left = true;
        first.continues_right = true;
        let mut second = flag("second", 0, 2, Strand::Forward);
        second.piece = 1;
        second.continues_left = true;
        second.continues_right = true;
        let mut first_label = flag("first", 0, 10, Strand::Forward);
        first_label.piece = 2;
        let mut second_label = flag("second", 0, 10, Strand::Forward);
        second_label.piece = 2;
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([
            (short_node, vec![first, second]),
            (first_host, vec![first_label]),
            (second_host, vec![second_label]),
        ]));
        let renderer = GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer);
        assert_eq!(renderer.get_node_size(&short_node), (2, 3));

        let area = WorldRect::from_coords(2, 2, 3, 4);
        let mut viewport = WorldViewport::new();
        viewport.viewport_bounds = Rect::new(0, 0, 40, 12);
        viewport.camera_current = WorldPos::new(20, 6);
        let mut buffer = Buffer::empty(viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
        renderer.render_node(&mut world_buffer, area, &short_node);

        let center = area.max.y;
        let theme = current_theme();
        let sequence_cell = world_buffer
            .get_char_styled(WorldPos::new(2, center))
            .expect("should paint the center cell");
        assert_eq!(sequence_cell.0, 'G');
        assert_eq!(
            world_buffer
                .get_char_styled(WorldPos::new(3, center))
                .unwrap()
                .0,
            'T'
        );
        assert_eq!(sequence_cell.1.fg, Some(theme[0x00]));
        assert_eq!(sequence_cell.1.bg, Some(theme[0x05]));
        for row in [center - 1, center - 2] {
            assert_eq!(
                world_buffer
                    .get_char_styled(WorldPos::new(2, row))
                    .expect("should paint an annotation marker")
                    .0,
                ANNOTATION_BAR
            );
        }
    }

    #[test]
    fn test_unlabeled_single_base_node_shows_sequence_and_annotation_symbol() {
        let one_base = GraphNode {
            node_id: HashId::convert_str("one base"),
            sequence_start: 100,
            sequence_end: 101,
        };
        let label_host = GraphNode {
            node_id: HashId::convert_str("label host"),
            sequence_start: 0,
            sequence_end: 20,
        };
        let layer = NodeAnnotationLayer::new();
        let mut first = flag("feature", 0, 1, Strand::Forward);
        first.piece = 0;
        first.continues_right = true;
        let mut second = flag("feature", 2, 10, Strand::Forward);
        second.piece = 1;
        layer.replace(HashMap::from([
            (one_base, vec![first]),
            (label_host, vec![second]),
        ]));
        let renderer = GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer);
        assert_eq!(renderer.get_node_size(&one_base), (1, 2));
        let area = WorldRect::from_coords(2, 2, 2, 3);
        let mut viewport = WorldViewport::new();
        viewport.viewport_bounds = Rect::new(0, 0, 40, 12);
        viewport.camera_current = WorldPos::new(20, 6);
        let mut buffer = Buffer::empty(viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
        renderer.render_node(&mut world_buffer, area, &one_base);
        let row = area.max.y;
        assert_eq!(
            world_buffer
                .get_char_styled(WorldPos::new(2, row))
                .unwrap()
                .0,
            'A'
        );
        assert_eq!(
            world_buffer
                .get_char_styled(WorldPos::new(2, row - 1))
                .unwrap()
                .0,
            '['
        );
    }

    #[test]
    fn test_continuations_show_sequence_context_without_extra_boundary_columns() {
        let first = GraphNode {
            node_id: HashId::convert_str("first piece"),
            sequence_start: 0,
            sequence_end: 20,
        };
        let middle = GraphNode {
            node_id: HashId::convert_str("middle piece"),
            sequence_start: 20,
            sequence_end: 40,
        };
        let last = GraphNode {
            node_id: HashId::convert_str("last piece"),
            sequence_start: 40,
            sequence_end: 60,
        };
        let mut first_flag = flag("span", 2, 20, Strand::Forward);
        first_flag.continues_right = true;
        let mut middle_flag = flag("span", 0, 20, Strand::Forward);
        middle_flag.piece = 1;
        middle_flag.continues_left = true;
        middle_flag.continues_right = true;
        let mut last_flag = flag("span", 0, 8, Strand::Forward);
        last_flag.piece = 2;
        last_flag.continues_left = true;
        let layer = NodeAnnotationLayer::new();
        layer.replace(HashMap::from([
            (first, vec![first_flag]),
            (middle, vec![middle_flag]),
            (last, vec![last_flag]),
        ]));
        let layout = layer.compact(&middle);
        assert!(layout.base_markers.is_empty());
        assert_eq!(layout.events, [0, 1, 2, 18, 19]);
        let renderer = GenGraphTruncatedRenderer::with_layer(RepeatingSequenceSource, layer);
        let (width, height) = renderer.get_node_size(&middle);
        let area = WorldRect::from_coords(2, 2, 1 + width as i64, 1 + height as i64);
        let mut viewport = WorldViewport::new();
        viewport.viewport_bounds = Rect::new(0, 0, 80, 12);
        viewport.camera_current = WorldPos::new(40, 6);
        let mut buffer = Buffer::empty(viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &viewport);
        renderer.render_node(&mut world_buffer, area, &middle);
        let row = area.max.y;
        for column in area.min.x + layout.left_padding
            ..=area.min.x + layout.left_padding + layout.columns.last().copied().unwrap_or(0)
        {
            assert_eq!(
                world_buffer
                    .get_char_styled(WorldPos::new(column, row))
                    .expect("should paint continuation sequence cell")
                    .0,
                layout
                    .events
                    .iter()
                    .zip(&layout.columns)
                    .find(|(_, mapped)| layout.left_padding + **mapped == column - area.min.x)
                    .map_or('…', |(raw, _)| "ACGT"
                        .chars()
                        .nth(*raw as usize % 4)
                        .unwrap()),
            );
        }
    }

    #[test]
    fn test_annotated_renderer_size_generation_moves_only_when_geometry_changes() {
        let node = GraphNode {
            node_id: HashId::convert_str("annotated"),
            sequence_start: 0,
            sequence_end: 40,
        };
        let layer = NodeAnnotationLayer::new();
        let renderer = GenGraphAnnotatedRenderer::new(SyntheticSequenceSource, layer.clone());
        let initial = renderer.size_generation();

        layer.replace(HashMap::new());
        assert_eq!(renderer.size_generation(), initial);

        layer.replace(HashMap::from([(
            node,
            vec![flag("a", 0, 10, Strand::Forward)],
        )]));
        let one_lane = renderer.size_generation();
        assert_ne!(one_lane, initial);

        // Moving the annotation away from the node start adds a compact gap.
        layer.replace(HashMap::from([(
            node,
            vec![flag("a", 2, 12, Strand::Forward)],
        )]));
        let shifted_lane = renderer.size_generation();
        assert_ne!(shifted_lane, one_lane);

        layer.replace(HashMap::from([(
            node,
            vec![
                flag("a", 0, 10, Strand::Forward),
                flag("b", 5, 15, Strand::Forward),
            ],
        )]));
        let two_lanes = renderer.size_generation();
        assert_ne!(two_lanes, shifted_lane);

        layer.replace(HashMap::new());
        assert_ne!(renderer.size_generation(), two_lanes);
    }

    #[derive(Clone, Copy)]
    struct RepeatingSequenceSource;

    impl SequenceSource for RepeatingSequenceSource {
        fn get_node_sequence(
            &self,
            _node_id: HashId,
            start: i64,
            end: i64,
        ) -> Result<String, SequenceError> {
            Ok("ACGT"
                .chars()
                .cycle()
                .skip(start as usize)
                .take((end - start) as usize)
                .collect())
        }
    }

    fn span_overlay(name: &str, segments: Vec<(GraphNode, i64, i64, Strand)>) -> GraphOverlay {
        GraphOverlay {
            content: OverlayContent::Span(AnnotationSpan {
                id: HashId::convert_str(name),
                name: name.to_string(),
                feature_type: None,
                segments: segments
                    .into_iter()
                    .map(|(node, start, end, strand)| AnnotationSegment {
                        node_id: node.node_id,
                        range: Range {
                            start: node.sequence_start + start,
                            end: node.sequence_start + end,
                        },
                        strand,
                    })
                    .collect(),
            }),
            source: OverlaySource::Track("features".to_string()),
            style: PathStyle {
                color: Color::Reset,
                line_style: LineStyle::Normal,
                merge_glyphs: true,
            },
        }
    }

    /// A graph holding the start and end sentinels and one 30-base node per name, unconnected.
    fn sentinels_and_nodes(names: &[&str]) -> GenGraph {
        let mut graph = GenGraph::new();
        for node_id in [PATH_START_NODE_ID, PATH_END_NODE_ID] {
            graph.add_node(GraphNode {
                node_id,
                sequence_start: 0,
                sequence_end: 0,
            });
        }
        for name in names {
            graph.add_node(GraphNode {
                node_id: HashId::convert_str(name),
                sequence_start: 0,
                sequence_end: 30,
            });
        }
        graph
    }

    #[test]
    fn test_zoom_table_has_one_minimal_step_before_truncated() {
        let levels = build_zoom_levels(SyntheticSequenceSource);
        let details: Vec<VisualDetail> = levels.iter().map(|(detail, _, _)| *detail).collect();
        assert_eq!(
            details,
            [
                VisualDetail::Minimal,
                VisualDetail::Truncated,
                VisualDetail::Full,
                VisualDetail::Full,
                VisualDetail::Full,
            ]
        );
        assert_eq!(details[MINIMAL_ZOOM_LEVEL], VisualDetail::Minimal);
        assert_eq!(details[FULL_ZOOM_LEVEL], VisualDetail::Full);
        assert_eq!(details[TRUNCATED_ZOOM_LEVEL], VisualDetail::Truncated);
    }

    #[test]
    fn test_annotation_labels_leave_out_annotations_at_truncated_detail() {
        let graph = sentinels_and_nodes(&["a"]);
        let node_a = GraphNode {
            node_id: HashId::convert_str("a"),
            sequence_start: 0,
            sequence_end: 30,
        };
        // Each span is shorter than the one before, so none is covered by a later one.
        let track = span_overlay("track", vec![(node_a, 0, 30, Strand::Unknown)]);
        let mut keyed = span_overlay("keyed", vec![(node_a, 0, 25, Strand::Unknown)]);
        keyed.source = OverlaySource::Track("keyed".to_string());
        let mut adhoc = span_overlay("adhoc", vec![(node_a, 0, 20, Strand::Unknown)]);
        adhoc.source = OverlaySource::Adhoc;
        let mut search = span_overlay("match", vec![(node_a, 0, 10, Strand::Unknown)]);
        search.source = OverlaySource::Search;
        let overlays = vec![track, keyed, adhoc, search];

        let label_texts = |detail_level| -> Vec<String> {
            AnnotationLabels::new(&graph, detail_level, &overlays)
                .labels
                .into_iter()
                .map(|label| label.text)
                .collect()
        };
        assert_eq!(label_texts(VisualDetail::Truncated), ["match"]);
        assert_eq!(
            label_texts(VisualDetail::Full),
            ["track", "keyed", "adhoc", "match"]
        );
    }

    /// An explicitly pinned color (e.g. `show(color="red")`) survives every
    /// `reapply_overlays` verbatim, and an overlapping automatic span steers clear of it.
    #[test]
    fn test_reapply_overlays_keeps_pinned_color_and_avoids_it_elsewhere() {
        let graph = sentinels_and_nodes(&["a"]);
        let node_a = GraphNode {
            node_id: HashId::convert_str("a"),
            sequence_start: 0,
            sequence_end: 30,
        };
        let pinned_color = accent_colors()[0];
        // The automatic span is longer, so it is colored first and would take the first
        // accent if the pinned span didn't occupy its cells beforehand.
        let mut overlays = vec![
            span_overlay("auto", vec![(node_a, 0, 30, Strand::Forward)]),
            span_overlay("pinned", vec![(node_a, 5, 10, Strand::Forward)]),
        ];
        let (engine, zoom_levels, mut view_state) =
            create_gen_graph_engine(graph, RepeatingSequenceSource);
        apply_zoom_level(&mut view_state, FULL_ZOOM_LEVEL, &zoom_levels);
        let mut colors = AnnotationColorCache::new();
        colors.pin(HashId::convert_str("pinned"), pinned_color);

        for _ in 0..2 {
            reapply_overlays(
                &engine,
                &mut view_state,
                &zoom_levels,
                &mut overlays,
                &mut colors,
            );
            assert_eq!(overlays[1].style.color, pinned_color);
            assert_ne!(overlays[0].style.color, pinned_color);
        }
    }

    #[test]
    fn test_split_compact_span_repeats_its_label_in_one_color() {
        let graph = sentinels_and_nodes(&["a", "b"]);
        let first = GraphNode {
            node_id: HashId::convert_str("a"),
            sequence_start: 0,
            sequence_end: 30,
        };
        let second = GraphNode {
            node_id: HashId::convert_str("b"),
            ..first
        };
        for pinned in [false, true] {
            let mut overlays = vec![span_overlay(
                "split",
                vec![
                    (first, 5, 30, Strand::Forward),
                    (second, 0, 10, Strand::Forward),
                ],
            )];
            let layer = NodeAnnotationLayer::new();
            let (engine, zoom_levels, mut view_state) = create_annotated_gen_graph_engine(
                graph.clone(),
                RepeatingSequenceSource,
                layer.clone(),
            );
            apply_zoom_level(&mut view_state, TRUNCATED_ZOOM_LEVEL, &zoom_levels);
            let mut colors = AnnotationColorCache::new();
            if pinned {
                colors.pin(HashId::convert_str("split"), Color::Magenta);
            }
            reapply_overlays(
                &engine,
                &mut view_state,
                &zoom_levels,
                &mut overlays,
                &mut colors,
            );
            update_node_annotations(&layer, &engine, &overlays);
            let first_piece = layer.compact(&first).pieces[0].clone();
            let second_piece = layer.compact(&second).pieces[0].clone();
            assert_eq!(first_piece.color, second_piece.color);
            assert_eq!(first_piece.color, overlays[0].style.color);
            assert_eq!(first_piece.label.as_deref(), Some("split"));
            assert_eq!(second_piece.label.as_deref(), Some("split"));
            if pinned {
                assert_eq!(first_piece.color, Color::Magenta);
            }
        }
    }

    /// A linear start → a → b → c → end graph with annotations covering every flag case:
    /// a name inside its bar, names beside bars too narrow for them, a
    /// multi-node span whose cap only shows on its last node, and overlapping features
    /// that pack into a second lane.
    #[test]
    fn test_snapshot_annotated_full_detail() {
        let node = |name: &str, length: i64| GraphNode {
            node_id: HashId::convert_str(name),
            sequence_start: 0,
            sequence_end: length,
        };
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let end = GraphNode {
            node_id: PATH_END_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let node_a = node("a", 30);
        let node_b = node("b", 12);
        let node_c = node("c", 30);
        let mut graph = GenGraph::new();
        let edge = |index: usize| {
            vec![GraphEdge {
                edge_id: HashId::convert_str(&format!("edge {index}")),
                source_strand: Strand::Forward,
                target_strand: Strand::Forward,
                chromosome_index: 0,
                phased: 0,
                created_on: 0,
            }]
        };
        graph.add_edge(start, node_a, edge(0));
        graph.add_edge(node_a, node_b, edge(1));
        graph.add_edge(node_b, node_c, edge(2));
        graph.add_edge(node_c, end, edge(3));

        let mut overlays = vec![
            span_overlay("AmpR", vec![(node_a, 4, 24, Strand::Forward)]),
            span_overlay("ori", vec![(node_a, 25, 30, Strand::Reverse)]),
            span_overlay(
                "lacZ",
                vec![
                    (node_a, 20, 30, Strand::Forward),
                    (node_b, 0, 12, Strand::Forward),
                    (node_c, 0, 5, Strand::Forward),
                ],
            ),
            span_overlay("promoter", vec![(node_b, 2, 6, Strand::Forward)]),
            span_overlay("terminator_region", vec![(node_c, 10, 20, Strand::Unknown)]),
            span_overlay("tag", vec![(node_c, 25, 27, Strand::Reverse)]),
        ];

        let layer = NodeAnnotationLayer::new();
        let (mut engine, zoom_levels, mut view_state) =
            create_annotated_gen_graph_engine(graph, RepeatingSequenceSource, layer.clone());
        apply_zoom_level(&mut view_state, FULL_ZOOM_LEVEL, &zoom_levels);
        let mut colors = AnnotationColorCache::new();

        let mut terminal = create_test_terminal(100, 16);
        let area = terminal.get_frame().area();
        // Two frames: the first establishes the camera and frame index, the second
        // paints with every node placed.
        for _ in 0..2 {
            reapply_overlays(
                &engine,
                &mut view_state,
                &zoom_levels,
                &mut overlays,
                &mut colors,
            );
            update_node_annotations(&layer, &engine, &overlays);
            let floating: Vec<_> = overlays
                .iter()
                .filter(|overlay| !overlay.source.is_annotation())
                .cloned()
                .collect();
            let labels = AnnotationLabels::new(
                engine.graph(),
                zoom_levels[view_state.zoom_index].0,
                &floating,
            );
            let visual = &zoom_levels[view_state.zoom_index].1;
            terminal
                .draw(|frame| {
                    GraphView::new(&mut engine, visual).render(
                        area,
                        frame.buffer_mut(),
                        &mut view_state,
                    );

                    draw_annotation_labels(frame.buffer_mut(), area, &view_state, &labels);
                })
                .unwrap();
        }

        // The sequence row stays on the rect's top row with the flags under it.
        let rect = view_state
            .frame
            .rect_of(node_a)
            .expect("should have placed node a");
        assert_eq!(
            rect.max.y - rect.min.y + 1,
            3,
            "AmpR and lacZ overlap: two lanes"
        );
        let sequence_y = area.height as i64 - 1 - rect.max.y;
        let buffer = terminal.backend().buffer();
        let lane = &buffer[((rect.min.x + 4) as u16, sequence_y as u16 + 1)];
        assert_eq!(lane.symbol(), "[");

        insta::assert_snapshot!("annotated_full_detail", terminal.backend().to_string());
    }

    mod annotation_snapshots {
        use std::{collections::HashSet, io::Cursor, path::Path};

        use gen_annotations::translate::gff::translate_gff;
        use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
        use gen_graph::{GenGraph, GraphEdge, GraphNode};
        use gen_models::{block_group::BlockGroup, sample::Sample};
        use gen_tui::{
            GraphViewState, VerticalAnchor,
            frame_index::Direction,
            graph_view::GraphView,
            highlight_style::{LineStyle, PathStyle},
            layout::VisualDetail,
            testing::create_test_terminal,
        };
        use ratatui::{
            style::{Color, Style},
            widgets::StatefulWidget as _,
        };

        use super::{RepeatingSequenceSource, span_overlay};
        use crate::{
            graphs::combinatorial_library::parse_library,
            imports::{fasta::import_fasta, library::import_library},
            test_helpers::setup_gen_on_disk,
            updates::vcf::update_with_vcf,
            views::{
                annotations::parse_translated_gff,
                gen_graph_controller::GenGraphController,
                gen_graph_widget::{
                    AnnotationLabels, AnnotationStarts, FULL_ZOOM_LEVEL, NodeAnnotationLayer,
                    SequenceSource, apply_zoom_level, create_annotated_gen_graph_engine,
                    draw_annotation_labels, reapply_overlays, update_node_annotations,
                },
                graph_database::GraphDatabase,
                graph_overlay::{
                    AnnotationColorCache, GraphOverlay, OverlayContent, OverlaySource,
                    PathMembership,
                },
            },
        };

        fn node(name: &str, length: i64) -> GraphNode {
            GraphNode {
                node_id: HashId::convert_str(name),
                sequence_start: 0,
                sequence_end: length,
            }
        }

        fn graph(edges: &[(GraphNode, GraphNode)]) -> GenGraph {
            let mut graph = GenGraph::new();
            let start = GraphNode {
                node_id: PATH_START_NODE_ID,
                sequence_start: 0,
                sequence_end: 0,
            };
            let end = GraphNode {
                node_id: PATH_END_NODE_ID,
                sequence_start: 0,
                sequence_end: 0,
            };
            let first = edges.first().expect("should have a first edge").0;
            let last = edges.last().expect("should have a last edge").1;
            for (index, (source, target)) in core::iter::once((start, first))
                .chain(edges.iter().copied())
                .chain(core::iter::once((last, end)))
                .enumerate()
            {
                graph.add_edge(
                    source,
                    target,
                    vec![GraphEdge {
                        edge_id: HashId::convert_str(&format!("annotation edge {index}")),
                        source_strand: Strand::Forward,
                        target_strand: Strand::Forward,
                        chromosome_index: 0,
                        phased: 0,
                        created_on: 0,
                    }],
                );
            }
            graph
        }

        // Exercise the viewer's complete overlay pass, including the settled frame
        // that uses the placed nodes for search and path labels.
        fn render(
            graph: GenGraph,
            overlays: Vec<GraphOverlay>,
            zoom_level: usize,
            size: (u16, u16),
        ) -> String {
            render_view(graph, overlays, zoom_level, size).0
        }

        /// `render`, also returning the annotation starts and view state it rendered with.
        fn render_view(
            graph: GenGraph,
            overlays: Vec<GraphOverlay>,
            zoom_level: usize,
            size: (u16, u16),
        ) -> (String, AnnotationStarts, GraphViewState<GraphNode>) {
            render_view_with_source(graph, RepeatingSequenceSource, overlays, zoom_level, size)
        }

        fn render_view_with_source<S: SequenceSource + Clone>(
            graph: GenGraph,
            source: S,
            mut overlays: Vec<GraphOverlay>,
            zoom_level: usize,
            size: (u16, u16),
        ) -> (String, AnnotationStarts, GraphViewState<GraphNode>) {
            let layer = NodeAnnotationLayer::new();
            let (mut engine, zoom_levels, mut view_state) =
                create_annotated_gen_graph_engine(graph, source, layer.clone());
            apply_zoom_level(&mut view_state, zoom_level, &zoom_levels);
            let mut colors = AnnotationColorCache::new();
            let mut terminal = create_test_terminal(size.0, size.1);
            for _ in 0..2 {
                reapply_overlays(
                    &engine,
                    &mut view_state,
                    &zoom_levels,
                    &mut overlays,
                    &mut colors,
                );
                update_node_annotations(&layer, &engine, &overlays);
                let floating: Vec<_> = overlays
                    .iter()
                    .filter(|overlay| !overlay.source.is_annotation())
                    .cloned()
                    .collect();
                let labels = AnnotationLabels::new(
                    engine.graph(),
                    zoom_levels[view_state.zoom_index].0,
                    &floating,
                );
                terminal
                    .draw(|frame| {
                        let area = frame.area();
                        GraphView::new(&mut engine, &zoom_levels[view_state.zoom_index].1).render(
                            area,
                            frame.buffer_mut(),
                            &mut view_state,
                        );
                        draw_annotation_labels(frame.buffer_mut(), area, &view_state, &labels);
                    })
                    .expect("should render annotations");
            }
            let starts = AnnotationStarts::new(&engine, &overlays);
            (terminal.backend().to_string(), starts, view_state)
        }

        // Snapshot through the controller used by text widgets, including current-path
        // alignment, lazy loading, and the production annotation rendering pass.
        fn render_annotated_variant_fixture(
            folder: &str,
            fasta: &str,
            gff: &str,
            vcf: &str,
            sample: &str,
            position: i64,
        ) -> String {
            let context = setup_gen_on_disk();
            let connection = context.graph().conn();
            let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/annotation_layout")
                .join(folder);
            let fasta_path = directory.join(fasta).to_string_lossy().into_owned();
            let vcf_path = directory.join(vcf).to_string_lossy().into_owned();
            import_fasta(
                &context,
                &fasta_path,
                folder,
                Sample::DEFAULT_NAME,
                None,
                None,
            )
            .expect("should import reference fixture");
            update_with_vcf(
                &context,
                &vcf_path,
                folder,
                String::new(),
                None,
                vec![Sample::DEFAULT_NAME.to_string()],
                false,
            )
            .expect("should import variant fixture");
            let graph = Sample::get_graph(connection, context.workspace(), folder, sample, None)
                .expect("should load variant graph");
            assert!(
                graph.node_count() > 3,
                "VCF should split the reference into nodes"
            );
            let node_filter: HashSet<_> = graph.nodes().map(|node| node.node_id).collect();
            let centered = graph
                .nodes()
                .filter(|node| node.sequence_start <= position && node.sequence_end > position)
                .max_by_key(|node| node.length())
                .expect("should find reference slice around annotated variants");
            let mut translated = Vec::new();
            let annotations =
                std::fs::read(directory.join(gff)).expect("should read annotation fixture");
            translate_gff(
                connection,
                context.workspace(),
                folder,
                sample,
                None,
                Cursor::new(annotations),
                &mut translated,
            )
            .expect("should translate annotations onto variant sample");
            let spans = parse_translated_gff(
                Cursor::new(translated),
                &node_filter,
                folder,
                Default::default(),
            );
            assert!(
                !spans.is_empty(),
                "fixture annotations should reach the graph"
            );
            let overlays: Vec<_> = spans
                .into_iter()
                .map(|span| GraphOverlay {
                    content: OverlayContent::Span(span),
                    source: OverlaySource::Track(folder.to_string()),
                    style: PathStyle {
                        color: Color::Reset,
                        line_style: LineStyle::Normal,
                        merge_glyphs: true,
                    },
                })
                .collect();
            let block_groups = BlockGroup::select(connection)
                .collection_name(folder)
                .sample_name(sample)
                .load()
                .expect("should load fixture block group");
            assert_eq!(
                block_groups.len(),
                1,
                "fixture should contain one block group"
            );
            let database = GraphDatabase::for_connection(connection, context.workspace())
                .expect("should open widget database");
            let mut controller = GenGraphController::new(database, None);
            controller
                .open_block_group(&block_groups[0].id)
                .expect("should open fixture in the text widget controller");
            controller.node_annotations().set_compact_names(true);
            controller.overlays_mut().extend(overlays);
            let mut terminal = create_test_terminal(140, 45);
            terminal
                .draw(|frame| {
                    let area = frame.area();
                    controller.render_settled(frame.buffer_mut(), area, Style::default());
                })
                .expect("should render initial widget frame");
            controller
                .go_to_coordinate(centered.node_id, position, true)
                .expect("should go to the centered position");
            controller.set_detail_level(VisualDetail::Truncated);
            terminal
                .draw(|frame| {
                    let area = frame.area();
                    controller.render_settled(frame.buffer_mut(), area, Style::default());
                })
                .expect("should render annotated widget frame");
            assert_eq!(controller.detail_level(), VisualDetail::Truncated);
            assert_eq!(
                controller.node_annotations().vertical_anchor(),
                VerticalAnchor::Top
            );
            terminal.backend().to_string()
        }

        #[test]
        fn test_annotation_library_branches() {
            let context = setup_gen_on_disk();
            let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
            let parts = directory.join("parts.fa");
            let design = directory.join("combinatorial_design.csv");
            let parts = parts.to_str().expect("should have a UTF-8 fixture path");
            let design = design.to_str().expect("should have a UTF-8 fixture path");
            import_library(
                &context,
                "library snapshot",
                Sample::DEFAULT_NAME,
                "parts",
                parse_library(parts, design).expect("should parse library fixture"),
                Some(parts),
                Some(design),
            )
            .expect("should import annotated library");
            let connection = context.graph().conn();
            let block_group = BlockGroup::get_by_name(
                connection,
                "library snapshot",
                Sample::DEFAULT_NAME,
                "parts",
                None,
            )
            .expect("should load library block group");
            let path = BlockGroup::get_current_path(connection, &block_group.id, None)
                .expect("should have a library current path");
            let membership = PathMembership::load(connection, &path.id, None);
            let database = GraphDatabase::for_connection(connection, context.workspace())
                .expect("should open widget database");
            let mut controller =
                GenGraphController::for_block_group(database, &block_group.id, None)
                    .expect("should open library in text widget controller");
            controller.node_annotations().set_compact_names(true);
            let mut terminal = create_test_terminal(80, 21);
            for detail in [VisualDetail::Full, VisualDetail::Truncated] {
                controller.set_detail_level(detail);
                terminal
                    .draw(|frame| {
                        let area = frame.area();
                        controller.render_settled(frame.buffer_mut(), area, Style::default());
                    })
                    .expect("should render annotated library");
            }
            let snapshot = terminal.backend().to_string();
            for name in ["p1", "p2", "p3", "cds1", "cds2", "cds3"] {
                assert!(
                    snapshot.contains(name),
                    "should display annotation {name} on its branch"
                );
            }
            assert!(
                controller
                    .overlays()
                    .iter()
                    .filter_map(GraphOverlay::span)
                    .any(|span| {
                        span.segments.iter().any(|segment| {
                            !membership.covers(
                                segment.node_id,
                                segment.range.start,
                                segment.range.end,
                            )
                        })
                    }),
                "should annotate nodes outside the current path"
            );
            insta::assert_snapshot!("annotation_library_branches", snapshot);
        }

        #[test]
        #[ignore = "snapshot depends on https://github.com/genhub-bio/gen/pull/354; re-enable once it merges"]
        fn test_annotation_hbb_vcf() {
            insta::assert_snapshot!(
                "annotation_hbb_vcf",
                render_annotated_variant_fixture(
                    "hbb_region",
                    "hbb_region.fa",
                    "hbb_region.gff3",
                    "hbb_variants.vcf",
                    "HG00096",
                    2600,
                )
            );
        }

        #[test]
        fn test_annotation_sarscov2_vcf() {
            insta::assert_snapshot!(
                "annotation_sarscov2_vcf",
                render_annotated_variant_fixture(
                    "sarscov2_genome",
                    "NC_045512.2.fa",
                    "NC_045512.2.gff3",
                    "lineages.vcf",
                    "Delta",
                    27650,
                )
            );
        }

        #[test]
        fn test_annotation_simple_strands() {
            let sequence = node("sequence", 24);
            let neighbor = node("unannotated", 4);
            for (name, strand) in [
                ("forward", Strand::Forward),
                ("reverse", Strand::Reverse),
                ("unknown", Strand::Unknown),
            ] {
                let snapshot = render(
                    graph(&[(sequence, neighbor)]),
                    vec![span_overlay("gene", vec![(sequence, 0, 24, strand)])],
                    FULL_ZOOM_LEVEL,
                    (44, 7),
                );
                insta::assert_snapshot!(format!("annotation_simple_{name}"), snapshot);
            }
        }

        #[test]
        fn test_annotation_truncated_mixed_nodes_and_strands() {
            let sequence = node("compact sequence", 24);
            let neighbor = node("compact unannotated", 4);
            let snapshot = render(
                graph(&[(sequence, neighbor)]),
                vec![
                    span_overlay("forward", vec![(sequence, 0, 12, Strand::Forward)]),
                    span_overlay("reverse", vec![(sequence, 5, 6, Strand::Reverse)]),
                    span_overlay("unknown", vec![(sequence, 15, 24, Strand::Unknown)]),
                ],
                FULL_ZOOM_LEVEL - 1,
                (70, 13),
            );
            assert!(snapshot.contains("forward"));
            assert!(!snapshot.contains("AAAA"));
            insta::assert_snapshot!("annotation_truncated_mixed_nodes", snapshot);
        }

        #[test]
        fn test_annotation_truncated_branching() {
            let (graph, overlays) = branching_spans();
            let snapshot = render(graph, overlays, FULL_ZOOM_LEVEL - 1, (110, 31));
            insta::assert_snapshot!("annotation_truncated_branching", snapshot);
        }

        #[test]
        fn test_annotation_packed_labels() {
            // A nonzero sequence origin also exercises translation into local columns.
            let sequence = GraphNode {
                sequence_start: 100,
                sequence_end: 140,
                ..node("packed", 40)
            };
            let neighbor = node("unannotated", 4);
            let snapshot = render(
                graph(&[(sequence, neighbor)]),
                vec![
                    span_overlay("promoter", vec![(sequence, 0, 2, Strand::Forward)]),
                    span_overlay("gene", vec![(sequence, 5, 26, Strand::Forward)]),
                    span_overlay("antisense", vec![(sequence, 8, 28, Strand::Reverse)]),
                    span_overlay("site", vec![(sequence, 30, 31, Strand::Reverse)]),
                    span_overlay("tag", vec![(sequence, 33, 40, Strand::Unknown)]),
                    span_overlay(
                        "a_label_too_long_for_either_side",
                        vec![(sequence, 18, 22, Strand::Unknown)],
                    ),
                ],
                FULL_ZOOM_LEVEL,
                (70, 15),
            );
            assert!(snapshot.contains("a_label_too_long_for_either_side"));
            insta::assert_snapshot!("annotation_packed_labels", snapshot);
        }

        #[test]
        fn test_annotation_labels_wider_than_node() {
            let sequence = node("short labeled", 16);
            let neighbor = node("short neighbor", 4);
            let snapshot = render(
                graph(&[(sequence, neighbor)]),
                vec![
                    span_overlay(
                        "first long feature",
                        vec![(sequence, 5, 8, Strand::Forward)],
                    ),
                    span_overlay(
                        "second long feature",
                        vec![(sequence, 7, 10, Strand::Reverse)],
                    ),
                ],
                FULL_ZOOM_LEVEL,
                (70, 13),
            );
            insta::assert_snapshot!("annotation_labels_wider_than_node", snapshot);
        }

        /// A fork and join carrying spans that cross it on either branch, a nested and a
        /// one-column span, and a span continuing past the join.
        fn branching_spans() -> (GenGraph, Vec<GraphOverlay>) {
            let first = node("first", 16);
            let upper = node("upper", 22);
            let lower = node("lower", 12);
            let merge = node("merge", 16);
            let last = node("last", 10);
            let graph = graph(&[
                (first, upper),
                (first, lower),
                (upper, merge),
                (lower, merge),
                (merge, last),
            ]);
            let overlays = vec![
                span_overlay(
                    "coding",
                    vec![
                        (first, 6, 16, Strand::Forward),
                        (upper, 0, 22, Strand::Forward),
                        (merge, 0, 9, Strand::Forward),
                    ],
                ),
                span_overlay(
                    "reverse",
                    vec![
                        (first, 10, 16, Strand::Reverse),
                        (lower, 0, 12, Strand::Reverse),
                        (merge, 0, 6, Strand::Reverse),
                    ],
                ),
                span_overlay("nested", vec![(upper, 3, 18, Strand::Reverse)]),
                span_overlay("site", vec![(lower, 5, 6, Strand::Forward)]),
                span_overlay(
                    "tail",
                    vec![
                        (merge, 11, 16, Strand::Unknown),
                        (last, 0, 10, Strand::Unknown),
                    ],
                ),
            ];
            (graph, overlays)
        }

        /// The cursor's node and its column within that node.
        fn cursor_column(view_state: &GraphViewState<GraphNode>) -> (GraphNode, i64) {
            let node = view_state.cursor.node.expect("should have a cursor node");
            let rect = view_state
                .frame
                .rect_of(node)
                .expect("should place the cursor node");
            (
                node,
                rect.point_at_fraction(view_state.cursor.fractional).x - rect.left(),
            )
        }

        #[test]
        fn test_annotation_start_jumps_across_a_fork() {
            let (graph, overlays) = branching_spans();
            let (_, annotation_starts, mut view_state) =
                render_view(graph, overlays, FULL_ZOOM_LEVEL, (110, 31));
            let (first, upper, lower, merge) = (
                node("first", 16),
                node("upper", 22),
                node("lower", 12),
                node("merge", 16),
            );
            // Every span starts at its left border, whatever its strand.
            assert_eq!(annotation_starts.on(&first), vec![6, 10]);
            assert_eq!(annotation_starts.on(&upper), vec![3]);
            assert_eq!(annotation_starts.on(&lower), vec![5]);
            assert_eq!(annotation_starts.on(&merge), vec![11]);

            let starts = |node: GraphNode| annotation_starts.on(&node);
            let branch_start = |branch: GraphNode| {
                let column = if branch == upper { 3 } else { 5 };
                (branch, column)
            };
            view_state.cursor.set_node(first, (0.0, 0.5));
            let mut forward = Vec::new();
            while view_state.move_cursor_to_stop(true, starts).is_ok() {
                forward.push(cursor_column(&view_state));
            }
            // At the fork, the jump takes whichever branch the cursor's right-arrow step would.
            let forward_branch = view_state
                .frame
                .neighbor(first, Direction::Right)
                .expect("should have a branch after the fork");
            assert_eq!(
                forward,
                vec![
                    (first, 6),
                    (first, 10),
                    branch_start(forward_branch),
                    (merge, 11)
                ]
            );
            assert_eq!(
                cursor_column(&view_state),
                (merge, 11),
                "should stay put at the batch's last annotation start"
            );

            let mut backward = Vec::new();
            while view_state.move_cursor_to_stop(false, starts).is_ok() {
                backward.push(cursor_column(&view_state));
            }
            let backward_branch = view_state
                .frame
                .neighbor(merge, Direction::Left)
                .expect("should have a branch before the join");
            assert_eq!(
                backward,
                vec![branch_start(backward_branch), (first, 10), (first, 6)]
            );
        }

        #[test]
        fn test_annotation_branching_spans() {
            let (graph, overlays) = branching_spans();
            for zoom_level in [FULL_ZOOM_LEVEL, 4] {
                let snapshot = render(graph.clone(), overlays.clone(), zoom_level, (110, 31));
                for label in ["coding", "reverse", "nested", "site", "tail"] {
                    assert!(snapshot.contains(label), "should label {label}");
                }
                insta::assert_snapshot!(
                    format!("annotation_branching_zoom_{zoom_level}"),
                    snapshot
                );
            }
        }
    }

    #[test]
    fn test_zero_length_slices_are_invisible_at_every_zoom_level() {
        let junction = GraphNode {
            node_id: HashId::convert_str("zero-length-junction"),
            sequence_start: 3,
            sequence_end: 3,
        };
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let end = GraphNode {
            node_id: PATH_END_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let content = GraphNode {
            node_id: HashId::convert_str("content"),
            sequence_start: 0,
            sequence_end: 5,
        };

        let plain = build_zoom_levels(SyntheticSequenceSource);
        let annotated =
            build_annotated_zoom_levels(SyntheticSequenceSource, NodeAnnotationLayer::new());
        for (detail_level, renderer, _) in plain.iter().chain(annotated.iter()) {
            assert!(
                !renderer.is_visible(&junction),
                "a zero-length slice should be a junction at {detail_level:?}"
            );
            for node in [start, end, content] {
                assert!(
                    renderer.is_visible(&node),
                    "{node:?} should be drawn at {detail_level:?}"
                );
            }
        }
    }

    #[test]
    fn test_join_touching_slices_joins_only_parts_that_meet() {
        let node = GraphNode {
            node_id: HashId::convert_str("plasmid"),
            sequence_start: 0,
            sequence_end: 100,
        };
        let other = GraphNode {
            node_id: HashId::convert_str("other"),
            sequence_start: 0,
            sequence_end: 100,
        };
        let slice = |block: GraphNode, start: usize, end: usize, strand: Strand| GraphNodeSlice {
            block,
            start,
            end,
            strand,
        };

        assert_eq!(
            join_touching_slices(&[
                slice(node, 40, 46, Strand::Forward),
                slice(node, 46, 64, Strand::Forward),
                slice(node, 64, 71, Strand::Forward),
            ]),
            vec![slice(node, 40, 71, Strand::Forward)],
            "forward parts meeting end to end should join"
        );
        assert_eq!(
            join_touching_slices(&[
                slice(node, 50, 60, Strand::Reverse),
                slice(node, 60, 70, Strand::Reverse),
            ]),
            vec![slice(node, 50, 70, Strand::Reverse)],
            "reverse parts meeting end to end should join"
        );
        let wrapping_origin = [
            slice(node, 0, 10, Strand::Forward),
            slice(node, 90, 100, Strand::Forward),
        ];
        assert_eq!(
            join_touching_slices(&wrapping_origin),
            wrapping_origin.to_vec(),
            "the halves of a feature wrapping the origin don't meet"
        );
        let apart = [
            slice(node, 0, 10, Strand::Forward),
            slice(node, 11, 20, Strand::Forward),
            slice(other, 20, 30, Strand::Forward),
            slice(other, 30, 40, Strand::Reverse),
        ];
        assert_eq!(
            join_touching_slices(&apart),
            apart.to_vec(),
            "gaps, other nodes and other strands should stay separate"
        );
    }

    /// Segments arrive in source order (a CDS in GFF line order), but caps follow position: the
    /// leftmost loaded piece holds the left cap and the rightmost the right cap, whatever the
    /// order or strand, and a feature with only some segments loaded caps its loaded edges.
    #[test]
    fn test_caps_follow_position_not_segment_order() {
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let plasmid = GraphNode {
            node_id: HashId::convert_str("plasmid"),
            sequence_start: 0,
            sequence_end: 100,
        };
        let end = GraphNode {
            node_id: PATH_END_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let mut graph = GenGraph::new();
        graph.add_edge(start, plasmid, Vec::new());
        graph.add_edge(plasmid, end, Vec::new());
        let overlays = vec![
            span_overlay(
                "descending",
                vec![
                    (plasmid, 70, 90, Strand::Reverse),
                    (plasmid, 40, 50, Strand::Reverse),
                    (plasmid, 5, 20, Strand::Reverse),
                ],
            ),
            span_overlay(
                "ascending",
                vec![
                    (plasmid, 5, 20, Strand::Forward),
                    (plasmid, 40, 50, Strand::Forward),
                    (plasmid, 70, 90, Strand::Forward),
                ],
            ),
        ];
        let layer = NodeAnnotationLayer::new();
        let (engine, _, _) =
            create_annotated_gen_graph_engine(graph, RepeatingSequenceSource, layer.clone());

        update_node_annotations(&layer, &engine, &overlays);

        let flags = layer
            .lock()
            .get(&plasmid)
            .expect("should have plasmid annotations")
            .flags
            .clone();
        for name in ["descending", "ascending"] {
            let mut named: Vec<&AnnotationFlag> =
                flags.iter().filter(|flag| flag.name == name).collect();
            named.sort_by_key(|flag| flag.bar_start);
            let continuations: Vec<(bool, bool)> = named
                .iter()
                .map(|flag| (flag.continues_left, flag.continues_right))
                .collect();
            assert_eq!(
                continuations,
                vec![(false, true), (true, true), (true, false)],
                "{name} should be capped on its outermost pieces"
            );
        }
    }

    /// A GenBank `join(...)` whose parts meet end to end is drawn as one bar in one lane, and a
    /// feature wrapping the origin is drawn as two pieces at the node's ends, each capped on its
    /// outer side, with one name between them.
    #[test]
    fn test_node_annotations_join_touching_parts_and_wrap_the_origin() {
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let plasmid = GraphNode {
            node_id: HashId::convert_str("plasmid"),
            sequence_start: 0,
            sequence_end: 100,
        };
        let end = GraphNode {
            node_id: PATH_END_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let mut graph = GenGraph::new();
        graph.add_edge(start, plasmid, Vec::new());
        graph.add_edge(plasmid, end, Vec::new());
        let overlays = vec![
            // Ends exactly where the promoter below starts, like pUC19's AmpR promoter.
            span_overlay("neighbour", vec![(plasmid, 30, 40, Strand::Forward)]),
            span_overlay(
                "promoter",
                vec![
                    (plasmid, 40, 46, Strand::Forward),
                    (plasmid, 46, 64, Strand::Forward),
                    (plasmid, 64, 71, Strand::Forward),
                ],
            ),
            span_overlay(
                "ori",
                vec![
                    (plasmid, 90, 100, Strand::Forward),
                    (plasmid, 0, 10, Strand::Forward),
                ],
            ),
        ];
        let layer = NodeAnnotationLayer::new();
        let (engine, _, _) =
            create_annotated_gen_graph_engine(graph, RepeatingSequenceSource, layer.clone());

        update_node_annotations(&layer, &engine, &overlays);

        let flags = layer
            .lock()
            .get(&plasmid)
            .expect("should have plasmid annotations")
            .flags
            .clone();
        let named = |name: &str| {
            let mut named: Vec<&AnnotationFlag> =
                flags.iter().filter(|flag| flag.name == name).collect();
            named.sort_by_key(|flag| flag.piece);
            named
        };
        let promoter = named("promoter");
        assert_eq!(
            promoter.len(),
            1,
            "the promoter's parts should join into one bar"
        );
        assert_eq!((promoter[0].bar_start, promoter[0].bar_end), (40, 71));
        assert!(!promoter[0].continues_left && !promoter[0].continues_right);
        assert!(promoter[0].show_label);

        let ori = named("ori");
        assert_eq!(ori.len(), 2, "the halves of ori should stay two bars");
        assert_eq!((ori[0].bar_start, ori[0].bar_end), (0, 10));
        assert!(!ori[0].continues_left && ori[0].continues_right);
        assert_eq!((ori[1].bar_start, ori[1].bar_end), (90, 100));
        assert!(ori[1].continues_left && !ori[1].continues_right);
        assert_eq!(
            ori.iter().filter(|flag| flag.show_label).count(),
            1,
            "ori should be named once"
        );
    }

    mod edge_highlights {
        use std::collections::HashSet;

        use gen_core::{HashId, Strand};
        use gen_graph::{GenGraph, GraphEdge, GraphNode, GraphNodeSlice};
        use gen_models::locus::GraphLocus;
        use gen_tui::{
            edge_ports::{EdgePorts, NodeSide, PortedEdge},
            highlight_style::PathStyle,
            testing::{create_test_terminal, draw_graph},
        };
        use ratatui::style::Color;

        use super::RepeatingSequenceSource;
        use crate::views::gen_graph_widget::{
            FULL_ZOOM_LEVEL, MINIMAL_ZOOM_LEVEL, TRUNCATED_ZOOM_LEVEL, apply_zoom_level,
            create_gen_graph_engine, highlight_match_range, strand_ports, walk_hop_ported_edge,
        };

        const FORWARD_TO_FORWARD: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::West);
        const FORWARD_TO_REVERSE: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);

        fn node(name: &str) -> GraphNode {
            GraphNode {
                node_id: HashId::convert_str(name),
                sequence_start: 0,
                sequence_end: 30,
            }
        }

        fn stored(name: &str, source_strand: Strand, target_strand: Strand) -> GraphEdge {
            GraphEdge {
                edge_id: HashId::convert_str(name),
                source_strand,
                target_strand,
                chromosome_index: 0,
                phased: 0,
                created_on: 0,
            }
        }

        fn slice(block: GraphNode, strand: Strand) -> GraphNodeSlice {
            GraphNodeSlice::full(block, strand)
        }

        /// `a -> b` as a plain forward edge and as an inversion (`a+ -> b-`), and `b -> a`
        /// closing a cycle.
        fn parallel_edges_in_a_cycle() -> GenGraph {
            let (a, b) = (node("a"), node("b"));
            let mut graph = GenGraph::new();
            graph.add_edge(
                a,
                b,
                vec![
                    stored("a-b forward", Strand::Forward, Strand::Forward),
                    stored("a-b inversion", Strand::Forward, Strand::Reverse),
                ],
            );
            graph.add_edge(
                b,
                a,
                vec![stored("b-a forward", Strand::Forward, Strand::Forward)],
            );
            graph
        }

        fn locus(slices: Vec<GraphNodeSlice>) -> GraphLocus {
            GraphLocus { slices }
        }

        #[test]
        fn test_walk_hop_names_the_forward_edge_among_parallel_edges() {
            let graph = parallel_edges_in_a_cycle();
            let (a, b) = (node("a"), node("b"));

            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(a, Strand::Forward),
                    &slice(b, Strand::Forward)
                ),
                Some(PortedEdge::new(a, b, FORWARD_TO_FORWARD))
            );
        }

        #[test]
        fn test_walk_hop_names_the_inversion_edge_when_the_strand_changes() {
            let graph = parallel_edges_in_a_cycle();
            let (a, b) = (node("a"), node("b"));

            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(a, Strand::Forward),
                    &slice(b, Strand::Reverse)
                ),
                Some(PortedEdge::new(a, b, FORWARD_TO_REVERSE))
            );
        }

        #[test]
        fn test_walk_hop_read_backward_names_the_stored_twin_once() {
            let graph = parallel_edges_in_a_cycle();
            let (a, b) = (node("a"), node("b"));

            // Reading b- then a- crosses the stored `a+ -> b+` edge backwards.
            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(b, Strand::Reverse),
                    &slice(a, Strand::Reverse)
                ),
                Some(PortedEdge::new(a, b, FORWARD_TO_FORWARD))
            );
            // Reading b+ then a- is the inversion edge read from its other end.
            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(b, Strand::Forward),
                    &slice(a, Strand::Reverse)
                ),
                Some(PortedEdge::new(a, b, FORWARD_TO_REVERSE))
            );
        }

        #[test]
        fn test_walk_hop_without_a_stored_edge_is_none() {
            let graph = parallel_edges_in_a_cycle();
            let (a, b) = (node("a"), node("b"));

            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(a, Strand::Reverse),
                    &slice(b, Strand::Forward)
                ),
                None
            );
            assert_eq!(
                walk_hop_ported_edge(
                    &graph,
                    &slice(a, Strand::Forward),
                    &slice(node("c"), Strand::Forward)
                ),
                None
            );
        }

        #[test]
        fn test_strand_ports_match_the_ports_of_stored_edges() {
            assert_eq!(
                strand_ports(Strand::Forward, Strand::Forward),
                FORWARD_TO_FORWARD
            );
            assert_eq!(
                strand_ports(Strand::Forward, Strand::Reverse),
                FORWARD_TO_REVERSE
            );
        }

        #[test]
        fn test_locus_around_a_cycle_highlights_each_edge_once() {
            let graph = parallel_edges_in_a_cycle();
            let (a, b) = (node("a"), node("b"));
            let (_, zoom_levels, mut view_state) =
                create_gen_graph_engine(graph.clone(), RepeatingSequenceSource);
            let around_twice = locus(vec![
                slice(a, Strand::Forward),
                slice(b, Strand::Forward),
                slice(a, Strand::Forward),
                slice(b, Strand::Forward),
            ]);
            view_state.clear_all_highlights();

            highlight_match_range(
                &mut view_state,
                &zoom_levels,
                &graph,
                &around_twice,
                PathStyle::new(Color::Red),
            );

            let lit_edges: Vec<_> = view_state
                .highlights
                .styles
                .iter()
                .filter_map(|(kind, _)| match kind {
                    gen_tui::graph_painter::HighlightKind::Edge(selector) => Some(*selector),
                    _ => None,
                })
                .collect();
            assert_eq!(
                lit_edges.len(),
                2,
                "should light a->b and b->a once each, got {lit_edges:?}"
            );
        }

        /// The cells painted red when `slices` is highlighted over the parallel-edge graph.
        fn red_cells(zoom_index: usize, slices: Vec<GraphNodeSlice>) -> HashSet<(u16, u16)> {
            let graph = parallel_edges_in_a_cycle();
            let (mut engine, zoom_levels, mut view_state) =
                create_gen_graph_engine(graph.clone(), RepeatingSequenceSource);
            apply_zoom_level(&mut view_state, zoom_index, &zoom_levels);
            view_state.clear_all_highlights();
            highlight_match_range(
                &mut view_state,
                &zoom_levels,
                &graph,
                &locus(slices),
                PathStyle::new(Color::Red),
            );
            let renderer = &zoom_levels[view_state.zoom_index].1;
            let mut terminal = create_test_terminal(100, 30);
            draw_graph(&mut terminal, &mut engine, renderer, &mut view_state);
            let buffer = terminal.backend().buffer();
            buffer
                .content
                .iter()
                .enumerate()
                .filter(|(_, cell)| cell.fg == Color::Red)
                .map(|(index, _)| {
                    let width = usize::from(buffer.area.width);
                    ((index % width) as u16, (index / width) as u16)
                })
                .collect()
        }

        #[test]
        fn test_parallel_edges_light_independently_at_every_zoom_level() {
            let (a, b) = (node("a"), node("b"));
            for zoom_index in [MINIMAL_ZOOM_LEVEL, TRUNCATED_ZOOM_LEVEL, FULL_ZOOM_LEVEL] {
                let forward = red_cells(
                    zoom_index,
                    vec![slice(a, Strand::Forward), slice(b, Strand::Forward)],
                );
                let inversion = red_cells(
                    zoom_index,
                    vec![slice(a, Strand::Forward), slice(b, Strand::Reverse)],
                );

                assert!(!forward.is_empty(), "zoom {zoom_index}: forward walk");
                assert!(!inversion.is_empty(), "zoom {zoom_index}: inversion walk");
                assert_ne!(
                    forward, inversion,
                    "zoom {zoom_index}: the two parallel edges should not light together"
                );
                let both_walks = red_cells(
                    zoom_index,
                    vec![
                        slice(a, Strand::Forward),
                        slice(b, Strand::Forward),
                        slice(a, Strand::Forward),
                        slice(b, Strand::Reverse),
                    ],
                );
                assert!(
                    forward.is_subset(&both_walks) && inversion.is_subset(&both_walks),
                    "zoom {zoom_index}: a walk over both edges should light each"
                );
            }
        }
    }
}
