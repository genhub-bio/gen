//! The pages, overlays and PNG rendering behind the notebook and R widgets, free of any
//! language-binding types. A [`GraphSession`] holds one or more [`GraphPage`]s, each a
//! [`GenGraphController`] plus the annotation tracks and highlights a plot layers on it. The
//! Python and R bindings wrap a session, so both draw the same pixels and both reach the
//! controller through the same methods.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    mem,
    path::{Path, PathBuf},
};

use gen_core::{HashId, Workspace};
use gen_models::{block_group::BlockGroup, db::GraphConnection, port_crawl::LocateError};
use gen_tui::{
    LayoutMode, LineStyle, RasterConfig, highlight_style::PathStyle, layout::VisualDetail,
    layout_engine::BatchId, theme::current_theme,
};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style},
    widgets::{Clear, Widget},
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod diff;
use crate::views::{
    annotation_files::{AnnotationFileEntry, load_annotation_file_entries},
    annotation_groups::DiffAnnotationSource,
    annotation_search::{
        RegionSearchIndexCache, RegionSearchMatch, RegionSearchRequest,
        resolve_region_search_matches, resolve_selected_search_match,
    },
    annotation_track::AnnotationSpan,
    annotations::{AnnotationFileTrackRequest, AnnotationQuery, load_annotation_file_track},
    gen_graph_controller::{ClickOutcome, GenGraphController},
    graph_database::GraphDatabase,
    graph_overlay::{
        GraphOverlay, OverlayContent, OverlaySource, PathMembership, remove_path_overlay,
        set_path_overlay,
    },
    path_scale::ScalePlacement,
    png_export::{MAX_SCALE, write_cropped_png, write_uncropped_png},
    region_match::{activate_region, remove_search_overlay},
};

/// Why a session operation failed, split the way bindings report it: a bad argument is a
/// value error, anything else a runtime error.
#[derive(Debug, Error)]
pub enum GraphSessionError {
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    Operation(String),
}

impl GraphSessionError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidArgument(message.into())
    }

    pub fn operation(message: impl Into<String>) -> Self {
        Self::Operation(message.into())
    }
}

pub fn operation_error(error: impl ToString) -> GraphSessionError {
    GraphSessionError::operation(error.to_string())
}

const HIGHLIGHT_ACCENT_SLOT: usize = 0x0A;
const FRAME_HEADER_HEIGHT: u16 = 1;

pub fn frame_areas(cols: u16, rows: u16) -> (Rect, Rect) {
    (
        Rect::new(0, 0, cols, FRAME_HEADER_HEIGHT.min(rows)),
        Rect::new(
            0,
            FRAME_HEADER_HEIGHT,
            cols,
            rows.saturating_sub(FRAME_HEADER_HEIGHT),
        ),
    )
}

pub fn workspace_for_connection(conn: &GraphConnection) -> Result<Workspace, GraphSessionError> {
    let database_path = conn
        .path()
        .map(PathBuf::from)
        .ok_or_else(|| GraphSessionError::operation("graph DB has no file path"))?;
    let base_dir = database_path
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| GraphSessionError::operation("graph DB path has no workspace parent"))?;
    Ok(Workspace::new(base_dir))
}

/// Parse a CSS hex colour string like `"#rrggbb"` into a ratatui `Color`.
pub fn parse_hex_color(hex: &str) -> Result<ratatui::style::Color, GraphSessionError> {
    use ratatui::style::Color;
    if hex.starts_with('#') && hex.len() == 7 {
        let r = u8::from_str_radix(&hex[1..3], 16)
            .map_err(|_| GraphSessionError::invalid("bad color"))?;
        let g = u8::from_str_radix(&hex[3..5], 16)
            .map_err(|_| GraphSessionError::invalid("bad color"))?;
        let b = u8::from_str_radix(&hex[5..7], 16)
            .map_err(|_| GraphSessionError::invalid("bad color"))?;
        Ok(Color::Rgb(r, g, b))
    } else {
        Err(GraphSessionError::invalid(format!(
            "invalid colour {hex:?}; expected a CSS hex string like \"#ff4444\""
        )))
    }
}

/// Sort key ordering annotation spans longest-first, so shorter (inner) spans paint on top.
pub fn sort_key_longest_first(span: &AnnotationSpan) -> i64 {
    -span
        .segments
        .iter()
        .map(|segment| segment.range.end - segment.range.start)
        .sum::<i64>()
}

/// One sequence graph "page" of a `PyGraphController`. A plain `GraphWidget` has exactly one
/// page; a `Sample`-backed widget pages through several.
///
/// The graph, its view, dimming, overlays and annotation groups all live in a
/// [`GenGraphController`], the same one the terminal viewers draw, so a notebook widget loads
/// lazily, steps through doors and reloads annotation groups per batch exactly as they do. The
/// page adds only what is particular to notebooks: the Python-side colors, file tracks and
/// annotation listing.
///
/// # Thread safety
///
/// ipykernel 6+ runs cell code in a thread-pool executor while anywidget comm/observe callbacks
/// fire on the asyncio ioloop, so a page is created on one thread and used from another. The
/// controller owns its database handle rather than borrowing a connection, which keeps it
/// `Send + Sync`.
#[derive(Clone)]
pub struct GraphPage {
    pub name: String,
    pub controller: GenGraphController,
    /// Diff pages reserve a footer for the comparison key.
    legend: Option<ratatui::text::Line<'static>>,
    /// Set once Python has set up the annotation groups (with or without colors). Survives
    /// cloning so that cell-display clones do not set them up again.
    pub annotation_groups_loaded: bool,
    /// The repository's annotation files. All start hidden: a file names its reference but not
    /// the sample it was written against, so the reader has to switch it on.
    pub annotation_files: Vec<FileTrack>,
    /// Annotation file indexes read by earlier searches.
    search_indexes: RegionSearchIndexCache,
    /// The side of a comparison whose path a diff page projects annotation files through,
    /// since a diff graph has no block group of its own. Nodes off that path get none.
    diff_file_source: Option<DiffAnnotationSource>,
}

/// Which kind of annotation track a [`TrackSummary`] is: a group stored in the graph database
/// or an annotation file recorded in the repository.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TrackKind {
    Group,
    File,
}

/// An annotation track a viewer can switch on or off, as a page lists it. `id` names it for
/// [`GraphPage::set_track_enabled`]; unlike `name` it is unique across groups and files.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackSummary {
    pub kind: TrackKind,
    pub id: String,
    pub name: String,
    pub enabled: bool,
}

#[derive(Clone)]
pub struct FileTrack {
    entry: AnnotationFileEntry,
    shown: bool,
    index_available: bool,
    /// The path positions the loaded records serve; see `AnnotationQuery::Around`.
    covered_positions: Option<(i64, i64)>,
    /// The batch whose nodes the records were projected onto.
    batch: Option<BatchId>,
}

/// How `plot()` loads and lays out a page.
#[derive(Clone, Copy, Debug)]
pub struct PlotOptions {
    /// Keep pruned/retired edit-site edges in the graph, dimmed, instead of removing them.
    pub show_history: bool,
    /// Place the block group's current path on one straight row.
    pub align_path: bool,
}

impl Default for PlotOptions {
    fn default() -> Self {
        Self {
            show_history: false,
            align_path: true,
        }
    }
}

/// The information needed to lazily build a `GraphPage` on first visit.
#[derive(Clone)]
pub struct PageRef {
    name: String,
    database: GraphDatabase,
    block_group_id: HashId,
    /// Mirrors `plot(show_history=..., align_path=...)` - see `GraphPage::new`.
    options: PlotOptions,
    history_ref: Option<String>,
}

/// One page of a `PyGraphController`: either already loaded, or pending lazy
/// construction the first time it becomes the active page.
#[derive(Clone)]
pub enum Page {
    Loaded(Box<GraphPage>),
    Pending(Box<PageRef>),
}

impl Page {
    pub fn name(&self) -> &str {
        match self {
            Page::Loaded(page) => &page.name,
            Page::Pending(page_ref) => &page_ref.name,
        }
    }
}

enum PageSource {
    BlockGroup(HashId),
    Diff {
        legend: ratatui::text::Line<'static>,
        file_source: Option<DiffAnnotationSource>,
    },
}

impl GraphPage {
    /// Open `block_group_id` in a controller, its graph seeded and grown lazily as renders
    /// crawl it. `show_history=False` leaves pruned/retired edit-site edges out of the crawl
    /// entirely; `show_history=True` loads them and dims them instead. `align_path=True`
    /// aligns the current path to y = 0, with variants placed around that axis.
    pub fn new(
        name: String,
        database: GraphDatabase,
        block_group_id: HashId,
        options: PlotOptions,
    ) -> Result<Self, GraphSessionError> {
        Self::new_at_revision(name, database, block_group_id, options, None)
    }

    /// Open a block group at an optional historical graph revision.
    pub fn new_at_revision(
        name: String,
        database: GraphDatabase,
        block_group_id: HashId,
        options: PlotOptions,
        history_ref: Option<String>,
    ) -> Result<Self, GraphSessionError> {
        let controller = GenGraphController::new(database, history_ref)
            .with_pruned_history(!options.show_history)
            .with_aligned_current_path(options.align_path);
        Self::open(name, controller, PageSource::BlockGroup(block_group_id))
    }

    fn open(
        name: String,
        mut controller: GenGraphController,
        source: PageSource,
    ) -> Result<Self, GraphSessionError> {
        let (legend, diff_file_source) = match source {
            PageSource::BlockGroup(id) => {
                controller.open_block_group(&id).map_err(operation_error)?;
                (None, None)
            }
            PageSource::Diff {
                legend,
                file_source,
            } => (Some(legend), file_source),
        };
        Ok(Self {
            name,
            controller,
            annotation_groups_loaded: legend.is_some(),
            legend,
            annotation_files: Vec::new(),
            search_indexes: RegionSearchIndexCache::default(),
            diff_file_source,
        })
    }

    pub fn block_group_id(&self) -> Option<HashId> {
        self.controller
            .block_group()
            .map(|block_group| block_group.id)
    }

    /// Draw the graph, its annotation flags into `graph_area`.
    pub fn render_into(&mut self, buf: &mut Buffer, graph_area: Rect) {
        let mut graph_area = graph_area;
        if let Some(legend) = &self.legend
            && graph_area.height > 1
        {
            graph_area.height -= 1;
            self.controller
                .render_settled(buf, graph_area, Style::default());
            let row = self
                .controller
                .footer_row(buf, graph_area, graph_area.bottom());
            buf.set_line(graph_area.x, row, legend, graph_area.width);
            return;
        }
        self.draw_graph(buf, graph_area);
        // Annotation files are read for the nodes already loaded, so a draw that loads more
        // can leave the shown files to be read again.
        if self.refresh_annotation_files_for_viewport() {
            Clear.render(graph_area, buf);
            self.draw_graph(buf, graph_area);
        }
    }

    pub fn draw_graph(&mut self, buf: &mut Buffer, graph_area: Rect) {
        self.controller
            .render_settled(buf, graph_area, Style::default());
    }

    pub fn resolve_color(&mut self, color: Option<&str>) -> Result<Color, GraphSessionError> {
        match color {
            None => Ok(self.controller.view_state_mut().next_accent_color()),
            Some(s) => match s {
                "red" => Ok(Color::Red),
                "green" => Ok(Color::Green),
                "yellow" => Ok(Color::Yellow),
                "blue" => Ok(Color::Blue),
                "magenta" => Ok(Color::Magenta),
                "cyan" => Ok(Color::Cyan),
                "white" => Ok(Color::White),
                hex if hex.starts_with('#') => parse_hex_color(hex),
                other => Err(GraphSessionError::invalid(format!(
                    "unknown color {other:?}"
                ))),
            },
        }
    }

    /// Add `span` as a nameless ad hoc highlight. It gets its own id so an explicit `color`
    /// pins only this highlight. Without one it takes the theme's highlight accent, the same
    /// on every call: ad hoc highlights mark what the reader just asked to see, so they
    /// aren't colored apart from each other or from the annotation tracks.
    pub fn push_adhoc_highlight(
        &mut self,
        mut span: AnnotationSpan,
        color: Option<&str>,
    ) -> Result<(), GraphSessionError> {
        span.id = HashId::random_str();
        let color = match color {
            Some(color) => self.resolve_color(Some(color))?,
            None => current_theme()[HIGHLIGHT_ACCENT_SLOT],
        };
        self.controller.pin_annotation_color(span.id, color);
        self.controller.overlays_mut().push(GraphOverlay {
            content: OverlayContent::Span(span),
            source: OverlaySource::Adhoc,
            style: annotation_style(color),
        });
        Ok(())
    }

    /// Add `spans` as the file or ad hoc track `name`; `reapply_overlays` colors them.
    pub fn push_track(&mut self, name: &str, spans: Vec<AnnotationSpan>) {
        let overlays = track_overlays(name, spans);
        self.controller.overlays_mut().extend(overlays);
    }

    /// The annotation group named `name`, as the entry id its overlays are keyed by.
    pub fn annotation_group_id(&self, name: &str) -> Option<String> {
        self.controller
            .annotation_group_entries()
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| entry.id.clone())
    }
}

/// The overlays of the track `name`, longest first.
fn track_overlays(name: &str, mut spans: Vec<AnnotationSpan>) -> Vec<GraphOverlay> {
    spans.sort_by_key(sort_key_longest_first);
    spans
        .into_iter()
        .map(|span| GraphOverlay {
            content: OverlayContent::Span(span),
            source: OverlaySource::Track(name.to_string()),
            style: annotation_style(Color::Reset),
        })
        .collect()
}

pub fn annotation_style(color: Color) -> PathStyle {
    PathStyle::new(color)
        .with_line_style(LineStyle::Bold)
        .with_merge_glyphs(true)
}

impl GraphPage {
    /// Match `query` against the model regions of this page's sample and the names in the
    /// annotation files it shows, the browser's region search. Matches on other block groups of
    /// the sample are kept so the caller can say where they are, but only matches on this page
    /// can be activated.
    pub fn search_regions(
        &mut self,
        query: &str,
    ) -> Result<Vec<RegionSearchMatch>, GraphSessionError> {
        self.with_search_request(|request| resolve_region_search_matches(request, query))
    }

    /// Centre the view on `search_match` and highlight it, replacing any earlier search
    /// highlight. The zoom level stays as the reader set it.
    pub fn activate_region_match(
        &mut self,
        search_match: &RegionSearchMatch,
    ) -> Result<(), GraphSessionError> {
        let selected = self.with_search_request(|request| {
            resolve_selected_search_match(request, search_match.clone())
        })?;
        let region = selected
            .resolved_region()
            .map_err(GraphSessionError::operation)?;
        if self.block_group_id() != Some(region.block_group.id) {
            return Err(GraphSessionError::operation(format!(
                "That match is on {}; open that page to show it",
                region.block_group.name
            )));
        }
        let mut database = self.controller.database_mut().clone();
        let workspace = database.workspace().clone();
        let conn = database.connection().map_err(operation_error)?;
        activate_region(&mut self.controller, region, &conn, &workspace)
            .map_err(GraphSessionError::operation)
    }

    /// Run `search` against this page's block group and shown annotation tracks.
    fn with_search_request<T>(
        &mut self,
        search: impl FnOnce(&RegionSearchRequest<'_>) -> Result<T, String>,
    ) -> Result<T, GraphSessionError> {
        let block_group = self
            .controller
            .block_group()
            .ok_or_else(|| GraphSessionError::operation("No block group is open"))?
            .clone();
        let mut database = self.controller.database_mut().clone();
        let workspace = database.workspace().clone();
        let conn = database.connection().map_err(operation_error)?;
        self.sync_annotation_files(&conn);
        let annotation_files = self
            .annotation_files
            .iter()
            .map(|file| file.entry.clone())
            .collect::<Vec<_>>();
        let shown_files = self
            .annotation_files
            .iter()
            .filter(|file| file.shown)
            .map(|file| file.entry.file_addition.id)
            .collect::<HashSet<_>>();
        let hidden_groups = self
            .controller
            .annotation_group_entries()
            .iter()
            .filter(|group| !self.controller.annotation_group_enabled(&group.id))
            .cloned()
            .collect::<Vec<_>>();
        let index_cache = RefCell::new(mem::take(&mut self.search_indexes));
        let result = search(&RegionSearchRequest {
            conn: &conn,
            workspace: &workspace,
            collection_name: &block_group.collection_name,
            sample_name: &block_group.sample_name,
            block_group: &block_group,
            history_ref: self.controller.history_ref(),
            annotation_files: &annotation_files,
            active_annotation_files: &shown_files,
            hidden_annotation_groups: &hidden_groups,
            index_cache: &index_cache,
        });
        self.search_indexes = index_cache.into_inner();
        result.map_err(GraphSessionError::operation)
    }

    /// Whether Python has already set up this page's annotation groups.
    ///
    /// Returns ``true`` after either [`Self::trigger_auto_load`] or
    /// [`Self::load_annotation_groups_with_colors`] has been called. Cloned
    /// pages inherit this flag, preventing double set-up on cell re-display.
    pub fn annotations_loaded(&self) -> bool {
        self.annotation_groups_loaded
    }

    /// Show every annotation group in the automatic theme palette. The groups load for each
    /// batch as renders reach it.
    pub fn trigger_auto_load(&mut self) -> Result<(), GraphSessionError> {
        self.annotation_groups_loaded = true;
        Ok(())
    }

    /// Show every annotation group, coloring annotations from a Python-resolved map.
    ///
    /// `color_map` maps annotation ID hex strings to a CSS hex colour string
    /// (e.g. ``"#ff4444"``) or ``None`` to hide that annotation entirely.
    /// Annotations absent from the map fall back to the auto theme palette. No-op if
    /// annotations have already been set up.
    pub fn load_annotation_groups_with_colors(
        &mut self,
        color_map: &HashMap<String, Option<String>>,
    ) -> Result<(), GraphSessionError> {
        if self.annotation_groups_loaded {
            return Ok(());
        }
        let overrides = color_map
            .iter()
            .filter_map(|(id, color)| {
                let id = HashId::try_from(id.as_str()).ok()?;
                match color {
                    None => Some((id, None)),
                    // An unreadable color falls back to the automatic palette.
                    Some(hex) => parse_hex_color(hex).ok().map(|color| (id, Some(color))),
                }
            })
            .collect();
        self.controller.set_annotation_color_overrides(overrides);
        self.annotation_groups_loaded = true;
        Ok(())
    }

    /// Set the level of node detail, matching the four zoom steps of the CLI viewer.
    ///
    /// Parameters
    /// detail : {"minimal", "compact", "normal", "full"}
    ///     ``"minimal"`` shows the smallest representation; ``"compact"`` shows truncated
    ///     nodes with annotation names hidden; ``"normal"`` shows truncated nodes with
    ///     annotation names; ``"full"`` shows complete sequences.
    pub fn set_detail(&mut self, detail: &str) -> Result<(), GraphSessionError> {
        let (level, labels) = match detail {
            "minimal" => (VisualDetail::Minimal, None),
            "compact" => (VisualDetail::Truncated, Some(false)),
            "normal" => (VisualDetail::Truncated, Some(true)),
            "full" => (VisualDetail::Full, None),
            other => {
                return Err(GraphSessionError::invalid(format!(
                    "detail must be \"minimal\", \"compact\", \"normal\", or \"full\"; got {other:?}"
                )));
            }
        };
        self.controller.set_detail_level(level);
        if let Some(shown) = labels {
            self.controller.show_annotation_names(shown);
        }
        Ok(())
    }

    pub fn truncate_sequences(&mut self) {
        self.controller.set_detail_level(VisualDetail::Truncated);
    }

    pub fn full_sequences(&mut self) {
        self.controller.set_detail_level(VisualDetail::Full);
    }

    pub fn minimize_sequences(&mut self) {
        self.controller.set_detail_level(VisualDetail::Minimal);
    }

    /// Show `coordinate` of node `node_id` at the current detail level, centred when `center`
    /// is set and otherwise against the left edge. Fails when the block group lacks that
    /// position or edits cut it off from the start of the pruned view.
    pub fn go_to_coordinate(
        &mut self,
        node_id: HashId,
        coordinate: i64,
        center: bool,
    ) -> Result<(), LocateError> {
        self.controller
            .go_to_coordinate(node_id, coordinate, center)
    }

    pub fn zoom_in(&mut self) {
        self.controller.zoom_in();
    }

    pub fn set_labels_shown(&mut self, shown: bool) {
        self.controller.show_annotation_names(shown);
    }

    pub fn labels_shown(&self) -> bool {
        self.controller.annotation_names_shown()
    }

    pub fn zoom_out(&mut self) {
        self.controller.zoom_out();
    }

    /// Apply a click; a door takes the view into the batch behind it. Returns whether
    /// anything changed.
    pub fn handle_click(&mut self, col: u16, row: u16) -> bool {
        self.controller.click(col, row) != ClickOutcome::Missed
    }

    pub fn move_by(&mut self, dx: i16, dy: i16) {
        self.controller.pan(dx, dy);
    }

    /// Remove ephemeral highlights while keeping named tracks and the selected path.
    pub fn clear_highlights(&mut self) {
        self.controller.overlays_mut().retain(|overlay| {
            matches!(
                overlay.source,
                OverlaySource::Track(_) | OverlaySource::Path
            )
        });
    }

    /// Highlight the most recent path associated with this sequence graph.
    ///
    /// Parameters
    /// color : str, optional
    ///     Colour for the highlight.  Accepts named colours
    ///     (``"yellow"``, ``"cyan"``, ``"red"``, …) or a CSS hex string
    ///     (``"#ff4444"``).  When omitted the next unused theme accent
    ///     colour is chosen automatically.
    ///
    /// Raises
    /// RuntimeError
    ///     If no sequence graph is associated with this widget, or if no path
    ///     exists for the sequence graph.
    /// ValueError
    ///     If ``color`` is not a recognised colour name or CSS hex string.
    pub fn show_path(&mut self, color: Option<&str>) -> Result<(), GraphSessionError> {
        let block_group_id = self.block_group_id().ok_or_else(|| {
            GraphSessionError::operation(
                "show_path() requires a sequence graph; obtain the widget via SequenceGraph.plot()",
            )
        })?;
        let highlight_color = self.resolve_color(color)?;
        let conn = self
            .controller
            .database_mut()
            .connection()
            .map_err(operation_error)?;
        let path =
            BlockGroup::get_current_path(&conn, &block_group_id, None).map_err(operation_error)?;
        // Only the path's edge ids are fetched; nothing is added to the crawled graph. Each
        // reapply highlights whichever of those edges are loaded, so batches crawled later
        // extend the highlight without touching the database again.
        let membership = PathMembership::load(&conn, &path.id, None);
        drop(conn);
        if membership.is_empty() {
            return Err(GraphSessionError::operation("Path has no edges"));
        }
        set_path_overlay(
            self.controller.overlays_mut(),
            annotation_style(highlight_color),
            membership,
        );
        Ok(())
    }

    /// Clear path highlighting previously applied by `show_path`.
    pub fn clear_path(&mut self) {
        remove_path_overlay(self.controller.overlays_mut());
    }

    /// Show the annotation group `group` again after `remove_track` or
    /// `clear_all_annotations` hid it.
    pub fn add_track_group(&mut self, group: &str) -> Result<(), GraphSessionError> {
        if self.annotation_group_id(group).is_none() {
            let mut database = self.controller.database_mut().clone();
            let conn = database.connection().map_err(operation_error)?;
            if self.show_annotation_file(&conn, group) {
                return Ok(());
            }
        }
        let group_id = self.annotation_group_id(group).ok_or_else(|| {
            GraphSessionError::operation(format!("no annotation group named {group:?}"))
        })?;
        self.controller
            .set_annotation_group_enabled(&group_id, true);
        Ok(())
    }

    /// Remove the track `name`: an annotation group stays hidden for later batches too, until
    /// `add_track_group` shows it again.
    pub fn remove_track(&mut self, name: &str) {
        for file in &mut self.annotation_files {
            if file.entry.display_name == name {
                file.shown = false;
            }
        }
        if let Some(group_id) = self.annotation_group_id(name) {
            self.controller
                .set_annotation_group_enabled(&group_id, false);
        }
        self.controller
            .overlays_mut()
            .retain(|overlay| !matches!(&overlay.source, OverlaySource::Track(key) if key == name));
    }

    /// Every annotation group and annotation file this page can show, with whether each is
    /// switched on. A file counts as on once it has been loaded and not hidden since.
    pub fn track_summaries(&mut self) -> Result<Vec<TrackSummary>, GraphSessionError> {
        let mut database = self.controller.database_mut().clone();
        let conn = database.connection().map_err(operation_error)?;
        self.sync_annotation_files(&conn);
        let groups = self
            .controller
            .annotation_group_entries()
            .iter()
            .map(|entry| TrackSummary {
                kind: TrackKind::Group,
                id: entry.id.clone(),
                name: entry.name.clone(),
                enabled: self.controller.annotation_group_enabled(&entry.id),
            });
        let files = self.annotation_files.iter().map(|file| TrackSummary {
            kind: TrackKind::File,
            id: file.entry.file_addition.id.to_string(),
            name: file.entry.display_name.clone(),
            enabled: file.shown,
        });
        Ok(groups.chain(files).collect())
    }

    /// Switch the track `id` of `kind` on or off. A group's overlays come and go with the
    /// controller's next sync; a file is read for the viewport now when switched on.
    pub fn set_track_enabled(
        &mut self,
        kind: TrackKind,
        id: &str,
        enabled: bool,
    ) -> Result<(), GraphSessionError> {
        match kind {
            TrackKind::Group => {
                let known = self
                    .controller
                    .annotation_group_entries()
                    .iter()
                    .any(|entry| entry.id == id);
                if !known {
                    return Err(GraphSessionError::operation(
                        "That annotation group is not on this page",
                    ));
                }
                self.controller.change_in_place(|controller| {
                    controller.set_annotation_group_enabled(id, enabled);
                    // Loads a group just switched on now, so its width is part of this change.
                    controller.sync_active_world();
                });
            }
            TrackKind::File => self.set_annotation_file_enabled(id, enabled)?,
        }
        // The highlighted match may have come from the track just switched off.
        if !enabled {
            self.controller
                .change_overlays_in_place(remove_search_overlay);
        }
        Ok(())
    }

    fn set_annotation_file_enabled(
        &mut self,
        id: &str,
        enabled: bool,
    ) -> Result<(), GraphSessionError> {
        let mut database = self.controller.database_mut().clone();
        let conn = database.connection().map_err(operation_error)?;
        self.sync_annotation_files(&conn);
        let index = self
            .annotation_files
            .iter()
            .position(|file| file.entry.file_addition.id.to_string() == id)
            .ok_or_else(|| GraphSessionError::operation("That annotation file is not recorded"))?;
        if enabled {
            let query = self.controller.annotation_query();
            if !self.load_annotation_file(&conn, index, query) {
                return Err(GraphSessionError::operation(
                    "Could not read that annotation file",
                ));
            }
            return Ok(());
        }
        let file = &mut self.annotation_files[index];
        file.shown = false;
        let name = file.entry.display_name.clone();
        self.controller.change_overlays_in_place(|overlays| {
            overlays.retain(
                |overlay| !matches!(&overlay.source, OverlaySource::Track(key) if *key == name),
            );
        });
        Ok(())
    }

    /// Clear all annotations from the graph, hiding every annotation group.
    pub fn clear_all_annotations(&mut self) {
        for file in &mut self.annotation_files {
            file.shown = false;
        }
        let group_ids: Vec<String> = self
            .controller
            .annotation_group_entries()
            .iter()
            .map(|entry| entry.id.clone())
            .collect();
        for group_id in &group_ids {
            self.controller
                .set_annotation_group_enabled(group_id, false);
        }
        // Keep ad hoc highlights (e.g. search matches) and the path.
        self.controller
            .overlays_mut()
            .retain(|overlay| matches!(overlay.source, OverlaySource::Adhoc | OverlaySource::Path));
    }

    /// Remove all overlays whose annotation name matches `name`, regardless of
    /// which track (if any) they belong to. If the same name was added more
    /// than once, every copy is removed.
    pub fn remove_annotation(&mut self, name: &str) {
        self.controller
            .overlays_mut()
            .retain(|overlay| overlay.span().is_none_or(|span| span.name != name));
    }
}

impl GraphPage {
    fn annotation_history_ref(&self) -> Option<&str> {
        self.diff_file_source.as_ref().map_or_else(
            || self.controller.history_ref(),
            |source| source.history_ref.as_deref(),
        )
    }

    /// Read the repository's annotation files, keeping the display state of ones already known.
    pub fn sync_annotation_files(&mut self, conn: &GraphConnection) {
        let entries = load_annotation_file_entries(conn, self.annotation_history_ref());
        let mut previous = std::mem::take(&mut self.annotation_files);
        self.annotation_files = entries
            .into_iter()
            .map(|entry| {
                let known = previous
                    .iter()
                    .position(|file| file.entry.file_addition.id == entry.file_addition.id);
                match known {
                    Some(index) => FileTrack {
                        entry,
                        ..previous.swap_remove(index)
                    },
                    None => FileTrack {
                        entry,
                        shown: false,
                        index_available: false,
                        covered_positions: None,
                        batch: None,
                    },
                }
            })
            .collect();
    }

    /// Load what `query` asks of one file, replacing whatever it showed before.
    pub fn load_annotation_file(
        &mut self,
        conn: &GraphConnection,
        index: usize,
        query: Option<AnnotationQuery>,
    ) -> bool {
        let history_ref = self.annotation_history_ref().map(str::to_owned);
        let block_group = match &self.diff_file_source {
            Some(source) => source.block_group.clone(),
            None => {
                let Some(block_group_id) = self.block_group_id() else {
                    return false;
                };
                let Ok(block_group) =
                    BlockGroup::get_by_id(conn, &block_group_id, history_ref.as_deref())
                else {
                    return false;
                };
                block_group
            }
        };
        let node_filter = self.controller.loaded_node_ids();
        let entry = self.annotation_files[index].entry.clone();
        // The database's workspace carries how its assets are read, including the browser's
        // cloud reader.
        let workspace = self.controller.database_mut().workspace().clone();
        let loaded = load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: history_ref.as_deref(),
            workspace: &workspace,
            collection_name: &block_group.collection_name,
            sample_name: &block_group.sample_name,
            block_group_name: Some(&block_group.name),
            query,
            node_filter: &node_filter,
            entry: &entry,
        });
        let Ok(loaded) = loaded else {
            return false;
        };
        let name = entry.display_name.clone();
        let batch = self.controller.engine().active_batch();
        let track = loaded.track;
        let overlays = track_overlays(&track.name, track.annotations);
        self.controller.change_overlays_in_place(|shown| {
            shown.retain(
                |overlay| !matches!(&overlay.source, OverlaySource::Track(track) if *track == name),
            );
            shown.extend(overlays);
        });
        let file = &mut self.annotation_files[index];
        file.shown = true;
        file.index_available = loaded.index_available;
        file.covered_positions = loaded.covered_positions;
        file.batch = batch;
        true
    }

    /// Show the file recorded under `name`, returning whether there is one.
    pub fn show_annotation_file(&mut self, conn: &GraphConnection, name: &str) -> bool {
        self.sync_annotation_files(conn);
        let Some(index) = self
            .annotation_files
            .iter()
            .position(|file| file.entry.display_name == name)
        else {
            return false;
        };
        let query = self.controller.annotation_query();
        self.load_annotation_file(conn, index, query)
    }

    /// Reload shown files whose records weren't projected onto the active batch's nodes
    /// (including ones switched on before the first draw), and indexed files once the reader
    /// nears the end of the records loaded.
    pub fn refresh_annotation_files_for_viewport(&mut self) -> bool {
        let query = self.controller.annotation_query();
        let position = query.and_then(|query| query.position());
        let batch = self.controller.engine().active_batch();
        let stale: Vec<usize> = self
            .annotation_files
            .iter()
            .enumerate()
            .filter(|(_, file)| file.shown)
            .filter(|(_, file)| {
                file.batch != batch
                    || file.index_available
                        && position.is_some_and(|position| {
                            file.covered_positions
                                .is_none_or(|(low, high)| position < low || position > high)
                        })
            })
            .map(|(index, _)| index)
            .collect();
        if stale.is_empty() {
            return false;
        }
        let mut database = self.controller.database_mut().clone();
        let Ok(conn) = database.connection() else {
            return false;
        };
        let mut reloaded = false;
        for index in stale {
            reloaded |= self.load_annotation_file(&conn, index, query);
        }
        reloaded
    }
}

/// Draw a one-line header into `area`: the sequence graph name, centred. The
/// page index/count are not drawn into the grid; they are exposed as widget
/// metadata instead, so the frontend can render its own `<index/count>`
/// pager indicator outside the canvas.
pub fn draw_header(buf: &mut Buffer, area: Rect, name: &str) {
    let theme = current_theme();
    let style = Style::default().fg(theme[0x07]);
    let name_x = area.x + area.width.saturating_sub(name.len() as u16) / 2;
    buf.set_string(name_x, area.y, name, style);
}

/// Reject a pixel scale the exporter should not be asked for.
pub fn validated_png_scale(scale: usize) -> Result<usize, GraphSessionError> {
    if (1..=MAX_SCALE).contains(&scale) {
        Ok(scale)
    } else {
        Err(GraphSessionError::invalid(format!(
            "scale must be between 1 and {MAX_SCALE}, got {scale}"
        )))
    }
}

/// One clickable cell of the last rendered viewport, for the browser's hover and click mapping.
#[derive(Serialize)]
struct HitRegion {
    x: u16,
    y: u16,
    kind: &'static str,
}

/// One or more pages of sequence graphs, one of them active.
///
/// A plain single-graph plot is the common case of one page. A sample pages through several,
/// building each page's graph on first visit since most sessions never page through them all.
#[derive(Clone)]
pub struct GraphSession {
    pages: Vec<Page>,
    current_index: usize,
    /// Set by `set_cursor_hidden`: keeps the cursor out of every render, including after a
    /// later go-to or click would otherwise bring it back.
    cursor_hidden: bool,
}

impl GraphSession {
    /// A session holding one already built page.
    pub fn single(page: GraphPage) -> Self {
        Self {
            pages: vec![Page::Loaded(Box::new(page))],
            current_index: 0,
            cursor_hidden: false,
        }
    }

    /// A session paging through `page_refs`, each page built when first visited.
    pub fn paged(page_refs: Vec<PageRef>) -> Result<Self, GraphSessionError> {
        if page_refs.is_empty() {
            return Err(GraphSessionError::operation(
                "Sample has no sequence graphs to plot",
            ));
        }
        Ok(Self {
            pages: page_refs
                .into_iter()
                .map(|page_ref| Page::Pending(Box::new(page_ref)))
                .collect(),
            current_index: 0,
            cursor_hidden: false,
        })
    }

    /// The active page, built now if it has not been visited yet.
    pub fn active(&mut self) -> Result<&mut GraphPage, GraphSessionError> {
        let page = &mut self.pages[self.current_index];
        if let Page::Pending(page_ref) = page {
            let loaded = GraphPage::new_at_revision(
                page_ref.name.clone(),
                page_ref.database.clone(),
                page_ref.block_group_id,
                page_ref.options,
                page_ref.history_ref.clone(),
            )?;
            *page = Page::Loaded(Box::new(loaded));
        }
        match page {
            Page::Loaded(page) => Ok(page.as_mut()),
            Page::Pending(_) => unreachable!("just loaded above"),
        }
    }

    pub fn active_name(&self) -> &str {
        self.pages[self.current_index].name()
    }

    /// Switch to the next page, wrapping around. A no-op when there is only one page.
    pub fn next_page(&mut self) {
        self.current_index = (self.current_index + 1) % self.pages.len();
    }

    /// Switch to the previous page, wrapping around. A no-op when there is only one page.
    pub fn previous_page(&mut self) {
        self.current_index = (self.current_index + self.pages.len() - 1) % self.pages.len();
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn page_index(&self) -> usize {
        self.current_index
    }

    /// Keep the cursor out of every later render (`true`), or let navigation bring it back.
    pub fn set_cursor_hidden(&mut self, hidden: bool) -> Result<(), GraphSessionError> {
        self.cursor_hidden = hidden;
        if !hidden {
            self.active()?.controller.view_state_mut().show_cursor();
        }
        Ok(())
    }

    /// Draw just the active page's graph into a fresh `cols` x `rows` buffer, without the header.
    pub fn render_graph_buffer(
        &mut self,
        cols: u16,
        rows: u16,
    ) -> Result<Buffer, GraphSessionError> {
        let mut buf = Buffer::empty(Rect::new(0, 0, cols, rows));
        self.render_active(&mut buf, Rect::new(0, 0, cols, rows))?;
        Ok(buf)
    }

    /// Draw the header and the active page into a fresh `cols` x `rows` buffer.
    pub fn render_frame_buffer(
        &mut self,
        cols: u16,
        rows: u16,
    ) -> Result<Buffer, GraphSessionError> {
        let mut buf = Buffer::empty(Rect::new(0, 0, cols, rows));
        let (header_area, graph_area) = frame_areas(cols, rows);
        draw_header(&mut buf, header_area, self.active_name());
        self.render_active(&mut buf, graph_area)?;
        Ok(buf)
    }

    /// Draw the active page into `graph_area`, honouring `set_cursor_hidden`.
    pub fn render_active(
        &mut self,
        buf: &mut Buffer,
        graph_area: Rect,
    ) -> Result<(), GraphSessionError> {
        let cursor_hidden = self.cursor_hidden;
        let page = self.active()?;
        if cursor_hidden {
            page.controller.view_state_mut().hide_cursor();
        }
        page.render_into(buf, graph_area);
        Ok(())
    }

    /// Rasterize the active page to PNG bytes with Bezier edges. With `full_viewport` the
    /// header and every cell keep their positions, as in the interactive widget; otherwise
    /// the image is the graph alone, cropped to its content.
    pub fn render_png(
        &mut self,
        (cols, rows): (u16, u16),
        full_viewport: bool,
        scale: usize,
    ) -> Result<Vec<u8>, GraphSessionError> {
        let scale = validated_png_scale(scale)?;
        let controller = &mut self.active()?.controller;
        let previous_layout_mode = controller.view_state().layout_mode;
        let previous_placement = controller.scale_placement();
        controller.view_state_mut().layout_mode = LayoutMode::Curved;
        controller.set_scale_placement(if full_viewport {
            ScalePlacement::Bottom
        } else {
            ScalePlacement::BelowContent
        });
        let buffer_result = if full_viewport {
            self.render_frame_buffer(cols, rows)
        } else {
            self.render_graph_buffer(cols, rows)
        };
        let controller = &mut self.active()?.controller;
        controller.view_state_mut().layout_mode = previous_layout_mode;
        controller.set_scale_placement(previous_placement);
        let buffer = buffer_result?;
        let mut bytes = Vec::new();
        let write_result = if full_viewport {
            write_uncropped_png(&buffer, controller.overlay_primitives(), scale, &mut bytes)
        } else {
            write_cropped_png(&buffer, controller.overlay_primitives(), scale, &mut bytes)
        };
        write_result.map_err(operation_error)?;
        Ok(bytes)
    }

    /// The clickable cells of the last rendered `cols` x `rows` viewport, as JSON
    /// `[{"x", "y", "kind"}]` with `kind` either `"node"` or `"wormhole"`.
    pub fn hit_regions_json(&mut self, cols: u16, rows: u16) -> Result<String, GraphSessionError> {
        let view_state = self.active()?.controller.view_state();
        let mut hit_regions = Vec::new();
        for y in 0..rows {
            for x in 0..cols {
                let kind = if view_state.wormhole_hit(x, y).is_some() {
                    Some("wormhole")
                } else if view_state.node_hit(x, y).is_some() {
                    Some("node")
                } else {
                    None
                };
                if let Some(kind) = kind {
                    hit_regions.push(HitRegion { x, y, kind });
                }
            }
        }
        serde_json::to_string(&hit_regions).map_err(operation_error)
    }

    /// The logical pixel dimensions of a PNG terminal cell. A PNG rendered at scale `s` has
    /// cells `s` times this size in image pixels.
    pub fn png_cell_size() -> (usize, usize) {
        RasterConfig::default().logical_cell_size()
    }

    /// The exact canvas color of the native PNG renderer, as `#rrggbb`.
    pub fn png_background_color() -> String {
        let [red, green, blue] = RasterConfig::default().background;
        format!("#{red:02x}{green:02x}{blue:02x}")
    }

    /// Every annotation-group and annotation-file name visible from the active page, the full
    /// menu `add_track_group` accepts.
    pub fn track_names(&mut self) -> Result<Vec<String>, GraphSessionError> {
        let page = self.active()?;
        let mut database = page.controller.database_mut().clone();
        let conn = database.connection().map_err(operation_error)?;
        page.sync_annotation_files(&conn);
        Ok(page
            .controller
            .annotation_group_entries()
            .iter()
            .map(|entry| entry.name.clone())
            .chain(
                page.annotation_files
                    .iter()
                    .map(|file| file.entry.display_name.clone()),
            )
            .collect())
    }
}

impl PageRef {
    pub fn new(
        name: String,
        database: GraphDatabase,
        block_group_id: HashId,
        options: PlotOptions,
    ) -> Self {
        Self::new_at_revision(name, database, block_group_id, options, None)
    }

    pub fn new_at_revision(
        name: String,
        database: GraphDatabase,
        block_group_id: HashId,
        options: PlotOptions,
        history_ref: Option<String>,
    ) -> Self {
        Self {
            name,
            database,
            block_group_id,
            options,
            history_ref,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        io::{self, Cursor},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use gen_core::{
        AssetReadRequest, AssetReadSeek, AssetReaderSource, HashId, PATH_END_NODE_ID,
        PATH_START_NODE_ID, Strand, Workspace,
    };
    use gen_models::{
        annotations::{AnnotationFileChecksumOverrides, add_annotation, add_annotation_file},
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        edge::Edge,
        history::dolt::commit_all,
        node::Node,
        path::Path,
        sequence::Sequence,
    };

    use super::{
        GraphPage, GraphSession, GraphSessionError, MAX_SCALE, OverlaySource, PlotOptions,
        TrackKind, TrackSummary, load_annotation_file_entries, validated_png_scale,
        workspace_for_connection,
    };
    use crate::{
        test_helpers::{TestContext, create_bg, setup_block_group, setup_gen_on_disk},
        views::{
            annotations::{
                AnnotationFileTrackRequest, AnnotationQuery, load_annotation_file_track,
            },
            graph_database::GraphDatabase,
        },
    };

    fn session_with_one_page() -> (crate::test_helpers::TestContext, GraphSession) {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _) = setup_block_group(conn);
        let workspace = workspace_for_connection(conn).expect("should find the workspace");
        let database = GraphDatabase::for_connection(conn, &workspace)
            .expect("should open the graph database");
        let page = GraphPage::new(
            "test".to_string(),
            database,
            block_group_id,
            PlotOptions::default(),
        )
        .expect("should open the block group");
        (context, GraphSession::single(page))
    }

    fn png_width(bytes: &[u8]) -> u32 {
        assert_eq!(
            &bytes[..8],
            b"\x89PNG\r\n\x1a\n",
            "should start with the PNG signature"
        );
        u32::from_be_bytes(
            bytes[16..20]
                .try_into()
                .expect("should read the IHDR width"),
        )
    }

    #[test]
    fn test_validated_png_scale_rejects_zero_and_oversized_scales() {
        assert!(matches!(
            validated_png_scale(0),
            Err(GraphSessionError::InvalidArgument(_))
        ));
        assert!(matches!(
            validated_png_scale(MAX_SCALE + 1),
            Err(GraphSessionError::InvalidArgument(_))
        ));
        assert_eq!(validated_png_scale(2).expect("should accept 2"), 2);
    }

    #[test]
    fn test_paged_session_needs_at_least_one_page() {
        assert!(matches!(
            GraphSession::paged(Vec::new()),
            Err(GraphSessionError::Operation(_))
        ));
    }

    #[test]
    fn test_render_png_doubles_at_scale_two() {
        let (_context, mut session) = session_with_one_page();

        let single = session
            .render_png((40, 12), true, 1)
            .expect("should render at scale 1");
        let doubled = session
            .render_png((40, 12), true, 2)
            .expect("should render at scale 2");

        assert_eq!(png_width(&doubled), 2 * png_width(&single));
    }

    #[test]
    fn test_hit_regions_cover_the_rendered_nodes() {
        let (_context, mut session) = session_with_one_page();
        session
            .render_png((40, 12), true, 1)
            .expect("should render the first batch");

        let regions = session
            .hit_regions_json(40, 12)
            .expect("should scan the viewport");

        assert!(regions.contains("\"kind\":\"node\""));
    }

    #[test]
    fn test_png_cell_size_and_background_describe_the_exporter_defaults() {
        let (width, height) = GraphSession::png_cell_size();

        assert!(width > 0 && height > 0);
        assert!(GraphSession::png_background_color().starts_with('#'));
    }

    #[test]
    fn test_annotation_file_tracks_list_and_switch_off_and_on() {
        let (context, mut session) = session_with_one_page();
        let directory = tempfile::tempdir().expect("should create the annotation directory");
        let bed_path = directory.path().join("features.bed");
        std::fs::write(&bed_path, "chr1\t4\t10\tfeature\t0\t+\n")
            .expect("should write the BED file");
        add_annotation_file(
            &context,
            bed_path.to_str().expect("should encode the BED path"),
            Some("bed"),
            None,
            Some("features.bed"),
            None,
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record the annotation file");
        session
            .render_png((60, 12), false, 1)
            .expect("should render the first frame");

        let page = session.active().expect("should have an active page");
        let tracks = page.track_summaries().expect("should list the tracks");
        let file = tracks
            .iter()
            .find(|track| track.kind == TrackKind::File)
            .expect("should list the annotation file");
        assert_eq!(file.name, "features.bed");
        assert!(
            !file.enabled,
            "a file stays off until the reader asks for it"
        );
        let id = file.id.clone();
        let drawn = |page: &mut GraphPage| {
            page.controller.overlays_mut().iter().any(
                |overlay| matches!(&overlay.source, OverlaySource::Track(name) if name == "features.bed"),
            )
        };
        assert!(!drawn(page));
        assert!(
            page.search_regions("eatur").is_err(),
            "a hidden file is not searched"
        );

        page.set_track_enabled(TrackKind::File, &id, true)
            .expect("should switch the file on");
        assert!(drawn(page));
        assert_eq!(
            page.search_regions("eatur").expect("should search").len(),
            1
        );

        page.set_track_enabled(TrackKind::File, &id, false)
            .expect("should switch the file off");
        let shown = |page: &mut GraphPage| {
            page.track_summaries()
                .expect("should list the tracks")
                .iter()
                .any(|track| track.id == id && track.enabled)
        };
        assert!(!shown(page));
        assert!(!drawn(page));
        assert!(page.search_regions("eatur").is_err());

        page.set_track_enabled(TrackKind::File, &id, true)
            .expect("should switch the file back on");
        assert!(shown(page));
    }

    #[test]
    fn test_historical_sample_diff_uses_selected_annotation_reference() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _) = setup_block_group(conn);
        let directory = tempfile::tempdir().expect("should create the annotation directory");
        let add_gff = |filename: &str, feature_name: &str, start: u32| {
            let path = directory.path().join(filename);
            std::fs::write(
                &path,
                format!(
                    "##gff-version 3\nchr1\tgenhub\tgene\t{start}\t{}\t.\t+\t.\tID={feature_name};Name={feature_name}\n",
                    start + 5
                ),
            )
            .expect("should write the GFF file");
            add_annotation_file(
                &context,
                path.to_str().expect("should encode the GFF path"),
                Some("gff3"),
                None,
                Some(filename),
                None,
                AnnotationFileChecksumOverrides::default(),
            )
            .expect("should index the GFF file");
        };
        add_gff("historical.gff3", "historical-feature", 5);
        let snapshot_hash = commit_all(conn, "Add historical GFF file")
            .expect("should commit the historical GFF file")
            .to_string();

        add_gff("later.gff3", "later-feature", 15);
        commit_all(conn, "Add later GFF file").expect("should advance the branch head");
        Path::delete(conn, "chr1", &block_group_id);
        commit_all(conn, "Remove current path").expect("should commit the path removal");

        let database = GraphDatabase::for_connection(conn, context.workspace())
            .expect("should open the graph database");
        let historical_page = GraphPage::new_at_revision(
            "chr1".to_string(),
            database.clone(),
            block_group_id,
            PlotOptions::default(),
            Some(snapshot_hash.clone()),
        )
        .expect("should open the historical graph");
        let mut historical_session = GraphSession::single(historical_page);
        historical_session
            .render_png((60, 12), false, 1)
            .expect("should render the graph at the selected revision");
        let mut comparison = GraphSession::sample_diff_at_revision(
            database,
            "test",
            "chr1",
            "test",
            "test",
            Some(&snapshot_hash),
        )
        .expect("should compare samples at the historical graph revision");

        let historical_file_id_for = |page: &mut GraphPage| {
            let tracks = page
                .track_summaries()
                .expect("should list files at the selected revision");
            assert!(
                tracks.iter().any(|track| track.name == "historical.gff3"),
                "should list the indexed GFF that exists at the selected revision"
            );
            assert!(
                !tracks.iter().any(|track| track.name == "later.gff3"),
                "should not list a file added after the selected revision"
            );

            tracks
                .iter()
                .find(|track| track.name == "historical.gff3")
                .expect("should retain the historical file id")
                .id
                .clone()
        };

        let historical_page = historical_session
            .active()
            .expect("should reopen the rendered historical page");
        let historical_file_id = historical_file_id_for(historical_page);
        historical_page
            .set_track_enabled(TrackKind::File, &historical_file_id, true)
            .expect("should load the historical indexed GFF");
        let matches = historical_page
            .search_regions("historical-feature")
            .expect("should search the historical indexed GFF");
        assert!(
            matches.iter().any(|search_match| {
                search_match.label.contains("historical-feature")
                    && search_match.label.contains("historical.gff3")
            }),
            "should find the feature from the historical indexed GFF"
        );

        let comparison_page = comparison
            .active()
            .expect("should open the comparison page");
        let comparison_file_id = historical_file_id_for(comparison_page);
        comparison_page
            .set_track_enabled(TrackKind::File, &comparison_file_id, true)
            .expect("should enable the historical file on the sample comparison");
        assert!(comparison_page.load_annotation_file(
            conn,
            0,
            Some(AnnotationQuery::Window(0, 40)),
        ));
        assert!(comparison_page.controller.overlays_mut().iter().any(
            |overlay| matches!(&overlay.source, OverlaySource::Track(name) if name == "historical.gff3")
        ));
        assert!(
            comparison_page
                .track_summaries()
                .expect("should list the historical comparison tracks")
                .iter()
                .any(|track| track.id == comparison_file_id && track.enabled)
        );
    }

    #[test]
    fn test_annotation_file_switched_on_before_the_first_draw_is_drawn() {
        let (context, mut session) = session_with_one_page();
        let directory = tempfile::tempdir().expect("should create the annotation directory");
        let bed_path = directory.path().join("features.bed");
        std::fs::write(&bed_path, "chr1\t4\t10\tfeature\t0\t+\n")
            .expect("should write the BED file");
        add_annotation_file(
            &context,
            bed_path.to_str().expect("should encode the BED path"),
            Some("bed"),
            None,
            Some("features.bed"),
            None,
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record the annotation file");

        let page = session.active().expect("should have an active page");
        page.add_track_group("features.bed")
            .expect("should switch the file on");
        session
            .render_png((60, 12), false, 1)
            .expect("should render the first frame");

        let page = session.active().expect("should have an active page");
        assert!(page.controller.overlays_mut().iter().any(
            |overlay| matches!(&overlay.source, OverlaySource::Track(name) if name == "features.bed")
        ));
    }

    /// Serves archived assets by id, standing in for the browser's range reader.
    struct FakeAssetSource {
        assets: HashMap<HashId, Vec<u8>>,
        opened: AtomicUsize,
    }

    impl AssetReaderSource for FakeAssetSource {
        fn set_ref(&self, _branch: &str, _snapshot_hash: &str) -> io::Result<()> {
            Ok(())
        }

        fn close(&self) {}

        fn open(&self, request: &AssetReadRequest<'_>) -> io::Result<Box<dyn AssetReadSeek>> {
            self.opened.fetch_add(1, Ordering::SeqCst);
            self.assets
                .get(&request.id)
                .map(|bytes| Box::new(Cursor::new(bytes.clone())) as Box<dyn AssetReadSeek>)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "asset is not archived"))
        }
    }

    fn file_track_enabled(page: &mut GraphPage) -> bool {
        page.track_summaries()
            .expect("should list the tracks")
            .iter()
            .any(|track| track.kind == TrackKind::File && track.enabled)
    }

    #[test]
    fn test_annotation_files_load_through_the_asset_reader_source() {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        let (block_group_id, _) = setup_block_group(conn);
        let directory = tempfile::tempdir().expect("should create the annotation directory");
        let bed_path = directory.path().join("features.bed");
        std::fs::write(&bed_path, "chr1\t4\t10\tfeature\t0\t+\n")
            .expect("should write the BED file");
        add_annotation_file(
            &context,
            bed_path.to_str().expect("should encode the BED path"),
            Some("bed"),
            None,
            Some("features.bed"),
            None,
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record the annotation file");

        // Archive every asset of the file, then drop the local copies: a browser graph has
        // the records but none of the bytes.
        let asset_dir = context.workspace().asset_dir().expect("should have assets");
        let mut archived = HashMap::new();
        for entry in load_annotation_file_entries(conn, None) {
            for asset in [
                Some(&entry.file_addition),
                entry.index_file_addition.as_ref(),
                entry.attribute_index_file_addition.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let path = asset_dir.join(asset.hashed_filename().expect("should be checksummed"));
                archived.insert(
                    asset.id,
                    std::fs::read(&path).expect("should read the asset"),
                );
                std::fs::remove_file(path).expect("should remove the local copy");
            }
        }
        let source = Arc::new(FakeAssetSource {
            assets: archived,
            opened: AtomicUsize::new(0),
        });

        let open_page = |workspace: &Workspace| {
            let database = GraphDatabase::for_connection(conn, workspace)
                .expect("should open the graph database");
            let mut session = GraphSession::single(
                GraphPage::new(
                    "test".to_string(),
                    database,
                    block_group_id,
                    PlotOptions::default(),
                )
                .expect("should open the block group"),
            );
            session
                .render_png((60, 12), false, 1)
                .expect("should render the first frame");
            session
        };
        let file_id = load_annotation_file_entries(conn, None)[0]
            .file_addition
            .id
            .to_string();

        let mut without_source = open_page(context.workspace());
        let page = without_source.active().expect("should have a page");
        assert!(
            page.set_track_enabled(TrackKind::File, &file_id, true)
                .is_err(),
            "a file with no local copy and no reader source cannot be shown"
        );
        assert!(!file_track_enabled(page));

        let workspace = context
            .workspace()
            .clone()
            .with_asset_reader_source(Arc::clone(&source) as Arc<dyn AssetReaderSource>);
        let mut with_source = open_page(&workspace);
        let page = with_source.active().expect("should have a page");
        page.set_track_enabled(TrackKind::File, &file_id, true)
            .expect("should read the file through the source");
        assert!(file_track_enabled(page));
        assert!(source.opened.load(Ordering::SeqCst) > 0);
        assert!(page.controller.overlays_mut().iter().any(
            |overlay| matches!(&overlay.source, OverlaySource::Track(name) if name == "features.bed")
        ));
        let matches = page
            .search_regions("eatur")
            .expect("should search the file through the source");
        assert_eq!(
            matches
                .iter()
                .map(|search_match| search_match.label.as_str())
                .collect::<Vec<_>>(),
            ["feature (file annotation: features.bed)"]
        );
        page.activate_region_match(&matches[0])
            .expect("should show the file annotation");
        assert!(
            page.controller
                .overlays_mut()
                .iter()
                .any(|overlay| matches!(overlay.source, OverlaySource::Search))
        );
        // An unindexed record has no ranges to read, so it is unavailable.
        let mut unindexed = load_annotation_file_entries(conn, None)
            .into_iter()
            .next()
            .expect("should have the recorded annotation file");
        unindexed.index_file_addition = None;
        let error = match load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: None,
            workspace: &workspace,
            collection_name: "test",
            sample_name: "test",
            block_group_name: Some("chr1"),
            query: Some(AnnotationQuery::Window(0, 40)),
            node_filter: &HashSet::new(),
            entry: &unindexed,
        }) {
            Ok(_) => panic!("an unindexed annotation should not load through the source"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("no coordinate index"), "{error}");
    }

    /// A 1 Mb chromosome held in one node, with a 100 bp feature every 1,000 bp.
    fn setup_long_chromosome(context: &TestContext) -> (HashId, HashId) {
        let conn = context.graph().conn();
        let _collection = Collection::create(conn, "test");
        let block_group = create_bg(conn, "test", "test", "chr1");
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence(&"ACGT".repeat(250_000))
            .save(conn)
            .expect("should save the sequence");
        let node_id = Node::create(conn, &sequence.hash, &HashId::convert_str("long-node"))
            .expect("should create the node");
        let edge_ids: Vec<HashId> = [
            (PATH_START_NODE_ID, 0, node_id, 0),
            (node_id, 1_000_000, PATH_END_NODE_ID, 0),
        ]
        .into_iter()
        .map(|(source, source_coordinate, target, target_coordinate)| {
            Edge::create(
                conn,
                source,
                source_coordinate,
                Strand::Forward,
                target,
                target_coordinate,
                Strand::Forward,
            )
            .expect("should create the edge")
            .id
        })
        .collect();
        let block_group_edges: Vec<BlockGroupEdgeData> = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);
        Path::create(conn, "chr1", &block_group.id, &edge_ids).expect("should create the path");

        let directory = tempfile::tempdir().expect("should create the annotation directory");
        let bed_path = directory.path().join("features.bed");
        let records: String = (0..1_000)
            .map(|feature| {
                let start = feature * 1_000;
                format!("chr1\t{start}\t{}\tfeature{feature}\t0\t+\n", start + 100)
            })
            .collect();
        std::fs::write(&bed_path, records).expect("should write the BED file");
        add_annotation_file(
            context,
            bed_path.to_str().expect("should encode the BED path"),
            Some("bed"),
            None,
            Some("features.bed"),
            None,
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record the annotation file");
        (block_group.id, node_id)
    }

    fn loaded_features(page: &GraphPage) -> Vec<usize> {
        let mut features: Vec<usize> = page
            .controller
            .overlays()
            .iter()
            .filter_map(|overlay| overlay.span()?.name.strip_prefix("feature")?.parse().ok())
            .collect();
        features.sort_unstable();
        features
    }

    fn render_text(session: &mut GraphSession) -> String {
        let buffer = session
            .render_graph_buffer(100, 12)
            .expect("should render the graph");
        buffer.content.iter().map(|cell| cell.symbol()).collect()
    }

    #[test]
    fn test_long_chromosome_reads_only_the_annotations_around_the_reader() {
        let context = setup_gen_on_disk();
        let (block_group_id, node_id) = setup_long_chromosome(&context);
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should open the graph database");
        let mut page = GraphPage::new(
            "test".to_string(),
            database,
            block_group_id,
            PlotOptions::default(),
        )
        .expect("should open the block group");
        page.add_track_group("features.bed")
            .expect("should switch the file on");
        let mut session = GraphSession::single(page);

        render_text(&mut session);
        let features = loaded_features(session.active().expect("should have a page"));
        assert_eq!(features.first(), Some(&0));
        assert!((10..100).contains(&features.len()), "{}", features.len());

        session
            .active()
            .expect("should have a page")
            .go_to_coordinate(node_id, 500_050, true)
            .expect("should go to the middle");
        render_text(&mut session);
        let arrived = render_text(&mut session);
        let features = loaded_features(session.active().expect("should have a page"));
        assert!(features.contains(&490) && features.contains(&510));
        assert!(!features.contains(&0) && !features.contains(&999));
        assert!(arrived.contains("feature500"), "{arrived}");
        // Loading around the new position must leave the view on it.
        assert_eq!(render_text(&mut session), arrived);

        // Drag toward the end until the track has been read again several times over.
        let mut position = 500_050;
        for _ in 0..150 {
            let page = session.active().expect("should have a page");
            page.move_by(-40, 0);
            render_text(&mut session);
            let page = session.active().expect("should have a page");
            let moved_to = page
                .controller
                .annotation_query()
                .and_then(|query| query.position())
                .expect("should have a position");
            // A reload that shifted the view would show up as a jump.
            assert!(
                (position..position + 20_000).contains(&moved_to),
                "{position} to {moved_to}"
            );
            position = moved_to;
            assert!(
                loaded_features(page).contains(&((position / 1_000) as usize)),
                "the records around {position} should be loaded"
            );
        }
        assert!(position > 900_000, "should be near the end: {position}");

        // Dragging past the end leaves nothing on screen; what was loaded stays.
        for _ in 0..100 {
            session
                .active()
                .expect("should have a page")
                .move_by(-40, 0);
            render_text(&mut session);
        }
        let features = loaded_features(session.active().expect("should have a page"));
        assert_eq!(features.last(), Some(&999));
    }

    #[test]
    fn test_switching_tracks_leaves_the_view_where_it_was() {
        let context = setup_gen_on_disk();
        let (block_group_id, node_id) = setup_long_chromosome(&context);
        for index in 0..200 {
            let start = index * 5_000;
            add_annotation(
                &context,
                "test",
                &format!("gene{index}"),
                Some("genes"),
                "test",
                &format!("chr1:{start}-{}", start + 2_000),
            )
            .expect("should add the annotation");
        }
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should open the graph database");
        let page = GraphPage::new(
            "test".to_string(),
            database,
            block_group_id,
            PlotOptions::default(),
        )
        .expect("should open the block group");
        let mut session = GraphSession::single(page);
        render_text(&mut session);
        let page = session.active().expect("should have a page");
        page.go_to_coordinate(node_id, 500_050, true)
            .expect("should go to the middle");
        render_text(&mut session);
        let arrived = render_text(&mut session);
        let tracks = session
            .active()
            .expect("should have a page")
            .track_summaries()
            .expect("should list the tracks");
        let group = tracks
            .iter()
            .find(|track| track.kind == TrackKind::Group)
            .expect("should list the group");
        let file = tracks
            .iter()
            .find(|track| track.kind == TrackKind::File)
            .expect("should list the file");
        let mut switch = |track: &TrackSummary, enabled: bool| {
            session
                .active()
                .expect("should have a page")
                .set_track_enabled(track.kind, &track.id, enabled)
                .expect("should switch the track");
            render_text(&mut session)
        };

        switch(group, false);
        assert_eq!(switch(group, true), arrived);
        switch(file, true);
        assert_eq!(switch(file, false), arrived);
    }
}
