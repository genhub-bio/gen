//! Interactive graph viewer commands for the browser.
//!
//! GenHub's repository page draws a block group graph; this module lets that page do it with
//! Gen's own lazy graph controller and PNG rasterizer instead of shipping layout data to a
//! JavaScript renderer. A viewer is a [`GraphSession`] kept in the module's memory between
//! calls, so the page opens one, then asks for frames and sends pan, zoom and click input as
//! JSON commands through `genhub_viewer_command`. Every command runs on
//! the worker thread that loaded the module, and the session reads the graph's nodes and
//! sequences from cloud storage on demand while it draws.

use std::{cell::RefCell, collections::HashMap};
#[cfg(target_os = "emscripten")]
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use base64::{Engine, engine::general_purpose::STANDARD};
#[cfg(target_os = "emscripten")]
use r#gen::commands::remote::operations::open_browser_graph;
use r#gen::{
    diff::graph::BlockGroupChangeKind,
    views::{
        annotation_search::RegionSearchMatch,
        graph_database::GraphDatabase,
        graph_session::{GraphPage, GraphSession, PageRef, PlotOptions, TrackKind},
    },
};
#[cfg(target_os = "emscripten")]
use gen_core::config::{AssetReaderSource, Workspace};
use gen_core::{DoltHashId, HashId, errors::ConnectionError};
#[cfg(target_os = "emscripten")]
use gen_models::history::dolt::hash_of;
use gen_models::{block_group::BlockGroup, sample::Sample};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[cfg(target_os = "emscripten")]
use crate::{checked_branch, repository_url};

/// The largest viewport, in terminal cells, a page may request. A cell is 10 by 22 logical
/// pixels, so this keeps a frame within a few tens of megabytes of pixels.
const MAX_VIEWPORT_CELLS: u16 = 600;
const DEFAULT_SCALE: usize = 2;

#[derive(Debug, Deserialize)]
#[serde(untagged, rename_all_fields = "camelCase", deny_unknown_fields)]
enum Comparison {
    Samples {
        base_sample: String,
    },
    Branches {
        source_branch: String,
        target_branch: String,
    },
    Operation {
        operation: DoltHashId,
    },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DiffTarget {
    collection: String,
    sample: String,
    block_group: String,
    change: Option<String>,
    #[serde(flatten)]
    comparison: Comparison,
}

impl DiffTarget {
    fn open(&self, database: GraphDatabase) -> Result<GraphSession, String> {
        self.open_at_revision(database, None)
    }

    fn open_at_revision(
        &self,
        database: GraphDatabase,
        history_ref: Option<&str>,
    ) -> Result<GraphSession, String> {
        let (query, base) = match &self.comparison {
            Comparison::Samples { base_sample } => {
                return GraphSession::sample_diff_at_revision(
                    database,
                    &self.collection,
                    &self.block_group,
                    &self.sample,
                    base_sample,
                    history_ref,
                )
                .map_err(|error| format!("Could not compare the selected samples: {error}"));
            }
            Comparison::Branches {
                source_branch,
                target_branch,
            } => (source_branch.clone(), Some(target_branch.as_str())),
            Comparison::Operation { operation } => (operation.to_string(), None),
        };
        GraphSession::revision_diff(database, &query, base, |entry| {
            let (change, group) = match entry.change_kind() {
                Some(BlockGroupChangeKind::Removed) => ("removed", &entry.source_block_group),
                Some(BlockGroupChangeKind::Added) => ("added", &entry.target_block_group),
                Some(BlockGroupChangeKind::Modified) => ("modified", &entry.target_block_group),
                None => return None,
            };
            let group = group.as_ref()?;
            (self
                .change
                .as_deref()
                .is_none_or(|requested| requested == change)
                && group.collection_name == self.collection
                && group.sample_name == self.sample
                && group.name == self.block_group)
                .then(|| group.name.clone())
        })
        .map_err(|error| format!("Could not load the selected graph change: {error}"))
    }
}

#[derive(Debug, Deserialize)]
#[serde(
    tag = "command",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub(crate) enum ViewerCommand {
    /// Open one block group by id, or every block group of a collection's sample as pages.
    OpenViewer {
        server_url: String,
        namespace: String,
        slug: String,
        branch: Option<String>,
        snapshot_hash: Option<DoltHashId>,
        diff: Option<Box<DiffTarget>>,
        block_group_id: Option<String>,
        collection: Option<String>,
        sample: Option<String>,
        show_history: Option<bool>,
        align_path: Option<bool>,
    },
    CloseViewer {
        viewer_id: u32,
    },
    /// The graph as PNG, or with `full_viewport` the interactive frame with its header.
    RenderViewer {
        viewer_id: u32,
        cols: u16,
        rows: u16,
        scale: Option<usize>,
        full_viewport: Option<bool>,
    },
    ViewerHitRegions {
        viewer_id: u32,
        cols: u16,
        rows: u16,
    },
    MoveViewer {
        viewer_id: u32,
        dx: i16,
        dy: i16,
    },
    ZoomViewerIn {
        viewer_id: u32,
    },
    ZoomViewerOut {
        viewer_id: u32,
    },
    ClickViewer {
        viewer_id: u32,
        col: u16,
        row: u16,
    },
    SetViewerDetail {
        viewer_id: u32,
        detail: String,
    },
    NextViewerPage {
        viewer_id: u32,
    },
    PreviousViewerPage {
        viewer_id: u32,
    },
    /// Match a region query such as `chr1:100-200`, an annotation, an accession or a path name
    /// against the sample's model regions. The matches are kept for `SelectViewerMatch`.
    SearchViewer {
        viewer_id: u32,
        query: String,
    },
    /// The annotation groups and files of the active page, each with its id, name and whether
    /// it is switched on.
    ListViewerTracks {
        viewer_id: u32,
    },
    /// Switch one track from `ListViewerTracks` on or off; the next render shows the change.
    SetViewerTrack {
        viewer_id: u32,
        kind: TrackKind,
        id: String,
        enabled: bool,
    },
    /// Centre the active page on the `index`th match of the last search and highlight it.
    SelectViewerMatch {
        viewer_id: u32,
        index: usize,
    },
}

#[derive(Serialize)]
struct ViewerResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl ViewerResponse {
    fn success(result: Value) -> Self {
        Self {
            ok: true,
            result: Some(result),
            error: None,
        }
    }

    fn failure(error: impl Into<String>) -> Self {
        Self {
            ok: false,
            result: None,
            error: Some(error.into()),
        }
    }
}

/// Every open viewer, by the id handed to the page.
#[derive(Default)]
pub(crate) struct ViewerRegistry {
    next_viewer_id: u32,
    sessions: HashMap<u32, GraphSession>,
    searches: HashMap<u32, ViewerSearch>,
}

/// The matches of a viewer's last search and the page they were found for, since a match can
/// only be shown on the block group it lies on.
struct ViewerSearch {
    page_index: usize,
    matches: Vec<RegionSearchMatch>,
}

thread_local! {
    static VIEWERS: RefCell<ViewerRegistry> = RefCell::new(ViewerRegistry::default());
}

/// Run one JSON viewer command against the module's viewers and return the JSON response.
pub(crate) fn run_viewer_request(request: &str) -> String {
    let response = match serde_json::from_str::<ViewerCommand>(request) {
        Ok(command) => VIEWERS.with(|viewers| viewers.borrow_mut().execute(command)),
        Err(_) => ViewerResponse::failure("Invalid graph viewer request"),
    };
    serde_json::to_string(&response)
        .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"Graph viewer command failed\"}".to_string())
}

impl ViewerRegistry {
    fn execute(&mut self, command: ViewerCommand) -> ViewerResponse {
        match self.try_execute(command) {
            Ok(result) => ViewerResponse::success(result),
            Err(message) => ViewerResponse::failure(message),
        }
    }

    fn try_execute(&mut self, command: ViewerCommand) -> Result<Value, String> {
        match command {
            ViewerCommand::OpenViewer {
                server_url,
                namespace,
                slug,
                branch,
                snapshot_hash,
                diff,
                block_group_id,
                collection,
                sample,
                show_history,
                align_path,
            } => {
                if let Some(diff) = diff {
                    // Added nodes may exist only on the proposed branch.
                    let sequence_branch = match &diff.comparison {
                        Comparison::Branches { source_branch, .. } => Some(source_branch.as_str()),
                        Comparison::Operation { .. } | Comparison::Samples { .. } => {
                            branch.as_deref()
                        }
                    };
                    let selected_snapshot = match &diff.comparison {
                        Comparison::Samples { .. } => snapshot_hash,
                        Comparison::Branches { .. } | Comparison::Operation { .. } => None,
                    };
                    let (database, history_ref) = open_remote_database(
                        &server_url,
                        &namespace,
                        &slug,
                        sequence_branch,
                        selected_snapshot,
                    )?;
                    let mut summary =
                        self.insert(diff.open_at_revision(database, history_ref.as_deref())?);
                    summary["isDiff"] = json!(true);
                    return Ok(summary);
                }
                let options = PlotOptions {
                    show_history: show_history.unwrap_or(false),
                    align_path: align_path.unwrap_or(true),
                };
                let target = BlockGroupTarget::new(block_group_id, collection, sample)?;
                let (database, history_ref) = open_remote_database(
                    &server_url,
                    &namespace,
                    &slug,
                    branch.as_deref(),
                    snapshot_hash,
                )?;
                let session = open_session(database, &target, options, history_ref)?;
                Ok(self.insert(session))
            }
            ViewerCommand::CloseViewer { viewer_id } => {
                self.searches.remove(&viewer_id);
                self.sessions
                    .remove(&viewer_id)
                    .map(|_| json!({}))
                    .ok_or_else(unknown_viewer)
            }
            ViewerCommand::RenderViewer {
                viewer_id,
                cols,
                rows,
                scale,
                full_viewport,
            } => {
                checked_viewport(cols, rows)?;
                let session = self.session(viewer_id)?;
                let bytes = session
                    .render_png(
                        (cols, rows),
                        full_viewport.unwrap_or(false),
                        scale.unwrap_or(DEFAULT_SCALE),
                    )
                    .map_err(|error| error.to_string())?;
                Ok(json!({ "png": STANDARD.encode(bytes) }))
            }
            ViewerCommand::ViewerHitRegions {
                viewer_id,
                cols,
                rows,
            } => {
                checked_viewport(cols, rows)?;
                let session = self.session(viewer_id)?;
                let regions = session
                    .hit_regions_json(cols, rows)
                    .map_err(|error| error.to_string())?;
                serde_json::from_str(&regions).map_err(|_| "Could not read hit regions".to_string())
            }
            ViewerCommand::MoveViewer { viewer_id, dx, dy } => {
                self.active_page(viewer_id)?.move_by(dx, dy);
                Ok(json!({}))
            }
            ViewerCommand::ZoomViewerIn { viewer_id } => {
                self.active_page(viewer_id)?.zoom_in();
                Ok(json!({}))
            }
            ViewerCommand::ZoomViewerOut { viewer_id } => {
                self.active_page(viewer_id)?.zoom_out();
                Ok(json!({}))
            }
            ViewerCommand::ClickViewer {
                viewer_id,
                col,
                row,
            } => {
                let changed = self.active_page(viewer_id)?.handle_click(col, row);
                Ok(json!({ "changed": changed }))
            }
            ViewerCommand::SetViewerDetail { viewer_id, detail } => {
                self.active_page(viewer_id)?
                    .set_detail(&detail)
                    .map_err(|error| error.to_string())?;
                Ok(json!({}))
            }
            ViewerCommand::NextViewerPage { viewer_id } => {
                let session = self.session(viewer_id)?;
                session.next_page();
                Ok(page_summary(session))
            }
            ViewerCommand::PreviousViewerPage { viewer_id } => {
                let session = self.session(viewer_id)?;
                session.previous_page();
                Ok(page_summary(session))
            }
            ViewerCommand::ListViewerTracks { viewer_id } => {
                let tracks = self
                    .active_page(viewer_id)?
                    .track_summaries()
                    .map_err(|error| error.to_string())?;
                Ok(json!({ "tracks": tracks }))
            }
            ViewerCommand::SetViewerTrack {
                viewer_id,
                kind,
                id,
                enabled,
            } => {
                self.active_page(viewer_id)?
                    .set_track_enabled(kind, &id, enabled)
                    .map_err(|error| error.to_string())?;
                // The last search covered a different set of tracks.
                self.searches.remove(&viewer_id);
                Ok(json!({}))
            }
            ViewerCommand::SearchViewer { viewer_id, query } => self.search(viewer_id, &query),
            ViewerCommand::SelectViewerMatch { viewer_id, index } => {
                self.select_match(viewer_id, index)
            }
        }
    }

    fn search(&mut self, viewer_id: u32, query: &str) -> Result<Value, String> {
        let session = self.session(viewer_id)?;
        let page_index = session.page_index();
        let page = session.active().map_err(|error| error.to_string())?;
        let open_block_group = page.block_group_id();
        let open_name = page.name.clone();
        let matches = page
            .search_regions(query.trim())
            .map_err(|error| error.to_string())?;
        let summary = matches
            .iter()
            .enumerate()
            .map(|(index, search_match)| {
                let block_group = search_match.block_group();
                json!({
                    "index": index,
                    "label": search_match.label,
                    "blockGroup": block_group.map_or(&open_name, |block_group| &block_group.name),
                    "onThisPage": block_group
                        .is_none_or(|block_group| Some(block_group.id) == open_block_group),
                })
            })
            .collect::<Vec<_>>();
        self.searches.insert(
            viewer_id,
            ViewerSearch {
                page_index,
                matches,
            },
        );
        Ok(json!({ "matches": summary }))
    }

    fn select_match(&mut self, viewer_id: u32, index: usize) -> Result<Value, String> {
        let session = self
            .sessions
            .get_mut(&viewer_id)
            .ok_or_else(unknown_viewer)?;
        let search = self
            .searches
            .get(&viewer_id)
            .filter(|search| search.page_index == session.page_index())
            .ok_or_else(|| "Search again on this page first".to_string())?;
        let search_match = search
            .matches
            .get(index)
            .ok_or_else(|| "That search match does not exist".to_string())?;
        session
            .active()
            .map_err(|error| error.to_string())?
            .activate_region_match(search_match)
            .map_err(|error| error.to_string())?;
        Ok(json!({}))
    }

    /// Keep `session` and describe it for the page, with the cell geometry it needs to map
    /// pointer positions to the cells that `click` and `hit regions` speak in.
    fn insert(&mut self, session: GraphSession) -> Value {
        self.next_viewer_id += 1;
        let viewer_id = self.next_viewer_id;
        let (cell_width, cell_height) = GraphSession::png_cell_size();
        let mut summary = page_summary(&session);
        summary["viewerId"] = json!(viewer_id);
        summary["cellWidth"] = json!(cell_width);
        summary["cellHeight"] = json!(cell_height);
        summary["background"] = json!(GraphSession::png_background_color());
        self.sessions.insert(viewer_id, session);
        summary
    }

    fn session(&mut self, viewer_id: u32) -> Result<&mut GraphSession, String> {
        self.sessions.get_mut(&viewer_id).ok_or_else(unknown_viewer)
    }

    fn active_page(&mut self, viewer_id: u32) -> Result<&mut GraphPage, String> {
        self.session(viewer_id)?
            .active()
            .map_err(|error| error.to_string())
    }
}

fn unknown_viewer() -> String {
    "That graph viewer is not open".to_string()
}

fn page_summary(session: &GraphSession) -> Value {
    json!({
        "pageName": session.active_name(),
        "pageIndex": session.page_index(),
        "pageCount": session.page_count(),
    })
}

fn checked_viewport(cols: u16, rows: u16) -> Result<(), String> {
    if cols == 0 || rows == 0 || cols > MAX_VIEWPORT_CELLS || rows > MAX_VIEWPORT_CELLS {
        return Err("The graph viewport size is out of range".to_string());
    }
    Ok(())
}

/// Which block groups a viewer shows: one by id, or every block group of a sample.
enum BlockGroupTarget {
    Id(HashId),
    Sample { collection: String, sample: String },
}

impl BlockGroupTarget {
    fn new(
        block_group_id: Option<String>,
        collection: Option<String>,
        sample: Option<String>,
    ) -> Result<Self, String> {
        match (block_group_id, collection, sample) {
            (Some(block_group_id), None, None) => HashId::try_from(block_group_id.as_str())
                .map(Self::Id)
                .map_err(|_| "The block group id is invalid".to_string()),
            (None, Some(collection), Some(sample)) => Ok(Self::Sample { collection, sample }),
            _ => Err("Name either a block group id or a collection and sample".to_string()),
        }
    }
}

/// Build the viewer's session from `database`. A single block group opens at once so a bad id
/// fails here; a sample's block groups become pages that are built when first visited.
fn open_session(
    mut database: GraphDatabase,
    target: &BlockGroupTarget,
    options: PlotOptions,
    history_ref: Option<String>,
) -> Result<GraphSession, String> {
    let named_block_groups = match target {
        BlockGroupTarget::Id(block_group_id) => {
            let connection = database.connection().map_err(connection_message)?;
            let block_group =
                BlockGroup::get_by_id(&connection, block_group_id, history_ref.as_deref())
                    .map_err(|_| "The block group was not found".to_string())?;
            vec![(block_group.name, block_group.id)]
        }
        BlockGroupTarget::Sample { collection, sample } => {
            let connection = database.connection().map_err(connection_message)?;
            Sample::get_block_groups(&connection, collection, sample, history_ref.as_deref())
                .into_iter()
                .map(|block_group| (block_group.name, block_group.id))
                .collect()
        }
    };
    match <[_; 1]>::try_from(named_block_groups) {
        Ok([(name, block_group_id)]) => {
            let page =
                GraphPage::new_at_revision(name, database, block_group_id, options, history_ref)
                    .map_err(|error| error.to_string())?;
            Ok(GraphSession::single(page))
        }
        Err(named_block_groups) => {
            let page_refs = named_block_groups
                .into_iter()
                .map(|(name, block_group_id)| {
                    PageRef::new_at_revision(
                        name,
                        database.clone(),
                        block_group_id,
                        options,
                        history_ref.clone(),
                    )
                })
                .collect();
            GraphSession::paged(page_refs).map_err(|error| error.to_string())
        }
    }
}

fn connection_message(_error: ConnectionError) -> String {
    "Could not open the repository graph".to_string()
}

/// Open the repository's graph through a scoped read capability, without cloning it, pinned
/// to `branch` (the repository default when none is named).
#[cfg(target_os = "emscripten")]
fn open_remote_database(
    server_url: &str,
    namespace: &str,
    slug: &str,
    branch: Option<&str>,
    snapshot_hash: Option<DoltHashId>,
) -> Result<(GraphDatabase, Option<String>), String> {
    let remote_url = repository_url(server_url, namespace, slug)?;
    let branch = branch.map(checked_branch).transpose()?;
    let opened = open_browser_graph(&remote_url, branch.as_deref())?;
    let history_ref = if let Some(snapshot_hash) = snapshot_hash {
        let resolved = hash_of(&opened.graph, &snapshot_hash.to_string())
            .map_err(|_| "The requested graph snapshot is unavailable".to_string())?;
        let history_ref = resolved.to_string();
        opened
            .asset_reader_source
            .set_ref(&opened.branch, &history_ref)
            .map_err(|_| "Could not select assets for the requested graph snapshot".to_string())?;
        Some(history_ref)
    } else {
        None
    };
    let workspace = Workspace::new(PathBuf::from(format!("/genhub-viewer/{namespace}/{slug}")))
        .with_graph_db_path_override(opened.graph_path.clone())
        .with_asset_reader_source(opened.asset_reader_source);
    workspace.ensure_gen_dir();
    Ok((
        GraphDatabase::new(opened.graph_path, Some(opened.branch), workspace)
            .with_graph_anchor(Some(Arc::new(Mutex::new(opened.anchor)))),
        history_ref,
    ))
}

#[cfg(not(target_os = "emscripten"))]
fn open_remote_database(
    _server_url: &str,
    _namespace: &str,
    _slug: &str,
    _branch: Option<&str>,
    _snapshot_hash: Option<DoltHashId>,
) -> Result<(GraphDatabase, Option<String>), String> {
    Err("The Gen graph viewer requires the Emscripten build".to_string())
}

#[cfg(test)]
mod tests {
    use r#gen::{
        test_helpers::{TestContext, setup_block_group, setup_gen_on_disk},
        views::{
            graph_database::GraphDatabase,
            graph_session::{GraphSession, PlotOptions, TrackKind},
        },
    };
    use gen_core::HashId;
    use gen_models::{
        annotations::add_annotation,
        block_group::BlockGroup,
        history::dolt::{commit_all, create_branch},
        path::Path,
    };

    use super::{BlockGroupTarget, ViewerCommand, ViewerRegistry, checked_viewport, open_session};

    fn registry_with_viewer() -> (ViewerRegistry, u32) {
        let (_context, registry, viewer_id) = registry_with_context();
        (registry, viewer_id)
    }

    /// A viewer plus the context that owns its database files, for tests that open a fresh
    /// connection after the viewer is built.
    fn registry_with_context() -> (TestContext, ViewerRegistry, u32) {
        let context = setup_gen_on_disk();
        let (block_group_id, _path) = setup_block_group(context.graph().conn());
        open_registry(context, block_group_id)
    }

    /// Like `registry_with_context`, with the annotation group `genes` holding one gene, added
    /// before the viewer opens since a page reads its groups when it opens.
    fn registry_with_annotation() -> (TestContext, ViewerRegistry, u32) {
        let context = setup_gen_on_disk();
        let (block_group_id, _path) = setup_block_group(context.graph().conn());
        add_annotation(&context, "test", "gene", Some("genes"), "test", "chr1:5-10")
            .expect("should add the annotation");
        open_registry(context, block_group_id)
    }

    fn open_registry(
        context: TestContext,
        block_group_id: HashId,
    ) -> (TestContext, ViewerRegistry, u32) {
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should describe the graph database");
        let session = open_session(
            database,
            &BlockGroupTarget::Id(block_group_id),
            PlotOptions::default(),
            None,
        )
        .expect("should open the block group");
        let mut registry = ViewerRegistry::default();
        let summary = registry.insert(session);
        let viewer_id = summary["viewerId"]
            .as_u64()
            .expect("should return a viewer id") as u32;
        (context, registry, viewer_id)
    }

    fn parse(request: &str) -> ViewerCommand {
        serde_json::from_str(request).expect("should parse the public JavaScript command shape")
    }

    #[test]
    fn test_commands_deserialize_from_camel_case() {
        assert!(matches!(
            parse(
                r#"{"command":"renderViewer","viewerId":3,"cols":80,"rows":24,"fullViewport":true}"#
            ),
            ViewerCommand::RenderViewer {
                viewer_id: 3,
                cols: 80,
                rows: 24,
                full_viewport: Some(true),
                ..
            }
        ));
        assert!(matches!(
            parse(
                r#"{"command":"openViewer","serverUrl":"https://genhub.example","namespace":"alice","slug":"plasmids","collection":"main","sample":"mine"}"#
            ),
            ViewerCommand::OpenViewer {
                sample: Some(sample),
                ..
            } if sample == "mine"
        ));
        assert!(matches!(
            parse(
                r#"{"command":"openViewer","serverUrl":"https://genhub.example","namespace":"alice","slug":"plasmids","collection":"main","sample":"mine","snapshotHash":"0123456789abcdef0123456789abcdef01234567"}"#
            ),
            ViewerCommand::OpenViewer {
                snapshot_hash: Some(snapshot_hash),
                ..
            } if snapshot_hash.to_string() == "0123456789abcdef0123456789abcdef01234567"
        ));
    }

    #[test]
    fn test_operation_diff_renders_added_graph_and_filters_by_change() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        setup_block_group(connection);
        let operation = commit_all(connection, "Add graph").expect("should commit fixture");
        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open fixture");
        let request = serde_json::json!({
            "command":"openViewer", "serverUrl":"https://genhub.example",
            "namespace":"alice","slug":"demo",
            "diff":{"collection":"test","sample":"test","blockGroup":"chr1",
                    "operation":operation.to_string(), "change":"added"}
        });
        let ViewerCommand::OpenViewer {
            diff: Some(mut target),
            ..
        } = parse(&request.to_string())
        else {
            panic!("expected an operation comparison");
        };
        let mut session = target
            .open(database.clone())
            .expect("should select added graph");
        let frame = session
            .render_frame_buffer(80, 14)
            .expect("should draw the graph");
        let legend: String = frame
            .content
            .iter()
            .skip(80 * 13)
            .map(|cell| cell.symbol())
            .collect();
        assert!(legend.contains("+ added"));
        session.active().expect("should open page").zoom_in();
        let png = session
            .render_png((80, 14), true, 1)
            .expect("should render diff PNG");
        assert!(png.starts_with(b"\x89PNG"));
        target.change = Some("removed".to_owned());
        let Err(error) = target.open(database) else {
            panic!("expected no removed graph");
        };
        assert!(
            error.ends_with("No graph differences to display"),
            "the error should keep gen's reason: {error}"
        );
    }

    #[test]
    fn test_sample_comparison_opens_named_graph() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        setup_block_group(connection);
        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open fixture");
        let request = r#"{"command":"openViewer","serverUrl":"https://genhub.example","namespace":"alice","slug":"demo","diff":{"collection":"test","sample":"test","blockGroup":"chr1","baseSample":"test"}}"#;
        let ViewerCommand::OpenViewer {
            diff: Some(target), ..
        } = parse(request)
        else {
            panic!("expected a sample comparison");
        };
        let session = target.open(database).expect("should open comparison");
        assert_eq!(session.active_name(), "chr1");
    }

    #[test]
    fn test_snapshot_viewer_keeps_graph_and_annotations_after_branch_moves() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        let (_block_group_id, _) = setup_block_group(connection);
        add_annotation(&context, "test", "gene", Some("genes"), "test", "chr1:5-10")
            .expect("should add the annotation");
        let snapshot_hash = commit_all(connection, "Add graph and annotation")
            .expect("should commit the graph and annotation");
        add_annotation(
            &context,
            "test",
            "later gene",
            Some("later-genes"),
            "test",
            "chr1:5-10",
        )
        .expect("should add an annotation after the snapshot");
        commit_all(connection, "Add annotation after snapshot")
            .expect("should move the branch past the selected snapshot");

        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should reopen the advanced branch");
        let mut session = open_session(
            database,
            &BlockGroupTarget::Sample {
                collection: "test".to_string(),
                sample: "test".to_string(),
            },
            PlotOptions::default(),
            Some(snapshot_hash.to_string()),
        )
        .expect("should open sample graphs from the selected snapshot");
        assert_eq!(session.page_count(), 1);
        assert_eq!(session.active_name(), "chr1");

        {
            let page = session
                .active()
                .expect("should open the page at the selected snapshot");
            let tracks = page
                .track_summaries()
                .expect("should load annotation tracks from the selected snapshot");
            assert!(tracks.iter().any(|track| track.name == "genes"));
            assert!(!tracks.iter().any(|track| track.name == "later-genes"));
            page.set_track_enabled(TrackKind::Group, "test::genes", true)
                .expect("should show the historical annotation group");
            page.zoom_in();
        }
        let frame = session
            .render_frame_buffer(120, 30)
            .expect("should render historical graph sequences");
        let text: String = frame.content.iter().map(|cell| cell.symbol()).collect();
        assert!(
            text.contains("AAAA"),
            "should read sequences from the snapshot: {text}"
        );
        assert!(
            text.contains("gene"),
            "should read annotations from the snapshot: {text}"
        );

        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open the advanced branch for sample comparison");
        let mut comparison = GraphSession::sample_diff_at_revision(
            database,
            "test",
            "chr1",
            "test",
            "test",
            Some(&snapshot_hash.to_string()),
        )
        .expect("should compare samples at the selected snapshot");
        assert_eq!(comparison.active_name(), "chr1");
        let tracks = comparison
            .active()
            .expect("should open the sample comparison page")
            .track_summaries()
            .expect("should load the sample comparison tracks");
        assert!(tracks.iter().any(|track| track.name == "genes"));
        assert!(!tracks.iter().any(|track| track.name == "later-genes"));
    }

    #[test]
    fn test_snapshot_viewer_reads_sequences_after_branch_removes_graph() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        let (block_group_id, _) = setup_block_group(connection);
        let snapshot_hash =
            commit_all(connection, "Add graph").expect("should commit the graph snapshot");

        Path::delete(connection, "chr1", &block_group_id);
        connection
            .execute("DELETE FROM block_group_edges", [])
            .expect("should remove graph edges from the branch head");
        BlockGroup::delete(connection, "test", "test", "chr1")
            .expect("should remove the graph from the branch head");
        connection
            .execute("DELETE FROM edges", [])
            .expect("should remove graph edges from the branch head");
        connection
            .execute(
                "DELETE FROM nodes WHERE sequence_hash IN (SELECT hash FROM sequences WHERE length > 0)",
                [],
            )
            .expect("should remove nodes available only in history");
        commit_all(connection, "Remove graph")
            .expect("should advance the branch past the graph snapshot");

        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should reopen the advanced branch");
        let mut session = open_session(
            database,
            &BlockGroupTarget::Sample {
                collection: "test".to_string(),
                sample: "test".to_string(),
            },
            PlotOptions::default(),
            Some(snapshot_hash.to_string()),
        )
        .expect("should open the graph from its selected snapshot");
        session
            .active()
            .expect("should open the historical graph page")
            .zoom_in();
        let frame = session
            .render_frame_buffer(120, 30)
            .expect("should render sequences from the selected snapshot");
        let text: String = frame.content.iter().map(|cell| cell.symbol()).collect();
        assert!(
            text.contains("AAAA"),
            "should load node sequence data from the selected snapshot: {text}"
        );
    }

    #[test]
    fn test_removed_graph_renders_sequences_from_its_parent() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        let (block_group_id, _) = setup_block_group(connection);
        commit_all(connection, "Add graph").expect("should commit the original graph");
        Path::delete(connection, "chr1", &block_group_id);
        connection
            .execute("DELETE FROM block_group_edges", [])
            .expect("should remove graph edges");
        BlockGroup::delete(connection, "test", "test", "chr1").expect("should remove the graph");
        connection
            .execute("DELETE FROM edges", [])
            .expect("should remove unused edges");
        connection
            .execute("DELETE FROM nodes WHERE sequence_hash IN (SELECT hash FROM sequences WHERE length > 0)", [])
            .expect("should remove nodes available only in history");
        let operation =
            commit_all(connection, "Remove graph").expect("should commit graph removal");
        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open the remaining database");
        let request = serde_json::json!({
            "command":"openViewer", "serverUrl":"https://genhub.example",
            "namespace":"alice", "slug":"demo",
            "diff":{"collection":"test", "sample":"test", "blockGroup":"chr1",
                    "operation":operation.to_string(), "change":"removed"}
        });
        let ViewerCommand::OpenViewer {
            diff: Some(target), ..
        } = parse(&request.to_string())
        else {
            panic!("expected a removed graph comparison");
        };
        let mut session = target
            .open(database)
            .expect("should open the removed graph");
        session
            .active()
            .expect("should open a change region")
            .zoom_in();
        let frame = session
            .render_frame_buffer(120, 30)
            .expect("should draw historical bases");
        let text: String = frame.content.iter().map(|cell| cell.symbol()).collect();
        assert!(
            text.contains("AAAA"),
            "removed nodes should retain their historical bases"
        );
        assert!(text.contains("- removed"));
        assert!(
            session
                .render_png((120, 30), true, 1)
                .expect("should render removal PNG")
                .starts_with(b"\x89PNG")
        );
    }

    #[test]
    fn test_branch_diff_request() {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        create_branch(connection, "baseline").expect("should save initial revision");
        setup_block_group(connection);
        commit_all(connection, "Add graph").expect("should commit fixture");
        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open fixture");
        let request = r#"{"command":"openViewer","serverUrl":"https://genhub.example","namespace":"alice","slug":"demo","diff":{"collection":"test","sample":"test","blockGroup":"chr1","sourceBranch":"main","targetBranch":"baseline"}}"#;
        let ViewerCommand::OpenViewer {
            diff: Some(target), ..
        } = parse(request)
        else {
            panic!("expected a branch comparison");
        };
        let session = target.open(database).expect("should select proposed graph");
        assert_eq!(session.active_name(), "chr1");
    }

    #[test]
    fn test_viewport_bounds_reject_empty_and_oversized_frames() {
        assert!(checked_viewport(0, 10).is_err());
        assert!(checked_viewport(10, 601).is_err());
        assert!(checked_viewport(80, 24).is_ok());
    }

    #[test]
    fn test_target_needs_a_block_group_id_or_a_collection_and_sample() {
        assert!(BlockGroupTarget::new(None, None, None).is_err());
        assert!(BlockGroupTarget::new(None, Some("main".to_string()), None).is_err());
        assert!(
            BlockGroupTarget::new(
                Some("0".repeat(64)),
                Some("main".to_string()),
                Some("mine".to_string())
            )
            .is_err()
        );
        assert!(
            BlockGroupTarget::new(None, Some("main".to_string()), Some("mine".to_string())).is_ok()
        );
    }

    #[test]
    fn test_render_returns_a_png_and_input_changes_the_view() {
        let (mut registry, viewer_id) = registry_with_viewer();
        let render = r#"{"command":"renderViewer","viewerId":VIEWER,"cols":60,"rows":12}"#
            .replace("VIEWER", &viewer_id.to_string());

        let first = registry.execute(parse(&render));
        assert!(first.ok, "{:?}", first.error);
        let encoded = first.result.expect("should return a result")["png"]
            .as_str()
            .expect("should return a base64 PNG")
            .to_string();
        let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded)
            .expect("should decode the PNG");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");

        for command in [
            r#"{"command":"zoomViewerIn","viewerId":VIEWER}"#,
            r#"{"command":"moveViewer","viewerId":VIEWER,"dx":3,"dy":0}"#,
            r#"{"command":"setViewerDetail","viewerId":VIEWER,"detail":"full"}"#,
            r#"{"command":"viewerHitRegions","viewerId":VIEWER,"cols":60,"rows":12}"#,
        ] {
            let response =
                registry.execute(parse(&command.replace("VIEWER", &viewer_id.to_string())));
            assert!(response.ok, "{command}: {:?}", response.error);
        }
    }

    #[test]
    fn test_closed_and_unknown_viewers_are_refused() {
        let (mut registry, viewer_id) = registry_with_viewer();
        let close = parse(
            &r#"{"command":"closeViewer","viewerId":VIEWER}"#
                .replace("VIEWER", &viewer_id.to_string()),
        );
        assert!(registry.execute(close).ok);
        let render = parse(
            &r#"{"command":"renderViewer","viewerId":VIEWER,"cols":10,"rows":5}"#
                .replace("VIEWER", &viewer_id.to_string()),
        );
        assert!(!registry.execute(render).ok);
    }

    #[test]
    fn test_a_sample_opens_as_pages() {
        let context = setup_gen_on_disk();
        setup_block_group(context.graph().conn());
        let database = GraphDatabase::for_connection(context.graph().conn(), context.workspace())
            .expect("should describe the graph database");
        let session: GraphSession = open_session(
            database,
            &BlockGroupTarget::Sample {
                collection: "test".to_string(),
                sample: "test".to_string(),
            },
            PlotOptions::default(),
            None,
        )
        .expect("should open the sample");
        assert_eq!(session.page_count(), 1);
        assert_eq!(session.active_name(), "chr1");
    }

    fn run(registry: &mut ViewerRegistry, request: &str, viewer_id: u32) -> serde_json::Value {
        let response = registry.execute(parse(&request.replace("VIEWER", &viewer_id.to_string())));
        serde_json::to_value(&response).expect("should serialize the response")
    }

    #[test]
    fn test_search_commands_deserialize_from_camel_case() {
        assert!(matches!(
            parse(r#"{"command":"searchViewer","viewerId":2,"query":"chr1:5-15"}"#),
            ViewerCommand::SearchViewer { viewer_id: 2, query } if query == "chr1:5-15"
        ));
        assert!(matches!(
            parse(r#"{"command":"selectViewerMatch","viewerId":2,"index":1}"#),
            ViewerCommand::SelectViewerMatch {
                viewer_id: 2,
                index: 1
            }
        ));
    }

    #[test]
    fn test_search_lists_matches_and_selecting_one_highlights_it() {
        let (_context, mut registry, viewer_id) = registry_with_context();
        let search = run(
            &mut registry,
            r#"{"command":"searchViewer","viewerId":VIEWER,"query":"chr1:5-15"}"#,
            viewer_id,
        );
        assert_eq!(search["ok"], true, "{search}");
        let matches = search["result"]["matches"]
            .as_array()
            .expect("should list matches");
        assert_eq!(matches[0]["index"], 0);
        assert_eq!(matches[0]["blockGroup"], "chr1");
        assert_eq!(matches[0]["onThisPage"], true);

        let select = run(
            &mut registry,
            r#"{"command":"selectViewerMatch","viewerId":VIEWER,"index":0}"#,
            viewer_id,
        );
        assert_eq!(select["ok"], true, "{select}");
        let render = run(
            &mut registry,
            r#"{"command":"renderViewer","viewerId":VIEWER,"cols":60,"rows":12}"#,
            viewer_id,
        );
        assert_eq!(render["ok"], true, "{render}");
    }

    #[test]
    fn test_search_failures_are_reported_not_panicked() {
        let (_context, mut registry, viewer_id) = registry_with_context();
        let unmatched = run(
            &mut registry,
            r#"{"command":"searchViewer","viewerId":VIEWER,"query":"no-such-region"}"#,
            viewer_id,
        );
        assert_eq!(unmatched["ok"], false);
        let early_select = run(
            &mut registry,
            r#"{"command":"selectViewerMatch","viewerId":VIEWER,"index":0}"#,
            viewer_id,
        );
        assert_eq!(early_select["ok"], false);

        run(
            &mut registry,
            r#"{"command":"searchViewer","viewerId":VIEWER,"query":"chr1"}"#,
            viewer_id,
        );
        let missing = run(
            &mut registry,
            r#"{"command":"selectViewerMatch","viewerId":VIEWER,"index":99}"#,
            viewer_id,
        );
        assert_eq!(missing["ok"], false);
    }

    #[test]
    fn test_track_commands_deserialize_from_camel_case() {
        assert!(matches!(
            parse(r#"{"command":"listViewerTracks","viewerId":4}"#),
            ViewerCommand::ListViewerTracks { viewer_id: 4 }
        ));
        assert!(matches!(
            parse(
                r#"{"command":"setViewerTrack","viewerId":4,"kind":"group","id":"test::genes","enabled":false}"#
            ),
            ViewerCommand::SetViewerTrack {
                viewer_id: 4,
                kind: TrackKind::Group,
                enabled: false,
                ..
            }
        ));
    }

    #[test]
    fn test_a_group_track_lists_and_switches_off_and_on() {
        let (_context, mut registry, viewer_id) = registry_with_annotation();
        let listed = run(
            &mut registry,
            r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
            viewer_id,
        );
        assert_eq!(listed["ok"], true, "{listed}");
        let track = &listed["result"]["tracks"][0];
        assert_eq!(track["kind"], "group");
        assert_eq!(track["name"], "genes");
        assert_eq!(track["enabled"], true);

        for enabled in [false, true] {
            let request = format!(
                r#"{{"command":"setViewerTrack","viewerId":VIEWER,"kind":"group","id":{},"enabled":{enabled}}}"#,
                track["id"]
            );
            assert_eq!(run(&mut registry, &request, viewer_id)["ok"], true);
            let relisted = run(
                &mut registry,
                r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
                viewer_id,
            );
            assert_eq!(relisted["result"]["tracks"][0]["enabled"], enabled);
            let render = run(
                &mut registry,
                r#"{"command":"renderViewer","viewerId":VIEWER,"cols":60,"rows":12}"#,
                viewer_id,
            );
            assert_eq!(render["ok"], true, "{render}");
        }
    }

    /// Open the diff `diff` asks for on a repository whose `chr1` carries the annotation group
    /// `genes`, committed with the graph, and return its viewer and the text of a frame.
    fn open_annotated_diff(diff: serde_json::Value) -> (TestContext, ViewerRegistry, u32, String) {
        let context = setup_gen_on_disk();
        let connection = context.graph().conn();
        setup_block_group(connection);
        add_annotation(&context, "test", "gene", Some("genes"), "test", "chr1:5-10")
            .expect("should add the annotation");
        let operation =
            commit_all(connection, "Add annotated graph").expect("should commit fixture");
        let mut diff = diff;
        if diff.get("operation").is_some() {
            diff["operation"] = serde_json::json!(operation.to_string());
        }
        let database = GraphDatabase::for_connection(connection, context.workspace())
            .expect("should open fixture");
        let request = serde_json::json!({
            "command":"openViewer", "serverUrl":"https://genhub.example",
            "namespace":"alice", "slug":"demo", "diff":diff,
        });
        let ViewerCommand::OpenViewer {
            diff: Some(target), ..
        } = parse(&request.to_string())
        else {
            panic!("expected a comparison");
        };
        let mut session = target.open(database).expect("should open the comparison");
        let frame = session
            .render_frame_buffer(120, 30)
            .expect("should draw the comparison");
        let text = frame.content.iter().map(|cell| cell.symbol()).collect();
        let mut registry = ViewerRegistry::default();
        let viewer_id = registry.insert(session)["viewerId"]
            .as_u64()
            .expect("should return a viewer id") as u32;
        (context, registry, viewer_id, text)
    }

    #[test]
    fn test_operation_diff_lists_and_draws_annotation_groups() {
        let (_context, mut registry, viewer_id, text) = open_annotated_diff(serde_json::json!({
            "collection":"test", "sample":"test", "blockGroup":"chr1", "operation":"",
        }));
        assert!(
            text.contains("gene"),
            "the diff should draw the gene: {text}"
        );

        let listed = run(
            &mut registry,
            r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
            viewer_id,
        );
        let track = &listed["result"]["tracks"][0];
        assert_eq!(track["kind"], "group", "{listed}");
        assert_eq!(track["name"], "genes");
        assert_eq!(track["enabled"], true);
    }

    #[test]
    fn test_sample_comparison_switches_annotation_groups() {
        let (_context, mut registry, viewer_id, text) = open_annotated_diff(serde_json::json!({
            "collection":"test", "sample":"test", "blockGroup":"chr1", "baseSample":"test",
        }));
        assert!(
            text.contains("gene"),
            "the comparison should draw the gene: {text}"
        );

        let listed = run(
            &mut registry,
            r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
            viewer_id,
        );
        let switch_off = format!(
            r#"{{"command":"setViewerTrack","viewerId":VIEWER,"kind":"group","id":{},"enabled":false}}"#,
            listed["result"]["tracks"][0]["id"]
        );
        assert_eq!(run(&mut registry, &switch_off, viewer_id)["ok"], true);
        let relisted = run(
            &mut registry,
            r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
            viewer_id,
        );
        assert_eq!(relisted["result"]["tracks"][0]["enabled"], false);
    }

    #[test]
    fn test_search_covers_only_the_tracks_switched_on() {
        let (_context, mut registry, viewer_id) = registry_with_annotation();
        let search = r#"{"command":"searchViewer","viewerId":VIEWER,"query":"gene"}"#;
        let select = r#"{"command":"selectViewerMatch","viewerId":VIEWER,"index":0}"#;
        let listed = run(
            &mut registry,
            r#"{"command":"listViewerTracks","viewerId":VIEWER}"#,
            viewer_id,
        );
        let set_group = |enabled: bool| {
            format!(
                r#"{{"command":"setViewerTrack","viewerId":VIEWER,"kind":"group","id":{},"enabled":{enabled}}}"#,
                listed["result"]["tracks"][0]["id"]
            )
        };
        let found = run(&mut registry, search, viewer_id);
        assert_eq!(found["ok"], true, "{found}");

        assert_eq!(run(&mut registry, &set_group(false), viewer_id)["ok"], true);
        assert_eq!(
            run(&mut registry, select, viewer_id)["ok"],
            false,
            "a match listed before the switch cannot be selected"
        );
        let hidden = run(&mut registry, search, viewer_id);
        assert_eq!(hidden["ok"], false, "{hidden}");

        assert_eq!(run(&mut registry, &set_group(true), viewer_id)["ok"], true);
        let found_again = run(&mut registry, search, viewer_id);
        assert_eq!(found_again["result"], found["result"]);
    }

    #[test]
    fn test_unknown_tracks_are_refused() {
        let (_context, mut registry, viewer_id) = registry_with_annotation();
        for kind in ["group", "file"] {
            let request = format!(
                r#"{{"command":"setViewerTrack","viewerId":VIEWER,"kind":"{kind}","id":"nope","enabled":false}}"#
            );
            assert_eq!(run(&mut registry, &request, viewer_id)["ok"], false);
        }
    }
}
