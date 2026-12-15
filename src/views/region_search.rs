use std::{
    cell::RefCell,
    collections::HashSet,
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    thread,
};

use gen_core::{HashId, Workspace};
#[cfg(test)]
use gen_graph::GenGraph;
#[cfg(test)]
use gen_models::{
    annotations::{Annotation, add_annotation},
    sample::Sample,
};
use gen_models::{block_group::BlockGroup, db::GraphConnection};

#[cfg(test)]
use crate::test_helpers::TestContext;
pub(super) use crate::views::annotation_search::RegionSearchMatch;
#[cfg(test)]
use crate::views::graph_database::GraphDatabase;
use crate::views::{
    annotation_files::AnnotationFileEntry,
    annotation_search::{
        RegionSearchIndexCache, RegionSearchRequest, resolve_region_search_matches,
        resolve_selected_search_match,
    },
    gen_graph_controller::GenGraphController,
    helpers::open_worker_connection,
    region_match::activate_region,
};
#[cfg(test)]
use crate::{imports::fasta::import_fasta, test_helpers::setup_gen_on_disk};

#[derive(Clone)]
pub(super) struct RegionSearchContext {
    workspace: Workspace,
    collection_name: String,
    sample_name: String,
    block_group: BlockGroup,
    history_ref: Option<String>,
    annotation_files: Vec<AnnotationFileEntry>,
    active_annotation_files: HashSet<HashId>,
}

impl RegionSearchContext {
    pub(super) fn new(
        workspace: &Workspace,
        collection_name: &str,
        sample_name: &str,
        block_group: &BlockGroup,
        history_ref: Option<&str>,
        annotation_files: &[AnnotationFileEntry],
        active_annotation_files: &HashSet<HashId>,
    ) -> Self {
        Self {
            workspace: workspace.clone(),
            collection_name: collection_name.to_string(),
            sample_name: sample_name.to_string(),
            block_group: block_group.clone(),
            history_ref: history_ref.map(str::to_string),
            annotation_files: annotation_files.to_vec(),
            active_annotation_files: active_annotation_files.clone(),
        }
    }

    fn request<'a>(
        &'a self,
        conn: &'a GraphConnection,
        index_cache: &'a RefCell<RegionSearchIndexCache>,
    ) -> RegionSearchRequest<'a> {
        RegionSearchRequest {
            conn,
            workspace: &self.workspace,
            collection_name: &self.collection_name,
            sample_name: &self.sample_name,
            block_group: &self.block_group,
            history_ref: self.history_ref.as_deref(),
            annotation_files: &self.annotation_files,
            active_annotation_files: &self.active_annotation_files,
            hidden_annotation_groups: &[],
            index_cache,
        }
    }
}

pub(super) struct RegionSearchTask {
    generation: u64,
    context: RegionSearchContext,
    operation: RegionSearchOperation,
}

enum RegionSearchOperation {
    Query(String),
    ResolveSelection(Box<RegionSearchMatch>),
}

impl RegionSearchTask {
    pub(super) fn query(generation: u64, context: RegionSearchContext, query: String) -> Self {
        Self {
            generation,
            context,
            operation: RegionSearchOperation::Query(query),
        }
    }

    pub(super) fn resolve_selection(
        generation: u64,
        context: RegionSearchContext,
        search_match: RegionSearchMatch,
    ) -> Self {
        Self {
            generation,
            context,
            operation: RegionSearchOperation::ResolveSelection(Box::new(search_match)),
        }
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
}

pub(super) struct RegionSearchWorker {
    task_sender: Sender<RegionSearchTask>,
    response_receiver: Receiver<RegionSearchWorkerResponse>,
}

pub(super) enum RegionSearchWorkerPoll {
    Response(Box<RegionSearchWorkerResponse>),
    Empty,
    Disconnected,
}

pub(super) struct RegionSearchWorkerResponse {
    pub(super) generation: u64,
    pub(super) result: RegionSearchWorkerResult,
}

pub(super) enum RegionSearchWorkerResult {
    Matches(Result<Vec<RegionSearchMatch>, String>),
    Selection(Result<Box<RegionSearchMatch>, String>),
}

impl RegionSearchWorker {
    pub(super) fn new(
        database_path: PathBuf,
        branch: Option<String>,
        history_ref: Option<String>,
    ) -> Result<Self, String> {
        let (task_sender, task_receiver) = mpsc::channel::<RegionSearchTask>();
        let (response_sender, response_receiver) = mpsc::channel();
        thread::Builder::new()
            .name("region-search".to_string())
            .spawn(move || {
                let connection = open_worker_connection(
                    &database_path,
                    branch.as_deref(),
                    history_ref.as_deref(),
                );
                let index_cache = RefCell::new(RegionSearchIndexCache::default());
                while let Ok(task) = task_receiver.recv() {
                    let generation = task.generation;
                    let result = match task.operation {
                        RegionSearchOperation::Query(query) => match &connection {
                            Ok(conn) => {
                                let request = task.context.request(conn, &index_cache);
                                RegionSearchWorkerResult::Matches(resolve_region_search_matches(
                                    &request, &query,
                                ))
                            }
                            Err(error) => RegionSearchWorkerResult::Matches(Err(error.clone())),
                        },
                        RegionSearchOperation::ResolveSelection(search_match) => {
                            match &connection {
                                Ok(conn) => {
                                    let request = task.context.request(conn, &index_cache);
                                    RegionSearchWorkerResult::Selection(
                                        resolve_selected_search_match(&request, *search_match)
                                            .map(Box::new),
                                    )
                                }
                                Err(error) => {
                                    RegionSearchWorkerResult::Selection(Err(error.clone()))
                                }
                            }
                        }
                    };
                    if response_sender
                        .send(RegionSearchWorkerResponse { generation, result })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .map_err(|error| format!("failed to start region search worker: {error}"))?;
        Ok(Self {
            task_sender,
            response_receiver,
        })
    }

    pub(super) fn submit(&self, task: RegionSearchTask) -> Result<(), String> {
        self.task_sender
            .send(task)
            .map_err(|_| "region search worker is unavailable".to_string())
    }

    pub(super) fn try_receive(&self) -> RegionSearchWorkerPoll {
        match self.response_receiver.try_recv() {
            Ok(response) => RegionSearchWorkerPoll::Response(Box::new(response)),
            Err(mpsc::TryRecvError::Empty) => RegionSearchWorkerPoll::Empty,
            Err(mpsc::TryRecvError::Disconnected) => RegionSearchWorkerPoll::Disconnected,
        }
    }
}

/// Move the viewer to a search match and highlight it. The target is a backing-node coordinate,
/// so the controller locates it itself and a match in a batch the crawl has not reached opens
/// that batch. The zoom level is left as the user set it.
pub(super) fn activate_search_match(
    controller: &mut GenGraphController,
    search_match: &RegionSearchMatch,
    conn: &GraphConnection,
    workspace: &Workspace,
) -> Result<(), String> {
    activate_region(controller, search_match.resolved_region()?, conn, workspace)
}

#[cfg(test)]
pub(super) struct RegionSearchFixture {
    pub(super) context: TestContext,
    pub(super) graph: GenGraph,
    pub(super) block_group: BlockGroup,
    pub(super) annotation_files: Vec<AnnotationFileEntry>,
    pub(super) active_annotation_files: HashSet<HashId>,
    pub(super) index_cache: RefCell<RegionSearchIndexCache>,
}

#[cfg(test)]
impl RegionSearchFixture {
    pub(super) fn request(&self) -> RegionSearchRequest<'_> {
        RegionSearchRequest {
            conn: self.context.graph().conn(),
            workspace: self.context.workspace(),
            collection_name: "test",
            sample_name: self.block_group.sample_name.as_str(),
            block_group: &self.block_group,
            history_ref: None,
            annotation_files: &self.annotation_files,
            active_annotation_files: &self.active_annotation_files,
            hidden_annotation_groups: &[],
            index_cache: &self.index_cache,
        }
    }

    pub(super) fn workspace(&self) -> &Workspace {
        self.context.workspace()
    }

    /// A controller opened on the fixture's block group, the way the viewer holds one.
    pub(super) fn controller(&self) -> GenGraphController {
        let database =
            GraphDatabase::for_connection(self.context.graph().conn(), self.context.workspace())
                .expect("should open the search fixture database");
        let mut controller = GenGraphController::new(database, None);
        controller
            .open_block_group(&self.block_group.id)
            .expect("should open the search fixture block group");
        controller
    }
}

#[cfg(test)]
pub(super) fn search_request_fixture() -> RegionSearchFixture {
    let context = setup_gen_on_disk();
    let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
    let fasta_path = fasta_path
        .to_str()
        .expect("should encode FASTA fixture path")
        .to_string();
    import_fasta(&context, &fasta_path, "test", "simple", None, None)
        .expect("should import search fixture FASTA");
    add_annotation(&context, "test", "model-gene", None, "simple", "m123:5-20")
        .expect("should create model annotation");
    let conn = context.graph().conn();
    let duplicate_block_group = BlockGroup::get_by_name(conn, "test", "simple", "m123", None)
        .expect("should find duplicate annotation block group");
    let duplicate_path = BlockGroup::get_current_path(conn, &duplicate_block_group.id, None)
        .expect("should find duplicate annotation path");
    let path_edge_ids = gen_models::path::Path::edge_ids_for_path(conn, &duplicate_path.id, None);
    gen_models::path::Path::create(conn, "chr1", &duplicate_block_group.id, &path_edge_ids)
        .expect("should create a distinct path search fixture");
    for (accession_name, start, end) in [
        ("duplicate-accession-a", 0, 5),
        ("duplicate-accession-b", 20, 25),
    ] {
        let accession =
            BlockGroup::add_accession(conn, &duplicate_path, accession_name, start, end)
                .expect("should create duplicate annotation accession");
        Annotation::get_or_create(conn, "duplicate-gene", "default", &accession.id, None)
            .expect("should create duplicate model annotation");
    }

    let conn = context.graph().conn();
    let block_group = Sample::get_block_groups(conn, "test", "simple", None)
        .into_iter()
        .find(|block_group| block_group.name == "m123")
        .expect("should find imported block group");
    let graph = BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None)
        .expect("should load search graph");
    let annotation_files =
        crate::views::annotation_files::load_annotation_file_entries(context.graph().conn(), None);
    RegionSearchFixture {
        context,
        graph,
        block_group,
        annotation_files,
        active_annotation_files: HashSet::new(),
        index_cache: RefCell::default(),
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, fs, path::PathBuf};

    use gen_core::{HashId, Strand, range::Range};
    use gen_models::annotations::AnnotationFileChecksumOverrides;
    use gen_tui::layout::VisualDetail;
    use ratatui::{buffer::Buffer, layout::Rect, style::Style};
    use tempfile::tempdir;

    use super::{RegionSearchFixture, activate_search_match, search_request_fixture};
    use crate::views::{
        annotation_search::{
            CachedFileIndexes, NameMatch, RegionSearchMatch, indexed_source_identity,
            query_annotation_file, resolve_region_search_matches, resolve_selected_search_match,
        },
        annotation_track::{AnnotationSpan, annotation_span_from_resolved_region},
        gen_graph_controller::GenGraphController,
        graph_overlay::{OverlayContent, OverlaySource},
    };

    fn match_for_query(fixture: &RegionSearchFixture, query: &str) -> RegionSearchMatch {
        let request = fixture.request();
        let search_match = resolve_region_search_matches(&request, query)
            .expect("should resolve query")
            .into_iter()
            .next()
            .expect("query should have a match");
        resolve_selected_search_match(&request, search_match)
            .expect("should resolve selected search match")
    }

    fn span_for_match(
        fixture: &RegionSearchFixture,
        search_match: &RegionSearchMatch,
    ) -> AnnotationSpan {
        let request = fixture.request();
        let selected_match = resolve_selected_search_match(&request, search_match.clone())
            .expect("should resolve selected file annotations before projecting their spans");
        annotation_span_from_resolved_region(
            fixture.context.graph().conn(),
            fixture.workspace(),
            selected_match
                .resolved_region()
                .expect("should resolve search match"),
        )
        .expect("should map resolved region to an annotation span")
    }

    fn add_indexed_annotation_file(
        fixture: &mut RegionSearchFixture,
        filename: &str,
        file_type: &str,
        contents: &str,
        activate: bool,
    ) -> HashId {
        let directory = tempdir().expect("should create annotation input directory");
        let annotation_path = directory.path().join(filename);
        fs::write(&annotation_path, contents).expect("should write annotation search fixture");
        let annotation_path = annotation_path
            .to_str()
            .expect("should encode annotation search fixture path")
            .to_string();
        gen_models::annotations::add_annotation_file(
            &fixture.context,
            &annotation_path,
            Some(file_type),
            None,
            Some(filename),
            Some("add TUI annotation search fixture"),
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should add and index TUI annotation search fixture");
        fixture.annotation_files = crate::views::annotation_files::load_annotation_file_entries(
            fixture.context.graph().conn(),
            None,
        );
        let entry = fixture
            .annotation_files
            .iter()
            .find(|entry| entry.display_name == filename)
            .expect("should load added annotation file entry");
        let id = entry.file_addition.id;
        if activate {
            fixture.active_annotation_files.insert(id);
        }
        id
    }

    fn split_fixture_graph(fixture: &mut RegionSearchFixture) {
        crate::updates::sequence::update_with_sequence(
            &fixture.context,
            "test",
            "simple",
            "tui-search-split",
            "m123:8-10",
            "AAA",
            false,
        )
        .expect("should create a split graph around the file annotation");
        let conn = fixture.context.graph().conn();
        fixture.block_group =
            gen_models::sample::Sample::get_block_groups(conn, "test", "tui-search-split", None)
                .into_iter()
                .find(|block_group| block_group.name == "m123")
                .expect("should find the edited block group");
        fixture.graph = gen_models::block_group::BlockGroup::get_graph(
            conn,
            fixture.context.workspace(),
            &fixture.block_group.id,
            None,
        )
        .expect("should load the edited search graph");
    }

    #[test]
    fn test_region_search_locates_block_groups_paths_and_model_annotations() {
        let request = search_request_fixture();

        let path_match = match_for_query(&request, "chr1:20-30");
        assert_eq!(path_match.label, "chr1:20-30 (path)");
        let path_span = span_for_match(&request, &path_match);
        assert_eq!(path_span.segments.len(), 1);
        assert_eq!(path_span.segments[0].range.start, 19);
        assert_eq!(path_span.segments[0].range.end, 30);

        let mut controller = request.controller();
        activate_search_match(
            &mut controller,
            &path_match,
            request.context.graph().conn(),
            request.workspace(),
        )
        .expect("should select and center the path match");
        let selected_node = controller
            .view_state()
            .cursor
            .node
            .expect("should select the resolved graph node");
        let path_segment = &path_span.segments[0];
        assert_eq!(selected_node.node_id, path_segment.node_id);
        assert!(
            (selected_node.sequence_start..selected_node.sequence_end).contains(&24),
            "the cursor should land on the midpoint base of the path match"
        );
        assert_eq!(controller.overlays().len(), 1);
        assert!(matches!(
            controller.overlays()[0].source,
            OverlaySource::Search
        ));

        let path_slice_match = match_for_query(&request, "chr1:5-10");
        let path_slice_span = span_for_match(&request, &path_slice_match);
        assert_eq!(path_slice_span.segments.len(), 1);
        assert_eq!(path_slice_span.segments[0].range.start, 4);
        assert_eq!(path_slice_span.segments[0].range.end, 10);

        let single_base_match = match_for_query(&request, "chr1:5-5");
        let single_base_span = span_for_match(&request, &single_base_match);
        assert_eq!(single_base_span.segments.len(), 1);
        assert_eq!(single_base_span.segments[0].range.start, 4);
        assert_eq!(single_base_span.segments[0].range.end, 5);

        let model_match = match_for_query(&request, "model-gene:5-10");
        assert_eq!(model_match.label, "model-gene:5-10 (model annotation)");
        let model_span = span_for_match(&request, &model_match);
        assert_eq!(model_span.segments.len(), 1);
        assert_eq!(model_span.segments[0].range.start, 9);
        assert_eq!(model_span.segments[0].range.end, 15);

        let model_slice_match = match_for_query(&request, "model-gene:1-4");
        let model_slice_span = span_for_match(&request, &model_slice_match);
        assert_eq!(model_slice_span.segments.len(), 1);
        assert_eq!(model_slice_span.segments[0].range.start, 5);
        assert_eq!(model_slice_span.segments[0].range.end, 9);

        let model_single_base_match = match_for_query(&request, "model-gene:5-5");
        let model_single_base_span = span_for_match(&request, &model_single_base_match);
        assert_eq!(model_single_base_span.segments[0].range.start, 9);
        assert_eq!(model_single_base_span.segments[0].range.end, 10);

        let block_group_match = match_for_query(&request, "m123:20-30");
        assert_eq!(block_group_match.label, "m123:20-30 (block group)");
        let block_group_span = span_for_match(&request, &block_group_match);
        assert_eq!(block_group_span.segments.len(), 1);
        assert_eq!(block_group_span.segments[0].range.start, 19);
        assert_eq!(block_group_span.segments[0].range.end, 30);

        let zero_match = match_for_query(&request, "chr1:0-1");
        let zero_span = span_for_match(&request, &zero_match);
        assert_eq!(zero_span.segments[0].range.start, 0);
        assert_eq!(zero_span.segments[0].range.end, 1);
    }

    /// The sequence cells the search result is tinted on, read off a drawn frame without the
    /// cursor, which would otherwise cover one of them.
    fn highlighted_sequence(controller: &mut GenGraphController) -> String {
        let area = Rect::new(0, 0, 80, 14);
        let mut buffer = Buffer::empty(area);
        controller.view_state_mut().hide_cursor();
        controller.render_settled(&mut buffer, area, Style::default());
        let color = controller.overlays()[0].style.color;
        buffer
            .content()
            .iter()
            .filter(|cell| cell.bg == color)
            .map(|cell| cell.symbol())
            .collect()
    }

    #[test]
    fn test_region_search_highlight_follows_the_match_through_zoom() {
        let request = search_request_fixture();
        // The truncated view hides the middle of the 34 bp sequence behind an ellipsis, except
        // around the end of the fixture's model annotation at base 20.
        let search_match = match_for_query(&request, "chr1:15-20");
        let mut controller = request.controller();
        activate_search_match(
            &mut controller,
            &search_match,
            request.context.graph().conn(),
            request.workspace(),
        )
        .expect("should activate the path match");

        assert_eq!(
            highlighted_sequence(&mut controller),
            "\u{2026}GATCG",
            "should tint the ellipsis and the match's visible bases in the truncated view"
        );

        controller.zoom_in();
        assert_eq!(
            controller.detail_level(),
            VisualDetail::Full,
            "should reach full detail after one zoom step"
        );
        assert_eq!(
            highlighted_sequence(&mut controller),
            "CGATCG",
            "should tint exactly the matched bases at full detail"
        );
    }

    #[test]
    fn test_region_search_activates_zero_and_negative_points() {
        let request = search_request_fixture();
        let zero_match = match_for_query(&request, "chr1:0");
        let mut zero_view_state = request.controller();

        activate_search_match(
            &mut zero_view_state,
            &zero_match,
            request.context.graph().conn(),
            request.workspace(),
        )
        .expect("zero coordinate should navigate to the graph boundary");
        assert!(zero_view_state.view_state().cursor.node.is_some());
        assert_eq!(zero_view_state.overlays().len(), 1);
        assert!(matches!(
            &zero_view_state.overlays()[0].content,
            OverlayContent::Span(span) if span.segments.is_empty()
        ));

        let negative_match = match_for_query(&request, "model-gene:-3");
        let mut negative_view_state = request.controller();
        activate_search_match(
            &mut negative_view_state,
            &negative_match,
            request.context.graph().conn(),
            request.workspace(),
        )
        .expect("negative model annotation coordinate should navigate upstream");
        assert!(negative_view_state.view_state().cursor.node.is_some());
        assert_eq!(negative_view_state.overlays().len(), 1);
        assert!(matches!(
            &negative_view_state.overlays()[0].content,
            OverlayContent::Span(span) if span.segments.is_empty()
        ));
    }

    #[test]
    fn test_region_search_resolves_ambiguous_matches() {
        let request = search_request_fixture();
        let same_name_matches = resolve_region_search_matches(&request.request(), "m123")
            .expect("should return block group and path matches with the same name");
        assert_eq!(same_name_matches.len(), 2);
        assert!(
            same_name_matches
                .iter()
                .any(|search_match| search_match.label.contains("block group"))
        );
        assert!(
            same_name_matches
                .iter()
                .any(|search_match| search_match.label.contains("path"))
        );

        let duplicate_matches = resolve_region_search_matches(&request.request(), "duplicate-gene")
            .expect("should return ambiguous model annotation matches");
        assert_eq!(duplicate_matches.len(), 2);
    }

    #[test]
    fn test_indexed_file_annotation_search_translates_and_activates_matches() {
        let mut fixture = search_request_fixture();
        add_indexed_annotation_file(
            &mut fixture,
            "genes.gff3",
            "gff3",
            concat!(
                "##gff-version 3\n",
                "m123\tgen-test\tgene\t5\t20\t.\t+\t.\tID=private-id-a;Name=gene-a0001;gene=GENE_ONE;db_xref=GeneID:123\n",
                "other\tgen-test\tgene\t5\t20\t.\t+\t.\tID=private-id-b;Name=gene-a0001;gene=GENE_ONE;db_xref=GeneID:123\n",
                "m123\tgen-test\tgene\t10\t12\t.\t+\t.\tID=private-id-c;Name=chr1:5;gene=coordinate_alias\n",
                "m123\tgen-test\tgene\t25\t30\t.\t+\t.\tID=private-id-gene-name;gene_name=BRCA1\n",
            ),
            true,
        );
        split_fixture_graph(&mut fixture);

        let name_matches = resolve_region_search_matches(&fixture.request(), "a0001")
            .expect("should search indexed GFF Name values");
        assert_eq!(name_matches.len(), 1);
        assert_eq!(
            name_matches[0].label,
            "gene-a0001 (file annotation: genes.gff3)"
        );
        assert!(name_matches[0].needs_selection_resolution());
        let selected_name_match =
            resolve_selected_search_match(&fixture.request(), name_matches[0].clone())
                .expect("should resolve a selected indexed GFF annotation");
        let full_span = span_for_match(&fixture, &selected_name_match);
        assert!(full_span.segments.len() > 1);
        assert_eq!(
            full_span
                .segments
                .iter()
                .map(|segment| segment.range.end - segment.range.start)
                .sum::<i64>(),
            16
        );

        let mut controller = fixture.controller();
        activate_search_match(
            &mut controller,
            &selected_name_match,
            fixture.context.graph().conn(),
            fixture.workspace(),
        )
        .expect("should activate selected file annotation on the current graph");
        assert!(controller.view_state().cursor.node.is_some());
        assert!(matches!(
            &controller.overlays()[0].content,
            OverlayContent::Span(span)
                if span.segments.len() > 1
                    && span
                        .segments
                        .iter()
                        .map(|segment| segment.range.end - segment.range.start)
                        .sum::<i64>() == 16
        ));

        let gene_alias_matches = resolve_region_search_matches(&fixture.request(), "GENE_ONE")
            .expect("should search indexed GFF gene values case-insensitively");
        assert!(
            gene_alias_matches
                .iter()
                .any(|search_match| search_match.label.starts_with("GENE_ONE (file annotation:"))
        );

        let gene_name_matches = resolve_region_search_matches(&fixture.request(), "brca1")
            .expect("should search gene_name values case-insensitively");
        assert_eq!(gene_name_matches.len(), 1);
        assert_eq!(
            gene_name_matches[0].label,
            "BRCA1 (file annotation: genes.gff3)"
        );
        let selected_gene_name_match =
            resolve_selected_search_match(&fixture.request(), gene_name_matches[0].clone())
                .expect("should resolve the selected gene_name-only annotation");
        assert_eq!(
            (
                selected_gene_name_match
                    .resolved_region()
                    .expect("should resolve gene_name match")
                    .start,
                selected_gene_name_match
                    .resolved_region()
                    .expect("should resolve gene_name match")
                    .end,
            ),
            (0, 6),
            "gene_name-only search should preserve the six-base feature span"
        );
        let gene_name_span = span_for_match(&fixture, &selected_gene_name_match);
        assert_eq!(
            gene_name_span
                .segments
                .iter()
                .map(|segment| segment.range.end - segment.range.start)
                .sum::<i64>(),
            6
        );
        let mut gene_name_controller = fixture.controller();
        activate_search_match(
            &mut gene_name_controller,
            &selected_gene_name_match,
            fixture.context.graph().conn(),
            fixture.workspace(),
        )
        .expect("should activate selected gene_name-only file annotation");
        assert!(gene_name_controller.view_state().cursor.node.is_some());
        assert!(matches!(
            &gene_name_controller.overlays()[0].content,
            OverlayContent::Span(span)
                if span
                    .segments
                    .iter()
                    .map(|segment| segment.range.end - segment.range.start)
                    .sum::<i64>() == 6
        ));
        assert!(resolve_region_search_matches(&fixture.request(), "private-id-gene-name").is_err());

        let db_xref_matches = resolve_region_search_matches(&fixture.request(), "GeneID:123")
            .expect("should search db_xref values containing colons literally");
        assert!(db_xref_matches.iter().any(|search_match| {
            search_match
                .label
                .starts_with("GeneID:123 (file annotation:")
        }));

        let sliced_matches = resolve_region_search_matches(&fixture.request(), "gene-a0001:3-5")
            .expect("should resolve coordinates relative to a file annotation");
        assert_eq!(sliced_matches.len(), 1);
        let sliced_span = span_for_match(&fixture, &sliced_matches[0]);
        assert!(sliced_span.segments.len() > 1);
        assert_eq!(
            sliced_span
                .segments
                .iter()
                .map(|segment| segment.range.end - segment.range.start)
                .sum::<i64>(),
            3
        );
        assert_eq!(
            sliced_span
                .segments
                .iter()
                .map(|segment| (segment.range.start, segment.range.end))
                .collect::<Vec<_>>(),
            vec![(6, 8), (0, 1)]
        );

        let ambiguous_colon_matches = resolve_region_search_matches(&fixture.request(), "chr1:5")
            .expect("should retain coordinate and literal file matches for a colon alias");
        assert!(
            ambiguous_colon_matches
                .iter()
                .any(|search_match| search_match.label == "chr1:5 (path)")
        );
        assert!(ambiguous_colon_matches.iter().any(|search_match| {
            search_match
                .label
                .starts_with("chr1:5 (file annotation: genes.gff3)")
        }));

        assert!(resolve_region_search_matches(&fixture.request(), "private-id-a").is_err());
        assert_eq!(fixture.index_cache.borrow().len(), 1);
    }

    #[test]
    fn test_multi_record_file_annotation_preserves_record_and_slice_order() {
        let mut fixture = search_request_fixture();
        add_indexed_annotation_file(
            &mut fixture,
            "multipart.gff3",
            "gff3",
            concat!(
                "##gff-version 3\n",
                "m123\tgen-test\tgene\t5\t12\t.\t+\t.\tID=forward-a;Name=forward-multipart\n",
                "m123\tgen-test\tgene\t5\t12\t.\t-\t.\tID=reverse-a;Name=reverse-multipart\n",
                "m123\tgen-test\texon\t20\t22\t.\t+\t.\tID=forward-b;Name=forward-multipart\n",
                "m123\tgen-test\texon\t20\t22\t.\t-\t.\tID=reverse-b;Name=reverse-multipart\n",
            ),
            true,
        );

        for (name, slice_query, slice_bounds, expected_full_segments, expected_slice_segments) in [
            (
                "forward-multipart",
                "forward-multipart:8-9",
                (7, 9),
                vec![(4, 12, Strand::Forward), (19, 22, Strand::Forward)],
                vec![(11, 12, Strand::Forward), (19, 20, Strand::Forward)],
            ),
            (
                "reverse-multipart",
                "reverse-multipart:3-4",
                (2, 4),
                vec![(19, 22, Strand::Reverse), (4, 12, Strand::Reverse)],
                vec![(19, 20, Strand::Reverse), (11, 12, Strand::Reverse)],
            ),
        ] {
            let request = fixture.request();
            let matches = resolve_region_search_matches(&request, name)
                .expect("should find the indexed multipart annotation");
            let file_match = matches
                .into_iter()
                .find(|search_match| search_match.needs_selection_resolution())
                .expect("should return a selectable file annotation");
            let selected_match = resolve_selected_search_match(&request, file_match)
                .expect("should compose the selected file records");
            let resolved_region = selected_match
                .resolved_region()
                .expect("should resolve the multipart annotation");
            assert_eq!((resolved_region.start, resolved_region.end), (0, 11));
            let full_span = span_for_match(&fixture, &selected_match);
            assert_eq!(
                full_span
                    .segments
                    .iter()
                    .map(|segment| (segment.range.start, segment.range.end, segment.strand))
                    .collect::<Vec<_>>(),
                expected_full_segments
            );

            let slice_match = resolve_region_search_matches(&request, slice_query)
                .expect("should resolve an annotation-relative slice")
                .into_iter()
                .find(|search_match| search_match.needs_selection_resolution())
                .expect("should return the sliced file annotation");
            let sliced_match = resolve_selected_search_match(&request, slice_match)
                .expect("should resolve the annotation-relative slice");
            let sliced_region = sliced_match
                .resolved_region()
                .expect("should resolve sliced annotation match");
            assert_eq!((sliced_region.start, sliced_region.end), slice_bounds);
            let sliced_span = span_for_match(&fixture, &sliced_match);
            assert_eq!(
                sliced_span
                    .segments
                    .iter()
                    .map(|segment| (segment.range.start, segment.range.end, segment.strand))
                    .collect::<Vec<_>>(),
                expected_slice_segments,
                "the annotation-relative slice should cross the boundary between the two source records"
            );
        }
    }

    #[test]
    fn test_simple_gff_lowercase_name_search_activates_file_annotation() {
        let mut fixture = search_request_fixture();
        let annotation_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.gff");
        gen_models::annotations::add_annotation_file(
            &fixture.context,
            annotation_path
                .to_str()
                .expect("should encode simple GFF fixture path"),
            Some("gff3"),
            None,
            Some("simple.gff"),
            Some("add simple GFF viewer search fixture"),
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should add and index the simple GFF fixture");
        fixture.annotation_files = crate::views::annotation_files::load_annotation_file_entries(
            fixture.context.graph().conn(),
            None,
        );
        let annotation_file = fixture
            .annotation_files
            .iter()
            .find(|entry| entry.display_name == "simple.gff")
            .expect("should load simple GFF annotation file entry");
        fixture
            .active_annotation_files
            .insert(annotation_file.file_addition.id);

        let matches = resolve_region_search_matches(&fixture.request(), "FoObAr")
            .expect("should find a lowercase GFF name attribute case-insensitively");
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].label, "foobar (file annotation: simple.gff)");
        assert!(matches[0].needs_selection_resolution());
        let selected_match = resolve_selected_search_match(&fixture.request(), matches[0].clone())
            .expect("should resolve the selected lowercase-name annotation");
        let span = span_for_match(&fixture, &selected_match);
        assert_eq!(
            span.segments
                .iter()
                .map(|segment| segment.range.end - segment.range.start)
                .sum::<i64>(),
            16
        );

        let mut controller = fixture.controller();
        activate_search_match(
            &mut controller,
            &selected_match,
            fixture.context.graph().conn(),
            fixture.workspace(),
        )
        .expect("should activate selected simple GFF file annotation");
        assert!(controller.view_state().cursor.node.is_some());
        assert!(matches!(
            &controller.overlays()[0].content,
            OverlayContent::Span(span)
                if span
                    .segments
                    .iter()
                    .map(|segment| segment.range.end - segment.range.start)
                    .sum::<i64>() == 16
        ));
        assert!(resolve_region_search_matches(&fixture.request(), "gene-a0001").is_err());
    }

    #[test]
    fn test_region_search_uses_only_active_files_and_keeps_model_matches() {
        let mut fixture = search_request_fixture();
        let active_id = add_indexed_annotation_file(
            &mut fixture,
            "active.gff3",
            "gff3",
            "m123\tgen-test\tgene\t5\t20\t.\t+\t.\tID=active-private-id;Name=active-marker\n",
            true,
        );
        add_indexed_annotation_file(
            &mut fixture,
            "inactive.gff3",
            "gff3",
            "m123\tgen-test\tgene\t5\t20\t.\t+\t.\tID=inactive-private-id;Name=inactive-marker\n",
            false,
        );

        assert!(resolve_region_search_matches(&fixture.request(), "inactive-marker").is_err());
        let active_entry = fixture
            .annotation_files
            .iter()
            .find(|entry| entry.file_addition.id == active_id)
            .expect("should find active annotation file");
        let active_identity = indexed_source_identity(active_entry)
            .expect("active file should have recorded indexes");
        let inactive_entry = fixture
            .annotation_files
            .iter()
            .find(|entry| entry.display_name == "inactive.gff3")
            .expect("should find inactive annotation file");
        let inactive_identity = indexed_source_identity(inactive_entry)
            .expect("inactive file should have recorded indexes");
        assert!(fixture.index_cache.borrow().contains_key(&active_identity));
        assert!(
            !fixture
                .index_cache
                .borrow()
                .contains_key(&inactive_identity)
        );
        let active_matches = resolve_region_search_matches(&fixture.request(), "active-marker")
            .expect("should search the active annotation file");
        assert_eq!(active_matches.len(), 1);

        let broken_index_directory = tempdir().expect("should create missing index directory");
        let missing_index_path = broken_index_directory.path().join("missing.gai");
        let active_entry = fixture
            .annotation_files
            .iter_mut()
            .find(|entry| entry.file_addition.id == active_id)
            .expect("should find active annotation file");
        let attribute_index = active_entry
            .attribute_index_file_addition
            .as_mut()
            .expect("active file should have recorded attribute index");
        attribute_index.asset_uri = format!("file://{}", missing_index_path.display());
        attribute_index.checksum = None;
        fixture.index_cache.borrow_mut().clear();
        let model_matches = resolve_region_search_matches(&fixture.request(), "model-gene")
            .expect("a broken selected file index should not hide model results");
        assert!(
            model_matches
                .iter()
                .any(|search_match| search_match.label == "model-gene (model annotation)")
        );
        assert!(
            fixture
                .index_cache
                .borrow()
                .values()
                .any(|source| matches!(source, CachedFileIndexes::Failed(_)))
        );

        let active_entry = fixture
            .annotation_files
            .iter_mut()
            .find(|entry| entry.file_addition.id == active_id)
            .expect("should find active annotation file");
        active_entry.attribute_index_file_addition = None;
        fixture.index_cache.borrow_mut().clear();
        let model_matches = resolve_region_search_matches(&fixture.request(), "model-gene")
            .expect("a selected file without recorded indexes should not hide model results");
        assert!(
            model_matches
                .iter()
                .any(|search_match| search_match.label == "model-gene (model annotation)")
        );
    }

    #[test]
    fn test_indexed_contig_lookup_uses_case_insensitive_gai_match() {
        let mut fixture = search_request_fixture();
        add_indexed_annotation_file(
            &mut fixture,
            "uppercase-contig.gff3",
            "gff3",
            "M123\tgen-test\tgene\t5\t20\t.\t+\t.\tID=private-id;Name=case-contig-marker\n",
            true,
        );
        let entry = fixture
            .annotation_files
            .iter()
            .find(|entry| entry.display_name == "uppercase-contig.gff3")
            .expect("should find uppercase-contig annotation file");
        let reference_names = HashSet::from(["m123".to_string()]);
        let mut cache = fixture.index_cache.borrow_mut();

        let candidates = query_annotation_file(
            fixture.workspace(),
            entry,
            ("case-contig-marker", NameMatch::Contains),
            &reference_names,
            &mut cache,
        )
        .expect("should query an indexed annotation on a case-insensitive contig match");

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].annotation_name, "case-contig-marker");
        assert!(candidates[0].raw_records[0].starts_with("M123\t"));
    }

    #[test]
    fn test_bare_coordinates_precede_literal_annotation_matches() {
        let mut fixture = search_request_fixture();
        add_indexed_annotation_file(
            &mut fixture,
            "numbers.bed",
            "bed",
            "m123\t10\t20\t5\nm123\t21\t25\t999999\n",
            true,
        );

        let matches = resolve_region_search_matches(&fixture.request(), "5")
            .expect("should find both the position and numeric annotation");
        assert_eq!(matches[0].label, "m123:5 (block group)");
        assert_eq!(
            span_for_match(&fixture, &matches[0]).segments[0].range,
            Range { start: 4, end: 5 }
        );
        assert!(matches[1].label.starts_with("5 (file annotation:"));
        assert_eq!(
            span_for_match(&fixture, &matches[1]).segments[0].range,
            Range { start: 10, end: 20 }
        );

        for query in ["5-10", "5..10"] {
            let matches = resolve_region_search_matches(&fixture.request(), query)
                .expect("should resolve a range on the selected block group");
            assert_eq!(
                span_for_match(&fixture, &matches[0]).segments[0].range,
                Range { start: 4, end: 10 }
            );
        }

        let matches = resolve_region_search_matches(&fixture.request(), "999999")
            .expect("should retain a name outside the path bounds");
        assert!(matches[0].label.starts_with("999999 (file annotation:"));
    }

    #[test]
    fn test_bed4_name_search_pads_selected_records_for_annotation_reader() {
        let mut fixture = search_request_fixture();
        add_indexed_annotation_file(
            &mut fixture,
            "genes.bed",
            "bed",
            "m123\t4\t20\tbed-feature\n",
            true,
        );

        let matches = resolve_region_search_matches(&fixture.request(), "bed-feature")
            .expect("should search BED name field and translate a BED4 hit");
        assert_eq!(matches.len(), 1);
        assert!(
            matches[0]
                .label
                .starts_with("bed-feature (file annotation:")
        );
        assert!(matches[0].needs_selection_resolution());
        let span = span_for_match(&fixture, &matches[0]);
        assert_eq!(span.segments.len(), 1);
        assert_eq!(
            (span.segments[0].range.start, span.segments[0].range.end),
            (4, 20)
        );
    }
}
