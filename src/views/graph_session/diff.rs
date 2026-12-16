//! Comparisons for the paged PNG viewer.
use gen_core::CommitRef;
use gen_diff::{
    graph::DiffGenGraph,
    operations::{BlockGroupDiff, DiffRange, collect_operation_diff},
    sample::build_sample_diff,
};
use gen_models::history::{HistoryStore, dolt::DoltHistoryStore};

use super::{
    GraphDatabase, GraphPage, GraphSession, GraphSessionError, Page, PageSource, operation_error,
};
use crate::views::{
    annotation_groups::{DiffAnnotationGroups, DiffAnnotationSource},
    diff_graph::{DiffLegend, build_diff_graph_component, split_connected_components},
    gen_graph_controller::GenGraphController,
};

impl GraphSession {
    /// Show one operation against its first parent, or a proposed branch since divergence.
    /// GenHub names one selected graph while notebook sessions page through all changes.
    pub fn revision_diff(
        mut database: GraphDatabase,
        query: &str,
        base: Option<&str>,
        page_name: impl Fn(&BlockGroupDiff) -> Option<String>,
    ) -> Result<Self, GraphSessionError> {
        let (comparison, query, base) = {
            let connection = database.connection().map_err(operation_error)?;
            let history = DoltHistoryStore::new(&connection);
            let resolve = |reference: &str| {
                history
                    .resolve_operation_hash(&CommitRef(reference.to_owned()))
                    .map_err(operation_error)
            };
            let query = resolve(query)?;
            let (base, range) = match base {
                Some(base) => (Some(resolve(base)?), DiffRange::ThreeDot),
                None => (
                    history
                        .resolve_ref(&CommitRef(format!("{query}~1")))
                        .map_err(operation_error)?,
                    DiffRange::TwoDot,
                ),
            };
            let comparison =
                collect_operation_diff(&connection, base, query, range).map_err(operation_error)?;
            (comparison, query, base)
        };
        database.set_sequence_revisions(
            core::iter::once(query)
                .chain(base)
                .map(|id| id.to_string())
                .collect(),
        );
        let query_ref = Some(query.to_string());
        let base_ref = base.map(|base| base.to_string());
        let mut pages = Vec::new();
        for entry in comparison.diff_graph {
            if let Some(name) = page_name(&entry) {
                // The query side comes first: the graph is drawn as of the query.
                let sources = [
                    (entry.target_block_group.as_ref(), &query_ref),
                    (entry.source_block_group.as_ref(), &base_ref),
                ]
                .into_iter()
                .filter_map(|(block_group, history_ref)| {
                    block_group.map(|block_group| DiffAnnotationSource {
                        block_group: block_group.clone(),
                        history_ref: history_ref.clone(),
                    })
                })
                .collect::<Vec<_>>();
                pages.extend(Self::diff_pages(
                    &mut database,
                    &DiffPagesRequest {
                        name: &name,
                        graph: &entry.graph,
                        legend: &DiffLegend::changes(),
                        sources: &sources,
                    },
                )?);
            }
        }
        Self::from_diff_pages(pages)
    }

    /// Compare matching graphs on the database's current branch, relative to the base sample.
    pub fn sample_diff(
        database: GraphDatabase,
        collection: &str,
        name: &str,
        query: &str,
        base: &str,
    ) -> Result<Self, GraphSessionError> {
        Self::sample_diff_at_revision(database, collection, name, query, base, None)
    }

    /// Compare matching graphs at an optional historical graph revision.
    pub fn sample_diff_at_revision(
        mut database: GraphDatabase,
        collection: &str,
        name: &str,
        query: &str,
        base: &str,
        history_ref: Option<&str>,
    ) -> Result<Self, GraphSessionError> {
        if let Some(history_ref) = history_ref {
            database.set_sequence_revisions(vec![history_ref.to_string()]);
        }
        let comparison = {
            let connection = database.connection().map_err(operation_error)?;
            build_sample_diff(&connection, collection, name, query, base, history_ref)
                .map_err(operation_error)?
        };
        let sources =
            [comparison.query_block_group, comparison.base_block_group].map(|block_group| {
                DiffAnnotationSource {
                    block_group,
                    history_ref: history_ref.map(str::to_string),
                }
            });
        Self::from_diff_pages(Self::diff_pages(
            &mut database,
            &DiffPagesRequest {
                name,
                graph: &comparison.graph,
                legend: &DiffLegend::between(query, base),
                sources: &sources,
            },
        )?)
    }

    /// Give disconnected change regions separate pages so each has a reachable anchor. Every
    /// page shows the annotation groups of both sides.
    fn diff_pages(
        database: &mut GraphDatabase,
        request: &DiffPagesRequest<'_>,
    ) -> Result<Vec<Page>, GraphSessionError> {
        let groups = {
            let connection = database.connection().map_err(operation_error)?;
            DiffAnnotationGroups::load(&connection, request.sources)
        };
        split_connected_components(request.graph)
            .iter()
            .map(|graph| {
                let component = build_diff_graph_component(graph, request.name.to_owned());
                let legend = request.legend.line(component.has_modified_marks());
                let mut controller = GenGraphController::for_diff(database.clone(), component);
                controller.set_diff_annotation_groups(groups.clone());
                let page = GraphPage::open(
                    request.name.to_owned(),
                    controller,
                    PageSource::Diff {
                        legend,
                        file_source: request.sources.first().cloned(),
                    },
                )?;
                Ok(Page::Loaded(Box::new(page)))
            })
            .collect()
    }

    fn from_diff_pages(pages: Vec<Page>) -> Result<Self, GraphSessionError> {
        if pages.is_empty() {
            return Err(GraphSessionError::invalid(
                "No graph differences to display",
            ));
        }
        Ok(Self {
            pages,
            current_index: 0,
            cursor_hidden: false,
        })
    }
}

/// What [`GraphSession::diff_pages`] draws: one named graph's changes, the key to them, and
/// the sides whose annotation groups it shows, the drawn side first.
struct DiffPagesRequest<'a> {
    name: &'a str,
    graph: &'a DiffGenGraph,
    legend: &'a DiffLegend,
    sources: &'a [DiffAnnotationSource],
}
