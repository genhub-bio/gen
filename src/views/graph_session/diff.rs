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
        let mut pages = Vec::new();
        for entry in comparison.diff_graph {
            if let Some(name) = page_name(&entry) {
                pages.extend(Self::diff_pages(
                    &database,
                    &name,
                    &entry.graph,
                    &DiffLegend::changes(),
                )?);
            }
        }
        Self::from_diff_pages(pages)
    }

    /// Compare matching graphs on the database's current branch, relative to the base sample.
    pub fn sample_diff(
        mut database: GraphDatabase,
        collection: &str,
        name: &str,
        query: &str,
        base: &str,
    ) -> Result<Self, GraphSessionError> {
        let comparison = {
            let connection = database.connection().map_err(operation_error)?;
            build_sample_diff(&connection, collection, name, query, base, None)
                .map_err(operation_error)?
        };
        Self::from_diff_pages(Self::diff_pages(
            &database,
            name,
            &comparison.graph,
            &DiffLegend::between(query, base),
        )?)
    }

    /// Give disconnected change regions separate pages so each has a reachable anchor.
    fn diff_pages(
        database: &GraphDatabase,
        name: &str,
        graph: &DiffGenGraph,
        legend: &DiffLegend,
    ) -> Result<Vec<Page>, GraphSessionError> {
        split_connected_components(graph)
            .iter()
            .map(|graph| {
                let component = build_diff_graph_component(graph, name.to_owned());
                let legend = legend.line(component.has_modified_marks());
                let controller = GenGraphController::for_diff(database.clone(), component);
                let page = GraphPage::open(name.to_owned(), controller, PageSource::Diff(legend))?;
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
