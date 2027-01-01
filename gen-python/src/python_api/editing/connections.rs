//! Change direct connections without introducing an allele or rewriting a path.

use std::collections::{BTreeSet, HashSet};

use gen_core::{NO_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID, is_terminal};
use gen_models::{db::DbContext, errors::OperationError};
use pyo3::{PyResult, exceptions::PyValueError, pymethods};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{
    Anchor, EditPlan, PySequenceGraph, block_group_err_to_pyerr, blocks_past_routing, edit_error,
    edit_summary, run_context_operation_write, write_edges,
};
use crate::python_api::graph_read::current_graph_with_edges;

impl PySequenceGraph {
    /// Close the live routes inside the caller's import or edit transaction.
    pub(crate) fn close_circle(&self, context: &DbContext) -> PyResult<()> {
        let conn = context.graph().conn();
        let (graph, existing) = current_graph_with_edges(conn, context.workspace(), &self.id)
            .map_err(block_group_err_to_pyerr)?;
        let missing_route =
            || PyValueError::new_err("circularize requires a nonempty route from source to sink");
        let source = Self::sentinel(&graph, PATH_START_NODE_ID).map_err(|_| missing_route())?;
        let sink = Self::sentinel(&graph, PATH_END_NODE_ID).map_err(|_| missing_route())?;
        let starts = blocks_past_routing(&graph, source, true)?;
        let ends = blocks_past_routing(&graph, sink, false)?;
        let mut additions = Vec::new();
        for end in ends.iter().filter(|block| !is_terminal(block.node_id)) {
            for start in starts.iter().filter(|block| !is_terminal(block.node_id)) {
                let edge = Anchor::end_of(*end)
                    .port()
                    .edge_to(Anchor::start_of(*start).port());
                additions.push((edge, NO_CHROMOSOME_INDEX, 0));
            }
        }
        if additions.is_empty() {
            return Err(missing_route());
        }

        // The viewer recognizes a circle by this marker. Keep both sentinel
        // attachments so saved paths still read once from the original start.
        let marker = Anchor::end_of(sink)
            .port()
            .edge_to(Anchor::start_of(source).port());
        additions.push((marker, NO_CHROMOSOME_INDEX, 0));
        let plan = EditPlan::new([], [], BTreeSet::new(), HashSet::new(), true);
        if !write_edges(conn, &self.id, &plan, None, &existing, additions)? {
            return Err(edit_error(OperationError::NoChanges));
        }
        Ok(())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    /// Make this graph circular in place, keeping the current path and its coordinates.
    ///
    /// Call this after `Repository.stitch` or `splice` to close a linear assembly.
    /// Every last base connects to every first base, including branches outside
    /// the current path.
    ///
    /// Stepping forward from the last base can now reach both the first base and
    /// the sink. Indexing and default FASTA export still read the current path
    /// once, starting at its original first base. Returns ``None``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the graph is already fully closed, has no nonempty route or has
    ///     a reverse-strand boundary. No operation is recorded in these cases.
    ///
    /// Examples
    /// --------
    /// >>> left = repo.import_sequence("AA", name="left")
    /// >>> right = repo.import_sequence("CC", name="right")
    /// >>> construct = repo.stitch([left, right], "assembly", "construct")
    /// >>> construct.circularize()
    /// >>> construct[0] in (construct[-1] + 1)
    /// True
    /// >>> construct[:].sequence
    /// 'AACC'
    fn circularize(&self) -> PyResult<()> {
        run_context_operation_write(
            self.require_context("circularize")?,
            |context| {
                self.close_circle(context)?;
                let summary = edit_summary(None, || {
                    format!(
                        "{}: circularize in sample '{}'",
                        self.name, self.sample_name
                    )
                });
                Ok(((), summary))
            },
            edit_error,
        )
    }
}
