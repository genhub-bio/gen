//! Change direct connections without introducing an allele or rewriting a path.

use std::collections::{BTreeSet, HashSet};

use gen_core::{
    INDETERMINATE_CHROMOSOME_INDEX, NO_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, RESOLVED_JUNCTION_CHROMOSOME_INDEX, is_terminal,
};
use gen_models::{
    block_group::BlockGroup,
    block_group_edge::{AugmentedEdge, BlockGroupEdge},
    db::DbContext,
    edge::EdgeData,
    errors::OperationError,
};
use pyo3::{PyResult, exceptions::PyValueError, pymethods};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{
    Anchor, EditPlan, Port, Position, PySequenceGraph, TargetSite, block_group_err_to_pyerr,
    blocks_past_routing, describe_site, edit_error, edit_ports, edit_summary, is_route, junctions,
    locate_site, run_context_operation_write, write_edges,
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
    /// the current path. Use `connect` for individual pairs. Adding a connection
    /// alone does not mark the graph as circular.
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
    /// >>> construct.current_path.sequence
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

pub(crate) enum ConnectionEdit {
    Connect,
    Disconnect,
}

impl ConnectionEdit {
    pub(crate) fn apply(
        self,
        destination: &PySequenceGraph,
        after: &[Position],
        before: &[Position],
    ) -> PyResult<()> {
        let method = match self {
            Self::Connect => "connect",
            Self::Disconnect => "disconnect",
        };
        let context = destination.require_context(method)?;
        run_context_operation_write(
            context,
            |context| {
                let conn = context.graph().conn();
                let id = &destination.id;
                let mut existing = BlockGroupEdge::edges_for_block_group(conn, id, None);
                // Keep detached blocks addressable so a saved position can reconnect them.
                let live = existing
                    .iter()
                    .filter(|row| row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
                    .cloned()
                    .collect::<Vec<_>>();
                let graph = BlockGroup::get_graph_from_edges(conn, context.workspace(), id, &live)
                    .map_err(block_group_err_to_pyerr)?;
                let site = locate_site(&graph, &TargetSite::Between { after, before })?;
                let lefts = site.after.expect("should have both connection endpoints");
                let rights = site.before.expect("should have both connection endpoints");
                let ports = edit_ports(&graph, &lefts, &rights)?;
                if junctions::resolve_ports(conn, id, &graph, &existing, ports, false)? {
                    existing = BlockGroupEdge::edges_for_block_group(conn, id, None);
                }

                let (plan, additions) = self.plan(&lefts, &rights, &existing);
                if !write_edges(conn, id, &plan, None, &existing, additions)? {
                    return Err(edit_error(OperationError::NoChanges));
                }
                let summary = edit_summary(None, || {
                    format!(
                        "{}: {method} {} in sample '{}'",
                        destination.name,
                        describe_site(&lefts, &rights),
                        destination.sample_name
                    )
                });
                Ok(((), summary))
            },
            edit_error,
        )
    }

    fn plan(
        &self,
        lefts: &[Anchor],
        rights: &[Anchor],
        existing: &[AugmentedEdge],
    ) -> (EditPlan, Vec<(EdgeData, i64, i64)>) {
        let mut plan = EditPlan::new(
            [],
            [],
            BTreeSet::new(),
            HashSet::new(),
            matches!(self, Self::Connect),
        );
        let mut additions = Vec::new();
        match self {
            Self::Connect => {
                let routes = existing
                    .iter()
                    .filter(|row| is_route(row))
                    .map(|row| row.edge.id)
                    .collect::<HashSet<_>>();
                for left in lefts {
                    for right in rights {
                        let edge = left.port().edge_to(right.port());
                        if left == right || routes.contains(&edge.id_hash()) {
                            continue;
                        }
                        additions.push((edge, INDETERMINATE_CHROMOSOME_INDEX, 0));
                        for anchor in [left, right] {
                            if anchor.coordinate > anchor.block.sequence_start
                                && anchor.coordinate < anchor.block.sequence_end
                            {
                                plan.split_ports.insert(anchor.port());
                            }
                        }
                    }
                }
            }
            Self::Disconnect => {
                // Consecutive bases inside one block share an anchor and have no stored edge.
                plan.split_ports.extend(
                    lefts
                        .iter()
                        .filter(|left| rights.binary_search(left).is_ok())
                        .map(Anchor::port),
                );
                // Scan stored routes once, even when most of the selected pairs are absent.
                let sources = lefts.iter().map(Anchor::port).collect::<HashSet<_>>();
                let targets = rights.iter().map(Anchor::port).collect::<HashSet<_>>();
                for row in existing {
                    if is_route(row)
                        && sources.contains(&Port::source(&row.edge))
                        && targets.contains(&Port::target(&row.edge))
                    {
                        plan.retired_edges.insert(row.edge.id);
                    }
                }
            }
        }
        // A retired (-2) edge alone is excluded from graph construction. Keep the
        // cut visible, and keep new shortcuts from combining through a junction.
        for &port in &plan.split_ports {
            additions.push((port.edge_to(port), RESOLVED_JUNCTION_CHROMOSOME_INDEX, 0));
        }
        (plan, additions)
    }
}
