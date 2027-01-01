//! Select a fragment once, then either store it with terminal links or
//! reconnect those links at a splice site. Both operations project the same
//! routes, current path, node identities and annotation slices.

use std::collections::{HashMap, HashSet};

use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, RESOLVED_JUNCTION_CHROMOSOME_INDEX, Strand, is_terminal,
};
use gen_graph::{GenGraph, GraphNode};
use gen_models::{
    block_group::BlockGroup,
    block_group_edge::{AugmentedEdge, BlockGroupEdge, BlockGroupEdgeData},
    db::{DbContext, GraphConnection},
    edge::{Edge, EdgeData},
    node::Node,
    path::Path,
};
use pyo3::{
    Bound, PyAny, PyResult,
    exceptions::{PyRuntimeError, PyValueError},
    types::PyAnyMethods as _,
};

use super::{
    Anchor, EditSpan, Port, SpanKind, TargetInterval, current_path, describe_anchors, span_blocks,
};
use crate::python_api::{
    annotation_transfer::{AnnotationTarget, graph_annotations, project_annotations},
    block_group::PySequenceGraph,
    graph_read::current_graph,
    position::{Position, positions_of},
};

fn runtime_error(error: impl core::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(error.to_string())
}

const START: Port = Port {
    node_id: PATH_START_NODE_ID,
    coordinate: 0,
};
const END: Port = Port {
    node_id: PATH_END_NODE_ID,
    coordinate: 0,
};

/// Keep the interval in memory so splicing it never creates a sample or a second operation.
pub(super) struct Fragment<'a> {
    source: &'a PySequenceGraph,
    selection: Option<Selection>,
    pub(super) blocks: Vec<GraphNode>,
    kind: SpanKind,
    node_ids: Option<HashMap<HashId, HashId>>,
}

struct Selection {
    span: EditSpan,
    edge_ids: HashSet<HashId>,
}

impl Selection {
    fn new(
        graph: &GenGraph,
        interval: &TargetInterval,
        kind: SpanKind,
    ) -> PyResult<(Self, Vec<GraphNode>)> {
        let (span, blocks) = span_blocks(graph, interval, kind)?;
        if span.is_reverse {
            return Err(PyValueError::new_err("fragment requires forward positions"));
        }
        let mut edge_ids = HashSet::new();
        for block in &blocks {
            for (_, target, edges) in graph.edges(*block) {
                if blocks.contains(&target) {
                    edge_ids.extend(edges.iter().map(|edge| edge.edge_id));
                }
            }
        }
        let blocks = blocks
            .into_iter()
            .map(|block| GraphNode {
                sequence_start: span
                    .starts
                    .iter()
                    .find(|anchor| anchor.block == block)
                    .map_or(block.sequence_start, |start| start.coordinate),
                sequence_end: span
                    .ends
                    .iter()
                    .find(|anchor| anchor.block == block)
                    .map_or(block.sequence_end, |end| end.coordinate),
                ..block
            })
            .collect();
        Ok((Self { span, edge_ids }, blocks))
    }
}

impl<'a> Fragment<'a> {
    pub(super) fn new(
        context: &DbContext,
        source: &'a PySequenceGraph,
        interval: Option<&TargetInterval>,
        kind: SpanKind,
    ) -> PyResult<Self> {
        let mut graph = current_graph(context, &source.id)?;
        let (selection, blocks) = if let Some(interval) = interval {
            let closures = BlockGroup::open_circular_graph(&mut graph);
            let (mut selection, blocks) = Selection::new(&graph, interval, kind)?;
            // Splicing a complete circle keeps its internal return route.
            // A clipped span or a standalone subgraph stays open at the cut.
            if kind == SpanKind::Enclosed {
                for (end, start, edge_id) in closures {
                    if selection.span.ends.contains(&Anchor::end_of(end))
                        && selection.span.starts.contains(&Anchor::start_of(start))
                    {
                        selection.edge_ids.insert(edge_id);
                    }
                }
            }
            (Some(selection), blocks)
        } else {
            (None, graph.nodes().collect())
        };
        Ok(Self {
            source,
            selection,
            blocks,
            kind,
            node_ids: None,
        })
    }

    pub(super) fn relabel_nodes(&mut self) {
        self.node_ids = Some(HashMap::new());
    }

    // All slices of one backing node share one new id, including edges
    // used only by the reference path. Sentinels belong to every graph.
    fn map_edge(&mut self, mut data: EdgeData) -> EdgeData {
        if let Some(ids) = &mut self.node_ids {
            for id in [&mut data.source_node_id, &mut data.target_node_id] {
                if !is_terminal(*id) {
                    *id = *ids.entry(*id).or_insert_with(HashId::uuid7);
                }
            }
        }
        data
    }

    pub(super) fn rows(&mut self, conn: &GraphConnection) -> Vec<AugmentedEdge> {
        let mut rows = self.source_rows(conn);
        if self.node_ids.is_some() {
            // A fresh copy cannot meet an existing seam. Skip historical
            // rows so past edits do not create unused nodes in the copy.
            rows.retain(|row| row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);
            for row in &mut rows {
                row.edge = Edge::from(self.map_edge(EdgeData::from(&row.edge)));
            }
        }
        rows
    }

    /// Snapshot features before rewiring the destination, which may itself be the source.
    pub(super) fn save_copies(
        &self,
        context: &DbContext,
        destination: &PySequenceGraph,
    ) -> PyResult<()> {
        let conn = context.graph().conn();
        if let Some(ids) = &self.node_ids {
            let mut nodes = Node::select(conn)
                .query_by_ids(ids.keys().copied())
                .map_err(runtime_error)?;
            if nodes.len() != ids.len() {
                return Err(PyValueError::new_err("fragment has missing nodes"));
            }
            for node in &mut nodes {
                node.id = ids[&node.id];
            }
            Node::bulk_create(conn, &nodes).map_err(runtime_error)?;
        }
        copy_annotations(context, destination, self)
    }

    /// Bound each selected arm with a terminal link. An open boundary
    /// already has the source graph's terminal links among its selected edges.
    fn source_rows(&self, conn: &GraphConnection) -> Vec<AugmentedEdge> {
        let Some(selection) = &self.selection else {
            return BlockGroupEdge::edges_for_block_group(conn, &self.source.id, None);
        };
        // Resolved junction markers suppress implicit links, so the projected
        // graph has no edge for them. Carry them through internal cuts too.
        let starts = self
            .blocks
            .iter()
            .map(|&block| Anchor::start_of(block).port())
            .collect::<HashSet<_>>();
        let markers = self
            .blocks
            .iter()
            .map(|&block| Anchor::end_of(block).port())
            .filter(|port| starts.contains(port))
            .map(|port| port.edge_to(port).id_hash());
        let ids = selection
            .edge_ids
            .iter()
            .copied()
            .chain(markers)
            .collect::<Vec<_>>();
        let mut rows =
            BlockGroupEdge::specific_edges_for_block_group(conn, &self.source.id, &ids, None);
        rows.retain(|row| {
            row.chromosome_index == RESOLVED_JUNCTION_CHROMOSOME_INDEX
                || selection.edge_ids.contains(&row.edge.id)
        });
        let starts = selection
            .span
            .starts
            .iter()
            .filter(|anchor| anchor.port() != START)
            .map(|anchor| START.edge_to(anchor.port()));
        let ends = selection
            .span
            .ends
            .iter()
            .filter(|anchor| anchor.port() != END)
            .map(|anchor| anchor.port().edge_to(END));
        rows.extend(starts.chain(ends).map(|edge| AugmentedEdge {
            edge: Edge::from(edge),
            chromosome_index: INDETERMINATE_CHROMOSOME_INDEX,
            phased: 0,
            created_on: 0,
        }));
        rows
    }

    /// A source path missing either boundary gives a pathless fragment.
    /// Open ends keep the original terminal edges, including any routing blocks.
    pub(super) fn reference(
        &mut self,
        conn: &GraphConnection,
    ) -> PyResult<Option<(String, Vec<EdgeData>)>> {
        let Some(path) = current_path(conn, &self.source.id)? else {
            return Ok(None);
        };
        let route = Path::edges_for_path(conn, &path.id, None);
        if route.is_empty() {
            return Ok(None);
        }
        let mut clipped = Vec::new();
        if let Some(selection) = &self.selection {
            let (Some((first, start)), Some((last, end))) = (
                reference_flank(&route, &selection.span.starts, false)?,
                reference_flank(&route, &selection.span.ends, true)?,
            ) else {
                return Ok(None);
            };
            let Some(internal) = route.get(first..last) else {
                return Ok(None);
            };
            if start != START {
                clipped.push(self.map_edge(START.edge_to(start)));
            }
            clipped.extend(
                internal
                    .iter()
                    .map(|edge| self.map_edge(EdgeData::from(edge))),
            );
            if end != END {
                clipped.push(self.map_edge(end.edge_to(END)));
            }
        } else {
            clipped.extend(route.iter().map(|edge| self.map_edge(EdgeData::from(edge))));
        }
        Ok(Some((path.name, clipped)))
    }
}

/// Persist the selected routes in a fresh block group within the caller's operation.
pub(crate) fn derive_fragment(
    context: &DbContext,
    source: &PySequenceGraph,
    destination: &PySequenceGraph,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    relabel_nodes: bool,
) -> PyResult<()> {
    let boundary = |value: &Bound<'_, PyAny>, node_id| {
        if value.is_none() {
            Ok(vec![Position {
                node_id,
                coordinate: 0,
                strand: Strand::Forward,
            }])
        } else {
            positions_of(value)
        }
    };
    let interval = TargetInterval {
        starts: boundary(start, PATH_START_NODE_ID)?,
        ends: boundary(end, PATH_END_NODE_ID)?,
    };
    let mut fragment = Fragment::new(context, source, Some(&interval), SpanKind::Subgraph)?;
    if relabel_nodes {
        fragment.relabel_nodes();
    }
    let conn = context.graph().conn();
    let mut additions = fragment
        .rows(conn)
        .into_iter()
        .filter(|row| row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
        .map(|row| (EdgeData::from(&row.edge), row.chromosome_index, row.phased))
        .collect::<Vec<_>>();
    let path = fragment
        .reference(conn)?
        .map(|(name, route)| (name, record_route(&mut additions, route)));
    fragment.save_copies(context, destination)?;
    let edges = additions
        .iter()
        .map(|(edge, _, _)| *edge)
        .collect::<Vec<_>>();
    let ids = Edge::bulk_create(conn, &edges);
    let memberships = ids
        .into_iter()
        .zip(additions)
        .map(
            |(edge_id, (_, chromosome_index, phased))| BlockGroupEdgeData {
                block_group_id: destination.id,
                edge_id,
                chromosome_index,
                phased,
            },
        )
        .collect::<Vec<_>>();
    BlockGroupEdge::bulk_create(conn, &memberships);
    if let Some((name, ids)) = path {
        Path::create(conn, &name, &destination.id, &ids).map_err(runtime_error)?;
    }
    Ok(())
}

/// Keep path-only connections available without opening extra graph routes.
pub(super) fn record_route(
    additions: &mut Vec<(EdgeData, i64, i64)>,
    route: impl IntoIterator<Item = EdgeData>,
) -> Vec<HashId> {
    let mut live = additions
        .iter()
        .map(|(edge, _, _)| *edge)
        .collect::<HashSet<_>>();
    route
        .into_iter()
        .map(|edge| {
            if live.insert(edge) {
                additions.push((edge, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, 0));
            }
            edge.id_hash()
        })
        .collect()
}

/// Find the selected arm traversed by the current path. Index i denotes the
/// stretch entered by edge i-1 and exited by edge i, including both sentinels.
pub(super) fn reference_flank(
    edges: &[Edge],
    anchors: &[Anchor],
    after: bool,
) -> PyResult<Option<(usize, Port)>> {
    let mut found = None;
    for index in 0..=edges.len() {
        let start = index
            .checked_sub(1)
            .map_or_else(|| Port::source(&edges[0]), |i| Port::target(&edges[i]));
        let end = edges.get(index).map_or(start, Port::source);
        for anchor in anchors {
            let port = anchor.port();
            if port.node_id != start.node_id {
                continue;
            }
            let coordinate = port.coordinate - i64::from(after);
            if !is_terminal(port.node_id)
                && !(start.coordinate..end.coordinate).contains(&coordinate)
            {
                continue;
            }
            if found
                .replace((index, port))
                .is_some_and(|previous| previous != (index, port))
            {
                return Err(PyValueError::new_err(
                    "multiple boundaries on the current path require separate edits",
                ));
            }
        }
    }
    Ok(found)
}

/// Clip stored features to the source slices before mapping them to the destination.
fn copy_annotations(
    context: &DbContext,
    destination: &PySequenceGraph,
    insert: &Fragment<'_>,
) -> PyResult<()> {
    let conn = context.graph().conn();
    let mut features = graph_annotations(conn, insert.source)?;
    if features.is_empty() {
        return Ok(());
    }
    // A sibling already sees inherited accessions on shared nodes. New
    // node identities need their own accessions even in the same graph.
    if insert.node_ids.is_none() {
        let inherited = graph_annotations(conn, destination)?
            .into_iter()
            .map(|annotation| annotation.id)
            .collect::<HashSet<_>>();
        features.retain(|feature| !inherited.contains(&feature.id));
        if features.is_empty() {
            return Ok(());
        }
    }
    let origin = if let Some(copy) = insert.node_ids.as_ref().and_then(|ids| ids.values().min()) {
        copy.to_string()
    } else if let Some(selection) = &insert.selection {
        let span = &selection.span;
        format!(
            "{}:{}-{}",
            insert.source.id,
            describe_anchors(&span.starts),
            describe_anchors(&span.ends)
        )
    } else {
        insert.source.id.to_string()
    };
    project_annotations(
        conn,
        &AnnotationTarget {
            block_group_id: &destination.id,
            sample_name: &destination.sample_name,
            origin: &origin,
            node_ids: insert.node_ids.as_ref(),
        },
        &insert.blocks,
        features,
        insert.kind == SpanKind::Subgraph,
    )
}
