//! Plan each edit against the live graph and record it as one operation.
//!
//! A shared port connects all incoming and outgoing routes through a zero-width junction.
//! Before changing one connection, materialize the pairs at that junction and mark the port
//! resolved. Leave cuts inside a block unmarked so adjacent edits on separate branches can merge.
//!
//! Insertions share one node across the selected pairs, which can recombine parallel routes.
//! Replacements and deletions enclose a span with inclusive endpoints. Splices select the
//! donor the same way and use exclusive flanks on the destination.
//!
//! A stacked edit keeps the old connections and uses an index exempt from pruning.
//! Direct connection edits leave the current path intact even when retiring one of its edges.
//! Other edits update the current path if it crosses a replaced connection.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, RESOLVED_JUNCTION_CHROMOSOME_INDEX, Sha256Hash, Strand,
    is_terminal,
};
use gen_graph::{GenGraph, GraphNode, GraphNodeSlice};
use gen_models::{
    block_group::BlockGroup,
    block_group_edge::{AugmentedEdge, BlockGroupEdge, BlockGroupEdgeData},
    db::{DbContext, GraphConnection},
    edge::{Edge, EdgeData},
    errors::OperationError,
    locus::GraphLocus,
    node::Node,
    operations::{OperationInfo, OperationSummary},
    path::Path,
    sequence::{Sequence, reverse_complement},
};
use petgraph::{
    Direction::{self, Incoming, Outgoing},
    algo::kosaraju_scc,
};
use pyo3::{
    Bound, PyErr, PyResult,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    types::{PyTuple, PyTupleMethods as _},
};

use super::{
    block_group::PySequenceGraph,
    graph_read::{current_graph, current_path},
    position::{
        Position, adjacent_blocks, blocks_past_routing, canonical, is_routing_block, positions_of,
        require_blocks, step,
    },
    repository::run_context_operation_write,
    utils::block_group_err_to_pyerr,
};

mod connections;
mod fragment;
pub(crate) mod junctions;
mod path;
mod splice;
pub(crate) use connections::ConnectionEdit;
use fragment::Fragment;
pub(crate) use fragment::derive_fragment;
pub(crate) use path::set_path;
pub(crate) use splice::splice_graph;

/// The chromosome indexes an edge is recorded under. Edits never write phases.
type Rows = BTreeSet<i64>;

/// One end of a stored edge: a node coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Port {
    node_id: HashId,
    coordinate: i64,
}

impl Port {
    fn source(edge: &Edge) -> Self {
        Self {
            node_id: edge.source_node_id,
            coordinate: edge.source_coordinate,
        }
    }

    fn target(edge: &Edge) -> Self {
        Self {
            node_id: edge.target_node_id,
            coordinate: edge.target_coordinate,
        }
    }

    /// The zero-width block graph construction makes where routes share this port.
    const fn junction(self) -> GraphNode {
        GraphNode {
            node_id: self.node_id,
            sequence_start: self.coordinate,
            sequence_end: self.coordinate,
        }
    }

    /// The forward edge joining this port to `target`.
    const fn edge_to(self, target: Port) -> EdgeData {
        EdgeData {
            source_node_id: self.node_id,
            source_coordinate: self.coordinate,
            source_strand: Strand::Forward,
            target_node_id: target.node_id,
            target_coordinate: target.coordinate,
            target_strand: Strand::Forward,
        }
    }
}

/// One end of an edit's new edges: a node coordinate, and the block of the destination graph that
/// coordinate falls in or bounds, which may be a zero-width routing block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Anchor {
    block: GraphNode,
    coordinate: i64,
}

impl Anchor {
    const fn end_of(block: GraphNode) -> Self {
        Self {
            block,
            coordinate: block.sequence_end,
        }
    }

    const fn start_of(block: GraphNode) -> Self {
        Self {
            block,
            coordinate: block.sequence_start,
        }
    }

    const fn port(&self) -> Port {
        Port {
            node_id: self.block.node_id,
            coordinate: self.coordinate,
        }
    }

    fn describe(&self) -> String {
        format!("{}:{}", self.block.node_id, self.coordinate)
    }
}

/// Where an insertion lands, for its operation summary: one point when its left and right anchors
/// name the same node coordinates, as between two positions of one node, else both sides.
fn describe_site(lefts: &[Anchor], rights: &[Anchor]) -> String {
    let (left, right) = (describe_anchors(lefts), describe_anchors(rights));
    if left == right {
        left
    } else {
        format!("{left} -> {right}")
    }
}

/// A sequence for an operation summary, shortened when long.
fn describe_sequence(sequence: &str) -> String {
    const SHOWN: usize = 20;
    let length = sequence.chars().count();
    if length <= SHOWN {
        sequence.to_string()
    } else {
        let shown = sequence.chars().take(SHOWN).collect::<String>();
        format!("{shown}... ({length} long)")
    }
}

fn describe_anchors(anchors: &[Anchor]) -> String {
    anchors
        .iter()
        .map(Anchor::describe)
        .collect::<Vec<_>>()
        .join(",")
}

/// Positions bounding an edit in reading order.
#[derive(Clone, Copy)]
pub(crate) enum TargetSite<'a> {
    Before(&'a [Position]),
    After(&'a [Position]),
    Between {
        after: &'a [Position],
        before: &'a [Position],
    },
}

impl<'a> TargetSite<'a> {
    pub(crate) fn new(
        after: Option<&'a [Position]>,
        before: Option<&'a [Position]>,
        operation: &str,
    ) -> PyResult<Self> {
        match (after, before) {
            (Some(after), Some(before)) => Ok(Self::Between { after, before }),
            (Some(after), None) => Ok(Self::After(after)),
            (None, Some(before)) => Ok(Self::Before(before)),
            (None, None) => Err(PyTypeError::new_err(format!(
                "{operation}() needs a position: pass after= or before=",
            ))),
        }
    }
}

/// Inclusive endpoints in reading order. Either boundary can span several routes.
pub(crate) struct TargetInterval {
    pub(crate) starts: Vec<Position>,
    pub(crate) ends: Vec<Position>,
}

impl TargetInterval {
    pub(crate) fn from_tuple(span: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if span.len() != 2 {
            return Err(PyTypeError::new_err(
                "span must be a tuple of two positions",
            ));
        }
        Ok(Self {
            starts: positions_of(&span.get_item(0)?)?,
            ends: positions_of(&span.get_item(1)?)?,
        })
    }

    /// Step on the receiving graph even when the caller supplied coordinates
    /// saved on a different sample. A fork contributes every distinct base.
    pub(crate) fn between(
        graph: &GenGraph,
        after: &[Position],
        before: &[Position],
    ) -> PyResult<Option<Self>> {
        let reverse = reads_reverse(after)?;
        if reads_reverse(before)? != reverse {
            return Err(PyValueError::new_err("edit positions mix strands"));
        }
        let left = anchors(graph, after, !reverse)?;
        let right = anchors(graph, before, reverse)?;
        let interval = Self {
            starts: inward_positions(graph, after, true, &right, &left, reverse)?,
            ends: inward_positions(graph, before, false, &left, &right, !reverse)?,
        };
        // An adjacent pair denotes an insertion. The insertion planner checks
        // every named position has a match, including sparse junctions.
        if before.iter().any(|point| interval.starts.contains(point)) {
            return Ok(None);
        }
        Ok(Some(interval))
    }
}

/// At a fork, keep only the neighbors reachable from the opposite flank.
/// Each named position must contribute at least one base.
fn inward_positions(
    graph: &GenGraph,
    boundary: &[Position],
    forward: bool,
    opposite: &[Anchor],
    stops: &[Anchor],
    walk_from_opposite: bool,
) -> PyResult<Vec<Position>> {
    let mut groups = boundary
        .iter()
        .map(|point| step(graph, point, forward))
        .collect::<PyResult<Vec<_>>>()?;
    if groups.len() > 1 || groups.iter().any(|neighbors| neighbors.len() > 1) {
        let reachable = enclosed_blocks(graph, opposite, stops, walk_from_opposite)?;
        for neighbors in &mut groups {
            neighbors.retain(|point| {
                point
                    .block(graph)
                    .is_some_and(|block| reachable.contains(&block))
            });
        }
    }
    if groups.iter().any(Vec::is_empty) {
        return Err(PyValueError::new_err(
            "before must be reachable downstream of after",
        ));
    }
    Ok(canonical(groups.into_iter().flatten().collect()))
}

pub(crate) fn span_between(
    graph: &GenGraph,
    after: &[Position],
    before: &[Position],
) -> PyResult<TargetInterval> {
    let interval = TargetInterval::between(graph, after, before)?
        .ok_or_else(|| PyValueError::new_err("adjacent boundaries have no inclusive span"))?;
    locate_span(graph, &interval)?;
    Ok(interval)
}

/// Only a splice can reuse nodes from another graph.
enum Edit<'a> {
    Insert {
        site: TargetSite<'a>,
        sequence: &'a str,
    },
    Replace {
        interval: TargetInterval,
        sequence: &'a str,
    },
    Delete {
        interval: TargetInterval,
    },
    Splice {
        site: TargetSite<'a>,
        insert: &'a PySequenceGraph,
        interval: Option<&'a TargetInterval>,
    },
}

pub(crate) fn insert_at_positions(
    graph: &PySequenceGraph,
    site: TargetSite<'_>,
    sequence: &str,
    stack: bool,
) -> PyResult<GraphLocus> {
    let method = if stack { "add_insertion" } else { "insert" };
    if sequence.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{method} needs a non-empty sequence"
        )));
    }
    let context = graph.require_context(method)?;
    let locus = Edit::Insert { site, sequence }.apply(context, graph, stack)?;
    Ok(locus.expect("should return the inserted locus"))
}

/// What an edit writes: the anchors its new edges leave from and arrive at, the chromosomes those
/// edges inherit, and the stored connections it supersedes.
struct EditPlan {
    lefts: Vec<Anchor>,
    rights: Vec<Anchor>,
    /// The rows of the edge leaving each left anchor, in the order of `lefts`.
    entry_rows: Vec<Rows>,
    /// The rows of the edge arriving at each right anchor, in the order of `rights`.
    exit_rows: Vec<Rows>,
    /// Stored connections superseded by this edit.
    retired_edges: HashSet<HashId>,
    /// Ports inside a node where the edit splits its sequence, which needs a marker edge to say
    /// whether the sequence stays continuous across the split.
    split_ports: BTreeSet<Port>,
    /// The bases a replacement or deletion selects, which find it on the current path.
    span: Option<EditSpan>,
    stack: bool,
}

impl EditPlan {
    /// Keep each anchor paired with its inherited rows until the ordered anchor
    /// lists are needed for node identity, path updates and graph splicing.
    fn new(
        entries: impl IntoIterator<Item = (Anchor, Rows)>,
        exits: impl IntoIterator<Item = (Anchor, Rows)>,
        split_ports: BTreeSet<Port>,
        retired_edges: HashSet<HashId>,
        stack: bool,
    ) -> Self {
        let (lefts, entry_rows) = entries.into_iter().unzip();
        let (rights, exit_rows) = exits.into_iter().unzip();
        Self {
            lefts,
            rights,
            entry_rows,
            exit_rows,
            split_ports,
            retired_edges,
            span: None,
            stack,
        }
    }

    /// The new edges and what each is recorded under. A stacked edit uses the index pruning never
    /// competes on, so the routes it sits beside stay. Otherwise edges inherit the routes they
    /// replace, and edges arriving from one node on the same index would prune each other, so
    /// those use the index pruning never competes on.
    fn edges(&self, graph: &GenGraph, allele: Option<(HashId, i64)>) -> Vec<(EdgeData, Rows)> {
        let never_pruned = || Rows::from([INDETERMINATE_CHROMOSOME_INDEX]);
        let inherited = |rows: &Rows| {
            if self.stack {
                never_pruned()
            } else if rows.is_empty() {
                Rows::from([0])
            } else {
                rows.clone()
            }
        };
        let Some((node_id, length)) = allele else {
            // Pruning compares the edges leaving one block. A bypass that is alone there keeps
            // the rows of both connections it replaces. At a fork, an index that only the exit
            // carries could belong to a sibling route and prune it, so the bypass keeps just the
            // rows of the entry it replaces. Parallel bypasses must coexist in any case.
            let is_fork = |anchor: &Anchor| {
                *anchor == Anchor::end_of(anchor.block) && graph.neighbors(anchor.block).count() > 1
            };
            let skip_rows = match (&self.entry_rows[..], &self.exit_rows[..]) {
                ([entry], [_]) if is_fork(&self.lefts[0]) => inherited(entry),
                ([entry], [exit]) => inherited(&entry.union(exit).copied().collect()),
                _ => never_pruned(),
            };
            return self
                .lefts
                .iter()
                .flat_map(|left| {
                    self.rights
                        .iter()
                        .map(|right| (left.port().edge_to(right.port()), skip_rows.clone()))
                })
                .collect();
        };
        let start = Port {
            node_id,
            coordinate: 0,
        };
        let end = Port {
            node_id,
            coordinate: length,
        };
        let mut exit_rows = self.exit_rows.iter().map(inherited).collect::<Vec<_>>();
        let mut exits_by_index = BTreeMap::<i64, usize>::new();
        for rows in &exit_rows {
            for index in rows {
                *exits_by_index.entry(*index).or_default() += 1;
            }
        }
        for rows in &mut exit_rows {
            let contested = rows
                .iter()
                .any(|index| *index >= 0 && exits_by_index[index] > 1);
            if contested {
                *rows = never_pruned();
            }
        }
        let entries = self
            .lefts
            .iter()
            .zip(&self.entry_rows)
            .map(|(left, rows)| (left.port().edge_to(start), inherited(rows)));
        let exits = self
            .rights
            .iter()
            .zip(exit_rows)
            .map(|(right, rows)| (end.edge_to(right.port()), rows));
        entries.chain(exits).collect()
    }
}

/// Whether a row stores a route, rather than marking an edge retired or a port resolved.
/// The markers of a port share the edge that keeps the sequence continuous there.
fn is_route(row: &AugmentedEdge) -> bool {
    row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
        && row.chromosome_index != RESOLVED_JUNCTION_CHROMOSOME_INDEX
}

fn row_data(block_group_id: &HashId, row: &AugmentedEdge) -> BlockGroupEdgeData {
    BlockGroupEdgeData {
        block_group_id: *block_group_id,
        edge_id: row.edge.id,
        chromosome_index: row.chromosome_index,
        phased: row.phased,
    }
}

/// Writes an edit's edges, the markers that keep or cut the sequence at its ports, and removes
/// the connections it supersedes, all in one block group.
///
/// Superseded rows are removed rather than outranked, so nothing here depends on when a row was
/// created. Writing a node again, such as after deleting it, first removes the edges inside it
/// that earlier edits made, so the node reads whole again.
///
/// Returns whether the stored rows differ afterwards.
fn write_edges(
    conn: &GraphConnection,
    block_group_id: &HashId,
    plan: &EditPlan,
    allele: Option<(HashId, i64)>,
    existing: &[AugmentedEdge],
    additions: Vec<(EdgeData, i64, i64)>,
) -> PyResult<bool> {
    let new_row = |edge: &EdgeData, chromosome_index: i64| BlockGroupEdgeData {
        block_group_id: *block_group_id,
        edge_id: edge.id_hash(),
        chromosome_index,
        phased: 0,
    };
    let mut doomed = BTreeSet::<BlockGroupEdgeData>::new();
    let mut created = BTreeSet::<BlockGroupEdgeData>::new();
    let mut new_edges = BTreeSet::<EdgeData>::new();

    for (edge, chromosome_index, phased) in additions {
        new_edges.insert(edge);
        created.insert(BlockGroupEdgeData {
            phased,
            ..new_row(&edge, chromosome_index)
        });
    }

    for existing_row in existing {
        let superseded =
            is_route(existing_row) && plan.retired_edges.contains(&existing_row.edge.id);
        let inside_allele = allele.is_some_and(|(node_id, _)| {
            existing_row.edge.source_node_id == node_id
                && existing_row.edge.target_node_id == node_id
        });
        if superseded || inside_allele {
            doomed.insert(row_data(block_group_id, existing_row));
        }
    }

    for port in &plan.split_ports {
        let port = *port;
        let marker = port.edge_to(port);
        let marker_rows = existing
            .iter()
            .filter(|existing_row| {
                existing_row.edge.id == marker.id_hash()
                    && existing_row.chromosome_index != RESOLVED_JUNCTION_CHROMOSOME_INDEX
            })
            .collect::<Vec<_>>();
        let retired = marker_rows.iter().any(|existing_row| {
            existing_row.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
        });
        new_edges.insert(marker);
        if plan.stack {
            if marker_rows.is_empty() {
                created.insert(new_row(&marker, 0));
            }
        } else {
            for existing_row in &marker_rows {
                if existing_row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX {
                    doomed.insert(row_data(block_group_id, existing_row));
                }
            }
            if !retired {
                created.insert(new_row(&marker, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX));
            }
        }
    }

    // Earlier paths still read the edges this edit retires, and a path's edges must stay in its
    // block group, so a retired edge keeps a row on the index that marks it retired.
    let live_after = created
        .iter()
        .filter(|data| data.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
        .map(|data| data.edge_id)
        .collect::<HashSet<_>>();
    let retired_before = existing
        .iter()
        .filter(|existing_row| existing_row.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
        .map(|existing_row| existing_row.edge.id)
        .collect::<HashSet<_>>();
    for data in &doomed {
        let kept = data.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
            || live_after.contains(&data.edge_id)
            || retired_before.contains(&data.edge_id);
        if !kept {
            created.insert(BlockGroupEdgeData {
                chromosome_index: PRESERVE_EDIT_SITE_CHROMOSOME_INDEX,
                phased: 0,
                ..data.clone()
            });
        }
    }

    let stored = existing
        .iter()
        .map(|row| row_data(block_group_id, row))
        .collect::<BTreeSet<_>>();
    let changed = !doomed.is_subset(&created) || !created.is_subset(&stored);
    BlockGroupEdge::bulk_delete(conn, &doomed.into_iter().collect::<Vec<_>>());
    Edge::bulk_create(conn, &new_edges.into_iter().collect::<Vec<_>>());
    BlockGroupEdge::bulk_create(conn, &created.into_iter().collect::<Vec<_>>());
    Ok(changed)
}

/// The chromosome indexes of the routes entering or leaving `block`, looking through routing
/// blocks. Negative indexes do not identify chromosome copies, so they are left out.
fn routed_rows(graph: &GenGraph, block: GraphNode, direction: Direction) -> Rows {
    let mut rows = Rows::new();
    let mut pending = vec![block];
    let mut visited = HashSet::from([block]);
    while let Some(current) = pending.pop() {
        for (source, target, edges) in graph.edges_directed(current, direction) {
            rows.extend(
                edges
                    .iter()
                    .filter(|edge| edge.chromosome_index >= 0)
                    .map(|edge| edge.chromosome_index),
            );
            let neighbor = if direction == Incoming {
                source
            } else {
                target
            };
            if is_routing_block(neighbor) && visited.insert(neighbor) {
                pending.push(neighbor);
            }
        }
    }
    rows
}

/// An insertion uses both ends of each selected connection. Other edits, which cover
/// whatever lies between, keep the left ends of the first cut and the right ends of the second.
fn boundary_plan(
    graph: &GenGraph,
    entry: &[(Anchor, Anchor)],
    exit: Option<&[(Anchor, Anchor)]>,
    stack: bool,
) -> EditPlan {
    let mut split_ports = BTreeSet::new();
    let mut retired_edges = HashSet::new();
    let mut cut = |left: &Anchor, right: &Anchor| {
        // The ends of one block can also be joined to each other, closing a circular sequence.
        // Only equal ports are a cut inside the block.
        if left == right {
            if !is_terminal(left.block.node_id) {
                split_ports.insert(left.port());
            }
            return routed_rows(graph, left.block, Incoming);
        }
        let connections = graph
            .edge_weight(left.block, right.block)
            .map_or(&[][..], Vec::as_slice);
        if !stack {
            retired_edges.extend(connections.iter().map(|edge| edge.edge_id));
        }
        let mut rows = connections
            .iter()
            .map(|edge| edge.chromosome_index)
            .collect::<Rows>();
        if rows.iter().any(|index| *index >= 0) {
            // The marker joining two halves of a node is not recorded per chromosome.
            if left.port() == right.port() {
                return routed_rows(graph, left.block, Incoming);
            }
            // Negative indexes stay only when they are alone, so unrelated routes
            // are not pruned.
            rows.retain(|index| *index >= 0);
        }
        rows
    };
    let mut entries = BTreeMap::<Anchor, Rows>::new();
    let mut exits = BTreeMap::<Anchor, Rows>::new();
    for (left, right) in entry {
        let rows = cut(left, right);
        if exit.is_none() {
            exits.entry(*right).or_default().extend(&rows);
        }
        entries.entry(*left).or_default().extend(rows);
    }
    for (left, right) in exit.unwrap_or_default() {
        exits.entry(*right).or_default().extend(cut(left, right));
    }
    EditPlan::new(entries, exits, split_ports, retired_edges, stack)
}

/// The distinct anchors on one side of `positions`, in node order.
fn anchors(graph: &GenGraph, positions: &[Position], left: bool) -> PyResult<Vec<Anchor>> {
    let blocks = require_blocks(graph, positions)?;
    let anchors = positions
        .iter()
        .zip(blocks)
        .map(|(position, block)| {
            if position.points_outside(left) {
                return Err(PyValueError::new_err(
                    "cannot edit before the graph start or after the graph end",
                ));
            }
            let coordinate = (position.coordinate + i64::from(left)).min(block.sequence_end);
            Ok(Anchor { block, coordinate })
        })
        .collect::<PyResult<BTreeSet<_>>>()?;
    Ok(Vec::from_iter(anchors))
}

/// At an interior base the two ports coincide. At a block boundary the next
/// port can belong to a routing block, which has no user-facing Position.
fn neighbors(graph: &GenGraph, anchor: Anchor, forward: bool) -> PyResult<Vec<Anchor>> {
    let block = anchor.block;
    if (forward && anchor.coordinate < block.sequence_end)
        || (!forward && anchor.coordinate > block.sequence_start)
    {
        return Ok(vec![anchor]);
    }
    let facing = if forward {
        Anchor::start_of
    } else {
        Anchor::end_of
    };
    Ok(adjacent_blocks(graph, block, forward)?
        .into_iter()
        .map(facing)
        .collect())
}

/// Enumerate stored connections in node order, including the ports of routing
/// blocks. Interval edits use the entire flank; insertions select from it.
fn incident_pairs(
    graph: &GenGraph,
    named: &[Anchor],
    forward: bool,
) -> PyResult<Vec<(Anchor, Anchor)>> {
    let mut pairs = Vec::new();
    for &anchor in named {
        for neighbor in neighbors(graph, anchor, forward)? {
            pairs.push(if forward {
                (anchor, neighbor)
            } else {
                (neighbor, anchor)
            });
        }
    }
    if pairs.is_empty() {
        return Err(PyValueError::new_err(
            "insertion needs at least one connection",
        ));
    }
    pairs.sort_unstable();
    Ok(pairs)
}

/// A shared insertion must not lead back into itself. Walk from the selected
/// destinations toward the sources, accounting for cuts within the same block.
fn check_insertion_cycle(
    graph: &GenGraph,
    sources: &[Anchor],
    destinations: &BTreeSet<Anchor>,
    forward: bool,
) -> PyResult<()> {
    let cycle = || {
        PyValueError::new_err(
            "a shared insertion at successive sites would create a cycle. Insert separately at each site",
        )
    };
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    let direction = if forward { Outgoing } else { Incoming };
    let blocks = sources
        .iter()
        .map(|anchor| anchor.block)
        .collect::<HashSet<_>>();
    for target in destinations {
        // Equal coordinates are the two sides of one cut inside a block.
        if sources.iter().any(|source| {
            source.block == target.block
                && if forward {
                    source.coordinate > target.coordinate
                } else {
                    source.coordinate < target.coordinate
                }
        }) {
            return Err(cycle());
        }
        pending.push(target.block);
    }
    while let Some(block) = pending.pop() {
        if seen.insert(block) {
            for next in graph.neighbors_directed(block, direction) {
                if blocks.contains(&next) {
                    return Err(cycle());
                }
                pending.push(next);
            }
        }
    }
    Ok(())
}

/// Select existing pairs to cut. Every named position must participate. Only a
/// one-sided graph splice requires every selected position to connect to the
/// same set of positions on the opposite side of the cut.
fn selected_connections(
    graph: &GenGraph,
    named: &[Anchor],
    forward: bool,
    other: Option<&[Anchor]>,
    splice: bool,
) -> PyResult<Vec<(Anchor, Anchor)>> {
    let mut pairs = incident_pairs(graph, named, forward)?;
    let ends = |(left, right): (Anchor, Anchor)| {
        if forward {
            (left, right)
        } else {
            (right, left)
        }
    };
    if let Some(selected) = other {
        pairs.retain(|&pair| selected.contains(&ends(pair).1));
    }
    let mut reached = BTreeMap::<Anchor, BTreeSet<Anchor>>::new();
    for &pair in &pairs {
        let (source, target) = ends(pair);
        reached.entry(source).or_default().insert(target);
    }
    let destinations = reached.values().flatten().copied().collect::<BTreeSet<_>>();
    if reached.len() != named.len()
        || other.is_some_and(|selected| !destinations.iter().eq(selected))
    {
        return Err(PyValueError::new_err(
            "each position must have an adjacent match on the other side",
        ));
    }
    if reached.values().any(|row| row.len() != destinations.len()) {
        if splice {
            return Err(PyValueError::new_err(
                "attaching a graph on one side requires a complete rectangle of adjacent positions",
            ));
        }
        check_insertion_cycle(graph, named, &destinations, forward)?;
    }
    Ok(pairs)
}

/// Follow each flank up to the opposite boundary. Sharing the insert connects
/// every left to every right, so each pairing must already be reachable.
/// When cutting, any route escaping the interval would lose its connection.
fn check_splice_interval(
    graph: &GenGraph,
    starts: &[Anchor],
    ends: &[Anchor],
    forward: bool,
    stack: bool,
) -> PyResult<()> {
    let boundaries = ends
        .iter()
        .map(|anchor| anchor.block)
        .collect::<HashSet<_>>();
    if boundaries.len() != ends.len() {
        return Err(PyValueError::new_err(
            "multiple graph boundaries on one block",
        ));
    }
    for start in starts {
        let mut pending = vec![start.block];
        let mut seen = HashSet::new();
        let mut reached = 0;
        while let Some(block) = pending.pop() {
            if !seen.insert(block) {
                continue;
            }
            if boundaries.contains(&block) {
                reached += 1;
                continue;
            }
            let neighbors = adjacent_blocks(graph, block, forward)?;
            if !stack && neighbors.is_empty() {
                return Err(PyValueError::new_err(
                    "splice boundaries do not enclose every affected route",
                ));
            }
            pending.extend(neighbors);
        }
        if reached != boundaries.len()
            || ends.iter().any(|end| {
                start.block == end.block
                    && if forward {
                        start.coordinate > end.coordinate
                    } else {
                        start.coordinate < end.coordinate
                    }
            })
        {
            return Err(PyValueError::new_err(
                "before must be reachable downstream of after",
            ));
        }
    }
    Ok(())
}

/// The positions an insertion names, in node order: those it follows and those it precedes.
/// Either side can be left out, which selects every neighbor there.
struct InsertionSite {
    after: Option<Vec<Anchor>>,
    before: Option<Vec<Anchor>>,
    is_reverse: bool,
}

fn locate_site(graph: &GenGraph, site: &TargetSite<'_>) -> PyResult<InsertionSite> {
    let (after, before) = match *site {
        TargetSite::After(after) => (Some(after), None),
        TargetSite::Before(before) => (None, Some(before)),
        TargetSite::Between { after, before } => (Some(after), Some(before)),
    };
    let strands = [after, before]
        .into_iter()
        .flatten()
        .map(reads_reverse)
        .collect::<PyResult<BTreeSet<_>>>()?;
    if strands.len() > 1 {
        return Err(PyValueError::new_err("edit positions mix strands"));
    }
    let is_reverse = strands.contains(&true);
    let (after, before) = if is_reverse {
        (before, after)
    } else {
        (after, before)
    };
    let side = |positions: Option<&[Position]>, left| {
        positions
            .map(|positions| anchors(graph, positions, left))
            .transpose()
    };
    Ok(InsertionSite {
        after: side(after, true)?,
        before: side(before, false)?,
        is_reverse,
    })
}

/// A two-sided splice cuts everything after its left flank and before its right one.
/// Other insertions cut only the connections between the named positions.
fn plan_site(
    graph: &GenGraph,
    site: &InsertionSite,
    splice: bool,
    stack: bool,
) -> PyResult<EditPlan> {
    if splice && let (Some(after), Some(before)) = (&site.after, &site.before) {
        let entry = incident_pairs(graph, after, true)?;
        let exit = incident_pairs(graph, before, false)?;
        let plan = boundary_plan(graph, &entry, Some(&exit), stack);
        check_splice_interval(graph, &plan.lefts, &plan.rights, true, stack)?;
        check_splice_interval(graph, &plan.rights, &plan.lefts, false, stack)?;
        return Ok(plan);
    }
    let pairs = match (&site.after, &site.before) {
        (Some(after), before) => {
            selected_connections(graph, after, true, before.as_deref(), splice)?
        }
        (None, Some(before)) => selected_connections(graph, before, false, None, splice)?,
        (None, None) => unreachable!("an insertion names at least one side"),
    };
    Ok(boundary_plan(graph, &pairs, None, stack))
}

/// Whether the positions read on the reverse strand. Every position must agree, since one inserted
/// node is stored in a single orientation.
fn reads_reverse(positions: &[Position]) -> PyResult<bool> {
    let strands = positions
        .iter()
        .map(|position| position.strand == Strand::Reverse)
        .collect::<HashSet<_>>();
    if strands.len() > 1 {
        return Err(PyValueError::new_err(
            "positions mix strands; edit each strand separately",
        ));
    }
    Ok(strands.contains(&true))
}

pub(crate) fn replace_span(
    graph: &PySequenceGraph,
    interval: TargetInterval,
    sequence: &str,
    stack: bool,
) -> PyResult<GraphLocus> {
    let context = graph.require_context(if stack { "add_variant" } else { "replace" })?;
    if sequence.is_empty() {
        return Err(PyValueError::new_err(if stack {
            "add_variant() needs a non-empty sequence. Use add_bypass() to skip a target"
        } else {
            "replace() needs a non-empty sequence. Use delete() to remove a target"
        }));
    }
    let locus = Edit::Replace { interval, sequence }.apply(context, graph, stack)?;
    Ok(locus.expect("should return the replacement locus"))
}

pub(crate) fn delete_span(
    graph: &PySequenceGraph,
    interval: TargetInterval,
    stack: bool,
) -> PyResult<()> {
    let context = graph.require_context(if stack { "add_bypass" } else { "delete" })?;
    Edit::Delete { interval }.apply(context, graph, stack)?;
    Ok(())
}

/// Each boundary belongs to the selected base. Moving it onto a neighboring block
/// could also cut an unselected arm of a fork.
struct EditSpan {
    starts: Vec<Anchor>,
    ends: Vec<Anchor>,
    is_reverse: bool,
}

/// The blocks on both sides of each boundary, whose ports an edit there writes to.
///
/// Inside a block nothing else uses the port yet. At the edge of a block other routes
/// can arrive at the port or leave it, and must not combine with the ones the edit adds.
fn boundary_ports(
    graph: &GenGraph,
    boundary: &[Anchor],
    forward: bool,
) -> PyResult<BTreeSet<Port>> {
    let mut ports = BTreeSet::new();
    for anchor in boundary {
        let (edge, facing): (_, fn(GraphNode) -> Anchor) = if forward {
            (Anchor::end_of(anchor.block), Anchor::start_of)
        } else {
            (Anchor::start_of(anchor.block), Anchor::end_of)
        };
        if *anchor != edge {
            continue;
        }
        ports.insert(anchor.port());
        ports.extend(
            blocks_past_routing(graph, anchor.block, forward)?
                .into_iter()
                .map(|block| facing(block).port()),
        );
    }
    ports.retain(|port| !is_terminal(port.node_id));
    Ok(ports)
}

/// Connect whatever leads into the span to whatever follows it.
fn interval_plan(graph: &GenGraph, span: EditSpan, stack: bool) -> PyResult<EditPlan> {
    let mut entry = incident_pairs(graph, &span.starts, false)?;
    let mut exit = incident_pairs(graph, &span.ends, true)?;
    // A block that closes on itself is its own neighbor. When the span removes the whole block,
    // that connection goes with it, since attaching the edit there would keep the block in use.
    let mut closing_edges = HashSet::new();
    if !stack {
        for pairs in [&mut entry, &mut exit] {
            pairs.retain(|(left, right)| {
                let closes = left.block == right.block
                    && span.ends.contains(left)
                    && span.starts.contains(right);
                if closes {
                    closing_edges.extend(
                        graph
                            .edge_weight(left.block, right.block)
                            .into_iter()
                            .flatten()
                            .map(|edge| edge.edge_id),
                    );
                }
                !closes
            });
        }
    }
    let mut plan = boundary_plan(graph, &entry, Some(&exit), stack);
    plan.retired_edges.extend(closing_edges);
    plan.span = Some(span);
    Ok(plan)
}

/// Include junctions that could otherwise route a new edge to unselected neighbors.
fn edit_ports(graph: &GenGraph, after: &[Anchor], before: &[Anchor]) -> PyResult<BTreeSet<Port>> {
    let mut ports = boundary_ports(graph, after, true)?;
    ports.extend(boundary_ports(graph, before, false)?);
    // The junction an insertion returns to also leads back into it. That link is unused
    // until an edit enters or leaves the insertion partway.
    for blocks in kosaraju_scc(graph) {
        if after
            .iter()
            .chain(before)
            .any(|anchor| blocks.contains(&anchor.block))
        {
            ports.extend(
                blocks
                    .into_iter()
                    .filter(|&block| is_routing_block(block))
                    .map(|block| Anchor::start_of(block).port()),
            );
        }
    }
    Ok(ports)
}

impl Edit<'_> {
    /// The ports at existing block boundaries that this edit connects to.
    fn ports(&self, graph: &GenGraph) -> PyResult<BTreeSet<Port>> {
        let (after, before) = match self {
            Self::Replace { interval, .. } | Self::Delete { interval } => {
                let span = locate_span(graph, interval)?;
                (span.ends, span.starts)
            }
            Self::Insert { site, .. } | Self::Splice { site, .. } => {
                let site = locate_site(graph, site)?;
                (
                    site.after.unwrap_or_default(),
                    site.before.unwrap_or_default(),
                )
            }
        };
        edit_ports(graph, &after, &before)
    }

    fn plan(&self, graph: &GenGraph, stack: bool) -> PyResult<(EditPlan, bool)> {
        match self {
            Self::Replace { interval, .. } | Self::Delete { interval } => {
                let span = locate_span(graph, interval)?;
                let is_reverse = span.is_reverse;
                Ok((interval_plan(graph, span, stack)?, is_reverse))
            }
            Self::Insert { site, .. } | Self::Splice { site, .. } => {
                let splice = matches!(self, Self::Splice { .. });
                let site = locate_site(graph, site)?;
                Ok((plan_site(graph, &site, splice, stack)?, site.is_reverse))
            }
        }
    }

    fn description(
        &self,
        destination: &PySequenceGraph,
        source: &BlockGroup,
        plan: &EditPlan,
    ) -> String {
        let method = |regular, alternative| if plan.stack { alternative } else { regular };
        let verb = match self {
            Self::Splice { insert, .. } => {
                let verb = method("Splice", "add_subgraph");
                return format!("{verb} {} into {}", insert.name, destination.name);
            }
            Self::Insert { sequence, .. } => {
                return format!(
                    "{}: {} {} at {} in sample '{}'",
                    source.name,
                    method("insert", "add_insertion"),
                    describe_sequence(sequence),
                    describe_site(&plan.lefts, &plan.rights),
                    source.sample_name
                );
            }
            Self::Replace { .. } => method("replace", "add_variant"),
            Self::Delete { .. } => method("delete", "add_bypass"),
        };
        let description = describe_site(&plan.lefts, &plan.rights);
        format!(
            "{}: {} {} in sample '{}'",
            source.name, verb, description, source.sample_name
        )
    }

    fn apply(
        self,
        context: &DbContext,
        destination: &PySequenceGraph,
        stack: bool,
    ) -> PyResult<Option<GraphLocus>> {
        run_context_operation_write(
            context,
            |context| {
                let conn = context.graph().conn();
                let source = BlockGroup::get_by_id(conn, &destination.id, None)
                    .map_err(block_group_err_to_pyerr)?;
                let mut graph = current_graph(context, &source.id)?;
                let mut existing = BlockGroupEdge::edges_for_block_group(conn, &source.id, None);
                let ports = self.ports(&graph)?;
                if junctions::resolve_ports(conn, &source.id, &graph, &existing, ports, true)? {
                    graph = current_graph(context, &source.id)?;
                    existing = BlockGroupEdge::edges_for_block_group(conn, &source.id, None);
                }
                let (mut plan, is_reverse) = self.plan(&graph, stack)?;
                let allele = match &self {
                    Self::Insert { sequence, .. } | Self::Replace { sequence, .. } => {
                        let text = stored_sequence(sequence, is_reverse);
                        Some(inserted_node(conn, &plan, &text)?)
                    }
                    Self::Delete { .. } | Self::Splice { .. } => None,
                };
                let path = if stack {
                    None
                } else {
                    current_path(conn, &source.id)?
                };
                let (additions, reference) = match &self {
                    Self::Splice {
                        site,
                        insert,
                        interval,
                    } => {
                        if is_reverse {
                            return Err(PyValueError::new_err(
                                "attaching a graph requires forward positions",
                            ));
                        }
                        let mut fragment =
                            Fragment::new(context, insert, *interval, SpanKind::Enclosed)?;
                        splice::prepare_nodes(&graph, &mut plan, site, &mut fragment)?;
                        let mut additions = splice::graph_edges(fragment.rows(conn), &plan);
                        let reference = if let Some(path) = path {
                            splice::splice_reference(
                                conn,
                                path,
                                &mut fragment,
                                &plan,
                                site,
                                &mut additions,
                            )?
                        } else {
                            None
                        };
                        fragment.save_copies(context, destination)?;
                        (additions, reference)
                    }
                    Self::Insert { .. } | Self::Replace { .. } | Self::Delete { .. } => {
                        let reference = path
                            .and_then(|path| linear_reference(conn, path, &plan, &self, allele));
                        let additions = plan
                            .edges(&graph, allele)
                            .into_iter()
                            .flat_map(|(edge, rows)| {
                                rows.into_iter().map(move |index| (edge, index, 0))
                            })
                            .collect();
                        (additions, reference)
                    }
                };
                if let Some((node_id, _)) = allele {
                    // Replacing a whole node by its own sequence changes nothing.
                    let itself = plan.span.as_ref().is_some_and(|span| {
                        span.starts
                            .iter()
                            .any(|start| start.block.node_id == node_id)
                    });
                    if !itself {
                        refuse_edited_allele(&existing, node_id, &additions)?;
                    }
                }
                let changed = write_edges(conn, &source.id, &plan, allele, &existing, additions)?;
                if !changed && reference.is_none() {
                    return Err(edit_error(OperationError::NoChanges));
                }
                if let Some((path, ids)) = reference {
                    create_path(conn, &path, ids)?;
                }
                let inserted =
                    allele.map(|(node_id, length)| inserted_locus(node_id, length, is_reverse));
                let summary = edit_summary(None, || self.description(destination, &source, &plan));
                Ok((inserted, summary))
            },
            edit_error,
        )
    }
}

/// Traverse all arms together, stopping at the opposite boundary. A block can
/// contribute a partial prefix or suffix, so check the offsets separately below.
fn enclosed_blocks(
    graph: &GenGraph,
    origins: &[Anchor],
    stops: &[Anchor],
    forward: bool,
) -> PyResult<HashSet<GraphNode>> {
    let boundaries: HashSet<_> = stops.iter().map(|anchor| anchor.block).collect();
    if boundaries.len() != stops.len() {
        return Err(PyValueError::new_err(
            "multiple interval boundaries on one block",
        ));
    }
    let mut pending: Vec<_> = origins.iter().map(|anchor| anchor.block).collect();
    let mut seen = HashSet::new();
    while let Some(block) = pending.pop() {
        if seen.insert(block) && !boundaries.contains(&block) {
            pending.extend(adjacent_blocks(graph, block, forward)?);
        }
    }
    Ok(seen)
}

/// A shared replacement must not feed back into itself. Two starts on one
/// route (or two ends on one route) would join successive edits into a cycle
/// or leave a nested boundary inside the sequence being removed.
fn validate_boundary(
    graph: &GenGraph,
    anchors: &[Anchor],
    direction: Direction,
    kind: SpanKind,
) -> PyResult<()> {
    if anchors.len() < 2 {
        return Ok(());
    }
    let blocks: HashSet<_> = anchors.iter().map(|anchor| anchor.block).collect();
    let mut pending = Vec::from_iter(blocks.iter().copied());
    let mut seen = HashSet::new();
    while let Some(block) = pending.pop() {
        for neighbor in graph.neighbors_directed(block, direction) {
            if blocks.contains(&neighbor) {
                return Err(PyValueError::new_err(match kind {
                    SpanKind::Enclosed => {
                        "multiple starts or ends on the same route require separate edits"
                    }
                    // graph.start and graph.end hit this when one route begins or
                    // ends inside another, where the sentinels still work.
                    SpanKind::Subgraph => {
                        "a subgraph cannot have multiple starts or ends on the same route. \
                         Use graph.source to include every beginning or graph.sink to include every ending"
                    }
                }));
            }
            if seen.insert(neighbor) {
                pending.push(neighbor);
            }
        }
    }
    Ok(())
}

fn locate_span(graph: &GenGraph, interval: &TargetInterval) -> PyResult<EditSpan> {
    span_blocks(graph, interval, SpanKind::Enclosed).map(|(span, _)| span)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanKind {
    Enclosed,
    Subgraph,
}

fn span_blocks(
    graph: &GenGraph,
    interval: &TargetInterval,
    kind: SpanKind,
) -> PyResult<(EditSpan, HashSet<GraphNode>)> {
    let is_reverse = reads_reverse(&interval.starts)?;
    if reads_reverse(&interval.ends)? != is_reverse {
        return Err(PyValueError::new_err("edit positions mix strands"));
    }
    let (starts, ends) = if is_reverse {
        (&interval.ends, &interval.starts)
    } else {
        (&interval.starts, &interval.ends)
    };
    let boundary = |positions: &[Position], end: bool| -> PyResult<Vec<Anchor>> {
        let sentinel = if end {
            PATH_END_NODE_ID
        } else {
            PATH_START_NODE_ID
        };
        if kind == SpanKind::Subgraph
            && let [point] = positions
            && point.node_id == sentinel
        {
            let block = require_blocks(graph, positions)?[0];
            return Ok(vec![Anchor::start_of(block)]);
        }
        if positions.is_empty() || positions.iter().any(|point| is_terminal(point.node_id)) {
            return Err(PyValueError::new_err(
                "start and end must name bases inside the graph",
            ));
        }
        anchors(graph, positions, end)
    };
    let starts = boundary(starts, false)?;
    let ends = boundary(ends, true)?;
    for start in &starts {
        adjacent_blocks(graph, start.block, false)?;
        if ends
            .iter()
            .any(|end| start.block == end.block && start.coordinate >= end.coordinate)
        {
            return Err(PyValueError::new_err(
                "end must follow or equal start in reading order",
            ));
        }
    }
    for end in &ends {
        adjacent_blocks(graph, end.block, true)?;
    }
    // A junction can lead back into the insertion that made it, which is not a route out
    // of the span.
    let direct;
    let graph = if kind == SpanKind::Enclosed {
        direct = junctions::without_junctions(graph.clone());
        &direct
    } else {
        graph
    };
    validate_boundary(graph, &starts, Outgoing, kind)?;
    validate_boundary(graph, &ends, Incoming, kind)?;
    let mut blocks = enclosed_blocks(graph, &starts, &ends, true)?;
    let upstream = enclosed_blocks(graph, &ends, &starts, false)?;
    match kind {
        // Edits would cut a side entrance or exit. A standalone subgraph
        // can simply omit routes that miss either of its boundaries.
        SpanKind::Enclosed if blocks != upstream => {
            return Err(PyValueError::new_err(
                "start and end must enclose every affected route",
            ));
        }
        SpanKind::Subgraph => {
            blocks.retain(|block| upstream.contains(block));
            if starts
                .iter()
                .chain(&ends)
                .any(|anchor| !blocks.contains(&anchor.block))
            {
                return Err(PyValueError::new_err(
                    "each subgraph endpoint must be on a route from a start to an end",
                ));
            }
        }
        SpanKind::Enclosed => {}
    }
    Ok((
        EditSpan {
            starts,
            ends,
            is_reverse,
        },
        blocks,
    ))
}

/// The locus of a new node's whole sequence, read on the strand it was inserted on.
fn inserted_locus(node_id: HashId, length: i64, is_reverse: bool) -> GraphLocus {
    GraphLocus {
        slices: vec![GraphNodeSlice {
            block: GraphNode {
                node_id,
                sequence_start: 0,
                sequence_end: length,
            },
            start: 0,
            end: length as usize,
            strand: if is_reverse {
                Strand::Reverse
            } else {
                Strand::Forward
            },
        }],
    }
}

/// The sequence as stored in node order. Reverse-strand edits are written reverse complemented so
/// that reading the edit site on its strand yields `sequence`.
fn stored_sequence(sequence: &str, is_reverse: bool) -> String {
    if is_reverse {
        String::from_utf8(reverse_complement(sequence.as_bytes()))
            .expect("should reverse complement to valid UTF-8")
    } else {
        sequence.to_string()
    }
}

/// Stores a new sequence as a node keyed by where it attaches, and returns its id and length.
///
/// The key is the ports the node sits between and the sequence it reads (see `allele_node_id`),
/// so the same sequence in the same place is the same node whichever sample writes it: writing it
/// again, such as after deleting it, reuses the node and the edges already recorded for it
/// instead of adding another.
fn inserted_node(conn: &GraphConnection, plan: &EditPlan, stored: &str) -> PyResult<(HashId, i64)> {
    let saved = Sequence::new()
        .sequence_type("DNA")
        .sequence(stored)
        .save(conn)
        .map_err(|error| PyRuntimeError::new_err(format!("cannot store sequence: {error}")))?;
    let node_id = Node::create(conn, &saved.hash, &allele_node_id(plan, &saved.hash))
        .map_err(|error| PyRuntimeError::new_err(format!("cannot create node: {error}")))?;
    Ok((node_id, saved.length))
}

/// The id of the node holding `sequence_hash` at the site of `plan`. Only where it sits and what
/// it reads matter, so every edit putting the same sequence in the same place shares the node,
/// whichever sample or tool makes it.
///
/// Replacing part of a node puts the sequence where those bases were, whatever was edited beside
/// them. A whole node, such as an insertion, gives way to its replacement between its neighbors.
fn allele_node_id(plan: &EditPlan, sequence_hash: &Sha256Hash) -> HashId {
    let ports = |anchors: &[Anchor]| anchors.iter().map(Anchor::port).collect::<BTreeSet<_>>();
    let mut sides = [ports(&plan.lefts), ports(&plan.rights)];
    if let Some(span) = &plan.span {
        let selected = [ports(&span.starts), ports(&span.ends)];
        if (0..2).any(|side| !selected[side].is_disjoint(&sides[side])) {
            sides = selected;
        }
    }
    let [left, right] = sides.map(|side| {
        side.iter()
            .map(|port| format!("{}:{}", port.node_id, port.coordinate))
            .collect::<Vec<_>>()
            .join(",")
    });
    HashId::convert_str(&format!("{left}|{right}|{sequence_hash}"))
}

/// Refuses to store a sequence again at a site whose earlier copy has since been edited.
///
/// The node id follows from the site and the sequence, so both copies would be one node.
/// Writing it again would undo or redirect the edits made inside the first copy.
fn refuse_edited_allele(
    stored: &[AugmentedEdge],
    node_id: HashId,
    additions: &[(EdgeData, i64, i64)],
) -> PyResult<()> {
    let rewritten = additions
        .iter()
        .map(|(edge, ..)| edge.id_hash())
        .collect::<HashSet<_>>();
    let edited = stored.iter().any(|row| {
        is_route(row)
            && (row.edge.source_node_id == node_id || row.edge.target_node_id == node_id)
            && !rewritten.contains(&row.edge.id)
    });
    if edited {
        return Err(PyValueError::new_err(
            "the same sequence was already added at this site and has been edited since. \
             Edit that copy instead, or add a different sequence",
        ));
    }
    Ok(())
}

/// A stretch of a path inside one node, from the coordinate its entering edge arrives at to the
/// coordinate its leaving edge departs from. A routing block gives an empty stretch.
struct Stretch {
    node_id: HashId,
    enter: i64,
    exit: i64,
}

/// Plans the path an edit leaves behind next to the current one, if the path runs through the
/// edit's anchors.
///
/// The path is a list of edges, so the edit replaces the edges between its anchors with its own.
/// Several anchors on one side can lie on the path, as when a deletion skips the arm the path
/// reads and an insertion after it steps to both the arm and the position after it, so the pair
/// closest together along the path is the one the edit replaces there. Only the path's own edges
/// are read, so the edit need not lie on a single linear route of the graph.
fn linear_reference(
    conn: &GraphConnection,
    path: Path,
    plan: &EditPlan,
    edit: &Edit<'_>,
    allele: Option<(HashId, i64)>,
) -> Option<(Path, Vec<HashId>)> {
    let edges = Path::edges_for_path(conn, &path.id, None);
    if edges.is_empty() {
        return None;
    }
    let stretches = (0..=edges.len())
        .map(|index| {
            let entering = index.checked_sub(1).map(|previous| &edges[previous]);
            let leaving = edges.get(index);
            Stretch {
                node_id: entering.map_or(edges[0].source_node_id, |edge| edge.target_node_id),
                enter: entering.map_or(0, |edge| edge.target_coordinate),
                exit: leaving.map_or(0, |edge| edge.source_coordinate),
            }
        })
        .collect::<Vec<_>>();
    let holds = |stretch: &Stretch, anchor: &Anchor, start: bool| {
        // At a split, two stretches can touch the same port. Match the one
        // containing the selected base, so a neighboring insertion survives.
        if matches!(edit, Edit::Replace { .. } | Edit::Delete { .. }) {
            let base = anchor.coordinate - i64::from(!start);
            return stretch.node_id == anchor.block.node_id
                && (stretch.enter..stretch.exit).contains(&base);
        }
        stretch.node_id == anchor.block.node_id
            && stretch.enter <= anchor.coordinate
            && anchor.coordinate <= stretch.exit
    };
    // An edit attached to its neighbors begins on the path edge entering the selected
    // base, or ends on the one leaving it. Skip arms the edit does not attach to.
    let ports = |anchors: &[Anchor]| anchors.iter().map(Anchor::port).collect::<BTreeSet<_>>();
    let (left_ports, right_ports) = (ports(&plan.lefts), ports(&plan.rights));
    let (lefts, rights) = plan
        .span
        .as_ref()
        .map_or((&plan.lefts, &plan.rights), |span| {
            (&span.starts, &span.ends)
        });
    let attach_left = |index: usize, port: Port| {
        if left_ports.contains(&port) {
            return Some((index, port));
        }
        let previous = index.checked_sub(1)?;
        let port = Port::source(&edges[previous]);
        left_ports.contains(&port).then_some((previous, port))
    };
    let attach_right = |index: usize, port: Port| {
        if right_ports.contains(&port) {
            return Some((index, port));
        }
        let port = Port::target(edges.get(index)?);
        right_ports.contains(&port).then_some((index + 1, port))
    };
    let mut candidates = vec![];
    for left in lefts {
        for (left_index, left_stretch) in stretches.iter().enumerate() {
            if !holds(left_stretch, left, true) {
                continue;
            }
            for right in rights {
                for (right_index, right_stretch) in stretches.iter().enumerate() {
                    // A shortcut and a longer route can share both endpoints. An
                    // insertion on the shortcut must leave the longer path intact.
                    if matches!(edit, Edit::Insert { .. }) {
                        let same_point = left_index == right_index && left.port() == right.port();
                        let direct_edge = right_index == left_index + 1
                            && left_stretch.exit == left.coordinate
                            && right_stretch.enter == right.coordinate;
                        if !same_point && !direct_edge {
                            continue;
                        }
                    }
                    if holds(right_stretch, right, false)
                        && (left_index < right_index
                            || (left_index == right_index && left.coordinate <= right.coordinate))
                        && let Some((first, entry)) = attach_left(left_index, left.port())
                        && let Some((last, exit)) = attach_right(right_index, right.port())
                    {
                        candidates.push((
                            (right_index - left_index, right.coordinate - left.coordinate),
                            first,
                            last,
                            entry,
                            exit,
                        ));
                    }
                }
            }
        }
    }
    let (_, left_index, right_index, left, right) =
        candidates.into_iter().min_by_key(|candidate| candidate.0)?;

    let replacement = new_allele_edges(&left, &right, allele);
    Some((
        path,
        edges[..left_index]
            .iter()
            .map(|edge| edge.id)
            .chain(replacement)
            .chain(edges[right_index..].iter().map(|edge| edge.id))
            .collect(),
    ))
}

/// The ids of the edges an edit writes between two ports: the pair around a new node, or the one
/// that skips a deletion. At one port an insertion is never empty, so a deletion there writes
/// nothing for the path.
fn new_allele_edges(left: &Port, right: &Port, allele: Option<(HashId, i64)>) -> Vec<HashId> {
    match allele {
        None if left == right => vec![],
        None => vec![left.edge_to(*right).id_hash()],
        Some((node_id, length)) => {
            let start = Port {
                node_id,
                coordinate: 0,
            };
            let end = Port {
                node_id,
                coordinate: length,
            };
            vec![left.edge_to(start).id_hash(), end.edge_to(*right).id_hash()]
        }
    }
}

/// Writes `edge_ids` as an immutable path derived from its parent.
fn create_path(conn: &GraphConnection, path: &Path, edge_ids: Vec<HashId>) -> PyResult<()> {
    let name = Path::generate_path_name(&path.name, &edge_ids);
    Path::create(conn, &name, &path.block_group_id, &edge_ids)
        .map_err(|error| block_group_err_to_pyerr(error.into()))?;
    Ok(())
}

fn edit_summary(message: Option<&str>, generated: impl FnOnce() -> String) -> OperationSummary {
    OperationSummary::new(
        OperationInfo {
            files: vec![],
            description: "sequence_edit".to_string(),
        },
        message.map_or_else(generated, str::to_string),
    )
}

fn edit_error(error: OperationError) -> PyErr {
    match error {
        OperationError::NoChanges => {
            PyValueError::new_err("edit made no changes to the sequence graph")
        }
        other => PyRuntimeError::new_err(format!("failed to record edit: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use r#gen::test_helpers::{TestContext, setup_gen_on_disk};
    use gen_core::{
        HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX,
        RESOLVED_JUNCTION_CHROMOSOME_INDEX, Strand,
    };
    use gen_models::{
        block_group::{BlockGroup, NewBlockGroup},
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        db::DbContext,
        edge::Edge,
        locus::GraphLocus,
        node::Node,
        path::Path,
        sample::{NewSample, Sample},
        sequence::Sequence,
    };
    use pyo3::{PyErr, PyResult, Python};

    use crate::python_api::{
        block_group::PySequenceGraph,
        editing::{
            ConnectionEdit, TargetInterval, TargetSite, delete_span, insert_at_positions,
            replace_span, splice::splice_graph,
        },
        graph_search::PyGraphLocus,
        position::Position,
    };

    const START: &str = "start";
    const END: &str = "end";

    impl TargetInterval {
        fn from_locus(locus: &PyGraphLocus) -> PyResult<Self> {
            Ok(Self {
                starts: vec![locus.start()?.position],
                ends: vec![locus.end()?.position],
            })
        }
    }

    /// A sequence graph whose nodes are named by their sequences.
    struct Fixture {
        graph: PySequenceGraph,
        nodes: HashMap<&'static str, HashId>,
        context: TestContext,
    }

    impl Fixture {
        fn position(&self, node: &str, coordinate: i64) -> Position {
            Position {
                node_id: self.nodes[node],
                coordinate,
                strand: Strand::Forward,
            }
        }

        fn reverse_position(&self, node: &str, coordinate: i64) -> Position {
            Position {
                strand: Strand::Reverse,
                ..self.position(node, coordinate)
            }
        }

        fn insert(
            &self,
            site: TargetSite<'_>,
            sequence: &str,
            stack: bool,
        ) -> PyResult<GraphLocus> {
            Python::initialize();
            insert_at_positions(&self.graph, site, sequence, stack)
        }

        fn edit(
            &self,
            locus: GraphLocus,
            replacement: Option<&str>,
        ) -> PyResult<Option<GraphLocus>> {
            self.edit_with(locus, replacement, false)
        }

        fn edit_with(
            &self,
            locus: GraphLocus,
            replacement: Option<&str>,
            stack: bool,
        ) -> PyResult<Option<GraphLocus>> {
            Python::initialize();
            let interval = TargetInterval::from_locus(&PyGraphLocus::from_locus(locus))?;
            match replacement {
                Some(sequence) => replace_span(&self.graph, interval, sequence, stack).map(Some),
                None => {
                    delete_span(&self.graph, interval, stack)?;
                    Ok(None)
                }
            }
        }

        fn sequences(&self) -> HashSet<String> {
            BlockGroup::get_all_sequences(
                self.context.graph().conn(),
                self.context.workspace(),
                &self.graph.id,
                true,
            )
            .expect("should read sequences")
        }

        /// Stores the rows of a deletion that shares its ports with the routes beside it, which
        /// is how other writers than the Python edits record one.
        fn store_deletion(&self, node: &str, start: i64, end: i64) {
            let conn = self.context.graph().conn();
            let node_id = self.nodes[node];
            let rows = [
                (start, start, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX),
                (start, end, 0),
                (end, end, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX),
            ]
            .map(|(source, target, chromosome_index)| BlockGroupEdgeData {
                block_group_id: self.graph.id,
                edge_id: Edge::create(
                    conn,
                    node_id,
                    source,
                    Strand::Forward,
                    node_id,
                    target,
                    Strand::Forward,
                )
                .expect("should create edge")
                .id,
                chromosome_index,
                phased: 0,
            });
            BlockGroupEdge::bulk_create(conn, &rows);
        }

        fn path_sequence(&self) -> String {
            let conn = self.context.graph().conn();
            BlockGroup::get_current_path(conn, &self.graph.id, None)
                .expect("should have a current path")
                .sequence(conn, self.context.workspace(), None)
                .expect("should read the current path")
        }
    }

    fn strings(sequences: &[&str]) -> HashSet<String> {
        sequences.iter().map(ToString::to_string).collect()
    }

    fn error_message(error: PyErr) -> String {
        Python::initialize();
        Python::attach(|python| error.value(python).to_string())
    }

    fn setup_sample(context: &DbContext) {
        let conn = context.graph().conn();
        Collection::create(conn, "collection").expect("should create collection");
        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample",
                ..Default::default()
            },
        )
        .expect("should create sample");
    }

    /// Builds sequence graph `name` from `edges`, each joining the last position of one node to
    /// the first position of the next on a chromosome index. The current path reads the nodes in
    /// `path`.
    fn build_graph(
        context: &TestContext,
        name: &str,
        edges: &[(&'static str, &'static str, i64)],
        path: &[&'static str],
    ) -> Fixture {
        let conn = context.graph().conn();
        let block_group = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "collection",
                sample_name: "sample",
                name,
                parent_block_group_id: None,
                is_default: true,
            },
        )
        .expect("should create block group");
        let mut nodes = HashMap::from([(START, PATH_START_NODE_ID), (END, PATH_END_NODE_ID)]);
        for (source, target, _) in edges {
            for sequence in [source, target] {
                nodes.entry(*sequence).or_insert_with(|| {
                    let saved = Sequence::new()
                        .sequence_type("DNA")
                        .sequence(sequence)
                        .save(conn)
                        .expect("should save sequence");
                    Node::create(conn, &saved.hash, &HashId::convert_str(sequence))
                        .expect("should create node")
                });
            }
        }
        let mut edge_ids = HashMap::new();
        let mut rows = vec![];
        for (source, target, chromosome_index) in edges {
            let source_coordinate = if *source == START {
                0
            } else {
                source.len() as i64
            };
            let edge = Edge::create(
                conn,
                nodes[source],
                source_coordinate,
                Strand::Forward,
                nodes[target],
                0,
                Strand::Forward,
            )
            .expect("should create edge");
            edge_ids.insert((*source, *target), edge.id);
            rows.push(BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: edge.id,
                chromosome_index: *chromosome_index,
                phased: 0,
            });
        }
        BlockGroupEdge::bulk_create(conn, &rows);
        let route = [START]
            .iter()
            .chain(path)
            .chain(&[END])
            .copied()
            .collect::<Vec<_>>();
        let path_edges = route
            .windows(2)
            .map(|pair| edge_ids[&(pair[0], pair[1])])
            .collect::<Vec<_>>();
        Path::create_with_validated_edges(conn, name, &block_group.id, &path_edges)
            .expect("should create current path");
        Fixture {
            graph: PySequenceGraph {
                id: block_group.id,
                collection_name: "collection".to_string(),
                sample_name: "sample".to_string(),
                name: name.to_string(),
                context: Some(context.db_context().clone()),
            },
            nodes,
            context: context.clone(),
        }
    }

    fn fixture(edges: &[(&'static str, &'static str, i64)], path: &[&'static str]) -> Fixture {
        let context = setup_gen_on_disk();
        setup_sample(&context);
        build_graph(&context, "chr1", edges, path)
    }

    /// `ABCD` forks into `EFGH` and `IJKL`, one per chromosome, which rejoin at `MNOP`.
    fn bubble() -> Fixture {
        fixture(
            &[
                (START, "ABCD", 0),
                ("ABCD", "EFGH", 0),
                ("ABCD", "IJKL", 1),
                ("EFGH", "MNOP", 0),
                ("IJKL", "MNOP", 1),
                ("MNOP", END, 0),
            ],
            &["ABCD", "EFGH", "MNOP"],
        )
    }

    #[test]
    fn test_splice_relabel_preserves_sequence_hash_and_coordinates() {
        let fixture = fixture(&[(START, "ACGT", 0), ("ACGT", END, 0)], &["ACGT"]);
        let interval = TargetInterval {
            starts: vec![fixture.position("ACGT", 1)],
            ends: vec![fixture.position("ACGT", 2)],
        };
        let site = TargetSite::Before(&[fixture.position(END, 0)]);
        splice_graph(&fixture.graph, &fixture.graph, Some(&interval), site, false)
            .expect("should append a copy of the middle bases");
        let conn = fixture.context.graph().conn();
        let path = BlockGroup::get_current_path(conn, &fixture.graph.id, None)
            .expect("should find the updated path");
        let edges = Path::edges_for_path(conn, &path.id, None);
        let original = fixture.nodes["ACGT"];
        let copy = edges[1].target_node_id;
        assert_ne!(original, copy);
        assert_eq!(edges[2].source_node_id, copy);
        assert_eq!(
            (edges[1].target_coordinate, edges[2].source_coordinate),
            (1, 3)
        );
        let nodes = Node::select(conn)
            .query_by_ids([original, copy])
            .expect("should load both nodes");
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].sequence_hash, nodes[1].sequence_hash);
    }

    #[test]
    fn test_disconnect_retires_all_chromosome_rows_of_one_edge() {
        let fixture = fixture(
            &[
                (START, "AA", 0),
                ("AA", "CC", 0),
                ("AA", "CC", 1),
                ("AA", "GG", 2),
                ("CC", END, 0),
                ("GG", END, 2),
            ],
            &["AA", "CC"],
        );
        let graph = &fixture.graph;
        let left = fixture.position("AA", 1);
        let right = fixture.position("CC", 0);
        ConnectionEdit::Disconnect
            .apply(graph, &[left], &[right])
            .expect("should retire both copies of the connection");

        let rows =
            BlockGroupEdge::edges_for_block_group(fixture.context.graph().conn(), &graph.id, None);
        let indexes = rows
            .iter()
            .filter(|row| {
                row.edge.source_node_id == left.node_id && row.edge.target_node_id == right.node_id
            })
            .map(|row| row.chromosome_index)
            .collect::<Vec<_>>();
        assert_eq!(indexes, [PRESERVE_EDIT_SITE_CHROMOSOME_INDEX]);
        assert_eq!(fixture.sequences(), strings(&["AAGG"]));
        assert_eq!(fixture.path_sequence(), "AACC");
    }

    #[test]
    fn test_connection_edits_preserve_current_path_through_junction() {
        let fixture = fixture(&[(START, "AACC", 0), ("AACC", END, 0)], &["AACC"]);
        fixture.store_deletion("AACC", 0, 2);
        let conn = fixture.context.graph().conn();
        let graph = &fixture.graph;
        let current = || {
            BlockGroup::get_current_path(conn, &graph.id, None).expect("should have a current path")
        };
        let stored = || BlockGroupEdge::edges_for_block_group(conn, &graph.id, None);
        let jump = stored()
            .into_iter()
            .find(|row| row.edge.target_coordinate == 2 && row.edge.source_coordinate == 0)
            .expect("should find the prefix deletion");
        let mut path_edges = Path::edge_ids_for_path(conn, &current().id, None);
        path_edges.insert(1, jump.edge.id);
        let path = Path::create(conn, "short", &graph.id, &path_edges)
            .expect("should create a path through the junction");
        let after = [fixture.position(START, 0)];
        let before = [fixture.position("AACC", 2)];

        ConnectionEdit::Disconnect
            .apply(graph, &after, &before)
            .expect("should retire the shortcut through the junction");
        let indexes = stored()
            .into_iter()
            .filter(|row| {
                row.edge.source_node_id == PATH_START_NODE_ID && row.edge.target_coordinate == 2
            })
            .map(|row| row.chromosome_index)
            .collect::<Vec<_>>();
        assert_eq!(indexes, [PRESERVE_EDIT_SITE_CHROMOSOME_INDEX]);
        assert_eq!(current().id, path.id);
        assert_eq!(fixture.path_sequence(), "CC");

        ConnectionEdit::Connect
            .apply(graph, &after, &before)
            .expect("should restore the shortcut");
        assert_eq!(current().id, path.id);
        assert_eq!(Path::edge_ids_for_path(conn, &path.id, None), path_edges);
    }

    #[test]
    fn test_substitution_boundary_indexes() {
        for stack in [false, true] {
            let fixture = bubble();
            let graph = &fixture.graph;
            let stored = || {
                BlockGroupEdge::edges_for_block_group(
                    fixture.context.graph().conn(),
                    &graph.id,
                    None,
                )
            };
            let original = stored();
            let left = fixture.position("ABCD", 3);
            let right = fixture.position("MNOP", 0);
            let site = TargetSite::Between {
                after: &[left],
                before: &[right],
            };
            let insert = build_graph(
                &fixture.context,
                "insert",
                &[(START, "TT", 0), ("TT", END, 0)],
                &["TT"],
            );
            splice_graph(graph, &insert.graph, None, site, stack)
                .expect("should splice across the bubble");
            let rows = stored();
            let mut junctions = 0;
            let mut boundaries = 0;
            for row in rows {
                let edge = &row.edge;
                let elsewhere =
                    edge.source_node_id != left.node_id && edge.target_node_id != right.node_id;
                if elsewhere || row.chromosome_index == RESOLVED_JUNCTION_CHROMOSOME_INDEX {
                    continue;
                }
                if let Some(previous) = original.iter().find(|old| old.edge.id == edge.id) {
                    boundaries += 1;
                    assert_eq!(
                        row.chromosome_index,
                        if stack { previous.chromosome_index } else { -2 }
                    );
                } else {
                    assert_eq!(row.chromosome_index, -3);
                    junctions += 1;
                }
            }
            assert_eq!(junctions, 2);
            assert_eq!(boundaries, 4);
        }
    }

    /// The bubble in DNA, for tests that read the reverse strand: `AACC` forks into `GGGA` and
    /// `TTTC`, which rejoin at `CAAT`.
    fn dna_bubble() -> Fixture {
        fixture(
            &[
                (START, "AACC", 0),
                ("AACC", "GGGA", 0),
                ("AACC", "TTTC", 1),
                ("GGGA", "CAAT", 0),
                ("TTTC", "CAAT", 1),
                ("CAAT", END, 0),
            ],
            &["AACC", "GGGA", "CAAT"],
        )
    }

    /// Two parts that never meet, like two library members: `ABCD` then `EFGH`, and `IJKL` then
    /// `MNOP`.
    fn library() -> Fixture {
        fixture(
            &[
                (START, "ABCD", 0),
                (START, "IJKL", 1),
                ("ABCD", "EFGH", 0),
                ("IJKL", "MNOP", 1),
                ("EFGH", END, 0),
                ("MNOP", END, 1),
            ],
            &["ABCD", "EFGH"],
        )
    }

    /// A fully combinatorial layer, as a library import builds: `ABCD` and `EFGH` each read into
    /// both `IJKL` and `MNOP`.
    fn biclique() -> Fixture {
        fixture(
            &[
                (START, "ABCD", -3),
                (START, "EFGH", -3),
                ("ABCD", "IJKL", -3),
                ("ABCD", "MNOP", -3),
                ("EFGH", "IJKL", -3),
                ("EFGH", "MNOP", -3),
                ("IJKL", END, -3),
                ("MNOP", END, -3),
            ],
            &["ABCD", "IJKL"],
        )
    }

    /// Two combinatorial layers of three parts: `ABCD`, `EFGH` and `IJKL` each read into `MNOP`,
    /// `QRST` and `UVWX`.
    fn layers() -> Fixture {
        let mut edges = vec![];
        for left in ["ABCD", "EFGH", "IJKL"] {
            edges.push((START, left, -3));
            for right in ["MNOP", "QRST", "UVWX"] {
                edges.push((left, right, -3));
            }
        }
        for right in ["MNOP", "QRST", "UVWX"] {
            edges.push((right, END, -3));
        }
        fixture(&edges, &["ABCD", "MNOP"])
    }

    /// `ABCD` joined end to end to `EFGH` the way `stitch` and `import library` assemble parts,
    /// with every edge on the index pruning never competes on.
    fn seam() -> Fixture {
        fixture(
            &[(START, "ABCD", -3), ("ABCD", "EFGH", -3), ("EFGH", END, -3)],
            &["ABCD", "EFGH"],
        )
    }

    /// Edits driven from Python against the annotated `editing.gbk` fixture, which reads
    /// `AAACCCGGGTTTAAACCCGGGTTT`.
    mod python_scripts {
        use std::{collections::HashSet, ffi::CString};

        use r#gen::test_helpers::setup_gen_on_disk;
        use gen_models::{block_group::BlockGroup, db::DbContext};
        use pyo3::{
            Py, PyRef, Python,
            types::{PyDict, PyDictMethods as _},
        };

        use crate::python_api::{block_group::PySequenceGraph, repository::PyRepository};

        fn run_edit_test(script: &str, expected: &str) {
            Python::initialize();
            Python::attach(|python| {
                let context = setup_gen_on_disk();
                let repository = Py::new(
                    python,
                    PyRepository {
                        context: context.db_context().clone(),
                    },
                )
                .expect("should wrap repository");
                let sample = repository
                    .call_method1(
                        python,
                        "import_genbank",
                        (
                            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/editing.gbk"),
                            "parent",
                            "collection",
                        ),
                    )
                    .expect("should import annotated fixture");
                let sequence_graph = sample
                    .call_method1(python, "__getitem__", (0,))
                    .expect("should find sequence graph");
                let locals = PyDict::new(python);
                locals
                    .set_item("repo", repository)
                    .expect("should bind repository");
                locals
                    .set_item("sample", sample)
                    .expect("should bind sample");
                locals
                    .set_item("graph", &sequence_graph)
                    .expect("should bind graph");
                python
                    .run(
                        &CString::new(script).expect("should encode script"),
                        Some(&locals),
                        None,
                    )
                    .unwrap_or_else(|error| {
                        error.print(python);
                        panic!("Python edit assertions failed: {error}")
                    });
                let graph = sequence_graph
                    .extract::<PyRef<PySequenceGraph>>(python)
                    .expect("should extract graph");
                assert_sequence(&context, &graph, expected);
            });
        }

        fn assert_sequence(context: &DbContext, graph: &PySequenceGraph, expected: &str) {
            let sequences = BlockGroup::get_all_sequences(
                context.graph().conn(),
                context.workspace(),
                &graph.id,
                true,
            )
            .expect("should read edited sequences");
            assert_eq!(sequences, HashSet::from([expected.to_string()]));
        }

        #[test]
        fn test_edit_database_annotation_locus() {
            run_edit_test(
                r#"
annotations = graph.annotations
assert len(annotations) == 3
for annotation in annotations:
    assert annotation.locus is not None
    assert len(annotation.locus) == len(annotation) == 3
    assert len(annotation.locus.sequence) == 3
    assert len(annotation.locus.start.node.sequence) >= 3
assert any(annotation.metadata for annotation in annotations)
"#,
                "AAACCCGGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_stable_annotation_locus_after_unrelated_edit() {
            run_edit_test(
                r#"
annotation = next(item for item in graph.annotations if item.name == 'second')
locus = annotation.locus
[whole] = graph.search('AAACCCGGGTTTAAACCCGGGTTT', sequence_kind='exact')
graph.insert('AG', after=whole.start)
assert annotation.locus == locus
assert next(item for item in graph.annotations if item.id == annotation.id).locus == locus
graph.delete((locus.start, locus.end))
"#,
                "AAGAACCCGGGAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_sequential_annotation_relative_deletions() {
            run_edit_test(
                r#"
for annotation in graph.annotations:
    graph.delete((annotation.locus.start, annotation.locus.end))
"#,
                "AAAGGGAAAGGGTTT",
            );
        }

        #[test]
        fn test_edit_replacement_and_insertion() {
            run_edit_test(
                r#"
target = graph.search('CCCGGG', sequence_kind='exact')[0]
inserted = graph.replace((target.start, target.end), 'ATGC').locus
assert len(inserted) == 4
middle = graph.insert('TT', after=inserted.slice(1, 2).start).locus
assert len(middle) == 2
graph.delete((middle.start, middle.end))
graph.insert('C', after=inserted.end)
"#,
                "AAAATGCCTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_reverse_strand_targets() {
            run_edit_test(
                r#"
annotation = next(item for item in graph.annotations if item.name == 'reverse')
assert annotation.locus.strand == '-'
inserted = graph.replace((annotation.locus.start, annotation.locus.end), 'AGT').locus
assert inserted.strand == '-'
assert inserted.start.offset == 2
assert inserted.end.offset == 0
graph.delete((inserted[0], inserted[0]))
"#,
                "AAACCCGGGTTTAAAACGGGTTT",
            );
        }

        #[test]
        fn test_edit_missing_targets_and_failed_child_roll_back() {
            run_edit_test(
                r#"
annotation = next(item for item in graph.annotations if item.name == 'first')
graph.delete((annotation.locus.start, annotation.locus.end))
count = len(repo.get_operations())
try:
    graph.delete((annotation.locus.start, annotation.locus.end))
except ValueError as error:
    assert 'invalid position' in str(error)
else:
    assert False, 'deleted target must fail'
assert len(repo.get_operations()) == count
"#,
                "AAAGGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_one_operation_per_edit() {
            run_edit_test(
                r#"
count = len(repo.get_operations())
graph.delete((graph[3], graph[5]))
assert len(repo.get_operations()) == count + 1
inserted = graph.replace((graph[9], graph[11]), 'GA').locus
assert len(repo.get_operations()) == count + 2
graph.insert('C', before=inserted.start)
assert len(repo.get_operations()) == count + 3
"#,
                // 'edits:9-12' resolves against the path after the first delete.
                "AAAGGGTTTCGACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_child_sample() {
            run_edit_test(
                r#"
annotation = next(item for item in graph.annotations if item.name == 'first')
count = len(repo.get_operations())
child = sample.copy('child')
inserted = child[0].replace((annotation.locus.start, annotation.locus.end), 'ATGC').locus
assert len(inserted) == 4
assert len(repo.get_operations()) == count + 2
child[0].delete((inserted.start, inserted.end))
assert len(repo.get_operations()) == count + 3
assert child[0].search('AAAGGGTTT', sequence_kind='exact')
"#,
                "AAACCCGGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_adjacent_deletions_and_terminal_insertions() {
            run_edit_test(
                r#"
[whole] = graph.search('AAACCCGGGTTTAAACCCGGGTTT', sequence_kind='exact')
graph.delete((whole[3], whole[5]))
graph.delete((whole[6], whole[8]))
graph.delete((whole[0], whole[2]))
graph.delete((whole[21], whole[23]))
graph.insert('AG', before=whole.slice(9, 10).start)
graph.insert('TC', after=whole.slice(20, 21).start)
"#,
                "AGTTTAAACCCGGGTC",
            );
        }

        #[test]
        fn test_edit_accepts_deleted_interior_but_rejects_missing_endpoints() {
            run_edit_test(
                r#"
whole = graph.search('AAACCCGGGTTTAAACCCGGGTTT', sequence_kind='exact')[0]
graph.delete((whole[3], whole[5]))
count = len(repo.get_operations())
for target in [(whole[4], whole[4]), 'edits:50-60', 123]:
    try:
        graph.delete(target)
    except (ValueError, TypeError):
        pass
    else:
        assert False, 'invalid target must fail'
assert len(repo.get_operations()) == count
graph.delete((whole[2], whole[6]))
assert len(repo.get_operations()) == count + 1
"#,
                "AAGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands. later targets are regions, which resolve against the current path."]
        fn test_edit_bases_next_to_an_earlier_deletion() {
            run_edit_test(
                r#"
graph.delete((graph[3], graph[5]))
graph.replace((graph[3], graph[3]), 'T')
graph.replace((graph[2], graph[2]), 'C')
"#,
                "AACTGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_repeated_insertion_and_deletion() {
            run_edit_test(
                r#"
[whole] = graph.search('AAACCCGGGTTTAAACCCGGGTTT', sequence_kind='exact')
count = len(repo.get_operations())
for _ in range(3):
    inserted = graph.insert('AG', after=whole.slice(2, 3).start).locus
    graph.delete((inserted.start, inserted.end))
assert len(repo.get_operations()) == count + 6
"#,
                "AAACCCGGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_reverse_span_across_nodes() {
            run_edit_test(
                r#"
[whole] = graph.search('AAACCCGGGTTTAAACCCGGGTTT', sequence_kind='exact')
graph.insert('AG', after=whole.slice(2, 3).start)
target = graph.search('AAGCC', sequence_kind='exact')[0]
assert len({target[index].node for index in range(len(target))}) == 3
reverse = target.reverse_complement()
inserted = graph.replace((reverse.start, reverse.end), 'TCA').locus
assert len(inserted) == 3
"#,
                "AATGACGGGTTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_entire_graph_and_inserted_locus() {
            run_edit_test(
                r#"
inserted = graph.replace((graph[0], graph[-1]), 'AGTC').locus
graph.delete((inserted.start, inserted.end))
"#,
                "",
            );
        }

        #[test]
        fn test_edit_annotation_region_uses_resolved_offsets() {
            run_edit_test(
                r#"
site = graph.region('second:1-2')
graph.delete((site.start, site.end))
"#,
                "AAACCCGGGTTAAACCCGGGTTT",
            );
        }

        #[test]
        fn test_edit_annotation_region_does_not_clip_missing_bases() {
            run_edit_test(
                r#"
count = len(repo.get_operations())
try:
    graph.region('second:0-100')
except ValueError:
    pass
else:
    assert False, 'out-of-bounds annotation region must fail'
assert len(repo.get_operations()) == count
"#,
                "AAACCCGGGTTTAAACCCGGGTTT",
            );
        }
    }

    /// Deletion and replacement boundaries shared by several library routes.
    mod junction_edits {
        use std::collections::BTreeSet;

        use gen_core::{PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, Strand};
        use gen_graph::{GraphNode, GraphNodeSlice};
        use gen_models::{block_group_edge::BlockGroupEdge, locus::GraphLocus};

        use super::{END, Fixture, START, dna_bubble, error_message, fixture, strings};
        use crate::python_api::{
            editing::{
                TargetSite::{After, Before, Between},
                junctions,
            },
            locus::GraphLocusExt as _,
        };

        fn target(fixture: &Fixture, sequence: &str, start: usize, end: usize) -> GraphLocus {
            GraphLocus {
                slices: vec![GraphNodeSlice {
                    block: GraphNode {
                        node_id: fixture.nodes[sequence],
                        sequence_start: 0,
                        sequence_end: sequence.len() as i64,
                    },
                    start,
                    end,
                    strand: Strand::Forward,
                }],
            }
        }

        #[test]
        fn test_resolve_prefix_replaces_live_legs_with_a_stored_bypass() {
            let fixture = fixture(&[(START, "AACC", 0), ("AACC", END, 0)], &["AACC"]);
            fixture.store_deletion("AACC", 0, 2);
            let start = fixture.position(START, 0);
            let rows = || {
                BlockGroupEdge::edges_for_block_group(
                    fixture.context.graph().conn(),
                    &fixture.graph.id,
                    None,
                )
            };
            let legs = rows()
                .into_iter()
                .filter(|row| {
                    row.edge.target_node_id == fixture.nodes["AACC"]
                        && row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
                })
                .map(|row| row.edge.id)
                .collect::<BTreeSet<_>>();
            assert_eq!(legs.len(), 2);

            let count = junctions::resolve(&fixture.graph, &[start], &[], None)
                .expect("should resolve the first junction");
            assert_eq!(count, 1);
            let stored = rows();
            assert!(stored.iter().all(|row| !legs.contains(&row.edge.id)
                || row.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX));
            assert!(
                stored
                    .iter()
                    .any(|row| row.edge.source_node_id == start.node_id
                        && row.edge.target_node_id == fixture.nodes["AACC"]
                        && row.edge.target_coordinate == 2
                        && row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
            );
            assert_eq!(fixture.sequences(), strings(&["CC"]));

            let site = Between {
                after: &[start],
                before: &[fixture.position("AACC", 2)],
            };
            fixture
                .insert(site, "N", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["NCC"]));
        }

        #[test]
        fn test_deleting_an_alternative_keeps_the_sibling_on_the_exit_chromosome() {
            let fixture = fixture(
                &[
                    (START, "AA", 0),
                    ("AA", "CC", -3),
                    ("AA", "GG", 0),
                    ("CC", "TT", 0),
                    ("GG", "TT", 0),
                    ("TT", END, 0),
                ],
                &["AA", "GG", "TT"],
            );
            fixture
                .edit(target(&fixture, "CC", 0, 2), None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAGGTT", "AATT"]));
            assert_eq!(fixture.path_sequence(), "AAGGTT");
        }

        #[test]
        fn test_removing_a_whole_node_restores_rows_from_both_connections() {
            let fixture = fixture(
                &[
                    (START, "AA", 0),
                    ("AA", "CC", 0),
                    ("AA", "CC", 1),
                    ("CC", "TT", 1),
                    ("CC", "TT", 2),
                    ("TT", END, 0),
                ],
                &["AA", "CC", "TT"],
            );
            fixture
                .edit(target(&fixture, "CC", 0, 2), None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let indexes = BlockGroupEdge::edges_for_block_group(
                fixture.context.graph().conn(),
                &fixture.graph.id,
                None,
            )
            .into_iter()
            .filter(|row| {
                row.edge.source_node_id == fixture.nodes["AA"]
                    && row.edge.target_node_id == fixture.nodes["TT"]
            })
            .map(|row| row.chromosome_index)
            .collect::<BTreeSet<_>>();
            assert_eq!(indexes, BTreeSet::from([0, 1, 2]));
            assert_eq!(fixture.path_sequence(), "AATT");
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_delete_and_replace_at_a_heterozygous_join_on_both_strands() {
            for sequence in [None, Some("AG")] {
                for reverse in [false, true] {
                    let fixture = dna_bubble();
                    let locus = target(&fixture, "CAAT", 0, 2);
                    let locus = if reverse {
                        locus.reverse_complement()
                    } else {
                        locus
                    };
                    let replacement = if sequence.is_none() {
                        ""
                    } else if reverse {
                        "CT"
                    } else {
                        "AG"
                    };
                    fixture
                        .edit(locus, sequence)
                        .unwrap_or_else(|error| panic!("{}", error_message(error)));
                    assert_eq!(
                        fixture.sequences(),
                        strings(&[
                            &format!("AACCGGGA{replacement}AT"),
                            &format!("AACCTTTC{replacement}AT"),
                        ])
                    );
                    assert_eq!(fixture.path_sequence(), format!("AACCGGGA{replacement}AT"));
                }
            }
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_junction_edits_preserve_stacked_routes_and_unrelated_alternatives() {
            for sequence in [None, Some("ATAT")] {
                for stack in [false, true] {
                    let fixture = fixture(
                        &[
                            (START, "AAAA", 0),
                            (START, "CCCC", 1),
                            ("AAAA", "GGGG", 0),
                            ("AAAA", "ACAC", 1),
                            ("CCCC", "GGGG", 0),
                            ("CCCC", "ACAC", 1),
                            ("GGGG", "TTTT", 0),
                            ("GGGG", "CTCT", 1),
                            ("ACAC", "TTTT", -3),
                            ("ACAC", "CTCT", -3),
                            ("TTTT", END, -3),
                            ("CTCT", END, -3),
                        ],
                        &["AAAA", "GGGG", "TTTT"],
                    );
                    let replacement = sequence.unwrap_or_default();
                    fixture
                        .edit_with(target(&fixture, "GGGG", 0, 4), sequence, stack)
                        .unwrap_or_else(|error| panic!("{}", error_message(error)));
                    let mut expected = strings(&[]);
                    for left in ["AAAA", "CCCC"] {
                        for right in ["TTTT", "CTCT"] {
                            expected.insert(format!("{left}{replacement}{right}"));
                            expected.insert(format!("{left}ACAC{right}"));
                            if stack {
                                expected.insert(format!("{left}GGGG{right}"));
                            }
                        }
                    }
                    assert_eq!(fixture.sequences(), expected);
                    assert_eq!(
                        fixture.path_sequence(),
                        if stack {
                            "AAAAGGGGTTTT".to_string()
                        } else {
                            format!("AAAA{replacement}TTTT")
                        }
                    );
                    if stack {
                        fixture
                            .edit(target(&fixture, "GGGG", 0, 4), Some("TATA"))
                            .unwrap_or_else(|error| panic!("{}", error_message(error)));
                        expected.retain(|sequence| !sequence.contains("GGGG"));
                        for left in ["AAAA", "CCCC"] {
                            for right in ["TTTT", "CTCT"] {
                                expected.insert(format!("{left}TATA{right}"));
                            }
                        }
                        assert_eq!(fixture.sequences(), expected);
                        assert_eq!(fixture.path_sequence(), "AAAATATATTTT");
                    }
                }
            }
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_delete_and_replace_at_a_join_allow_followup_insertions() {
            for sequence in [None, Some("ATAT")] {
                let fixture = fixture(
                    &[
                        (START, "TTTTTTTTTT", -3),
                        (START, "CCCCCCCCCC", -3),
                        ("TTTTTTTTTT", "GGGGGAAAAA", -3),
                        ("CCCCCCCCCC", "GGGGGAAAAA", -3),
                        ("GGGGGAAAAA", END, -3),
                    ],
                    &["TTTTTTTTTT", "GGGGGAAAAA"],
                );
                let replacement = sequence.unwrap_or_default();
                fixture
                    .edit(target(&fixture, "GGGGGAAAAA", 0, 5), sequence)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                assert_eq!(
                    fixture.sequences(),
                    strings(&[
                        &format!("TTTTTTTTTT{replacement}AAAAA"),
                        &format!("CCCCCCCCCC{replacement}AAAAA"),
                    ])
                );
                assert_eq!(
                    fixture.path_sequence(),
                    format!("TTTTTTTTTT{replacement}AAAAA")
                );
                fixture
                    .insert(Before(&[fixture.position("GGGGGAAAAA", 5)]), "CG", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                fixture
                    .insert(After(&[fixture.position("TTTTTTTTTT", 9)]), "AC", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                assert_eq!(
                    fixture.sequences(),
                    strings(&[
                        &format!("TTTTTTTTTTAC{replacement}CGAAAAA"),
                        &format!("CCCCCCCCCC{replacement}CGAAAAA"),
                    ])
                );
            }
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_delete_and_replace_at_a_fork_keep_every_successor() {
            for sequence in [None, Some("ATAT")] {
                let fixture = fixture(
                    &[
                        (START, "AAAAAGGGGG", -3),
                        ("AAAAAGGGGG", "TTTTTTTTTT", -3),
                        ("AAAAAGGGGG", "CCCCCCCCCC", -3),
                        ("TTTTTTTTTT", END, -3),
                        ("CCCCCCCCCC", END, -3),
                    ],
                    &["AAAAAGGGGG", "TTTTTTTTTT"],
                );
                let replacement = sequence.unwrap_or_default();
                fixture
                    .edit(target(&fixture, "AAAAAGGGGG", 5, 10), sequence)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                assert_eq!(
                    fixture.sequences(),
                    strings(&[
                        &format!("AAAAA{replacement}TTTTTTTTTT"),
                        &format!("AAAAA{replacement}CCCCCCCCCC"),
                    ])
                );
                assert_eq!(
                    fixture.path_sequence(),
                    format!("AAAAA{replacement}TTTTTTTTTT")
                );
                fixture
                    .insert(After(&[fixture.position("AAAAAGGGGG", 4)]), "CG", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                assert_eq!(
                    fixture.sequences(),
                    strings(&[
                        &format!("AAAAACG{replacement}TTTTTTTTTT"),
                        &format!("AAAAACG{replacement}CCCCCCCCCC"),
                    ])
                );
            }
        }
    }

    /// Resolving replacement and deletion targets against the current graph and path.
    mod spans {
        use gen_core::{HashId, Strand};
        use gen_graph::{GenGraph, GraphEdge, GraphNode, GraphNodeSlice};
        use gen_models::locus::GraphLocus;

        use crate::python_api::{
            editing::{Rows, TargetInterval, interval_plan, locate_span},
            graph_search::PyGraphLocus,
        };

        fn interval(locus: GraphLocus) -> TargetInterval {
            TargetInterval::from_locus(&PyGraphLocus::from_locus(locus))
                .expect("should have endpoints")
        }

        fn graph_node(name: &str, start: i64, end: i64) -> GraphNode {
            GraphNode {
                node_id: HashId::convert_str(name),
                sequence_start: start,
                sequence_end: end,
            }
        }

        fn forward_edge() -> GraphEdge {
            GraphEdge {
                edge_id: HashId::convert_str("edge"),
                source_strand: Strand::Forward,
                target_strand: Strand::Forward,
                chromosome_index: 0,
                phased: 0,
                created_on: 0,
            }
        }

        #[test]
        fn test_edit_rejects_disconnected_blocks_with_contiguous_node_coordinates() {
            let mut graph = GenGraph::new();
            graph.add_node(graph_node("sequence", 0, 5));
            graph.add_node(graph_node("sequence", 5, 10));
            let locus = GraphLocus {
                slices: vec![GraphNodeSlice::full(
                    graph_node("sequence", 2, 8),
                    Strand::Forward,
                )],
            };
            assert!(
                locate_span(&graph, &interval(locus)).is_err(),
                "coverage alone must not establish connectivity"
            );
        }

        #[test]
        fn test_edit_anchors_a_whole_node_span_on_its_own_ends() {
            // The shape of a library column: the alternative leaves the same block as the target.
            let mut graph = GenGraph::new();
            let target = graph_node("target", 0, 10);
            let left = graph_node("left", 0, 10);
            let right = graph_node("right", 0, 10);
            graph.add_edge(left, target, vec![forward_edge()]);
            graph.add_edge(left, graph_node("alternative", 0, 10), vec![forward_edge()]);
            graph.add_edge(target, right, vec![forward_edge()]);
            let locus = GraphLocus {
                slices: vec![GraphNodeSlice::full(target, Strand::Forward)],
            };

            let span =
                locate_span(&graph, &interval(locus)).expect("should locate a whole-node span");

            assert_eq!(span.starts[0].block, target);
            assert_eq!(span.starts[0].coordinate, 0);
            assert_eq!(span.ends[0].block, target);
            assert_eq!(span.ends[0].coordinate, 10);
        }

        #[test]
        fn test_edit_inherits_the_chromosome_of_the_route_it_lands_on() {
            let mut graph = GenGraph::new();
            let target = graph_node("target", 0, 10);
            graph.add_edge(
                graph_node("left", 0, 10),
                target,
                vec![GraphEdge {
                    chromosome_index: 2,
                    phased: 1,
                    ..forward_edge()
                }],
            );
            let locus = GraphLocus {
                slices: vec![GraphNodeSlice::full(target, Strand::Forward)],
            };

            graph.add_edge(target, graph_node("right", 0, 10), vec![forward_edge()]);
            let span =
                locate_span(&graph, &interval(locus)).expect("should locate a whole-block span");

            assert_eq!(
                interval_plan(&graph, span, false)
                    .expect("should plan the span")
                    .entry_rows,
                vec![Rows::from([2])]
            );
        }

        #[test]
        fn test_edit_rejects_reverse_graph_edge_orientation() {
            let mut graph = GenGraph::new();
            graph.add_edge(
                graph_node("left", 0, 10),
                graph_node("target", 0, 10),
                vec![GraphEdge {
                    target_strand: Strand::Reverse,
                    ..forward_edge()
                }],
            );
            let locus = GraphLocus {
                slices: vec![GraphNodeSlice::full(
                    graph_node("target", 2, 5),
                    Strand::Forward,
                )],
            };
            assert!(
                locate_span(&graph, &interval(locus)).is_err(),
                "unsupported graph orientation must fail before mutation"
            );
        }
    }

    /// Edits that meet zero-width routing blocks, where several routes share a port, and edits that
    /// repeat at one point.
    mod routing_edits {
        use std::collections::HashSet;

        use gen_core::Strand;
        use gen_graph::{GenGraph, GraphEdge, GraphNode, GraphNodeSlice};
        use gen_models::locus::GraphLocus;

        use super::{END, Fixture, START, bubble, error_message, fixture, strings};
        use crate::python_api::{
            editing::TargetSite::{After, Before},
            position::{Position, step},
        };

        /// `sequence[start..end]` of a node named by its sequence.
        fn slice(fixture: &Fixture, sequence: &str, start: usize, end: usize) -> GraphLocus {
            GraphLocus {
                slices: vec![GraphNodeSlice {
                    block: GraphNode {
                        node_id: fixture.nodes[sequence],
                        sequence_start: 0,
                        sequence_end: sequence.len() as i64,
                    },
                    start,
                    end,
                    strand: Strand::Forward,
                }],
            }
        }

        fn single_node() -> Fixture {
            fixture(&[(START, "AAACCC", 0), ("AAACCC", END, 0)], &["AAACCC"])
        }

        fn after(fixture: &Fixture, coordinate: i64) -> [Position; 1] {
            [fixture.position("AAACCC", coordinate)]
        }

        #[test]
        fn test_stacked_insertions_at_one_point_join_current_neighbors() {
            let fixture = single_node();
            for sequence in ["GG", "TT"] {
                fixture
                    .insert(After(&after(&fixture, 2)), sequence, true)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
            }

            assert_eq!(
                fixture.sequences(),
                strings(&["AAACCC", "AAAGGCCC", "AAATTCCC", "AAATTGGCCC"])
            );
            assert_eq!(fixture.path_sequence(), "AAACCC");
        }

        #[test]
        fn test_repeated_insertions_at_one_point_stay_on_one_route() {
            let fixture = single_node();
            fixture
                .insert(After(&after(&fixture, 2)), "GG", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let second = fixture
                .insert(After(&after(&fixture, 2)), "TT", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAATTGGCCC"]));
            assert_eq!(fixture.path_sequence(), "AAATTGGCCC");

            fixture
                .edit(second, Some("CA"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["AAACAGGCCC"]));
            assert_eq!(fixture.path_sequence(), "AAACAGGCCC");
        }

        #[test]
        fn test_replacing_and_deleting_an_insertion_inside_a_node_restores_its_site() {
            let fixture = single_node();
            let inserted = fixture
                .insert(After(&after(&fixture, 2)), "GG", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let replacement = fixture
                .edit(inserted, Some("TT"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)))
                .expect("should return the replacement");
            assert_eq!(fixture.sequences(), strings(&["AAATTCCC"]));
            assert_eq!(fixture.path_sequence(), "AAATTCCC");

            fixture
                .edit(replacement, None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["AAACCC"]));
            assert_eq!(fixture.path_sequence(), "AAACCC");
        }

        #[test]
        fn test_replacing_part_of_an_inserted_node_keeps_the_rest() {
            let fixture = single_node();
            let inserted = fixture
                .insert(After(&after(&fixture, 2)), "GGTT", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let node_id = inserted.slices[0].block.node_id;
            let middle = GraphLocus {
                slices: vec![GraphNodeSlice {
                    block: GraphNode {
                        node_id,
                        sequence_start: 0,
                        sequence_end: 4,
                    },
                    start: 1,
                    end: 3,
                    strand: Strand::Forward,
                }],
            };

            fixture
                .edit(middle, Some("C"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAAGCTCCC"]));
            assert_eq!(fixture.path_sequence(), "AAAGCTCCC");
        }

        #[test]
        fn test_a_target_across_a_stacked_split_is_one_connected_span() {
            let fixture = single_node();
            fixture
                .insert(After(&after(&fixture, 2)), "GG", true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            fixture
                .edit(slice(&fixture, "AAACCC", 2, 4), Some("TT"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AATTCC"]));
            assert_eq!(fixture.path_sequence(), "AATTCC");
        }

        #[test]
        fn test_a_target_across_a_retired_split_includes_the_insertion() {
            let fixture = single_node();
            fixture
                .insert(After(&after(&fixture, 2)), "GG", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .edit(slice(&fixture, "AAACCC", 2, 4), Some("TT"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["AATTCC"]));
            assert_eq!(fixture.path_sequence(), "AATTCC");
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_edits_next_to_a_deleted_prefix_attach_to_the_routing_block() {
            let fixture = bubble();
            fixture
                .edit(slice(&fixture, "MNOP", 0, 2), None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["ABCDEFGHOP", "ABCDIJKLOP"]));

            fixture
                .insert(Before(&[fixture.position("MNOP", 2)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(
                    After(&[fixture.position("EFGH", 3), fixture.position("IJKL", 3)]),
                    "QQ",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHQQXYOP", "ABCDIJKLQQXYOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDEFGHQQXYOP");
        }

        #[test]
        #[ignore = "Needs Path::validate_ordered_edges to accept edges that meet at the same coordinate; that relaxation is a separate PR. Re-enable when it lands."]
        fn test_adjacent_deletions_and_insertions_beside_them() {
            let node = "AAAACCCCGGGG";
            let fixture = fixture(&[(START, node, 0), (node, END, 0)], &[node]);
            for (start, end) in [(4, 8), (8, 10)] {
                fixture
                    .edit(slice(&fixture, node, start, end), None)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
            }
            assert_eq!(fixture.sequences(), strings(&["AAAAGG"]));

            fixture
                .insert(Before(&[fixture.position(node, 10)]), "TT", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(After(&[fixture.position(node, 3)]), "CC", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAAACCTTGG"]));
            assert_eq!(fixture.path_sequence(), "AAAACCTTGG");
        }

        #[test]
        fn test_insert_before_a_routing_block_sits_in_front_of_it() {
            let fixture = fixture(
                &[
                    (START, "ABCD", 0),
                    ("ABCD", "EFGH", 0),
                    ("EFGH", "IJKL", 0),
                    ("IJKL", END, 0),
                ],
                &["ABCD", "EFGH", "IJKL"],
            );
            fixture
                .edit(slice(&fixture, "EFGH", 0, 4), None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            fixture
                .insert(Before(&[fixture.position("IJKL", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDXYIJKL"]));
            assert_eq!(fixture.path_sequence(), "ABCDXYIJKL");
        }

        /// A stacked alternative is a node of its own, so the base in front of its start is
        /// reached only through it.
        #[test]
        fn test_insert_before_a_stacked_alternative_reaches_only_the_alternative() {
            let fixture = single_node();
            let alternative = fixture
                .edit_with(slice(&fixture, "AAACCC", 3, 6), Some("TT"), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)))
                .expect("should return the stacked alternative");
            let start = Position {
                node_id: alternative.slices[0].block.node_id,
                coordinate: 0,
                strand: Strand::Forward,
            };

            fixture
                .insert(Before(&[start]), "GG", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAACCC", "AAAGGTT"]));
        }

        #[test]
        fn test_insert_at_the_ends_of_a_stacked_original_preserves_the_alternative() {
            let fixture = single_node();
            fixture
                .edit_with(slice(&fixture, "AAACCC", 3, 6), Some("TT"), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            for site in [
                Before(&[fixture.position("AAACCC", 3)]),
                After(&[fixture.position("AAACCC", 5)]),
            ] {
                fixture
                    .insert(site, "GG", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
            }
            assert_eq!(fixture.sequences(), strings(&["AAAGGCCCGG", "AAATT"]));
            assert_eq!(fixture.path_sequence(), "AAAGGCCCGG");
        }

        /// An insertion inside a node leaves and rejoins it at one port, where the original arm of
        /// a stacked edit also starts. Inserting before the original arm then puts the sequence
        /// between the earlier insertion and the original arm only, since the alternative is
        /// entered from the earlier insertion by an edge of its own.
        #[test]
        fn test_insert_before_the_original_arm_behind_an_insertion_in_front_of_the_fork() {
            let fixture = single_node();
            fixture
                .edit_with(slice(&fixture, "AAACCC", 3, 6), Some("TT"), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(After(&[fixture.position("AAACCC", 2)]), "GG", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(fixture.sequences(), strings(&["AAAGGCCC", "AAAGGTT"]));

            fixture
                .insert(Before(&[fixture.position("AAACCC", 3)]), "AC", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["AAAGGACCCC", "AAAGGTT"]));
        }

        #[test]
        fn test_stepping_crosses_routing_blocks_without_consuming_bases() {
            let fixture = bubble();
            fixture
                .edit(slice(&fixture, "MNOP", 0, 2), None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let graph = super::super::current_graph(&fixture.context, &fixture.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let stepped = step(&graph, &fixture.position("EFGH", 3), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(stepped, vec![fixture.position("MNOP", 2)]);
            let backward = step(&graph, &fixture.position("MNOP", 2), false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(
                backward.into_iter().collect::<HashSet<_>>(),
                HashSet::from([fixture.position("EFGH", 3), fixture.position("IJKL", 3)])
            );
        }

        #[test]
        fn test_stepping_through_a_cycle_of_routing_blocks_ends() {
            let node = |name: &str, start: i64, end: i64| GraphNode {
                node_id: gen_core::HashId::convert_str(name),
                sequence_start: start,
                sequence_end: end,
            };
            let edge = GraphEdge {
                edge_id: gen_core::HashId::convert_str("edge"),
                source_strand: Strand::Forward,
                target_strand: Strand::Forward,
                chromosome_index: 0,
                phased: 0,
                created_on: 0,
            };
            let (left, right) = (node("sequence", 0, 4), node("sequence", 6, 10));
            let (first, second) = (node("sequence", 4, 4), node("sequence", 6, 6));
            let mut graph = GenGraph::new();
            for (source, target) in [
                (left, first),
                (first, second),
                (second, first),
                (second, right),
            ] {
                graph.add_edge(source, target, vec![edge]);
            }
            let position = Position {
                node_id: left.node_id,
                coordinate: 3,
                strand: Strand::Forward,
            };

            let found = step(&graph, &position, true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                found,
                vec![Position {
                    coordinate: 6,
                    ..position
                }]
            );
        }
    }

    /// How edits treat the sequence graph's current path: they write a new one only when the edit
    /// lies on it and is not stacked, and the graph reads the same whichever route the path takes.
    mod current_path {
        use gen_core::Strand;
        use gen_graph::{GraphNode, GraphNodeSlice};
        use gen_models::{block_group::BlockGroup, locus::GraphLocus, path::Path};

        use super::{Fixture, bubble, error_message, strings};
        use crate::python_api::editing::{
            TargetSite::{After, Before},
            create_path,
        };

        fn path_count(fixture: &Fixture) -> usize {
            Path::query_for_collection_and_sample(
                fixture.context.graph().conn(),
                "collection",
                "sample",
            )
            .len()
        }

        #[test]
        fn test_an_edit_off_the_current_path_leaves_the_path_alone() {
            let fixture = bubble();
            let before = path_count(&fixture);

            fixture
                .insert(After(&[fixture.position("IJKL", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(path_count(&fixture), before);
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHMNOP", "ABCDIJKLXYMNOP"])
            );
        }

        #[test]
        fn test_each_edit_on_the_current_path_writes_one_path() {
            let fixture = bubble();
            let before = path_count(&fixture);

            let inserted = fixture
                .insert(After(&[fixture.position("EFGH", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(path_count(&fixture), before + 1);
            assert_eq!(fixture.path_sequence(), "ABCDEFGHXYMNOP");

            fixture
                .edit(inserted, None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(path_count(&fixture), before + 2);
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
        }

        #[test]
        fn test_repeated_python_path_creation_reuses_the_same_name() {
            let fixture = bubble();
            let conn = fixture.context.graph().conn();
            let parent_path = BlockGroup::get_current_path(conn, &fixture.graph.id, None)
                .expect("should load the imported path");
            let edge_ids = Path::edge_ids_for_path(conn, &parent_path.id, None);
            let generated_name = Path::generate_path_name(&parent_path.name, &edge_ids);
            let before = path_count(&fixture);

            create_path(conn, &parent_path, edge_ids.clone())
                .unwrap_or_else(|error| panic!("{}", error));
            let generated_path = Path::select(conn)
                .block_group_id(parent_path.block_group_id)
                .name(generated_name.clone())
                .load()
                .expect("should load the first generated path")
                .into_iter()
                .next()
                .expect("should find the first generated path");
            let stored_created_on = generated_path.created_on;
            assert_eq!(path_count(&fixture), before + 1);

            create_path(conn, &parent_path, edge_ids).unwrap_or_else(|error| panic!("{}", error));
            let generated_paths = Path::select(conn)
                .block_group_id(parent_path.block_group_id)
                .name(generated_name)
                .load()
                .expect("should load the repeated generated path");

            assert_eq!(generated_paths.len(), 1);
            assert_eq!(generated_paths[0].id, generated_path.id);
            assert_eq!(generated_paths[0].created_on, stored_created_on);
            assert_eq!(path_count(&fixture), before + 1);
        }

        #[test]
        fn test_replacing_with_a_previous_sequence_updates_the_current_path() {
            let fixture = bubble();
            let conn = fixture.context.graph().conn();
            let target = GraphLocus {
                slices: vec![GraphNodeSlice {
                    block: GraphNode {
                        node_id: fixture.nodes["EFGH"],
                        sequence_start: 0,
                        sequence_end: 4,
                    },
                    start: 0,
                    end: 4,
                    strand: Strand::Forward,
                }],
            };
            let first_replacement = fixture
                .edit(target, Some("WXYZ"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)))
                .expect("should return the first replacement locus");
            let first_path = BlockGroup::get_current_path(conn, &fixture.graph.id, None)
                .expect("should select the first WXYZ path");
            let first_edge_ids = Path::edge_ids_for_path(conn, &first_path.id, None);

            let intermediate_replacement = fixture
                .edit(first_replacement, Some("EFGH"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)))
                .expect("should return the intermediate replacement locus");
            let intermediate_path = BlockGroup::get_current_path(conn, &fixture.graph.id, None)
                .expect("should select the intermediate EFGH path");
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");

            // Exercise A -> B -> A (WXYZ -> EFGH -> WXYZ). Reusing the first A path would keep its
            // old created_on and leave B current; hashing the parent distinguishes the final A path.
            let _final_replacement = fixture
                .edit(intermediate_replacement, Some("WXYZ"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)))
                .expect("should return the final replacement locus");
            let final_path = BlockGroup::get_current_path(conn, &fixture.graph.id, None)
                .expect("should select the final WXYZ path");
            let final_edge_ids = Path::edge_ids_for_path(conn, &final_path.id, None);

            assert_eq!(first_edge_ids, final_edge_ids);
            assert_ne!(first_path.id, final_path.id);
            assert_ne!(intermediate_path.id, final_path.id);
            assert_eq!(fixture.path_sequence(), "ABCDWXYZMNOP");
        }

        #[test]
        fn test_a_stacked_edit_never_writes_a_path() {
            let fixture = bubble();
            let before = path_count(&fixture);

            fixture
                .insert(After(&[fixture.position("EFGH", 3)]), "XY", true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(path_count(&fixture), before);
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
        }

        #[test]
        fn test_every_earlier_path_stays_valid_after_superseding_edits() {
            let fixture = bubble();
            let inserted = fixture
                .insert(After(&[fixture.position("EFGH", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(Before(&[fixture.position("MNOP", 0)]), "QQ", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .edit(inserted, Some("ZZ"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let conn = fixture.context.graph().conn();
            let paths = Path::query_for_collection_and_sample(conn, "collection", "sample");
            assert!(paths.len() > 1, "each edit on the path leaves its own path");
            for path in paths {
                let edge_ids = Path::edge_ids_for_path(conn, &path.id, None);
                Path::validate_edges(conn, &edge_ids, &fixture.graph.id)
                    .unwrap_or_else(|error| panic!("{}: {error}", path.name));
            }
        }

        #[test]
        fn test_the_current_path_is_always_one_of_the_graph_sequences() {
            let fixture = bubble();
            let positions = [
                fixture.position("ABCD", 1),
                fixture.position("EFGH", 2),
                fixture.position("MNOP", 3),
            ];
            for (round, position) in positions.into_iter().enumerate() {
                fixture
                    .insert(After(&[position]), &format!("X{round}"), false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                assert!(
                    fixture.sequences().contains(&fixture.path_sequence()),
                    "the path must stay a route of the graph after round {round}"
                );
            }
        }
    }

    /// Insertions at `SuperPosition`s, and the edits that later reuse or remove them.
    mod inserts {
        use std::{collections::HashSet, ffi::CString};

        use gen_core::{INDETERMINATE_CHROMOSOME_INDEX, Strand};
        use gen_graph::{GraphNode, GraphNodeSlice};
        use gen_models::{
            block_group::BlockGroup, block_group_edge::BlockGroupEdge, locus::GraphLocus,
            sequence::reverse_complement,
        };
        use pyo3::{
            Py, Python,
            types::{PyDict, PyDictMethods as _},
        };

        use super::{
            END, Fixture, START, biclique, bubble, build_graph, dna_bubble, error_message, fixture,
            layers, library, seam, strings,
        };
        use crate::python_api::{
            editing::{
                TargetSite::{After, Before},
                current_graph,
            },
            position::{Position, PySuperPosition, require_blocks, step},
        };

        fn inserted_indexes(fixture: &Fixture, inserted: &GraphLocus) -> HashSet<i64> {
            let node_id = inserted.slices[0].block.node_id;
            BlockGroupEdge::edges_for_block_group(
                fixture.context.graph().conn(),
                &fixture.graph.id,
                None,
            )
            .into_iter()
            .filter(|row| row.edge.source_node_id == node_id || row.edge.target_node_id == node_id)
            .map(|row| row.chromosome_index)
            .collect()
        }

        #[test]
        fn test_step_splits_at_a_fork_and_joins_from_either_arm() {
            let fixture = bubble();
            let graph = current_graph(&fixture.context, &fixture.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let step_or_panic = |position: Position, forward: bool| {
                step(&graph, &position, forward)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)))
            };

            let fork = step_or_panic(fixture.position("ABCD", 3), true);
            let from_first_arm = step_or_panic(fixture.position("EFGH", 3), true);
            let from_second_arm = step_or_panic(fixture.position("IJKL", 3), true);
            let before_join = step_or_panic(fixture.position("MNOP", 0), false);

            assert_eq!(
                fork.into_iter().collect::<HashSet<_>>(),
                HashSet::from([fixture.position("EFGH", 0), fixture.position("IJKL", 0)])
            );
            assert_eq!(from_first_arm, vec![fixture.position("MNOP", 0)]);
            assert_eq!(from_second_arm, vec![fixture.position("MNOP", 0)]);
            assert_eq!(
                before_join.into_iter().collect::<HashSet<_>>(),
                HashSet::from([fixture.position("EFGH", 3), fixture.position("IJKL", 3)])
            );
        }

        #[test]
        fn test_step_on_the_reverse_strand_moves_toward_the_node_start() {
            let fixture = dna_bubble();
            let graph = current_graph(&fixture.context, &fixture.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let stepped = step(&graph, &fixture.reverse_position("CAAT", 0), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                stepped.into_iter().collect::<HashSet<_>>(),
                HashSet::from([
                    fixture.reverse_position("GGGA", 3),
                    fixture.reverse_position("TTTC", 3)
                ])
            );
        }

        /// `ABCD` reads into `MNOP` directly as well as through `EFGH`, so one step from `ABCD`
        /// lands on the first position of `EFGH` and on the first position of `MNOP`, which `EFGH`
        /// reads
        /// into.
        #[test]
        fn test_step_past_a_skipped_arm_covers_the_arm_and_the_base_after_it() {
            let fixture = fixture(
                &[
                    (START, "ABCD", 0),
                    ("ABCD", "EFGH", 0),
                    ("ABCD", "MNOP", 1),
                    ("EFGH", "MNOP", 0),
                    ("MNOP", END, 0),
                ],
                &["ABCD", "EFGH", "MNOP"],
            );
            let graph = current_graph(&fixture.context, &fixture.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let stepped = step(&graph, &fixture.position("ABCD", 3), true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                stepped.into_iter().collect::<HashSet<_>>(),
                HashSet::from([fixture.position("EFGH", 0), fixture.position("MNOP", 0)])
            );
        }

        #[test]
        fn test_step_past_the_end_of_the_graph_fails() {
            let fixture = bubble();
            let graph = current_graph(&fixture.context, &fixture.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let end = step(&graph, &fixture.position("MNOP", 3), true)
                .expect("should reach graph end")[0];
            let Err(error) = step(&graph, &end, true) else {
                panic!("stepping past the graph end must fail");
            };

            assert!(error_message(error).contains("past the end"));
        }

        #[test]
        fn test_insert_after_a_fork_attaches_to_every_branch() {
            let fixture = bubble();

            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYEFGHMNOP", "ABCDXYIJKLMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDXYEFGHMNOP");
        }

        #[test]
        fn test_insert_before_a_join_matches_insert_after_its_arms() {
            let before = bubble();
            let after = bubble();

            before
                .insert(Before(&[before.position("MNOP", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            after
                .insert(
                    After(&[after.position("EFGH", 3), after.position("IJKL", 3)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let expected = strings(&["ABCDEFGHXYMNOP", "ABCDIJKLXYMNOP"]);
            assert_eq!(before.sequences(), expected);
            assert_eq!(after.sequences(), expected);
            assert_eq!(before.path_sequence(), "ABCDEFGHXYMNOP");
            assert_eq!(after.path_sequence(), "ABCDEFGHXYMNOP");
        }

        #[test]
        fn test_insert_after_inside_a_node_splits_it() {
            let fixture = bubble();

            fixture
                .insert(After(&[fixture.position("ABCD", 1)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABXYCDEFGHMNOP", "ABXYCDIJKLMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABXYCDEFGHMNOP");
        }

        /// `ABCD` reads into `MNOP` directly as well as through `EFGH`, as after a deletion.
        #[test]
        fn test_insert_after_a_base_whose_neighbours_share_a_route_keeps_every_route() {
            let fixture = fixture(
                &[
                    (START, "ABCD", 0),
                    ("ABCD", "EFGH", 0),
                    ("ABCD", "MNOP", 1),
                    ("EFGH", "MNOP", 0),
                    ("MNOP", END, 0),
                ],
                &["ABCD", "EFGH", "MNOP"],
            );

            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYEFGHMNOP", "ABCDXYMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDXYEFGHMNOP");
        }

        #[test]
        fn test_insert_after_a_fork_keeps_each_branch_on_its_own_chromosome() {
            let fixture = bubble();

            let inserted = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(inserted_indexes(&fixture, &inserted), HashSet::from([0, 1]));
        }

        #[test]
        fn test_insert_before_one_branch_inherits_the_chromosome_it_replaces() {
            let fixture = bubble();

            let inserted = fixture
                .insert(Before(&[fixture.position("IJKL", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(inserted_indexes(&fixture, &inserted), HashSet::from([1]));
            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHMNOP", "ABCDXYIJKLMNOP"])
            );
        }

        #[test]
        fn test_insert_at_a_seam_keeps_the_never_pruned_index_of_its_connection() {
            let fixture = seam();

            let inserted = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                inserted_indexes(&fixture, &inserted),
                HashSet::from([INDETERMINATE_CHROMOSOME_INDEX])
            );
            assert_eq!(fixture.sequences(), strings(&["ABCDXYEFGH"]));
            assert_eq!(fixture.path_sequence(), "ABCDXYEFGH");
        }

        #[test]
        fn test_one_insert_joins_parallel_chains() {
            let fixture = library();
            let locus = fixture
                .insert(
                    After(&[fixture.position("ABCD", 3), fixture.position("IJKL", 3)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(locus.slices.len(), 1);
            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYEFGH", "ABCDXYMNOP", "IJKLXYEFGH", "IJKLXYMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDXYEFGH");
        }

        #[test]
        fn test_insert_before_one_branch_of_a_fork_leaves_the_other_unchanged() {
            let fixture = bubble();

            fixture
                .insert(Before(&[fixture.position("EFGH", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYEFGHMNOP", "ABCDIJKLMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDXYEFGHMNOP");
        }

        #[test]
        fn test_insert_after_one_arm_of_a_join_leaves_the_other_unchanged() {
            let fixture = bubble();

            fixture
                .insert(After(&[fixture.position("IJKL", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHMNOP", "ABCDIJKLXYMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
        }

        #[test]
        fn test_insert_after_one_left_of_a_biclique_leaves_the_other_left_alone() {
            let fixture = biclique();

            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYIJKL", "ABCDXYMNOP", "EFGHIJKL", "EFGHMNOP"])
            );
        }

        #[test]
        fn test_insert_before_one_right_of_a_biclique_leaves_the_other_right_alone() {
            let fixture = biclique();

            fixture
                .insert(Before(&[fixture.position("IJKL", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDXYIJKL", "EFGHXYIJKL", "ABCDMNOP", "EFGHMNOP"])
            );
        }

        /// Every left or every right of the layer names all four connections, so every route
        /// runs through the insertion either way.
        #[test]
        fn test_insert_after_every_left_matches_insert_before_every_right_of_a_biclique() {
            let after = biclique();
            let before = biclique();

            after
                .insert(
                    After(&[after.position("ABCD", 3), after.position("EFGH", 3)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            before
                .insert(
                    Before(&[before.position("IJKL", 0), before.position("MNOP", 0)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let expected = strings(&["ABCDXYIJKL", "ABCDXYMNOP", "EFGHXYIJKL", "EFGHXYMNOP"]);
            assert_eq!(after.sequences(), expected);
            assert_eq!(before.sequences(), expected);
        }

        /// Every route through the layer, reading `middle` between the parts where `through`
        /// holds for the pair.
        fn layer_routes(middle: &str, through: impl Fn(&str, &str) -> bool) -> HashSet<String> {
            let mut routes = HashSet::new();
            for left in ["ABCD", "EFGH", "IJKL"] {
                for right in ["MNOP", "QRST", "UVWX"] {
                    let between = if through(left, right) { middle } else { "" };
                    routes.insert(format!("{left}{between}{right}"));
                }
            }
            routes
        }

        #[test]
        fn test_insert_after_two_lefts_of_a_layer_leaves_the_third_left_alone() {
            let fixture = layers();

            fixture
                .insert(
                    After(&[fixture.position("ABCD", 3), fixture.position("EFGH", 3)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                layer_routes("XY", |left, _| left != "IJKL")
            );
        }

        #[test]
        fn test_insert_before_two_rights_of_a_layer_leaves_the_third_right_alone() {
            let fixture = layers();

            fixture
                .insert(
                    Before(&[fixture.position("MNOP", 0), fixture.position("QRST", 0)]),
                    "XY",
                    false,
                )
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                layer_routes("XY", |_, right| right != "UVWX")
            );
        }

        /// One insertion per chain keeps each chain's own pairing, where a single insertion after
        /// both would let either chain read on into the other.
        #[test]
        fn test_one_insert_per_parallel_chain_keeps_the_chains_apart() {
            let fixture = library();

            let inserted = [fixture.position("ABCD", 3), fixture.position("IJKL", 3)].map(|left| {
                fixture
                    .insert(After(&[left]), "XY", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)))
            });

            assert_eq!(fixture.sequences(), strings(&["ABCDXYEFGH", "IJKLXYMNOP"]));
            assert_ne!(
                inserted[0].slices[0].block.node_id,
                inserted[1].slices[0].block.node_id
            );
        }

        #[test]
        fn test_insert_before_a_branch_on_the_reverse_strand_reads_on_that_strand() {
            let fixture = dna_bubble();

            // The reverse strand reads CAAT into GGGA and TTTC, which both read into AACC.
            let inserted = fixture
                .insert(Before(&[fixture.reverse_position("GGGA", 3)]), "AC", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["AACCGGGAGTCAAT", "AACCTTTCCAAT"])
            );
            assert_eq!(inserted.slices[0].strand, Strand::Reverse);
        }

        #[test]
        fn test_inserts_at_the_ends_of_a_graph_supersede_their_terminal_edges() {
            let fixture = seam();

            fixture
                .insert(Before(&[fixture.position("ABCD", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(After(&[fixture.position("EFGH", 3)]), "WZ", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["XYABCDEFGHWZ"]));
            assert_eq!(fixture.path_sequence(), "XYABCDEFGHWZ");
        }

        #[test]
        fn test_repeated_inserts_after_one_base_stay_on_a_single_route() {
            let fixture = seam();

            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "WZ", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDWZXYEFGH"]));
            assert_eq!(fixture.path_sequence(), "ABCDWZXYEFGH");
        }

        #[test]
        fn test_insertion_chained_onto_an_insertion_keeps_the_path_connected() {
            let fixture = seam();
            let first = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let inserted_block = first.slices[0].block;
            let end_of_first = Position {
                node_id: inserted_block.node_id,
                coordinate: inserted_block.sequence_end - 1,
                strand: Strand::Forward,
            };

            fixture
                .insert(After(&[end_of_first]), "WZ", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDXYWZEFGH"]));
            assert_eq!(fixture.path_sequence(), "ABCDXYWZEFGH");
        }

        #[test]
        fn test_stacked_insert_after_a_fork_keeps_every_route() {
            let fixture = bubble();

            fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&[
                    "ABCDEFGHMNOP",
                    "ABCDIJKLMNOP",
                    "ABCDXYEFGHMNOP",
                    "ABCDXYIJKLMNOP"
                ])
            );
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
        }

        #[test]
        fn test_replacing_a_stacked_insertion_keeps_the_route_it_was_stacked_beside() {
            let fixture = seam();
            let stacked = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", true)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            fixture
                .edit(stacked, Some("WZ"))
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDWZEFGH", "ABCDEFGH"]));
        }

        #[test]
        fn test_deleting_an_insertion_reads_as_the_original() {
            let fixture = seam();
            let inserted = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            fixture
                .edit(inserted, None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDEFGH"]));
            assert_eq!(fixture.path_sequence(), "ABCDEFGH");
        }

        /// Both sides of an insertion inside a node attach at the same node coordinate, which must
        /// not read as an empty deletion.
        #[test]
        fn test_deleting_an_insertion_inside_a_node_reads_as_the_original() {
            let fixture = bubble();
            let inserted = fixture
                .insert(After(&[fixture.position("ABCD", 1)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            fixture
                .edit(inserted, None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHMNOP", "ABCDIJKLMNOP"])
            );
            assert_eq!(fixture.path_sequence(), "ABCDEFGHMNOP");
        }

        /// The insertion and its deletion are keyed on the sequence around them, so repeating
        /// them reuses both nodes and edges, so no repeat grows the graph.
        #[test]
        fn test_insert_and_delete_cycles_do_not_grow_the_graph() {
            let fixture = seam();
            let shape = || {
                let full_graph = BlockGroup::get_graph(
                    fixture.context.graph().conn(),
                    fixture.context.workspace(),
                    &fixture.graph.id,
                    None,
                )
                .expect("should build the graph");
                (full_graph.node_count(), full_graph.all_edges().count())
            };
            let mut shapes = vec![];
            let mut inserted_nodes = HashSet::new();
            for _ in 0..3 {
                let inserted = fixture
                    .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                inserted_nodes.insert(inserted.slices[0].block.node_id);
                fixture
                    .edit(inserted, None)
                    .unwrap_or_else(|error| panic!("{}", error_message(error)));
                shapes.push(shape());
            }

            assert_eq!(inserted_nodes.len(), 1);
            assert_eq!(shapes[0].0, shapes[1].0);
            assert_eq!(shapes[1], shapes[2]);
            assert_eq!(fixture.sequences(), strings(&["ABCDEFGH"]));
        }

        #[test]
        fn test_the_same_insertion_from_either_side_is_the_same_node() {
            let after = seam();
            let before = seam();
            let from_after = after
                .insert(After(&[after.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let from_before = before
                .insert(Before(&[before.position("EFGH", 0)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(
                from_after.slices[0].block.node_id,
                from_before.slices[0].block.node_id
            );
        }

        fn fixture_without_efgh() -> Fixture {
            fixture(
                &[(START, "ABCD", -3), ("ABCD", "IJKL", -3), ("IJKL", END, -3)],
                &["ABCD", "IJKL"],
            )
        }

        /// An insertion beside a deletion reads into what the deletion reads into, and is keyed as
        /// it would be without the deletion.
        #[test]
        fn test_insert_beside_a_deletion_reads_into_what_the_deletion_reads_into() {
            let fixture = fixture(
                &[
                    (START, "ABCD", -3),
                    ("ABCD", "EFGH", -3),
                    ("EFGH", "IJKL", -3),
                    ("IJKL", END, -3),
                ],
                &["ABCD", "EFGH", "IJKL"],
            );
            let never_had_efgh = fixture_without_efgh();
            let keyed_without_deletion = never_had_efgh
                .insert(After(&[never_had_efgh.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            let efgh = GraphLocus {
                slices: vec![GraphNodeSlice {
                    block: GraphNode {
                        node_id: fixture.nodes["EFGH"],
                        sequence_start: 0,
                        sequence_end: 4,
                    },
                    start: 0,
                    end: 4,
                    strand: Strand::Forward,
                }],
            };
            fixture
                .edit(efgh, None)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            let inserted = fixture
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["ABCDXYIJKL"]));
            assert_eq!(fixture.path_sequence(), "ABCDXYIJKL");
            let graph = current_graph(&fixture.context, &fixture.graph.id)
                .expect("should read the edited graph");
            let inserted_block = graph
                .nodes()
                .find(|block| block.node_id == inserted.slices[0].block.node_id)
                .expect("should reach the insertion");
            let successors = graph.neighbors(inserted_block).collect::<Vec<_>>();
            assert_eq!(successors.len(), 1);
            assert_eq!(successors[0].length(), 4);
            assert_eq!(
                inserted.slices[0].block.node_id,
                keyed_without_deletion.slices[0].block.node_id
            );
        }

        #[test]
        fn test_insert_on_the_reverse_strand_reads_on_that_strand() {
            let fixture = fixture(&[(START, "AAAC", 0), ("AAAC", END, 0)], &["AAAC"]);

            let inserted = fixture
                .insert(After(&[fixture.reverse_position("AAAC", 3)]), "AC", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            fixture
                .insert(After(&[fixture.reverse_position("AAAC", 0)]), "AC", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert_eq!(fixture.sequences(), strings(&["GTAAAGTC"]));
            assert_eq!(fixture.path_sequence(), "GTAAAGTC");
            // The reverse strand reads G (the last position), AC, TTT, AC.
            assert_eq!(reverse_complement(b"GTAAAGTC"), b"GACTTTAC");
            assert_eq!(inserted.slices[0].strand, Strand::Reverse);
        }

        #[test]
        fn test_insert_with_positions_on_both_strands_fails() {
            let fixture = dna_bubble();

            let Err(error) = fixture.insert(
                After(&[
                    fixture.position("AACC", 3),
                    fixture.reverse_position("GGGA", 0),
                ]),
                "AC",
                false,
            ) else {
                panic!("positions on both strands must be refused");
            };

            assert!(error_message(error).contains("mix strands"));
        }

        #[test]
        fn test_positions_are_valid_on_graphs_that_reach_them() {
            let fixture = bubble();
            let other = build_graph(
                &fixture.context,
                "chr2",
                &[(START, "ABCD", 0), ("ABCD", "QRST", 0), ("QRST", END, 0)],
                &["ABCD", "QRST"],
            );
            let other_graph = current_graph(&other.context, &other.graph.id)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));

            assert!(require_blocks(&other_graph, &[fixture.position("ABCD", 3)]).is_ok());
            let Err(error) = require_blocks(&other_graph, &[fixture.position("EFGH", 0)]) else {
                panic!("a position the graph does not reach must be invalid");
            };
            assert!(error_message(error).contains("invalid position"));

            other
                .insert(After(&[fixture.position("ABCD", 3)]), "XY", false)
                .unwrap_or_else(|error| panic!("{}", error_message(error)));
            assert_eq!(other.sequences(), strings(&["ABCDXYQRST"]));
            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDEFGHMNOP", "ABCDIJKLMNOP"])
            );
        }

        #[test]
        fn test_python_position_arithmetic_and_insert() {
            let fixture = bubble();
            Python::initialize();
            Python::attach(|python| {
                let graph = Py::new(python, fixture.graph.clone()).expect("should wrap graph");
                let locals = PyDict::new(python);
                locals.set_item("graph", &graph).expect("should bind graph");
                locals
                    .set_item("SuperPosition", python.get_type::<PySuperPosition>())
                    .expect("should bind SuperPosition");
                let script = r#"
[abcd] = graph.search('ABCD', sequence_kind='exact')
last = SuperPosition(abcd.end)
assert len(last) == 1 and last.graph is not None
assert last + 1 == last.on(graph) + 1
last = last.on(graph)
fork = last + 1
assert len(fork) == 2
assert fork + 1 == last + 2
assert fork - 1 == last
[efgh] = graph.search('EFGH', sequence_kind='exact')
[ijkl] = graph.search('IJKL', sequence_kind='exact')
assert SuperPosition(efgh.start).on(graph) + 3 == SuperPosition(efgh.end)
join = SuperPosition(efgh.end).on(graph) + 1
assert join == SuperPosition(ijkl.end).on(graph) + 1
assert len(join) == 1
arm_ends = SuperPosition(efgh.end, ijkl.end)
assert arm_ends.graph is not None
assert arm_ends == SuperPosition(efgh.end) | SuperPosition(ijkl.end)
assert arm_ends == efgh.end | ijkl.end
assert efgh.end + 1 == ijkl.end + 1
assert join - 1 == arm_ends
assert fork + 3 == arm_ends
assert fork + 4 == join
assert join - 5 == last
assert abcd.end + 5 == efgh.end + 1
assert len(fork | join) == 3
[mnop_start] = join.positions
assert mnop_start.offset == 0 and mnop_start.strand == '+'
try:
    join + 5
except IndexError:
    pass
else:
    assert False, 'stepping off the graph must fail'
inserted = graph.insert('XY', before=join).locus
assert len(inserted) == 2
inserted = graph.insert('WZ', after=abcd.end).locus
assert len(inserted) == 2
"#;
                python
                    .run(
                        &CString::new(script).expect("should encode script"),
                        Some(&locals),
                        None,
                    )
                    .unwrap_or_else(|error| {
                        error.print(python);
                        panic!("Python position assertions failed: {error}")
                    });
            });

            assert_eq!(
                fixture.sequences(),
                strings(&["ABCDWZEFGHXYMNOP", "ABCDWZIJKLXYMNOP"])
            );
        }
    }
}
