//! Global layout compaction for layout graphs.
//!
//! Rebuilds routed coordinates with size-aware separation constraints. This module derives
//! the constraints from a positioned layout graph; the axis-independent solver that
//! satisfies them lives in `crate::compaction`.
//!
//! Aligned nodes move as rigid segments. Tight Y placement packs them toward a chosen path.

use std::collections::HashMap;

use petgraph::{
    Undirected,
    graph::NodeIndex,
    stable_graph::StableGraph,
    visit::{EdgeRef, IntoEdgeReferences},
};

use crate::{
    compaction::{
        AxisPlacement, Constraint, compact_axis_with_centering, constraints_are_satisfied,
    },
    curved_edges::{HAIRPIN_ARC_RESERVED_CELLS, loopback_reach},
    edge_ports::NodeSide,
    layout::{LayoutEdge, LayoutNode, NodeRole},
    layout_mode::LayoutMode,
};

/// Cells of horizontal run a curved edge gets per row of vertical drop. A row is about twice as
/// tall as a cell is wide, so two cells per row keeps edges near 45 degrees as drawn. Compaction
/// widens the gap between two layers until their steepest edge fits, so a dense layer does not
/// turn its edges into near-vertical strokes that overprint each other.
const CURVED_RUN_CELLS_PER_ROW: i64 = 2;

/// Longest horizontal run compaction adds for the sake of a curved edge's slope. Beyond this the
/// edge is allowed to be steep: a few outlier edges should not stretch the whole window.
const MAX_CURVED_RUN: i64 = 20;

/// Extents on either side of a discrete center; `lo` receives the extra cell for odd sizes.
#[derive(Clone, Copy, Debug)]
pub struct Halves {
    pub lo: i64, // lower/negative direction (left for x, down for y)
    pub hi: i64, // higher/positive direction (right for x, up for y)
}

/// An inclusive interval [start, end] representing occupied cells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interval {
    pub start: i64, // inclusive
    pub end: i64,   // inclusive
}

/// Split a discrete size into lower and upper extents.
pub fn halves(size: i64) -> Halves {
    Halves {
        lo: (size + 1) / 2,
        hi: size / 2,
    }
}

/// Calculate the base center-to-center distance between two adjacent nodes
/// when they are touching (no gap).
pub(crate) fn base_step(width_i: i64, width_j: i64) -> i64 {
    let hi = halves(width_i);
    let hj = halves(width_j);
    hi.hi + hj.lo
}

/// Compute the cells occupied by a node along one axis, matching the
/// asymmetric extents of `WorldRect::from_center_and_size`: even sizes extend
/// one cell further in the positive direction.
fn occupied_extent(center: i64, size: i64) -> Interval {
    Interval {
        start: center - ((size + 1) / 2 - 1),
        end: center + size / 2,
    }
}

/// The axis being solved. The "perpendicular" direction is the other axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    X,
    Y,
}

impl Axis {
    fn pos(self, node: &LayoutNode) -> i64 {
        match self {
            Axis::X => node.pos.x,
            Axis::Y => node.pos.y,
        }
    }

    fn perp_pos(self, node: &LayoutNode) -> i64 {
        match self {
            Axis::X => node.pos.y,
            Axis::Y => node.pos.x,
        }
    }

    fn size(self, node: &LayoutNode) -> i64 {
        match self {
            Axis::X => node.size.0 as i64,
            Axis::Y => node.size.1 as i64,
        }
    }

    fn center_offset(self, node: &LayoutNode) -> i64 {
        match self {
            Axis::X => 0,
            Axis::Y => node.vertical_anchor.center_offset(node.size.1),
        }
    }

    fn perp_extent(self, node: &LayoutNode) -> Interval {
        let offset = match self {
            Axis::X => node.vertical_anchor.center_offset(node.size.1),
            Axis::Y => 0,
        };
        occupied_extent(self.perp_pos(node) + offset, self.perp_size(node))
    }

    fn perp_size(self, node: &LayoutNode) -> i64 {
        match self {
            Axis::X => node.size.1 as i64,
            Axis::Y => node.size.0 as i64,
        }
    }

    fn set_pos(self, node: &mut LayoutNode, value: i64) {
        match self {
            Axis::X => node.pos.x = value,
            Axis::Y => node.pos.y = value,
        }
    }
}

/// A maximal rigid group of nodes sharing one coordinate on the solved axis:
/// for x, a column connected by vertical edges; for y, a row connected by
/// horizontal edges. The whole segment moves as one constraint item.
struct AxisSegment {
    /// Current coordinate on the solved axis, used to direct constraints.
    pos: i64,
}

/// One collision-avoidance obstacle: either a real graph node or a
/// pass-through wire (an edge lying entirely within one segment, spanning
/// the perpendicular cells between its two same-coordinate endpoints).
/// Always carries its own real extent — never a segment aggregate — so a
/// wire only claims the specific perpendicular cells it actually occupies,
/// and a node only claims its own size, never a whole row's tallest member.
struct Obstacle {
    seg_id: usize,
    axis_pos: i64,
    /// Center coordinate captured before iterative compaction starts.
    incoming_axis_pos: i64,
    /// Size on the solved axis: the node's real size, or 1 for a wire (an
    /// edge line is one cell thick).
    axis_size: i64,
    center_offset: i64,
    /// Extent on the perpendicular axis: the node's own occupied extent, or
    /// the wire's own line interval (not the whole segment's span).
    perp: Interval,
    /// True for data and wormhole nodes, which share the data-node spacing policies.
    /// Pass-through wires and routing nodes are routing obstacles.
    is_data: bool,
}

/// Plain union-find over dense node ids, used to group nodes into segments.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, i: usize) -> usize {
        if self.parent[i] != i {
            let root = self.find(self.parent[i]);
            self.parent[i] = root;
        }
        self.parent[i]
    }

    fn union(&mut self, a: usize, b: usize) {
        let root_a = self.find(a);
        let root_b = self.find(b);
        if root_a != root_b {
            self.parent[root_a] = root_b;
        }
    }
}

/// Solved placement for one axis: the segment id of every node plus the
/// solver output for all segments.
struct AxisSolution {
    seg_of: HashMap<NodeIndex, usize>,
    placement: AxisPlacement,
}

/// Transforms an incoming free-space gap into the gap to enforce.
pub(crate) type GapTransform = fn(u64) -> u64;

/// How to place Y segments after satisfying the routed drawing's constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VerticalPlacement {
    /// Retain routed free space and center each segment in its feasible range.
    Balanced,
    /// Use minimum Y gaps and pack segments toward the aligned path.
    Tight,
}

/// Gap policy for both axes, split by the kinds of obstacle in a pair.
///
/// Each field is a function that transforms a pair's incoming free-space gap, captured
/// before iterative compaction, into the required gap to enforce. `data_data_x`/`data_data_y` cover pairs of
/// data nodes; `data_routing_*`/`routing_routing_*` cover pairs touching routing
/// or wire obstacles. Wormhole nodes count as data nodes for policy selection.
#[derive(Clone, Copy)]
pub struct GapPolicy {
    pub data_data_x: GapTransform,
    pub data_data_y: GapTransform,
    pub data_routing_x: GapTransform,
    pub data_routing_y: GapTransform,
    pub routing_routing_x: GapTransform,
    pub routing_routing_y: GapTransform,
}

impl Default for GapPolicy {
    fn default() -> Self {
        Self {
            data_data_x: |_| 1,
            data_data_y: |_| 1,
            data_routing_x: |_| 1,
            data_routing_y: |_| 0,
            routing_routing_x: |_| 1,
            routing_routing_y: |_| 0,
        }
    }
}

impl GapPolicy {
    fn between(&self, axis: Axis, a_is_data: bool, b_is_data: bool) -> GapTransform {
        match (axis, a_is_data && b_is_data, a_is_data || b_is_data) {
            (Axis::X, true, _) => self.data_data_x,
            (Axis::X, false, true) => self.data_routing_x,
            (Axis::X, false, false) => self.routing_routing_x,
            (Axis::Y, true, _) => self.data_data_y,
            (Axis::Y, false, true) => self.data_routing_y,
            (Axis::Y, false, false) => self.routing_routing_y,
        }
    }
}

/// Attachment-point minimum for an ordered obstacle pair.
fn required_distance(
    gap_transform: GapTransform,
    lower_incoming_pos: i64,
    upper_incoming_pos: i64,
    base: i64,
    preserve_incoming_gap: bool,
) -> i64 {
    let base_gap = u64::try_from(base).expect("should have a nonnegative base step");
    let incoming_distance = lower_incoming_pos.abs_diff(upper_incoming_pos);
    let suggested_gap = if preserve_incoming_gap {
        incoming_distance.saturating_sub(base_gap)
    } else {
        0
    };
    let transformed_gap = gap_transform(suggested_gap);
    let transformed_gap =
        i64::try_from(transformed_gap).expect("should fit transformed gap in layout coordinates");
    base.checked_add(transformed_gap)
        .expect("should fit constraint distance in layout coordinates")
}

/// Tight placement uses minimum Y gaps and packs toward `first_aligned_node`.
///
/// A curved `layout_mode` has no routed channels to give layers room, so compaction keeps each
/// layer a rigid column and spaces columns by the slope of the edges between them.
pub(crate) fn compact_layout_with_vertical_placement(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    gap_policy: &GapPolicy,
    vertical_placement: VerticalPlacement,
    first_aligned_node: Option<NodeIndex>,
    layout_mode: LayoutMode,
) {
    const MAX_ROUNDS: usize = 4;
    let incoming_positions: HashMap<NodeIndex, (i64, i64)> = graph
        .node_indices()
        .map(|node_index| {
            let pos = graph[node_index].pos;
            (node_index, (pos.x, pos.y))
        })
        .collect();
    let mut previous: Option<Vec<(i64, i64)>> = None;
    for _ in 0..MAX_ROUNDS {
        compact_x(graph, gap_policy, &incoming_positions, layout_mode);
        if let Some(solution) = solve_axis(
            graph,
            Axis::Y,
            gap_policy,
            &incoming_positions,
            vertical_placement == VerticalPlacement::Balanced,
            if vertical_placement == VerticalPlacement::Tight {
                first_aligned_node
            } else {
                None
            },
            layout_mode,
        ) {
            apply_axis(graph, Axis::Y, &solution);
        }

        let current: Vec<(i64, i64)> = graph
            .node_weights()
            .map(|node| (node.pos.x, node.pos.y))
            .collect();
        if previous.as_ref() == Some(&current) {
            break;
        }
        previous = Some(current);
    }
    snap_wormholes_to_neighbor(graph, gap_policy, &incoming_positions);
}

/// Move each side port out far enough that the sigmoid it starts stays in the gap between
/// layers. A port sits against its own node unless a wider node of the same layer lies on a row
/// the port's edges sweep, from the port's own row to the row of the far end of any of its edges;
/// then it clears that node, and the edge between the port and its node runs flat past it. Ports
/// of nodes with nothing wider beside them keep their one cell of padding, so the layer is not
/// padded to its widest node. A port serves every edge leaving its side, so it takes the largest
/// clearance any of them needs. Rows change as compaction proceeds, so this runs before each
/// horizontal pass.
fn clear_wider_layer_neighbors(graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>) {
    let mut offsets = Vec::new();
    for port in graph.node_indices() {
        let Some(anchor) = graph[port].side_port_anchor else {
            continue;
        };
        let is_east = graph[port].side_port_offset > 0;
        let mut rows = Axis::X.perp_extent(&graph[anchor]);
        for far_end in graph.neighbors(port).filter(|&neighbor| neighbor != anchor) {
            let far_rows = Axis::X.perp_extent(&graph[far_end]);
            rows = Interval {
                start: rows.start.min(far_rows.start),
                end: rows.end.max(far_rows.end),
            };
        }
        let reach = |node: &LayoutNode| {
            let node_halves = halves(node.size.0 as i64);
            if is_east {
                node_halves.hi + 1
            } else {
                node_halves.lo
            }
        };
        let layer_column = graph[anchor].pos.x;
        let clearance = graph
            .node_weights()
            .filter(|node| {
                let node_rows = Axis::X.perp_extent(node);
                node.side_port_anchor.is_none()
                    && matches!(node.role, NodeRole::Data(_) | NodeRole::Routing)
                    && node.pos.x == layer_column
                    && node_rows.start <= rows.end
                    && rows.start <= node_rows.end
            })
            .map(reach)
            .max()
            .unwrap_or(0)
            .max(reach(&graph[anchor]));
        offsets.push((port, if is_east { clearance } else { -clearance }));
    }
    // The solver groups nodes that share an x, so a port has to sit where its offset puts it.
    for (port, offset) in offsets {
        let anchor = graph[port]
            .side_port_anchor
            .expect("should link a side port to its node");
        graph[port].side_port_offset = offset;
        graph[port].pos.x = graph[anchor].pos.x + offset;
    }
}

fn compact_x(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    gap_policy: &GapPolicy,
    incoming_positions: &HashMap<NodeIndex, (i64, i64)>,
    layout_mode: LayoutMode,
) {
    if layout_mode.is_curved() {
        clear_wider_layer_neighbors(graph);
    }
    if let Some(solution) = solve_axis(
        graph,
        Axis::X,
        gap_policy,
        incoming_positions,
        true,
        None,
        layout_mode,
    ) {
        apply_axis(graph, Axis::X, &solution);
        snap_layers_to_anchor_columns(graph, &solution);
    }
}

/// Build segments and constraints for one axis and run the centering solver.
/// Returns `None` (leaving the graph untouched) if the graph is empty or the
/// solver rejects the constraint system.
fn solve_axis(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    axis: Axis,
    gap_policy: &GapPolicy,
    incoming_positions: &HashMap<NodeIndex, (i64, i64)>,
    preserve_incoming_y_gaps: bool,
    first_aligned_node: Option<NodeIndex>,
    layout_mode: LayoutMode,
) -> Option<AxisSolution> {
    let nodes: Vec<NodeIndex> = graph.node_indices().collect();
    if nodes.is_empty() {
        return None;
    }
    let dense_of: HashMap<NodeIndex, usize> = nodes
        .iter()
        .enumerate()
        .map(|(dense, &node_index)| (node_index, dense))
        .collect();

    // Group nodes connected by axis-aligned edges (equal coordinate on the
    // solved axis) into rigid segments.
    let mut union_find = UnionFind::new(nodes.len());
    for edge in graph.edge_references() {
        let source = &graph[edge.source()];
        let target = &graph[edge.target()];
        if axis.pos(source) == axis.pos(target) {
            union_find.union(dense_of[&edge.source()], dense_of[&edge.target()]);
        }
    }
    if axis == Axis::Y {
        for (dense, &index) in nodes.iter().enumerate() {
            if let Some(anchor) = graph[index].side_port_anchor {
                union_find.union(dense, dense_of[&anchor]);
            }
        }
    }
    // Without routing nodes to tie a layer together, keep its nodes in one column.
    let curved_columns = layout_mode.is_curved() && axis == Axis::X;
    if curved_columns {
        let mut first_in_column: HashMap<i64, usize> = HashMap::new();
        for (dense, &node_index) in nodes.iter().enumerate() {
            let first = *first_in_column
                .entry(graph[node_index].pos.x)
                .or_insert(dense);
            union_find.union(first, dense);
        }
    }

    // Compress union-find roots into dense segment ids.
    let mut seg_id_of_root: HashMap<usize, usize> = HashMap::new();
    let mut seg_of: HashMap<NodeIndex, usize> = HashMap::new();
    let mut segments: Vec<AxisSegment> = Vec::new();
    let mut obstacles: Vec<Obstacle> = Vec::new();
    for (dense, &node_index) in nodes.iter().enumerate() {
        let root = union_find.find(dense);
        let seg_id = *seg_id_of_root.entry(root).or_insert_with(|| {
            segments.push(AxisSegment {
                pos: axis.pos(&graph[node_index]),
            });
            segments.len() - 1
        });
        seg_of.insert(node_index, seg_id);

        let node = &graph[node_index];
        let incoming_pos = incoming_positions[&node_index];
        obstacles.push(Obstacle {
            seg_id,
            axis_pos: axis.pos(node),
            incoming_axis_pos: match axis {
                Axis::X => incoming_pos.0,
                Axis::Y => incoming_pos.1,
            },
            axis_size: axis.size(node),
            center_offset: axis.center_offset(node),
            perp: axis.perp_extent(node),
            is_data: matches!(node.role, NodeRole::Data(_) | NodeRole::Wormhole(_)),
        });
    }

    // Edge lines within a segment occupy the perpendicular cells between
    // their endpoints (extent 1 on the solved axis — an edge line is one
    // cell thick). Including them as their own obstacle, at their own real
    // extent rather than the whole segment's, makes a vertical edge passing
    // through a row act as an obstacle only where it actually runs (and
    // symmetrically for horizontal edges crossing a column).
    for edge in graph.edge_references() {
        let source = &graph[edge.source()];
        let target = &graph[edge.target()];
        if axis.pos(source) != axis.pos(target) {
            continue;
        }
        let a = axis.perp_extent(source);
        let b = axis.perp_extent(target);
        let line = Interval {
            start: a.end.min(b.end) + 1,
            end: a.start.max(b.start) - 1,
        };
        if line.start <= line.end {
            let segment_id = seg_of[&edge.source()];
            let incoming_pos = incoming_positions[&edge.source()];
            obstacles.push(Obstacle {
                seg_id: segment_id,
                axis_pos: segments[segment_id].pos,
                incoming_axis_pos: match axis {
                    Axis::X => incoming_pos.0,
                    Axis::Y => incoming_pos.1,
                },
                axis_size: 1,
                center_offset: 0,
                perp: line,
                is_data: false,
            });
        }
    }

    let mut constraints =
        collision_constraints(&obstacles, axis, gap_policy, preserve_incoming_y_gaps);

    // A tethered node stays exactly its row offset from its anchor, not just at least a minimum
    // away: placement would otherwise float it anywhere in its slack. The offset is widened to the
    // gap the policy asks between the two, which the collision between them requires anyway, so
    // the tie never contradicts it.
    if axis == Axis::Y {
        for &index in &nodes {
            let Some((anchor, offset)) = graph[index].row_tether else {
                continue;
            };
            let (lower, upper) = if offset < 0 {
                (index, anchor)
            } else {
                (anchor, index)
            };
            let required = constraint_distance(
                gap_policy,
                axis,
                &obstacles[dense_of[&lower]],
                &obstacles[dense_of[&upper]],
                preserve_incoming_y_gaps,
            );
            let offset = offset.signum() * offset.abs().max(required);
            constraints.push(Constraint {
                from: seg_of[&anchor],
                to: seg_of[&index],
                gap: offset,
            });
            constraints.push(Constraint {
                from: seg_of[&index],
                to: seg_of[&anchor],
                gap: -offset,
            });
        }
    }

    if curved_columns {
        for &index in &nodes {
            let port = &graph[index];
            let Some(anchor) = port.side_port_anchor else {
                continue;
            };
            let core_segment = seg_of[&anchor];
            let port_segment = seg_of[&index];
            constraints.push(Constraint {
                from: core_segment,
                to: port_segment,
                gap: port.side_port_offset,
            });
            constraints.push(Constraint {
                from: port_segment,
                to: core_segment,
                gap: -port.side_port_offset,
            });
        }
    }

    if curved_columns {
        constraints.extend(loop_bulge_constraints(graph, &seg_of));
    }

    // Curved edges (routed directly rather than through rectilinear dummies)
    // carry no spacing requirement, but their endpoint order on each axis must
    // survive compaction.
    for edge in graph.edge_references() {
        let source = &graph[edge.source()];
        let target = &graph[edge.target()];
        if axis.pos(source) == axis.pos(target) {
            continue;
        }
        let (lower, upper) = if axis.pos(source) < axis.pos(target) {
            (edge.source(), edge.target())
        } else {
            (edge.target(), edge.source())
        };
        // Nodes on one row are spaced by their collision constraints, so an edge along a row has
        // nothing to add unless a hairpin arc needs room between its ends.
        let along_row = axis.perp_pos(source) == axis.perp_pos(target);
        if along_row && !(curved_columns && hairpin_run(graph, (lower, upper)) > 0) {
            continue;
        }
        let gap = if curved_columns {
            curved_column_gap(graph, gap_policy, incoming_positions, (lower, upper))
        } else {
            0
        };
        constraints.push(Constraint {
            from: seg_of[&lower],
            to: seg_of[&upper],
            gap,
        });
    }

    match compact_axis_with_centering(0..segments.len(), &constraints) {
        Ok(mut placement) => {
            if axis == Axis::Y && preserve_incoming_y_gaps && !layout_mode.is_curved() {
                let neighbors = segment_neighbors(graph, &seg_of, segments.len());
                pull_in_drifting_lanes(&mut placement.centered, &constraints, &neighbors);
            }
            if axis == Axis::Y && !preserve_incoming_y_gaps {
                let anchor_segment = first_aligned_node
                    .and_then(|node_index| seg_of.get(&node_index).copied())
                    .unwrap_or_else(|| {
                        let mut segment_order: Vec<_> = (0..segments.len()).collect();
                        segment_order.sort_by_key(|segment| placement.centered[segment]);
                        segment_order[segment_order.len() / 2]
                    });
                pack_toward_first_aligned_node(
                    &mut placement.centered,
                    &constraints,
                    anchor_segment,
                );
            }
            Some(AxisSolution { seg_of, placement })
        }
        Err(error) => {
            log::warn!("layout compaction failed on {axis:?} axis: {error:?}");
            None
        }
    }
}

/// Center distance two columns need for the curved edge from `lower` (left) to `upper`: the
/// zoom level's gap between the pair, widened so the edge's drop fits its horizontal run.
fn curved_column_gap(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    gap_policy: &GapPolicy,
    incoming_positions: &HashMap<NodeIndex, (i64, i64)>,
    (lower, upper): (NodeIndex, NodeIndex),
) -> i64 {
    let is_data =
        |node: &LayoutNode| matches!(node.role, NodeRole::Data(_) | NodeRole::Wormhole(_));
    let (left, right) = (&graph[lower], &graph[upper]);
    let policy = required_distance(
        gap_policy.between(Axis::X, is_data(left), is_data(right)),
        incoming_positions[&lower].0,
        incoming_positions[&upper].0,
        base_step(Axis::X.size(left), Axis::X.size(right)),
        true,
    );
    let touching = base_step(Axis::X.size(left), Axis::X.size(right));
    let drop = (left.pos.y - right.pos.y).abs();
    let slope_run = (drop * CURVED_RUN_CELLS_PER_ROW).min(MAX_CURVED_RUN);
    // A side port is met on its outer face, half a cell from its center, so two facing ports
    // would otherwise leave the slope that much shorter than the run it asked for.
    let port_faces = [left, right]
        .into_iter()
        .filter(|node| node.side_port_anchor.is_some())
        .count() as i64;
    let slope_run = slope_run + (port_faces + 1) / 2;
    // An edge along a row has no drop, so only a hairpin arc asks anything of it.
    policy.max(touching + slope_run.max(hairpin_run(graph, (lower, upper))))
}

/// Column spacing that keeps the turnaround of each lateral-bend loop clear of the data nodes
/// beside it. A loop leaves its node one cell out and bulges `loopback_reach` of the rows it
/// spans, so a data node on the loop's side that overlaps those rows must sit past the bulge.
/// Rows come from the previous round of compaction, which is why the passes repeat.
fn loop_bulge_constraints(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    seg_of: &HashMap<NodeIndex, usize>,
) -> Vec<Constraint> {
    let is_data = |node: &LayoutNode| matches!(node.role, NodeRole::Data(_));
    let mut constraints = Vec::new();
    for edge in graph.edge_references() {
        let Some(side) = edge.weight().in_layer_side else {
            continue;
        };
        let (first, second) = (edge.source(), edge.target());
        let (anchor, routing) = if is_data(&graph[first]) {
            (first, second)
        } else {
            (second, first)
        };
        if !is_data(&graph[anchor]) || is_data(&graph[routing]) {
            continue;
        }
        let rows = graph[anchor].pos.y.min(graph[routing].pos.y)
            ..=graph[anchor].pos.y.max(graph[routing].pos.y);
        let height = (graph[anchor].pos.y - graph[routing].pos.y).abs();
        let bulge = 1 + loopback_reach(height as f64).ceil() as i64;
        for neighbor in graph.node_indices() {
            let beyond = match side {
                NodeSide::East => graph[neighbor].pos.x > graph[anchor].pos.x,
                NodeSide::West => graph[neighbor].pos.x < graph[anchor].pos.x,
            };
            let extent = Axis::X.perp_extent(&graph[neighbor]);
            if !beyond
                || !is_data(&graph[neighbor])
                || extent.end < *rows.start()
                || extent.start > *rows.end()
            {
                continue;
            }
            let touching = base_step(Axis::X.size(&graph[anchor]), Axis::X.size(&graph[neighbor]));
            let (from, to) = match side {
                NodeSide::East => (anchor, neighbor),
                NodeSide::West => (neighbor, anchor),
            };
            constraints.push(Constraint {
                from: seg_of[&from],
                to: seg_of[&to],
                gap: touching + bulge,
            });
        }
    }
    constraints
}

/// The horizontal run needed by hairpins on the data nodes behind two facing side ports.
fn hairpin_run(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    (lower, upper): (NodeIndex, NodeIndex),
) -> i64 {
    let east_port_loops = graph[lower].side_port_offset > 0
        && graph[lower]
            .side_port_anchor
            .is_some_and(|anchor| graph[anchor].hairpin_east);
    let west_port_loops = graph[upper].side_port_offset < 0
        && graph[upper]
            .side_port_anchor
            .is_some_and(|anchor| graph[anchor].hairpin_west);
    (i64::from(east_port_loops) + i64::from(west_port_loops)) * HAIRPIN_ARC_RESERVED_CELLS
}

/// How far from the rows its edges reach a routing segment may sit before it is pulled back.
const MAX_LANE_DRIFT_ROWS: i64 = 1;

/// For each segment, the segments joined to it by an edge that changes row, listed once per edge
/// end. Segment positions on the row axis are attachment rows, so a neighbor's position is where
/// the edge meets it, whatever the height or anchor of the node it belongs to.
fn segment_neighbors(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    seg_of: &HashMap<NodeIndex, usize>,
    segment_count: usize,
) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); segment_count];
    for edge in graph.edge_references() {
        let source = seg_of[&edge.source()];
        let target = seg_of[&edge.target()];
        if source != target {
            neighbors[source].push(target);
            neighbors[target].push(source);
        }
    }
    neighbors
}

/// Centering puts a segment in the middle of its slack, which for a bypass is the span between
/// its bubble and the farthest long-edge lane, so the bypass drifts away from the nodes it
/// belongs to while the insert beside it stays close. Pull each routing segment back toward the
/// mean attachment row of the segments its edges reach once centering has left it more than
/// [`MAX_LANE_DRIFT_ROWS`] away, as far as the spacing constraints allow. A segment that
/// centering left near its neighbors keeps its place, which preserves the symmetry of a lane
/// centered between two nodes. Data nodes stay where centering put them.
fn pull_in_drifting_lanes(
    positions: &mut HashMap<usize, i64>,
    constraints: &[Constraint],
    neighbors: &[Vec<usize>],
) {
    const MAX_SWEEPS: usize = 8;
    let mut outgoing = vec![Vec::new(); neighbors.len()];
    let mut incoming = vec![Vec::new(); neighbors.len()];
    for constraint in constraints {
        outgoing[constraint.from].push((constraint.to, constraint.gap));
        incoming[constraint.to].push((constraint.from, constraint.gap));
    }
    let mut order: Vec<usize> = (0..neighbors.len())
        .filter(|&segment| !neighbors[segment].is_empty())
        .collect();
    for sweep in 0..MAX_SWEEPS {
        order.sort_by_key(|segment| positions[segment]);
        if sweep % 2 == 1 {
            order.reverse();
        }
        let mut moved = false;
        for &segment in &order {
            let total: i64 = neighbors[segment]
                .iter()
                .map(|neighbor| positions[neighbor])
                .sum();
            let target = total.div_euclid(neighbors[segment].len() as i64);
            let lower_bound = incoming[segment]
                .iter()
                .map(|&(predecessor, gap)| positions[&predecessor] + gap)
                .max();
            let upper_bound = outgoing[segment]
                .iter()
                .map(|&(successor, gap)| positions[&successor] - gap)
                .min();
            let mut new_position = positions[&segment]
                .clamp(target - MAX_LANE_DRIFT_ROWS, target + MAX_LANE_DRIFT_ROWS);
            if let Some(lower_bound) = lower_bound {
                new_position = new_position.max(lower_bound);
            }
            if let Some(upper_bound) = upper_bound {
                new_position = new_position.min(upper_bound);
            }
            if new_position != positions[&segment] {
                positions.insert(segment, new_position);
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    debug_assert!(constraints_are_satisfied(positions, constraints));
}

/// Move each segment inward without crossing an ordered obstacle. Processing the nearest
/// segments first lets movement on either side propagate toward the outside of the graph.
fn pack_toward_first_aligned_node(
    positions: &mut HashMap<usize, i64>,
    constraints: &[Constraint],
    anchor_segment: usize,
) {
    let anchor_position = positions[&anchor_segment];
    let segment_count = positions.len();
    let mut outgoing = vec![Vec::new(); segment_count];
    let mut incoming = vec![Vec::new(); segment_count];
    for constraint in constraints {
        outgoing[constraint.from].push((constraint.to, constraint.gap));
        incoming[constraint.to].push((constraint.from, constraint.gap));
    }
    let mut below: Vec<_> = positions
        .iter()
        .filter_map(|(&segment, &position)| (position < anchor_position).then_some(segment))
        .collect();
    // Segments sharing a position are taken in segment order, not in the map's order.
    below.sort_by_key(|&segment| (std::cmp::Reverse(positions[&segment]), segment));
    for segment in below {
        let upper_bound = outgoing[segment]
            .iter()
            .map(|&(successor, gap)| positions[&successor] - gap)
            .min()
            .unwrap_or(anchor_position);
        let new_position = anchor_position.min(upper_bound);
        if new_position > positions[&segment] {
            positions.insert(segment, new_position);
        }
    }

    let mut above: Vec<_> = positions
        .iter()
        .filter_map(|(&segment, &position)| (position > anchor_position).then_some(segment))
        .collect();
    above.sort_by_key(|&segment| (positions[&segment], segment));
    for segment in above {
        let lower_bound = incoming[segment]
            .iter()
            .map(|&(predecessor, gap)| positions[&predecessor] + gap)
            .max()
            .unwrap_or(anchor_position);
        let new_position = anchor_position.max(lower_bound);
        if new_position < positions[&segment] {
            positions.insert(segment, new_position);
        }
    }
    debug_assert!(constraints_are_satisfied(positions, constraints));
}

/// Group indices by transitive overlap of their perpendicular intervals.
///
/// Groups only prune candidate pairs; callers must still test direct overlap within a group.
fn overlap_groups<T>(items: &[T], perp: impl Fn(&T) -> Interval) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&item_index| perp(&items[item_index]).start);

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_end = i64::MIN;
    for i in order {
        let interval = perp(&items[i]);
        if !current.is_empty() && interval.start > current_end {
            groups.push(std::mem::take(&mut current));
            current_end = i64::MIN;
        }
        current_end = current_end.max(interval.end);
        current.push(i);
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

/// Build pairwise constraints for obstacles whose perpendicular extents overlap.
///
/// Each gap combines the pair's rectangular minimum with its transformed incoming free space.
fn collision_constraints(
    obstacles: &[Obstacle],
    axis: Axis,
    gap_policy: &GapPolicy,
    preserve_incoming_y_gaps: bool,
) -> Vec<Constraint> {
    let mut constraints = Vec::new();
    for group in overlap_groups(obstacles, |obstacle| obstacle.perp) {
        for (rank, &i) in group.iter().enumerate() {
            for &j in &group[rank + 1..] {
                // A stable total order (axis position, then index) on every pair,
                // not just a per-pair comparison, so the constraint graph — built
                // from many overlapping pairs, not a single sorted chain — stays
                // acyclic.
                let (i, j) = if (obstacles[i].axis_pos, i) <= (obstacles[j].axis_pos, j) {
                    (i, j)
                } else {
                    (j, i)
                };
                let (a, b) = (&obstacles[i], &obstacles[j]);
                if a.seg_id == b.seg_id {
                    continue;
                }
                if a.perp.start > b.perp.end || b.perp.start > a.perp.end {
                    continue;
                }
                let gap = constraint_distance(gap_policy, axis, a, b, preserve_incoming_y_gaps);
                constraints.push(Constraint {
                    from: a.seg_id,
                    to: b.seg_id,
                    gap,
                });
            }
        }
    }
    constraints
}

fn constraint_distance(
    gap_policy: &GapPolicy,
    axis: Axis,
    lower: &Obstacle,
    upper: &Obstacle,
    preserve_incoming_y_gaps: bool,
) -> i64 {
    let gap_transform = gap_policy.between(axis, lower.is_data, upper.is_data);
    required_distance(
        gap_transform,
        lower.incoming_axis_pos,
        upper.incoming_axis_pos,
        base_step(lower.axis_size, upper.axis_size) + lower.center_offset - upper.center_offset,
        axis == Axis::X || preserve_incoming_y_gaps,
    )
}

/// Snap each degree-one wormhole beside its neighbor after shared compaction settles, keeping the
/// data-to-data gap a door has to any other node, whatever kind of node that is.
fn snap_wormholes_to_neighbor(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    gap_policy: &GapPolicy,
    incoming_positions: &HashMap<NodeIndex, (i64, i64)>,
) {
    let wormhole_indices: Vec<NodeIndex> = graph
        .node_indices()
        .filter(|&node_index| matches!(graph[node_index].role, NodeRole::Wormhole(_)))
        .collect();
    for wormhole_index in wormhole_indices {
        let Some(neighbor_index) = graph.neighbors(wormhole_index).next() else {
            continue;
        };
        let distance = required_distance(
            gap_policy.data_data_x,
            incoming_positions[&wormhole_index].0,
            incoming_positions[&neighbor_index].0,
            base_step(
                Axis::X.size(&graph[wormhole_index]),
                Axis::X.size(&graph[neighbor_index]),
            ),
            true,
        );
        let neighbor_x = graph[neighbor_index].pos.x;
        let side = if graph[wormhole_index].pos.x <= neighbor_x {
            -1
        } else {
            1
        };
        graph[wormhole_index].pos.x = neighbor_x + side * distance;
    }
}

/// Write the solved placement back into the graph.
fn apply_axis(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    axis: Axis,
    solution: &AxisSolution,
) {
    for node_index in graph.node_indices().collect::<Vec<_>>() {
        let segment = solution.seg_of[&node_index];
        let value = solution.placement.centered[&segment];
        axis.set_pos(&mut graph[node_index], value);
    }
}

/// Re-snap the Sugiyama `layer` field of data nodes that were moved within
/// horizontal slack. Fully-constrained columns (`low == high`) keep their
/// layers and act as anchors; floating nodes adopt the layer of the nearest
/// anchor column, preferring the lower layer on distance ties. This keeps
/// cursor navigation consistent: vertical stacking partners that end up at
/// the same x share the same layer.
fn snap_layers_to_anchor_columns(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    solution: &AxisSolution,
) {
    let has_slack =
        |segment: usize| solution.placement.low[&segment] != solution.placement.high[&segment];

    let mut anchors: Vec<(i64, i32)> = graph
        .node_indices()
        .filter(|node_index| !has_slack(solution.seg_of[node_index]))
        .filter_map(|node_index| {
            let node = &graph[node_index];
            match node.role {
                NodeRole::Data(_) => node.layer.map(|layer| (node.pos.x, layer)),
                _ => None,
            }
        })
        .collect();
    if anchors.is_empty() {
        return;
    }
    anchors.sort_unstable();

    for node_index in graph.node_indices().collect::<Vec<_>>() {
        if !has_slack(solution.seg_of[&node_index]) {
            continue;
        }
        let node = &mut graph[node_index];
        if !matches!(node.role, NodeRole::Data(_)) || node.layer.is_none() {
            continue;
        }
        let snapped = anchors
            .iter()
            .map(|&(x, layer)| ((x - node.pos.x).abs(), layer))
            .min_by_key(|&(dist, layer)| (dist, layer))
            .map(|(_, layer)| layer);
        node.layer = snapped;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::{
        cross_coordinates::{align_layers, assign_cross_coordinates},
        edge_ports::{EdgePorts, PortedEdge},
        geometry::{LocalPos, WorldPos},
        layout::VerticalAnchor,
    };

    /// Compact both axes until stable while enforcing the requested rendered gaps.
    ///
    /// Alternating axes handles overlaps introduced by the preceding solve. Incoming coordinates
    /// remain the baseline for gap transforms, and data layers are re-snapped after each X solve.
    fn compact_layout(
        graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
        gap_policy: &GapPolicy,
    ) {
        compact_layout_with_vertical_placement(
            graph,
            gap_policy,
            VerticalPlacement::Balanced,
            None,
            LayoutMode::Rectilinear,
        );
    }

    /// The column gap for the edge between the east port of a node and the west port of the node
    /// in the next layer, which sit on one row, with hairpins on the given sides of the two nodes.
    fn column_gap_between_ports(first_east_hairpin: bool, second_west_hairpin: bool) -> i64 {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let first = graph.add_node(data_node(0, 0, 0, (5, 1), Some(0)));
        let second = graph.add_node(data_node(1, 10, 0, (5, 1), Some(1)));
        graph[first].hairpin_east = first_east_hairpin;
        graph[second].hairpin_west = second_west_hairpin;
        if first_east_hairpin {
            graph.add_edge(first, first, edge(0, 0));
        }
        if second_west_hairpin {
            graph.add_edge(second, second, edge(1, 1));
        }
        let mut port = |anchor: NodeIndex, x: i64, offset: i64| {
            let mut node = LayoutNode::new(NodeRole::Routing, LocalPos::new_xy(x, 0), (1, 1), None);
            node.side_port_anchor = Some(anchor);
            node.side_port_offset = offset;
            graph.add_node(node)
        };
        let east_port = port(first, 3, 3);
        let west_port = port(second, 7, -3);
        let incoming: HashMap<NodeIndex, (i64, i64)> = graph
            .node_indices()
            .map(|index| (index, (graph[index].pos.x, graph[index].pos.y)))
            .collect();
        curved_column_gap(
            &graph,
            &GapPolicy::default(),
            &incoming,
            (east_port, west_port),
        )
    }

    /// A routing node tied to its data node keeps the row offset the layout gave it, widened to
    /// the gap the policy asks between the two. Held at an offset the policy forbids, the tie and
    /// the collision between the pair contradict each other, the solve is rejected, and the
    /// rows stay as they were instead of being compacted.
    #[test]
    fn test_a_tethered_routing_node_keeps_the_gap_the_policy_asks_of_its_anchor() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let anchor = graph.add_node(data_node(0, 0, 5, (1, 1), Some(0)));
        let routing = graph.add_node(LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(0, 4),
            (1, 1),
            Some(0),
        ));
        graph[routing].row_tether = Some((anchor, -1));
        graph.add_edge(anchor, routing, edge(0, 0));
        let policy = GapPolicy {
            data_routing_y: |_| 1,
            ..GapPolicy::default()
        };

        compact_layout_with_vertical_placement(
            &mut graph,
            &policy,
            VerticalPlacement::Balanced,
            None,
            LayoutMode::Curved,
        );

        assert!(
            graph[anchor].pos.y - graph[routing].pos.y >= 2,
            "a data node and a routing node should be two rows apart under this policy, but are \
             at rows {} and {}",
            graph[anchor].pos.y,
            graph[routing].pos.y
        );
    }

    #[test]
    fn test_hairpins_facing_across_a_flat_edge_raise_its_minimum_gap_to_the_arc_reach_each() {
        let reach = HAIRPIN_ARC_RESERVED_CELLS;
        let plain = column_gap_between_ports(false, false);
        let one_side = column_gap_between_ports(true, false);
        let both_sides = column_gap_between_ports(true, true);
        assert!(one_side > plain);
        assert_eq!(both_sides - one_side, reach);
    }

    /// The cells between a node and the next node on its row, with a loop leaving the node's east
    /// side for a routing node `rows` rows below it.
    fn cells_beside_a_loop(rows: i64) -> i64 {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let anchor = graph.add_node(data_node(0, 0, 0, (3, 1), Some(0)));
        let neighbor = graph.add_node(data_node(1, 4, 0, (3, 1), Some(1)));
        let routing = graph.add_node(LayoutNode::new(
            NodeRole::Routing,
            LocalPos::new_xy(0, rows),
            (1, 1),
            Some(0),
        ));
        graph[routing].row_tether = Some((anchor, rows));
        graph.add_edge(anchor, neighbor, edge(0, 1));
        graph.add_edge(
            anchor,
            routing,
            LayoutEdge {
                bundle: vec![domain_edge(0, 1)],
                in_layer_side: Some(NodeSide::East),
            },
        );
        compact_layout_with_vertical_placement(
            &mut graph,
            &GapPolicy::default(),
            VerticalPlacement::Balanced,
            None,
            LayoutMode::Curved,
        );
        graph[neighbor].rect(WorldPos::ZERO).min.x - graph[anchor].rect(WorldPos::ZERO).max.x
    }

    #[test]
    fn test_a_loop_keeps_the_data_node_beside_it_past_its_bulge() {
        let (short, tall) = (cells_beside_a_loop(2), cells_beside_a_loop(12));
        assert!(
            tall > loopback_reach(12.0).ceil() as i64,
            "a loop 12 rows tall should have its bulge clear, but {tall} cells are left"
        );
        assert!(tall > short, "a taller loop should ask for more room");
    }

    #[test]
    fn test_top_anchors_use_upper_nodes_full_height_for_separation() {
        for height in [4, 9] {
            let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
            let lower = graph.add_node(data_node(0, 0, 0, (5, 3), Some(0)));
            let upper = graph.add_node(data_node(1, 0, 1, (5, height), Some(0)));
            for node in graph.node_weights_mut() {
                node.vertical_anchor = VerticalAnchor::Top;
            }
            assign_cross_coordinates(&mut graph, 1);
            assert_eq!(graph[upper].pos.y - graph[lower].pos.y, height as i64 + 1);
            align_layers(&mut graph, &HashSet::from([NodeIndex::new(0)]));
            assert_eq!(graph[lower].pos.y, 0);
            assert_eq!(graph[upper].pos.y, height as i64 + 1);
            compact_layout(&mut graph, &GapPolicy::default());
            let lower_rect = graph[lower].rect(WorldPos::ZERO);
            let upper_rect = graph[upper].rect(WorldPos::ZERO);
            assert_eq!(lower_rect.max.y, graph[lower].pos.y);
            assert_eq!(upper_rect.max.y, graph[upper].pos.y);
            assert_eq!(upper_rect.min.y - lower_rect.max.y, 2);
        }
    }

    #[test]
    fn test_top_anchored_annotation_blocks_wire_below_sequence() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let annotated = graph.add_node(data_node(0, 0, 0, (5, 6), Some(0)));
        graph[annotated].vertical_anchor = VerticalAnchor::Top;
        let left = graph.add_node(LayoutNode::routing(LocalPos::new_xy(-10, -10), (1, 1)));
        let right = graph.add_node(LayoutNode::routing(LocalPos::new_xy(10, -10), (1, 1)));
        graph.add_edge(left, right, edge(0, 1));
        compact_layout(&mut graph, &GapPolicy::default());
        assert_eq!(graph[left].pos.y, graph[right].pos.y);
        assert!(graph[left].pos.y < graph[annotated].rect(WorldPos::ZERO).min.y);
    }

    #[test]
    fn test_halves() {
        let h = halves(9);
        assert_eq!(h.lo, 5);
        assert_eq!(h.hi, 4);

        let h = halves(8);
        assert_eq!(h.lo, 4);
        assert_eq!(h.hi, 4);

        let h = halves(1);
        assert_eq!(h.lo, 1);
        assert_eq!(h.hi, 0);
    }

    #[test]
    fn test_base_step() {
        let step = base_step(9, 9);
        assert_eq!(step, 9); // hi + lo = 4 + 5

        let step = base_step(8, 8);
        assert_eq!(step, 8); // hi + lo = 4 + 4

        let step = base_step(9, 7);
        assert_eq!(step, 8); // hi(9) + lo(7) = 4 + 4
    }

    #[test]
    fn test_iterative_rounds_reuse_the_incoming_baseline() {
        let gap_policy = GapPolicy {
            data_data_x: |gap| gap.saturating_mul(2),
            ..GapPolicy::default()
        };
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let left = graph.add_node(data_node(0, 0, 0, (3, 1), Some(0)));
        let right = graph.add_node(data_node(1, 10, 0, (3, 1), Some(1)));
        graph.add_edge(left, right, edge(0, 1));

        compact_layout(&mut graph, &gap_policy);

        assert_eq!(graph[left].pos.x.abs_diff(graph[right].pos.x), 17);
    }

    #[test]
    fn test_tight_vertical_placement_packs_both_sides_of_anchor() {
        let gap_policy = GapPolicy {
            data_data_y: |gap| gap.max(3),
            ..GapPolicy::default()
        };
        let mut balanced = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let first = balanced.add_node(data_node(0, 0, 0, (1, 1), Some(0)));
        let middle = balanced.add_node(data_node(1, 0, 4, (1, 1), Some(0)));
        let last = balanced.add_node(data_node(2, 0, 10, (1, 1), Some(0)));
        let mut tight = balanced.clone();

        compact_layout_with_vertical_placement(
            &mut balanced,
            &gap_policy,
            VerticalPlacement::Balanced,
            None,
            LayoutMode::Rectilinear,
        );
        compact_layout_with_vertical_placement(
            &mut tight,
            &gap_policy,
            VerticalPlacement::Tight,
            Some(middle),
            LayoutMode::Rectilinear,
        );

        assert_eq!(
            (
                balanced[first].pos.y,
                balanced[middle].pos.y,
                balanced[last].pos.y
            ),
            (0, 4, 10)
        );
        assert_eq!(tight[middle].pos.y - tight[first].pos.y, 4);
        assert_eq!(tight[last].pos.y - tight[middle].pos.y, 4);
    }

    #[test]
    fn test_unconnected_wormhole_counts_as_data_for_gap_policy() {
        let gap_policy = GapPolicy {
            data_data_x: |_| 2,
            data_routing_x: |_| 0,
            routing_routing_x: |_| 0,
            ..GapPolicy::default()
        };
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let boundary = graph.add_node(data_node(0, 0, 0, (1, 1), Some(0)));
        let wormhole = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(NodeIndex::new(1)),
            LocalPos::new_xy(1, 0),
            (1, 1),
            None,
        ));

        compact_layout(&mut graph, &gap_policy);

        assert_eq!(graph[boundary].pos.x.abs_diff(graph[wormhole].pos.x), 3);
    }

    #[test]
    fn test_connected_wormhole_stays_within_data_data_x_of_routing_neighbor() {
        let gap_policy = GapPolicy {
            data_data_x: |_| 1,
            data_routing_x: |_| 0,
            routing_routing_x: |gap| gap,
            ..GapPolicy::default()
        };
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();
        let wormhole = graph.add_node(LayoutNode::new(
            NodeRole::Wormhole(NodeIndex::new(1)),
            LocalPos::new_xy(0, 0),
            (1, 1),
            None,
        ));
        let neighbor = graph.add_node(LayoutNode::routing(LocalPos::new_xy(100, 0), (1, 1)));
        let vertical_anchor =
            graph.add_node(LayoutNode::routing(LocalPos::new_xy(100, 10), (1, 1)));
        let left_anchor = graph.add_node(LayoutNode::routing(LocalPos::new_xy(0, 10), (1, 1)));
        graph.add_edge(wormhole, neighbor, edge(0, 1));
        graph.add_edge(neighbor, vertical_anchor, edge(0, 1));
        graph.add_edge(left_anchor, vertical_anchor, edge(0, 1));

        compact_layout(&mut graph, &gap_policy);

        assert_eq!(graph[wormhole].pos.x.abs_diff(graph[neighbor].pos.x), 2);
    }

    #[test]
    fn test_occupied_extent_matches_rect_convention() {
        // Odd size: symmetric
        let extent = occupied_extent(10, 3);
        assert_eq!((extent.start, extent.end), (9, 11));

        // Even size: extends one cell further in the positive direction
        let extent = occupied_extent(10, 4);
        assert_eq!((extent.start, extent.end), (9, 12));

        // Unit size occupies a single cell
        let extent = occupied_extent(10, 1);
        assert_eq!((extent.start, extent.end), (10, 10));
    }

    fn data_node(
        domain: usize,
        x: i64,
        y: i64,
        size: (u64, u64),
        layer: Option<i32>,
    ) -> LayoutNode {
        LayoutNode::data(NodeIndex::new(domain), LocalPos::new_xy(x, y), size, layer)
    }

    fn edge(domain_a: usize, domain_b: usize) -> LayoutEdge {
        LayoutEdge::new(domain_edge(domain_a, domain_b))
    }

    fn domain_edge(domain_a: usize, domain_b: usize) -> PortedEdge<NodeIndex> {
        PortedEdge::new(
            NodeIndex::new(domain_a),
            NodeIndex::new(domain_b),
            EdgePorts::default(),
        )
    }

    /// Miniature bypass-arc scenario: a wide node D rides an arc above a row
    /// containing a wide grid node W.
    ///
    /// ```text
    ///   ╭──DDDDDD──╮
    ///   │          │
    ///   A WWWW...W B
    /// ```
    ///
    /// Solved x positions: the corner columns are pinned by W through A/B —
    /// both A/B and W are data nodes, so their pair gets the data-data X
    /// gap (1 in the default policy) on top of base_step(1,21)=11, landing W's column 12 away on
    /// each side — while D (routing-to-data, no floor) floats in [4, 21] and
    /// must be centered at 12.
    #[test]
    fn test_wide_node_centered_within_arc_slack() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        let c1 = graph.add_node(LayoutNode::routing(LocalPos::new_xy(0, 0), (1, 1)));
        let d = graph.add_node(data_node(0, 3, 0, (6, 1), Some(1)));
        let c2 = graph.add_node(LayoutNode::routing(LocalPos::new_xy(25, 0), (1, 1)));
        let a = graph.add_node(data_node(1, 0, 4, (1, 1), Some(0)));
        let w = graph.add_node(data_node(2, 12, 4, (21, 1), Some(1)));
        let b = graph.add_node(data_node(3, 25, 4, (1, 1), Some(2)));

        graph.add_edge(c1, d, edge(1, 0));
        graph.add_edge(d, c2, edge(0, 3));
        graph.add_edge(c1, a, edge(1, 1));
        graph.add_edge(c2, b, edge(3, 3));
        graph.add_edge(a, w, edge(1, 2));
        graph.add_edge(w, b, edge(2, 3));

        compact_layout(&mut graph, &GapPolicy::default());

        assert_eq!(graph[a].pos.x, 0);
        assert_eq!(graph[w].pos.x, 12);
        assert_eq!(graph[b].pos.x, 24);
        assert_eq!(graph[c2].pos.x, 24);

        // D floats in its slack range; centered placement is the midpoint.
        assert_eq!(graph[d].pos.x, 11);

        // D occupies [9, 14]: 8 free cells on the left arc, 9 on the right —
        // the 1-cell asymmetry is inherent to the odd total slack.
        let extent = occupied_extent(graph[d].pos.x, 6);
        let left_dashes = extent.start - graph[c1].pos.x - 1;
        let right_dashes = graph[c2].pos.x - extent.end - 1;
        assert!((left_dashes - right_dashes).abs() <= 2);

        // Vertical dead space between the rows is compacted to min_gap.
        assert_eq!(graph[c1].pos.y, 0);
        assert_eq!(graph[a].pos.y, 2);

        // D had slack, so its layer snaps to the nearest anchor column (W).
        assert_eq!(graph[d].layer, Some(1));
    }

    /// A row already at minimum spacing must not move.
    #[test]
    fn test_tight_row_unchanged() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        // Widths 5 with a requested data-data gap of 1: centers base_step(5,5)+1 = 6 apart.
        let n0 = graph.add_node(data_node(0, 0, 0, (5, 1), Some(0)));
        let n1 = graph.add_node(data_node(1, 6, 0, (5, 1), Some(1)));
        let n2 = graph.add_node(data_node(2, 12, 0, (5, 1), Some(2)));
        graph.add_edge(n0, n1, edge(0, 1));
        graph.add_edge(n1, n2, edge(1, 2));

        compact_layout(&mut graph, &GapPolicy::default());

        assert_eq!(graph[n0].pos.x, 0);
        assert_eq!(graph[n1].pos.x, 6);
        assert_eq!(graph[n2].pos.x, 12);
        // No slack anywhere, so layers are untouched.
        assert_eq!(graph[n1].layer, Some(1));
    }

    /// Oversized vertical gaps shrink to the minimum spacing.
    #[test]
    fn test_vertical_dead_space_removed() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        let top = graph.add_node(data_node(0, 0, 0, (1, 1), Some(0)));
        let bottom = graph.add_node(data_node(1, 0, 10, (1, 1), Some(0)));
        graph.add_edge(top, bottom, edge(0, 1));

        compact_layout(&mut graph, &GapPolicy::default());

        assert_eq!(graph[top].pos.y, 0);
        assert_eq!(graph[bottom].pos.y, 2);
    }

    /// A vertical edge passing through a row is an obstacle: the row's nodes
    /// keep a width-aware distance from the crossing column.
    #[test]
    fn test_crossing_edge_blocks_row_nodes() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        // Vertical edge from (10, 0) to (10, 4) crossing the row at y=2.
        let top = graph.add_node(data_node(0, 10, 0, (1, 1), Some(1)));
        let bottom = graph.add_node(data_node(1, 10, 4, (1, 1), Some(1)));
        graph.add_edge(top, bottom, edge(0, 1));

        // Row at y=2: two nodes on either side of the crossing.
        let left = graph.add_node(data_node(2, 0, 2, (5, 1), Some(0)));
        let right = graph.add_node(data_node(3, 20, 2, (5, 1), Some(2)));
        graph.add_edge(left, right, edge(2, 3));

        compact_layout(&mut graph, &GapPolicy::default());

        // The crossing column must stay strictly between the row nodes with
        // a one-cell clearance from each label: base_step(5,1)+1 = 4 from the
        // left center and base_step(1,5)+1 = 4 to the right center.
        let line_x = graph[top].pos.x;
        assert_eq!(graph[top].pos.x, graph[bottom].pos.x, "edge stays vertical");
        assert!(line_x - graph[left].pos.x >= 4);
        assert!(graph[right].pos.x - line_x >= 4);
    }

    /// A diamond whose two middle-layer branches have very different heights. The size-aware
    /// cross-coordinate assignment must (a) separate the branches by their real-height minimum,
    /// not a unit-size gap, and (b) center the shared source and sink on the midpoint between the
    /// branches. A uniform-height diamond cannot distinguish this from a size-blind pass, which is
    /// why the branches here are 5x9 and 5x3.
    #[test]
    fn test_cross_coordinates_center_between_uneven_branches() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        // Layer columns: source at x=0, the two branches at x=1, sink at x=2. Initial y only
        // fixes the within-layer order (tall branch above short branch).
        let source = graph.add_node(data_node(0, 0, 5, (5, 3), Some(0)));
        let tall = graph.add_node(data_node(1, 1, 0, (5, 9), Some(1)));
        let short = graph.add_node(data_node(2, 1, 20, (5, 3), Some(1)));
        let sink = graph.add_node(data_node(3, 2, 5, (5, 3), Some(2)));

        graph.add_edge(source, tall, edge(0, 1));
        graph.add_edge(source, short, edge(0, 2));
        graph.add_edge(tall, sink, edge(1, 3));
        graph.add_edge(short, sink, edge(2, 3));

        assign_cross_coordinates(&mut graph, 1);

        // The branches keep their order and are separated by their real-height minimum step
        // (base_step(9, 3) + min_gap = 6 + 1 = 7), well above the unit-size gap of 2.
        let branch_gap = graph[short].pos.y - graph[tall].pos.y;
        assert_eq!(branch_gap, base_step(9, 3) + 1);

        // The source and sink center on the midpoint between the two branches, and on each other.
        // The true midpoint (0 + 7) / 2 = 3.5 is a half cell; round the same way the assignment
        // does rather than truncating, since the branch gap here is odd by construction.
        let midpoint = ((graph[tall].pos.y + graph[short].pos.y) as f64 / 2.0).round() as i64;
        assert_eq!(graph[source].pos.y, midpoint);
        assert_eq!(graph[sink].pos.y, midpoint);
        assert_eq!(graph[source].pos.y, graph[sink].pos.y);
    }

    /// A long edge routed through a dummy stays straight even when a tall real node shares the
    /// dummy's column: the dummy (top priority) holds the source-sink line and pushes the tall
    /// node aside rather than bending toward it.
    #[test]
    fn test_cross_coordinates_straighten_long_edge_past_tall_node() {
        let mut graph = StableGraph::<LayoutNode, LayoutEdge, Undirected, u32>::default();

        // source -> dummy -> sink is the only edge path; the tall node just occupies the middle
        // column above nothing, so its only interaction is being displaced by the dummy.
        let source = graph.add_node(data_node(0, 0, 0, (5, 3), Some(0)));
        let dummy = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 0), (1, 1)));
        let tall = graph.add_node(data_node(1, 1, 10, (5, 15), Some(1)));
        let sink = graph.add_node(data_node(2, 2, 0, (5, 3), Some(2)));

        graph.add_edge(source, dummy, edge(0, 0));
        graph.add_edge(dummy, sink, edge(0, 2));

        assign_cross_coordinates(&mut graph, 1);

        // The dummy keeps the source-sink edge straight: all three share one y.
        assert_eq!(graph[source].pos.y, graph[dummy].pos.y);
        assert_eq!(graph[dummy].pos.y, graph[sink].pos.y);
        // The tall node kept the within-layer order (dummy above it) and was pushed clear.
        assert!(graph[tall].pos.y > graph[dummy].pos.y);
    }
}
