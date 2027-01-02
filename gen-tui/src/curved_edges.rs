//! Curved edge planning, the counterpart of the rectilinear router.
//!
//! Curved edges keep the Sugiyama layers and dummy nodes but skip `edge_router`. A loop has no
//! vertex of its own: it is the in-layer segment between a data node and the routing node beside
//! it, which records the side the loop bulges toward (see `curved_bends`).
//! The buffer holds only nodes; each edge is reported as an [`OverlayPrimitive`](crate::overlay_primitive::OverlayPrimitive) in buffer cell units,
//! and the caller draws the primitives at pixel resolution (see `pixel_overlay`).

use std::collections::HashMap;

use ratatui::style::Color;

use crate::{
    edge_offsets::{EDGE_OFFSET_ROWS, EndOffsets, leaving_direction},
    edge_ports::NodeSide,
    geometry::{WorldPos, WorldRect},
    highlight_style::LineStyle,
    layout::{LayoutNode, NodeRole},
    overlay_primitive::{BezierCurve, StraightSegment},
    routed_window_graph::RoutedWindowGraph,
};

/// Build the S-curve of an ordinary edge: a cubic with horizontal tangents at both ends and
/// handles extending halfway toward the opposite endpoint.
pub(crate) fn bezier_curve(
    from: (f64, f64),
    to: (f64, f64),
    color: Color,
    line_style: LineStyle,
) -> BezierCurve {
    let midpoint_x = (from.0 + to.0) / 2.0;
    BezierCurve {
        from,
        control1: (midpoint_x, from.1),
        control2: (midpoint_x, to.1),
        to,
        color,
        line_style,
    }
}

/// Which way a loopback bulges away from the data node it leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopbackSide {
    Right,
    Left,
}

impl From<NodeSide> for LoopbackSide {
    fn from(side: NodeSide) -> Self {
        match side {
            NodeSide::East => Self::Right,
            NodeSide::West => Self::Left,
        }
    }
}

/// Cells a loopback bulges away from its anchor, for a return run `height` rows from its start.
/// The turnaround is a semicircle, so its radius grows with the distance it spans. Loops that
/// leave one side of a node share their start, and a bulge that stopped growing past some span
/// would draw the loops of neighboring rows on top of each other; growing with the span keeps
/// them nested.
pub(crate) fn loopback_reach(height: f64) -> f64 {
    height / 2.0
}

/// The turnaround of a loopback: a cubic that leaves `start` horizontally toward `side`, reverses
/// direction, and finishes back at `start`'s X on the row `return_y`, tangent to the horizontal
/// return run that continues from there. With the row separation `h`, handles reach `2h / 3` and the curve bulges `h / 2`. The loop depends only on the
/// anchor and the return row.
pub(crate) fn loopback_curve(
    start: (f64, f64),
    return_y: f64,
    side: LoopbackSide,
    color: Color,
    line_style: LineStyle,
) -> BezierCurve {
    let handle = 4.0 * loopback_reach((return_y - start.1).abs()) / 3.0;
    let handle_x = match side {
        LoopbackSide::Right => start.0 + handle,
        LoopbackSide::Left => start.0 - handle,
    };
    BezierCurve {
        from: start,
        control1: (handle_x, start.1),
        control2: (handle_x, return_y),
        to: (start.0, return_y),
        color,
        line_style,
    }
}

/// A loopback in continuous world coordinates, found from the in-layer segment that carries it.
struct Loopback {
    side: LoopbackSide,
    /// Where the straight departure from the anchor meets the turnaround.
    start: (f64, f64),
    anchor_end: (f64, f64),
    /// Where the straight return run meets the routing node the loop returns to.
    return_end: (f64, f64),
}

/// The loop that leaves the data node `anchor` on `side` and returns on the row of the routing
/// node `returning`. Without a data node as its anchor (it became a junction) a segment is not a
/// recognizable loop, and its edge stays an ordinary S-curve.
fn loopback_at(
    routed_window_graph: &RoutedWindowGraph,
    (anchor, returning): (WorldPos, WorldPos),
    side: NodeSide,
    content_rects: &HashMap<WorldPos, WorldRect>,
) -> Option<Loopback> {
    let anchor_node = routed_window_graph.node_data_by_pos.get(&anchor)?;
    let returning_node = routed_window_graph.node_data_by_pos.get(&returning)?;
    if !matches!(anchor_node.role, NodeRole::Data(_)) {
        return None;
    }
    let loopback_side = LoopbackSide::from(side);
    let outward = match loopback_side {
        LoopbackSide::Right => 1,
        LoopbackSide::Left => -1,
    };
    // The anchor attaches on the border the loop leaves from, as if the loop's far end were a
    // cell beside it.
    let anchor_end = attach(
        (anchor, anchor_node),
        WorldPos::new(anchor.x + outward, anchor.y),
        content_rects.get(&anchor),
    );
    let return_end = attach(
        (returning, returning_node),
        anchor,
        content_rects.get(&returning),
    );
    let bend_x = match loopback_side {
        LoopbackSide::Right => anchor_end.0.max(return_end.0) + 1.0,
        LoopbackSide::Left => anchor_end.0.min(return_end.0) - 1.0,
    };
    Some(Loopback {
        side: loopback_side,
        start: (bend_x, anchor_end.1),
        anchor_end,
        return_end,
    })
}

/// An edge's cubic together with whether it is a loopback turnaround.
pub(crate) struct RoutedCurve {
    pub(crate) curve: BezierCurve,
    /// A horizontal departure from a loopback's anchor to its outward bend.
    pub(crate) stub: Option<StraightSegment>,
    /// The straight run from a loopback's outward bend to the routing node it returns to.
    pub(crate) return_run: Option<BezierCurve>,
}

/// Build the cubic for an edge, including loopback routing and its optional departure stub and
/// return run. `loop_side` is the side a loopback bulges toward when the edge is the in-layer
/// segment that carries one (see [`RoutedWindowGraph::lateral_sides`]); a loop segment is drawn
/// once for each of its sides, from the end the loop leaves the anchor on. An ordinary S-curve ends
/// `offsets` rows from its attachment rows, which keeps opposite edges apart (see
/// [`crate::edge_offsets`]); a loopback and the span of a contracted self-link meet the rows their
/// offsets give them, and a hairpin ignores them.
pub(crate) fn routed_edge_curve(
    routed_window_graph: &RoutedWindowGraph,
    source: (WorldPos, &LayoutNode),
    target: (WorldPos, &LayoutNode),
    content_rects: &HashMap<WorldPos, WorldRect>,
    offsets: EndOffsets,
    (color, line_style): (Color, LineStyle),
    loop_side: Option<NodeSide>,
) -> RoutedCurve {
    loop_side
        .and_then(|side| {
            loopback_edge_curve(
                routed_window_graph,
                (source, target),
                side,
                content_rects,
                offsets,
                (color, line_style),
            )
        })
        .or_else(|| {
            self_link_span_curve(
                routed_window_graph,
                (source, target),
                content_rects,
                offsets,
                (color, line_style),
            )
        })
        .or_else(|| hairpin_edge_bend(routed_window_graph, source, target, color, line_style))
        .unwrap_or_else(|| {
            let (mut from, mut to) = segment_endpoints(source, target, content_rects);
            from.1 += offsets.first;
            to.1 += offsets.second;
            RoutedCurve {
                curve: bezier_curve(from, to, color, line_style),
                stub: None,
                return_run: None,
            }
        })
}

/// The room, in cells, a layout keeps free beside a node side that has a hairpin. Neighboring
/// loops may extend beyond this reservation, leaving a small gap between facing hairpins.
pub(crate) const HAIRPIN_ARC_RESERVED_CELLS: i64 = 3;

/// How far, in cells, each of the two straight pieces of a hairpin runs beside its node. The
/// returning one carries the arrowhead, and the leaving one matches it so the loop is symmetric.
const HAIRPIN_STRAIGHT_CELLS: f64 = 0.75;

/// How far, in cells, the sigmoid between a straight piece and the bend runs.
const HAIRPIN_SIGMOID_CELLS: f64 = 1.0;

/// How far above and below the attachment row, in rows, the bend of a hairpin reaches. The bend
/// is a semicircle of this radius. It stops just short of half a row so that its stroke stays
/// inside the row.
const HAIRPIN_BEND_REACH_ROWS: f64 = 0.45;

/// A logical cell is 10 by 22 pixels (see `RasterConfig`), so a distance in rows is this many
/// times as long in cells. It makes the bend round and not an ellipse.
const HAIRPIN_CELLS_PER_ROW: f64 = 22.0 / 10.0;

/// A hairpin, an edge that leaves a side of a node and returns to the same side, drawn as five
/// pieces: a straight leg on the row an edge leaving that side runs on, a sigmoid out to
/// [`HAIRPIN_BEND_REACH_ROWS`] beyond the attachment row, a semicircle round the far end, a
/// sigmoid back in, and a straight leg on the row an arriving edge runs on. The two legs stay
/// apart from each other and merge with the other edges of the side that travel the same way
/// (see [`crate::edge_offsets`]). World y grows upward.
pub(crate) struct HairpinLoop {
    pub(crate) leaving_leg: StraightSegment,
    pub(crate) outward: BezierCurve,
    pub(crate) bend: BezierCurve,
    pub(crate) inward: BezierCurve,
    pub(crate) returning_leg: StraightSegment,
    /// Where the returning leg meets the node's flank, which is where its arrowhead goes.
    pub(crate) tip: (f64, f64),
    /// Direction of travel into the node.
    pub(crate) arrival: (f64, f64),
}

/// The loop of a data node's hairpin, attached to its visible side.
pub(crate) fn hairpin_loop(
    (position, node): (WorldPos, &LayoutNode),
    side: NodeSide,
    content_rects: &HashMap<WorldPos, WorldRect>,
    (color, line_style): (Color, LineStyle),
) -> HairpinLoop {
    let direction = if side == NodeSide::West { -1.0 } else { 1.0 };
    let (x, row) = attach(
        (position, node),
        WorldPos::new(position.x + direction as i64, position.y),
        content_rects.get(&position),
    );
    let leaving_sign = leaving_direction(side);
    let leaving_row = row + leaving_sign * EDGE_OFFSET_ROWS;
    let returning_row = row - leaving_sign * EDGE_OFFSET_ROWS;
    let top_row = row + leaving_sign * HAIRPIN_BEND_REACH_ROWS;
    let bottom_row = row - leaving_sign * HAIRPIN_BEND_REACH_ROWS;
    let straight_end = x + direction * HAIRPIN_STRAIGHT_CELLS;
    let bend_x = straight_end + direction * HAIRPIN_SIGMOID_CELLS;
    let radius = HAIRPIN_BEND_REACH_ROWS * HAIRPIN_CELLS_PER_ROW;
    let segment = |from, to| StraightSegment {
        from,
        to,
        color,
        line_style,
    };
    // An S-curve with level tangents at both ends, like the curve of an ordinary edge.
    let sigmoid = |(from_x, from_y): (f64, f64), (to_x, to_y): (f64, f64)| {
        let middle_x = (from_x + to_x) / 2.0;
        BezierCurve {
            from: (from_x, from_y),
            control1: (middle_x, from_y),
            control2: (middle_x, to_y),
            to: (to_x, to_y),
            color,
            line_style,
        }
    };
    // A symmetric cubic reaches three quarters of the way to its controls at its middle.
    let control_x = bend_x + direction * radius / 0.75;
    HairpinLoop {
        leaving_leg: segment((x, leaving_row), (straight_end, leaving_row)),
        outward: sigmoid((straight_end, leaving_row), (bend_x, top_row)),
        bend: BezierCurve {
            from: (bend_x, top_row),
            control1: (control_x, top_row),
            control2: (control_x, bottom_row),
            to: (bend_x, bottom_row),
            color,
            line_style,
        },
        inward: sigmoid((bend_x, bottom_row), (straight_end, returning_row)),
        returning_leg: segment((straight_end, returning_row), (x, returning_row)),
        tip: (x, returning_row),
        arrival: (-direction, 0.0),
    }
}

/// How far, in cells, the bend at the end of a hairpin reaches past the flat edges it joins, for
/// each row between them. A cell is about twice as tall as it is wide, so a bend two rows tall
/// reads as a semicircle when it reaches two cells.
const HAIRPIN_EDGE_BEND_REACH_PER_ROW: f64 = 1.0;

/// The bend that closes a hairpin at the far end of its lane: the edge between the two routing
/// nodes there, which lie in one column and carry only a self-edge. It starts and
/// ends flat, bulging away from the flat edges that reach it, so it continues them as a semicircle.
fn hairpin_edge_bend(
    routed_window_graph: &RoutedWindowGraph,
    (source, source_node): (WorldPos, &LayoutNode),
    (target, target_node): (WorldPos, &LayoutNode),
    color: Color,
    line_style: LineStyle,
) -> Option<RoutedCurve> {
    let between_routing_nodes = matches!(source_node.role, NodeRole::Routing)
        && matches!(target_node.role, NodeRole::Routing);
    if !between_routing_nodes || source.x != target.x || source.y == target.y {
        return None;
    }
    let bundle = routed_window_graph.graph.edge_weight(source, target)?;
    if bundle.is_empty() || !bundle.iter().all(|entry| entry.source == entry.target) {
        return None;
    }
    let inward = routed_window_graph
        .neighbors(source)
        .find(|&neighbor| neighbor != target)?;
    let direction = if inward.x < source.x { 1.0 } else { -1.0 };
    // A cubic with both handles this far out reaches three quarters of the way to them.
    let rows = (source.y - target.y).abs() as f64;
    let handle = direction * rows * HAIRPIN_EDGE_BEND_REACH_PER_ROW * 4.0 / 3.0;
    let from = (source.x as f64 + 0.5, source.y as f64 + 0.5);
    let to = (target.x as f64 + 0.5, target.y as f64 + 0.5);
    Some(RoutedCurve {
        curve: BezierCurve {
            from,
            control1: (from.0 + handle, from.1),
            control2: (to.0 + handle, to.1),
            to,
            color,
            line_style,
        },
        stub: None,
        return_run: None,
    })
}

/// Join the two turnaround ends of a contracted self-link, the routing nodes that each loop of
/// one data node returns to, without extending toward either.
fn self_link_span_curve(
    routed_window_graph: &RoutedWindowGraph,
    ((source, source_node), (target, target_node)): (
        (WorldPos, &LayoutNode),
        (WorldPos, &LayoutNode),
    ),
    content_rects: &HashMap<WorldPos, WorldRect>,
    offsets: EndOffsets,
    (color, line_style): (Color, LineStyle),
) -> Option<RoutedCurve> {
    let between_routing_nodes = matches!(source_node.role, NodeRole::Routing)
        && matches!(target_node.role, NodeRole::Routing);
    let bundle = routed_window_graph.graph.edge_weight(source, target)?;
    if !between_routing_nodes
        || bundle.is_empty()
        || !bundle.iter().all(|entry| entry.source == entry.target)
    {
        return None;
    }
    let anchor = routed_window_graph.neighbors(source).find(|&neighbor| {
        neighbor != target
            && !routed_window_graph
                .lateral_sides(neighbor, source)
                .is_empty()
            && !routed_window_graph
                .lateral_sides(neighbor, target)
                .is_empty()
    })?;
    let loop_returning_to = |returning| {
        let [side] = routed_window_graph.lateral_sides(anchor, returning) else {
            return None;
        };
        loopback_at(
            routed_window_graph,
            (anchor, returning),
            *side,
            content_rects,
        )
    };
    let first = loop_returning_to(target)?;
    let second = loop_returning_to(source)?;
    if first.side == second.side {
        return None;
    }
    // The span meets the return ends of the two loops on the rows their offsets give them, the
    // first loop returning to the target end and the second to the source end.
    Some(RoutedCurve {
        curve: straight_bezier(
            (first.start.0, first.return_end.1 + offsets.second),
            (second.start.0, second.return_end.1 + offsets.first),
            color,
            line_style,
        ),
        stub: None,
        return_run: None,
    })
}

/// The loop that the in-layer segment between a data node and the routing node beside it carries
/// toward `side`: the turnaround and the stub from its anchor, and the straight run back to the
/// routing node unless that node is an end of a contracted self-link, whose span the loop does not
/// run to. The turnaround is traced outward from its anchor, so it is reversed when the edge
/// starts at the routing node; the return run is traced from the routing node.
fn loopback_edge_curve(
    routed_window_graph: &RoutedWindowGraph,
    ((source, source_node), (target, target_node)): (
        (WorldPos, &LayoutNode),
        (WorldPos, &LayoutNode),
    ),
    side: NodeSide,
    content_rects: &HashMap<WorldPos, WorldRect>,
    offsets: EndOffsets,
    (color, line_style): (Color, LineStyle),
) -> Option<RoutedCurve> {
    let (anchor, returning) = if matches!(source_node.role, NodeRole::Data(_)) {
        (source, target)
    } else if matches!(target_node.role, NodeRole::Data(_)) {
        (target, source)
    } else {
        return None;
    };
    let mut loopback = loopback_at(
        routed_window_graph,
        (anchor, returning),
        side,
        content_rects,
    )?;
    // The loop's two ends sit on the rows their edge's offsets give them, so the straight run
    // beyond the routing node continues the curve it came from.
    let offset_at = |position: WorldPos| {
        if position == source {
            offsets.first
        } else {
            offsets.second
        }
    };
    loopback.anchor_end.1 += offset_at(anchor);
    loopback.start.1 += offset_at(anchor);
    loopback.return_end.1 += offset_at(returning);
    let turnaround = loopback_curve(
        loopback.start,
        loopback.return_end.1,
        loopback.side,
        color,
        line_style,
    );
    let stub = StraightSegment {
        from: loopback.anchor_end,
        to: loopback.start,
        color,
        line_style,
    };
    let ends_a_span = routed_window_graph.neighbors(returning).any(|neighbor| {
        neighbor != anchor
            && !routed_window_graph
                .lateral_sides(anchor, neighbor)
                .is_empty()
    });
    let return_run = (!ends_a_span).then(|| {
        let corner = (loopback.start.0, loopback.return_end.1);
        let run = straight_bezier(corner, loopback.return_end, color, line_style);
        if source == returning {
            run
        } else {
            run.reversed()
        }
    });
    Some(RoutedCurve {
        curve: if source == anchor {
            turnaround
        } else {
            turnaround.reversed()
        },
        stub: Some(stub),
        return_run,
    })
}

/// Build a cubic whose control points lie on the straight segment between its endpoints.
pub(crate) fn straight_bezier(
    from: (f64, f64),
    to: (f64, f64),
    color: Color,
    line_style: LineStyle,
) -> BezierCurve {
    let interpolate = |fraction: f64| {
        (
            from.0 + (to.0 - from.0) * fraction,
            from.1 + (to.1 - from.1) * fraction,
        )
    };
    BezierCurve {
        from,
        control1: interpolate(1.0 / 3.0),
        control2: interpolate(2.0 / 3.0),
        to,
        color,
        line_style,
    }
}

/// The ends of the straight line for the edge between `from` and `to`, in continuous world
/// coordinates (cell `(x, y)` spans `[x, x + 1) x [y, y + 1)`, y up). A line leaves a data or
/// wormhole node from the border facing the other end, at its attachment row. Routing nodes are
/// met at their centers, so a chain of flat edges through them is one continuous line;
/// a side port is met on its outer face so that the edge between it and its node is flat.
pub(crate) fn segment_endpoints(
    from: (WorldPos, &LayoutNode),
    to: (WorldPos, &LayoutNode),
    content_rects: &HashMap<WorldPos, WorldRect>,
) -> ((f64, f64), (f64, f64)) {
    (
        attach(from, to.0, content_rects.get(&from.0)),
        attach(to, from.0, content_rects.get(&to.0)),
    )
}

fn attach(
    (position, node): (WorldPos, &LayoutNode),
    other: WorldPos,
    content: Option<&WorldRect>,
) -> (f64, f64) {
    let row = position.y as f64 + 0.5;
    match node.role {
        NodeRole::Data(_) | NodeRole::Wormhole(_) => {
            let rect = content
                .copied()
                .unwrap_or_else(|| node.vertical_anchor.rect(position, node.size));
            let column = match other.x.cmp(&position.x) {
                core::cmp::Ordering::Greater => rect.max.x as f64 + 1.0,
                core::cmp::Ordering::Less => rect.min.x as f64,
                core::cmp::Ordering::Equal => position.x as f64 + 0.5,
            };
            (column, row)
        }
        NodeRole::Routing if node.side_port_anchor.is_some() => {
            // A side port is met on the face away from its node. The edge between the node and
            // the port then runs flat for the whole port cell, and the sigmoid to the next layer
            // starts after that padding instead of at the port's center.
            let outer_face = if node.side_port_offset > 0 { 1.0 } else { 0.0 };
            (position.x as f64 + outer_face, row)
        }
        NodeRole::Routing | NodeRole::Source | NodeRole::Sink => (position.x as f64 + 0.5, row),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use petgraph::graph::NodeIndex;
    use ratatui::style::Color;

    use super::{
        BezierCurve, LoopbackSide, RoutedCurve, hairpin_loop, loopback_curve, loopback_reach,
        routed_edge_curve, segment_endpoints,
    };
    use crate::{
        edge_offsets::{EDGE_OFFSET_ROWS, EndOffsets},
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::{LocalPos, WorldPos, WorldRect},
        highlight_style::LineStyle,
        layout::{LayoutNode, NodeRole},
        overlay_primitive::StraightSegment,
        routed_window_graph::RoutedWindowGraph,
    };

    /// Sample a cubic at evenly spaced parameter values.
    fn sample_bezier(curve: &BezierCurve, steps: usize) -> Vec<(f64, f64)> {
        (0..=steps)
            .map(|step| {
                let t = step as f64 / steps as f64;
                let inverse = 1.0 - t;
                let weights = (
                    inverse.powi(3),
                    3.0 * inverse.powi(2) * t,
                    3.0 * inverse * t.powi(2),
                    t.powi(3),
                );
                (
                    weights.0 * curve.from.0
                        + weights.1 * curve.control1.0
                        + weights.2 * curve.control2.0
                        + weights.3 * curve.to.0,
                    weights.0 * curve.from.1
                        + weights.1 * curve.control1.1
                        + weights.2 * curve.control2.1
                        + weights.3 * curve.to.1,
                )
            })
            .collect()
    }

    #[test]
    fn test_edges_attach_to_sequence_instead_of_annotation_margins() {
        let source_position = WorldPos::new(0, 0);
        let target_position = WorldPos::new(80, 5);
        let source = LayoutNode::new(
            NodeRole::Data(NodeIndex::new(0)),
            LocalPos::new_xy(0, 0),
            (40, 5),
            None,
        );
        let target = LayoutNode::new(
            NodeRole::Data(NodeIndex::new(1)),
            LocalPos::new_xy(80, 5),
            (50, 7),
            None,
        );
        let content = HashMap::from([
            (source_position, WorldRect::from_coords(-2, 0, 2, 0)),
            (target_position, WorldRect::from_coords(78, 5, 82, 5)),
        ]);
        assert_eq!(
            segment_endpoints(
                (source_position, &source),
                (target_position, &target),
                &content
            ),
            ((3.0, 0.5), (78.0, 5.5))
        );
        assert_eq!(
            segment_endpoints(
                (target_position, &target),
                (source_position, &source),
                &content
            ),
            ((78.0, 5.5), (3.0, 0.5))
        );
    }

    fn data_node(x: i64, y: i64) -> LayoutNode {
        LayoutNode::new(
            NodeRole::Data(NodeIndex::new(0)),
            LocalPos::new_xy(x, y),
            (1, 1),
            None,
        )
    }

    fn plain_node(role: NodeRole, x: i64, y: i64) -> LayoutNode {
        LayoutNode::new(role, LocalPos::new_xy(x, y), (1, 1), None)
    }

    /// A data node at `anchor` and the routing node at `returning` that its loop toward `side`
    /// returns to, joined by one segment.
    fn loopback_graph(
        anchor: WorldPos,
        returning: WorldPos,
        side: NodeSide,
    ) -> (RoutedWindowGraph, [WorldPos; 2]) {
        let mut graph = RoutedWindowGraph::empty();
        graph
            .node_data_by_pos
            .insert(anchor, data_node(anchor.x, anchor.y));
        graph.node_data_by_pos.insert(
            returning,
            plain_node(NodeRole::Routing, returning.x, returning.y),
        );
        graph.graph.add_edge(anchor, returning, Vec::new());
        graph.add_lateral_side(anchor, returning, side);
        (graph, [anchor, returning])
    }

    fn routed_between(
        graph: &RoutedWindowGraph,
        (source, target): (WorldPos, WorldPos),
        loop_side: Option<NodeSide>,
        offsets: EndOffsets,
    ) -> RoutedCurve {
        routed_edge_curve(
            graph,
            (source, &graph.node_data_by_pos[&source]),
            (target, &graph.node_data_by_pos[&target]),
            &HashMap::new(),
            offsets,
            (Color::Red, LineStyle::Normal),
            loop_side,
        )
    }

    /// The self edge of node 0.
    fn self_loop() -> PortedEdge<NodeIndex> {
        PortedEdge::new(NodeIndex::new(0), NodeIndex::new(0), EdgePorts::default())
    }

    fn curve_between(graph: &RoutedWindowGraph, source: WorldPos, target: WorldPos) -> BezierCurve {
        routed_between(graph, (source, target), None, EndOffsets::default()).curve
    }

    fn loop_between(
        graph: &RoutedWindowGraph,
        ends: (WorldPos, WorldPos),
        side: NodeSide,
    ) -> RoutedCurve {
        routed_between(graph, ends, Some(side), EndOffsets::default())
    }

    fn extremes(curve: &BezierCurve) -> (f64, f64) {
        let xs: Vec<f64> = sample_bezier(curve, 1024)
            .into_iter()
            .map(|(x, _)| x)
            .collect();
        (
            xs.iter().copied().fold(f64::INFINITY, f64::min),
            xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        )
    }

    #[test]
    fn test_rightward_loopback_returning_above_start() {
        let curve = loopback_curve(
            (10.0, 2.5),
            8.5,
            LoopbackSide::Right,
            Color::Red,
            LineStyle::Normal,
        );
        let reach = loopback_reach(6.0);
        let handle = 2.0 * 6.0 / 3.0;
        assert_eq!(curve.from, (10.0, 2.5));
        assert_eq!(curve.control1, (10.0 + handle, 2.5));
        assert_eq!(curve.control2, (10.0 + handle, 8.5));
        assert_eq!(curve.to, (10.0, 8.5));
        let (min_x, max_x) = extremes(&curve);
        assert!((min_x - 10.0).abs() < 1e-9, "it should never bulge left");
        assert!((max_x - (10.0 + reach)).abs() < 1e-3);
    }

    #[test]
    fn test_rightward_loopback_returning_below_start() {
        let curve = loopback_curve(
            (10.0, 8.5),
            2.5,
            LoopbackSide::Right,
            Color::Red,
            LineStyle::Normal,
        );
        assert_eq!(curve.control1, (14.0, 8.5));
        assert_eq!(curve.control2, (14.0, 2.5));
        assert_eq!(curve.to, (10.0, 2.5));
        let (_, max_x) = extremes(&curve);
        assert!((max_x - 13.0).abs() < 1e-3);
    }

    #[test]
    fn test_leftward_loopback_mirrors_rightward_loopback() {
        for return_y in [8.5, -3.5] {
            let right = loopback_curve(
                (10.0, 2.5),
                return_y,
                LoopbackSide::Right,
                Color::Red,
                LineStyle::Normal,
            );
            let left = loopback_curve(
                (10.0, 2.5),
                return_y,
                LoopbackSide::Left,
                Color::Red,
                LineStyle::Normal,
            );
            let mirror = |(x, y): (f64, f64)| (20.0 - x, y);
            assert_eq!(left, right.mapped(mirror));
            let (min_x, max_x) = extremes(&left);
            assert!((max_x - 10.0).abs() < 1e-9, "it should never bulge right");
            assert!((min_x - (10.0 - (return_y - 2.5).abs() / 2.0)).abs() < 1e-3);
        }
    }

    #[test]
    fn test_loopback_is_horizontal_at_both_ends() {
        for side in [LoopbackSide::Right, LoopbackSide::Left] {
            let curve = loopback_curve((4.0, 1.5), -6.5, side, Color::Red, LineStyle::Normal);
            assert_eq!(curve.control1.1, curve.from.1, "leaves horizontally");
            assert_eq!(curve.control2.1, curve.to.1, "arrives horizontally");
            let outward = match side {
                LoopbackSide::Right => 1.0,
                LoopbackSide::Left => -1.0,
            };
            assert!(outward * (curve.control1.0 - curve.from.0) > 0.0);
            assert!(
                outward * (curve.to.0 - curve.control2.0) < 0.0,
                "it should return toward the anchor"
            );
        }
    }

    #[test]
    fn test_loopback_edges_split_into_turnaround_and_return_run() {
        for returning_x in [-3, -20] {
            let (graph, [anchor, returning]) = loopback_graph(
                WorldPos::new(0, 0),
                WorldPos::new(returning_x, -5),
                NodeSide::East,
            );
            let routed = loop_between(&graph, (anchor, returning), NodeSide::East);
            let turnaround = routed.curve;
            let run = routed.return_run.expect("should have a return run");
            // The bend starts one cell beyond the anchor's right border.
            assert_eq!(turnaround.from, (2.0, 0.5));
            assert_eq!(turnaround.to, (2.0, -4.5));
            assert_eq!(run.to, turnaround.to, "the run continues the turnaround");
            assert_eq!(run.from, (f64::from(returning_x as i32) + 0.5, -4.5));
            assert_eq!(run.from.1, run.to.1, "the return run is horizontal");
            assert_eq!(run.control1.1, run.from.1);
            assert_eq!(run.control2.1, run.to.1);
        }
    }

    #[test]
    fn test_loopback_ends_follow_the_offsets_of_their_edge() {
        let (graph, [anchor, returning]) =
            loopback_graph(WorldPos::new(0, 0), WorldPos::new(-3, -5), NodeSide::East);
        let (anchor_offset, return_offset) = (0.1, -0.2);
        let routed = routed_between(
            &graph,
            (anchor, returning),
            Some(NodeSide::East),
            EndOffsets {
                first: anchor_offset,
                second: return_offset,
            },
        );
        let run = routed.return_run.expect("should have a return run");
        assert_eq!(routed.curve.from.1, 0.5 + anchor_offset);
        assert_eq!(routed.curve.to.1, -4.5 + return_offset);
        assert_eq!(run.to, routed.curve.to, "the run continues the turnaround");
        assert_eq!(run.to.1, run.from.1, "the return run stays level");
    }

    #[test]
    fn test_loopback_bend_clears_both_variable_width_endpoints() {
        for (anchor_width, returning_width, expected_bend) in [(20, 2, 12.0), (2, 30, 7.0)] {
            let (mut graph, [anchor, returning]) =
                loopback_graph(WorldPos::new(0, 2), WorldPos::new(-10, -4), NodeSide::East);
            graph.node_data_by_pos.insert(
                anchor,
                LayoutNode::new(
                    NodeRole::Data(NodeIndex::new(0)),
                    LocalPos::new_xy(0, 2),
                    (anchor_width, 1),
                    None,
                ),
            );
            graph.node_data_by_pos.insert(
                returning,
                LayoutNode::new(
                    NodeRole::Data(NodeIndex::new(1)),
                    LocalPos::new_xy(-10, -4),
                    (returning_width, 1),
                    None,
                ),
            );
            let routed = loop_between(&graph, (anchor, returning), NodeSide::East);
            let run = routed.return_run.expect("should have a return run");
            let stub = routed.stub.expect("should have an anchor stub");
            assert_eq!(routed.curve.from.0, expected_bend);
            assert_eq!(routed.curve.to.0, expected_bend);
            assert_eq!(run.to, routed.curve.to);
            assert_eq!(stub.to, routed.curve.from);
            assert!(stub.to.0 - stub.from.0 >= 1.0);
            assert!(run.to.0 - run.from.0 >= 1.0);
            assert_eq!(routed.curve.control1.1, routed.curve.from.1);
            assert_eq!(routed.curve.control2.1, routed.curve.to.1);
        }
        for (anchor_width, returning_width, expected_bend) in [(20, 2, 0.0), (2, 30, 9.0)] {
            let anchor = WorldPos::new(10, 2);
            let returning = WorldPos::new(30, -4);
            let (mut graph, _) = loopback_graph(anchor, returning, NodeSide::West);
            for (position, width, index) in
                [(anchor, anchor_width, 0), (returning, returning_width, 1)]
            {
                graph.node_data_by_pos.insert(
                    position,
                    LayoutNode::new(
                        NodeRole::Data(NodeIndex::new(index)),
                        LocalPos::new_xy(position.x, position.y),
                        (width, 1),
                        None,
                    ),
                );
            }
            let routed = loop_between(&graph, (anchor, returning), NodeSide::West);
            let run = routed.return_run.expect("should have a return run");
            let stub = routed.stub.expect("should have an anchor stub");
            assert_eq!(routed.curve.from.0, expected_bend);
            assert_eq!(routed.curve.to.0, expected_bend);
            assert_eq!(run.to, routed.curve.to);
            assert_eq!(stub.to, routed.curve.from);
            assert!(stub.from.0 - stub.to.0 >= 1.0);
            assert!(run.from.0 - run.to.0 >= 1.0);
        }
    }

    #[test]
    fn test_loopback_edges_follow_the_requested_direction() {
        let (graph, [anchor, returning]) =
            loopback_graph(WorldPos::new(0, 0), WorldPos::new(-4, -5), NodeSide::East);
        let forward = loop_between(&graph, (anchor, returning), NodeSide::East);
        let backward = loop_between(&graph, (returning, anchor), NodeSide::East);
        assert_eq!(backward.curve.from, forward.curve.to);
        assert_eq!(backward.curve.control1, forward.curve.control2);
        assert_eq!(backward.curve.control2, forward.curve.control1);
        assert_eq!(backward.curve.to, forward.curve.from);
        let run = forward.return_run.expect("should have a return run");
        let reversed_run = backward.return_run.expect("should have a return run");
        assert_eq!(reversed_run.from, run.to);
        assert_eq!(reversed_run.to, run.from);
    }

    #[test]
    fn test_contracted_self_link_span_joins_both_turnarounds() {
        let anchor = WorldPos::new(10, 0);
        let left = WorldPos::new(2, 3);
        let right = WorldPos::new(18, 3);
        let mut graph = RoutedWindowGraph::empty();
        graph.node_data_by_pos.insert(anchor, data_node(10, 0));
        graph
            .node_data_by_pos
            .insert(left, plain_node(NodeRole::Routing, 2, 3));
        graph
            .node_data_by_pos
            .insert(right, plain_node(NodeRole::Routing, 18, 3));
        let self_edge = vec![self_loop()];
        // Each loop returns to the turnaround node on the far side of its anchor.
        graph.graph.add_edge(anchor, right, self_edge.clone());
        graph.add_lateral_side(anchor, right, NodeSide::West);
        graph.graph.add_edge(anchor, left, self_edge.clone());
        graph.add_lateral_side(anchor, left, NodeSide::East);
        graph.graph.add_edge(left, right, self_edge);

        let left_turn = loop_between(&graph, (anchor, right), NodeSide::West);
        let right_turn = loop_between(&graph, (anchor, left), NodeSide::East);
        let span = curve_between(&graph, left, right);
        assert_eq!(span.from, left_turn.curve.to);
        assert_eq!(span.to, right_turn.curve.to);
        assert!(
            left_turn.return_run.is_none() && right_turn.return_run.is_none(),
            "the span replaces the return runs"
        );
    }

    #[test]
    fn test_leftward_loopback_turns_around_to_the_left() {
        let (graph, [anchor, returning]) =
            loopback_graph(WorldPos::new(10, 0), WorldPos::new(14, -5), NodeSide::West);
        let turnaround = loop_between(&graph, (anchor, returning), NodeSide::West).curve;
        // The bend starts one cell beyond the anchor's left border.
        assert_eq!(turnaround.from, (9.0, 0.5));
        assert!(turnaround.control1.0 < turnaround.from.0);
        let (min_x, max_x) = extremes(&turnaround);
        assert!((max_x - 9.0).abs() < 1e-9);
        assert!((min_x - 6.5).abs() < 1e-3);
    }

    #[test]
    fn test_loopback_turnaround_does_not_depend_on_a_return_run_that_stays_clear_of_the_anchor() {
        let anchor = WorldPos::new(0, 0);
        let (near, [_, near_returning]) =
            loopback_graph(anchor, WorldPos::new(-2, -5), NodeSide::East);
        let (far, [_, far_returning]) =
            loopback_graph(anchor, WorldPos::new(-40, -5), NodeSide::East);
        let near_curve = loop_between(&near, (anchor, near_returning), NodeSide::East).curve;
        let far_curve = loop_between(&far, (anchor, far_returning), NodeSide::East).curve;
        assert_eq!(near_curve, far_curve);
        let (_, max_x) = extremes(&near_curve);
        assert!((max_x - 4.5).abs() < 1e-3);
    }

    #[test]
    fn test_loopback_bulge_keeps_growing_with_the_span_it_covers() {
        let bulge = |return_y: f64| {
            let curve = loopback_curve(
                (10.0, 0.0),
                return_y,
                LoopbackSide::Right,
                Color::Red,
                LineStyle::Normal,
            );
            extremes(&curve).1 - 10.0
        };
        for (shorter, longer) in [(8.0, 12.0), (12.0, 13.0), (20.0, 40.0)] {
            assert!(
                bulge(longer) > bulge(shorter),
                "a loop spanning {longer} rows should bulge further than one spanning {shorter}"
            );
        }
        assert!((bulge(40.0) - 20.0).abs() < 1e-3);
    }

    #[test]
    fn test_loopback_without_vertical_separation_has_no_extent() {
        let curve = loopback_curve(
            (3.0, 1.5),
            1.5,
            LoopbackSide::Right,
            Color::Red,
            LineStyle::Normal,
        );
        assert_eq!(curve.from, curve.to);
        assert_eq!(curve.control1, curve.from);
        assert_eq!(curve.control2, curve.to);
        assert_eq!(loopback_reach(0.0), 0.0);
    }

    #[test]
    fn test_loop_segment_without_data_anchor_keeps_ordinary_s_curve() {
        let mut graph = RoutedWindowGraph::empty();
        let first = WorldPos::new(20, 0);
        let second = WorldPos::new(-20, -15);
        for point in [first, second] {
            graph
                .node_data_by_pos
                .insert(point, plain_node(NodeRole::Routing, point.x, point.y));
        }
        graph.graph.add_edge(first, second, Vec::new());
        graph.add_lateral_side(first, second, NodeSide::East);
        let curve = loop_between(&graph, (first, second), NodeSide::East).curve;
        let (from, to) = (curve.from, curve.to);
        assert_eq!(curve.control1, ((from.0 + to.0) / 2.0, from.1));
        assert_eq!(curve.control2, ((from.0 + to.0) / 2.0, to.1));
    }

    /// The routing nodes of a hairpin's route, with the bend between the two at the far end.
    fn hairpin_route(
        near_x: i64,
        far_x: i64,
        bend_bundle: Vec<PortedEdge<NodeIndex>>,
    ) -> RoutedWindowGraph {
        let mut graph = RoutedWindowGraph::empty();
        let corners = [(near_x, 1), (near_x, -1), (far_x, 1), (far_x, -1)];
        for (x, y) in corners {
            graph
                .node_data_by_pos
                .insert(WorldPos::new(x, y), plain_node(NodeRole::Routing, x, y));
        }
        let self_edge = vec![self_loop()];
        for (first, second) in [(corners[0], corners[2]), (corners[1], corners[3])] {
            graph.graph.add_edge(
                WorldPos::new(first.0, first.1),
                WorldPos::new(second.0, second.1),
                self_edge.clone(),
            );
        }
        graph.graph.add_edge(
            WorldPos::new(far_x, 1),
            WorldPos::new(far_x, -1),
            bend_bundle,
        );
        graph
    }

    #[test]
    fn test_hairpin_edge_bend_continues_the_flat_edges_as_a_semicircle() {
        for (near_x, far_x, direction) in [(0, 3, 1.0), (3, 0, -1.0)] {
            let graph = hairpin_route(near_x, far_x, vec![self_loop()]);
            let (top, bottom) = (WorldPos::new(far_x, 1), WorldPos::new(far_x, -1));
            let routed = routed_edge_curve(
                &graph,
                (top, &graph.node_data_by_pos[&top]),
                (bottom, &graph.node_data_by_pos[&bottom]),
                &HashMap::new(),
                EndOffsets::default(),
                (Color::Reset, LineStyle::Normal),
                None,
            );

            // Two rows apart, so the bend reaches two cells.
            let handle = direction * 2.0 * 4.0 / 3.0;
            let column = far_x as f64 + 0.5;
            assert_eq!(routed.curve.from, (column, 1.5));
            assert_eq!(routed.curve.control1, (column + handle, 1.5));
            assert_eq!(routed.curve.control2, (column + handle, -0.5));
            assert_eq!(routed.curve.to, (column, -0.5));
        }
    }

    #[test]
    fn test_vertical_edge_that_is_not_a_self_edge_is_not_a_hairpin_edge_bend() {
        let graph = hairpin_route(
            0,
            3,
            vec![PortedEdge::new(
                NodeIndex::new(0),
                NodeIndex::new(1),
                EdgePorts::default(),
            )],
        );
        let (top, bottom) = (WorldPos::new(3, 1), WorldPos::new(3, -1));
        let routed = routed_edge_curve(
            &graph,
            (top, &graph.node_data_by_pos[&top]),
            (bottom, &graph.node_data_by_pos[&bottom]),
            &HashMap::new(),
            EndOffsets::default(),
            (Color::Reset, LineStyle::Normal),
            None,
        );
        assert_eq!(
            routed.curve.control1.0, routed.curve.from.0,
            "a vertical edge that is no self-edge is an ordinary curve, not a bulging bend"
        );
    }

    fn hairpin_node() -> (WorldPos, LayoutNode, HashMap<WorldPos, WorldRect>) {
        let position = WorldPos::new(10, 0);
        let content = HashMap::from([(position, WorldRect::from_coords(8, 0, 12, 0))]);
        let node = LayoutNode::new(
            NodeRole::Data(NodeIndex::new(0)),
            LocalPos::new_xy(10, 0),
            (9, 1),
            None,
        );
        (position, node, content)
    }

    #[test]
    fn test_hairpin_attaches_to_data_content_on_both_sides() {
        let (position, node, content) = hairpin_node();
        for (side, expected_x) in [(NodeSide::West, 8.0), (NodeSide::East, 13.0)] {
            let hairpin = hairpin_loop(
                (position, &node),
                side,
                &content,
                (Color::Red, LineStyle::Normal),
            );
            assert_eq!(hairpin.leaving_leg.from.0, expected_x);
            assert_eq!(hairpin.returning_leg.to.0, expected_x);
            assert_eq!(hairpin.tip.0, expected_x);
        }
    }

    #[test]
    fn test_hairpin_legs_run_on_the_rows_of_the_edges_that_share_their_side() {
        let (position, node, content) = hairpin_node();
        // An east side leaves on the upper row and takes arrivals on the lower row, and a west
        // side the other way round, like every other edge of that side.
        for (side, leaving_sign) in [(NodeSide::East, 1.0), (NodeSide::West, -1.0)] {
            let hairpin = hairpin_loop(
                (position, &node),
                side,
                &content,
                (Color::Red, LineStyle::Normal),
            );
            let (leaving, returning) = (hairpin.leaving_leg, hairpin.returning_leg);
            assert_eq!(leaving.from.1, leaving.to.1, "the legs are level");
            assert_eq!(returning.from.1, returning.to.1);
            assert_eq!(leaving.from.1, 0.5 + leaving_sign * EDGE_OFFSET_ROWS);
            assert_eq!(returning.from.1, 0.5 - leaving_sign * EDGE_OFFSET_ROWS);
            assert_eq!(hairpin.tip.1, returning.from.1);
        }
    }

    #[test]
    fn test_hairpin_pieces_join_end_to_end_with_level_tangents() {
        let (position, node, content) = hairpin_node();
        for side in [NodeSide::East, NodeSide::West] {
            let hairpin = hairpin_loop(
                (position, &node),
                side,
                &content,
                (Color::Red, LineStyle::Normal),
            );
            assert_eq!(hairpin.outward.from, hairpin.leaving_leg.to);
            assert_eq!(hairpin.bend.from, hairpin.outward.to);
            assert_eq!(hairpin.inward.from, hairpin.bend.to);
            assert_eq!(hairpin.returning_leg.from, hairpin.inward.to);
            for curve in [hairpin.outward, hairpin.bend, hairpin.inward] {
                assert_eq!(curve.control1.1, curve.from.1);
                assert_eq!(curve.control2.1, curve.to.1);
            }
        }
    }

    #[test]
    fn test_hairpin_bend_stays_within_the_row_it_is_attached_to() {
        let (position, node, content) = hairpin_node();
        for (side, direction, sign) in [(NodeSide::East, 1.0, 1.0), (NodeSide::West, -1.0, -1.0)] {
            let hairpin = hairpin_loop(
                (position, &node),
                side,
                &content,
                (Color::Red, LineStyle::Normal),
            );
            assert!((hairpin.bend.from.1 - (0.5 + sign * 0.45)).abs() < 1e-9);
            assert!((hairpin.bend.to.1 - (0.5 - sign * 0.45)).abs() < 1e-9);
            let middle = sample_bezier(&hairpin.bend, 2)[1];
            assert!(
                (middle.0 - hairpin.bend.from.0) * direction > 0.0,
                "the semicircle bulges away from the node"
            );
            assert_eq!(hairpin.arrival, (-direction, 0.0));
        }
    }

    #[test]
    fn test_hairpin_straight_pieces_have_equal_length_for_a_symmetric_loop() {
        let (position, node, content) = hairpin_node();
        let hairpin = hairpin_loop(
            (position, &node),
            NodeSide::East,
            &content,
            (Color::Red, LineStyle::Normal),
        );
        let length = |segment: StraightSegment| (segment.to.0 - segment.from.0).abs();
        assert_eq!(length(hairpin.leaving_leg), length(hairpin.returning_leg));
    }
}
