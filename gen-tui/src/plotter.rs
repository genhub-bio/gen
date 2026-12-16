//! Plots a `RoutedWindowGraph` into a cell buffer, clipping to the visible area as it goes.
//!
//! Rectilinear edges, junction glyphs, arrows and highlights are drawn into the buffer; a curved
//! layout mode instead returns overlay primitives for `pixel_overlay` to draw at pixel resolution.

use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

use petgraph::{
    graph::NodeIndex,
    visit::{GraphBase, NodeIndexable},
};
use ratatui::{
    style::{Color, Style},
    symbols::merge::MergeStrategy,
};

use crate::{
    curved_edges::{hairpin_loop, routed_edge_curve},
    edge_offsets::{EndOffsets, Stroke},
    edge_ports::{NodeSide, PortedEdge},
    geometry::{WorldPos, WorldRect},
    highlight_style::{CellHighlight, DirectedHighlight, LineStyle, PathStyle},
    layout::{JunctionSymbol, NodeRole},
    layout_mode::LayoutMode,
    node_renderer::{Endcap, NodeRenderer},
    overlay_primitive::{
        ArrowMark, BezierCurve, NodeGlow, OverlayPrimitive, StraightSegment, SymbolGlow,
    },
    pixel_overlay::HIGHLIGHTED_SYMBOL_RADIUS,
    raster_config::{LOGICAL_CELL_HEIGHT, LOGICAL_CELL_WIDTH},
    routed_window_graph::RoutedWindowGraph,
    theme::Theme,
    window_geometry::NODE_GLYPH,
    world_buffer::WorldBuffer,
};

/// How many cells apart the direction markers sit along a rectilinear run.
const ARROW_GAPS: i64 = 10;

/// How far, in cells, a curved edge can stray from the box around its endpoints when it is not a
/// tall loopback: a hairpin loop bulges 2.7 cells and a stroke's halo adds a couple more. A
/// loopback bulges half the rows it spans (see `loopback_reach`), so the box's height widens it.
const EDGE_REACH_CELLS: i64 = 8;

/// How far apart, in logical pixels, a curved plot stacks the highlights of one edge or node. A
/// whole number, so that a shifted stroke stays on whole pixels at every raster scale.
const HIGHLIGHT_LAYER_SPACING: f64 = 3.0;

/// How far, as a fraction of the radius, the control points of a quarter circle drawn as a cubic
/// curve sit from its ends.
const QUARTER_CIRCLE_CONTROL: f64 = 0.552_284_75;

pub(crate) struct PlotDecorations<'a> {
    pub(crate) node_highlights: &'a [(WorldPos, PathStyle)],
    pub edge_highlights: &'a [((WorldPos, WorldPos), PathStyle)],
    pub(crate) hairpin_highlights: &'a [((NodeIndex, NodeSide), PathStyle)],
    /// Edges highlighted along their own route. A curved plot lights an edge's strokes only along
    /// these, so an edge running the other way over the same segments stays dark.
    pub(crate) directed_highlights: &'a [DirectedHighlight],
    pub(crate) cell_highlights: &'a [CellHighlight],
    pub lowlights: &'a [(WorldPos, WorldPos)],
    pub node_lowlights: &'a [WorldPos],
}

/// Gap in cells between a sentinel's two lines and between the outer line and the cell edge. The
/// edge is kept a little inside so the stroke is not clipped by the cell it hugs.
const ENDCAP_LINE_INSET: f64 = 0.1;
const ENDCAP_LINE_GAP: f64 = 0.25;

/// A sentinel drawn as two parallel vertical lines spanning the cell's full height: flush against
/// its right edge for a start, its left edge for an end. Unlike a glyph they reach every
/// fraction of the row, so an edge offset above or below the attachment row still meets them.
fn endcap_lines(
    buffer: &WorldBuffer<'_>,
    rect: WorldRect,
    endcap: Endcap,
    color: Color,
) -> [OverlayPrimitive; 2] {
    let (outer, step) = match endcap {
        Endcap::Start => (
            rect.max.x as f64 + 1.0 - ENDCAP_LINE_INSET,
            -ENDCAP_LINE_GAP,
        ),
        Endcap::End => (rect.min.x as f64 + ENDCAP_LINE_INSET, ENDCAP_LINE_GAP),
    };
    [outer, outer + step].map(|x| {
        OverlayPrimitive::Line(StraightSegment {
            from: buffer.world_to_terminal_continuous((x, rect.max.y as f64 + 1.0)),
            to: buffer.world_to_terminal_continuous((x, rect.min.y as f64)),
            color,
            line_style: LineStyle::Normal,
        })
    })
}

/// The glow around the highlighted cells of `rect`, a part of the node content `container`, in
/// buffer cell units.
fn cell_glow(
    buffer: &WorldBuffer<'_>,
    rect: WorldRect,
    container: WorldRect,
    color: Color,
) -> OverlayPrimitive {
    OverlayPrimitive::NodeGlow(NodeGlow {
        top_left: buffer.world_to_terminal_continuous((rect.min.x as f64, rect.max.y as f64 + 1.0)),
        bottom_right: buffer
            .world_to_terminal_continuous((rect.max.x as f64 + 1.0, rect.min.y as f64)),
        clip_left: rect.min.x > container.min.x,
        clip_right: rect.max.x < container.max.x,
        color,
    })
}

/// Whether `rect` is a lone node glyph, as a node is drawn at minimal detail.
fn is_node_symbol(buffer: &WorldBuffer<'_>, rect: WorldRect) -> bool {
    rect.min == rect.max
        && buffer
            .get_char_styled(rect.min)
            .is_some_and(|(character, _)| character == NODE_GLYPH)
}

/// The styles to draw a stroke or minimal node with, bottom layer first, or `[None]` when
/// nothing highlights it. `highlights` come in the order they were applied, each with the edge or
/// node it was applied to, since several edges can share one stroke.
///
/// A curved plot shows every color of an edge or minimal node: the first one on the item itself
/// and each further one on a layer of its own, above an edge or around a node. Where items
/// sharing a stroke meet on a layer, the highlight applied last wins. A rectilinear plot has only
/// the cells to draw in, so it has the one layer.
fn highlight_layers<K: Copy + Eq + Hash>(
    highlights: impl Iterator<Item = (K, PathStyle)>,
    layout_mode: LayoutMode,
    theme: &Theme,
) -> Vec<Option<PathStyle>> {
    if !layout_mode.is_curved() {
        return vec![highlights.last().map(|(_, style)| style)];
    }
    let mut applied = HashSet::new();
    let mut depths: HashMap<K, usize> = HashMap::new();
    let mut layers = Vec::new();
    for (item, style) in highlights {
        if !applied.insert((item, resolved_color(style.color, theme))) {
            continue;
        }
        let depth = depths.entry(item).or_default();
        if *depth == layers.len() {
            layers.push(Some(style));
        } else {
            layers[*depth] = Some(style);
        }
        *depth += 1;
    }
    if layers.is_empty() {
        layers.push(None);
    }
    layers
}

/// The color a highlight is drawn in: `Color::Reset` stands for the cursor highlight slot.
fn resolved_color(color: Color, theme: &Theme) -> Color {
    match color {
        Color::Reset => theme[0x07],
        color => color,
    }
}

/// `point`, in terminal cells, moved up to where a line on `layer` runs.
fn on_layer((x, y): (f64, f64), layer: usize) -> (f64, f64) {
    let shift = layer as f64 * HIGHLIGHT_LAYER_SPACING / LOGICAL_CELL_HEIGHT as f64;
    (x, y - shift)
}

/// Columns of a node's content, both ends inclusive.
type ColumnSpan = (i64, i64);

/// How a highlight shows on a curved node that is wide enough to tell its columns apart.
#[derive(Debug, Clone, Copy, PartialEq)]
enum NodeMark {
    /// Cells that no earlier highlight covers take the color.
    Tint(WorldRect),
    /// Columns that already have another color get a line this many layers above the node.
    Line { columns: ColumnSpan, layer: usize },
}

/// The parts of `span` that none of `covered` reaches, left to right.
fn uncovered_columns(
    span: ColumnSpan,
    covered: impl Iterator<Item = ColumnSpan>,
) -> Vec<ColumnSpan> {
    let mut covered: Vec<_> = covered.collect();
    covered.sort_unstable();
    let (mut start, end) = span;
    let mut gaps = Vec::new();
    for (first, last) in covered {
        if last < start || first > end {
            continue;
        }
        if first > start {
            gaps.push((start, first - 1));
        }
        start = last + 1;
    }
    if start <= end {
        gaps.push((start, end));
    }
    gaps
}

/// What the highlights of a curved node add to it, given in the order applied. A column takes
/// the first color that covers it and shows each further one as a line above it. All the lines of
/// one highlight share the lowest layer free along them, so that it never steps between layers.
/// A color adds nothing to a column that already shows it.
fn node_marks(
    highlights: impl Iterator<Item = (WorldRect, PathStyle)>,
    theme: &Theme,
) -> Vec<(NodeMark, PathStyle)> {
    // The columns, color and layer of every mark so far, with tints on layer 0.
    let mut shown: Vec<(ColumnSpan, Color, usize)> = Vec::new();
    let mut marks = Vec::new();
    for (region, style) in highlights {
        let color = resolved_color(style.color, theme);
        let same_color = shown
            .iter()
            .filter(|(_, other, _)| *other == color)
            .map(|(columns, ..)| *columns);
        let mut untinted = Vec::new();
        let mut tinted = Vec::new();
        for span in uncovered_columns((region.min.x, region.max.x), same_color) {
            let free = uncovered_columns(span, shown.iter().map(|(columns, ..)| *columns));
            tinted.extend(uncovered_columns(span, free.iter().copied()));
            untinted.extend(free);
        }
        let layer = (1..)
            .find(|candidate| {
                !shown.iter().any(|((first, last), _, layer)| {
                    layer == candidate
                        && tinted
                            .iter()
                            .any(|(start, end)| start <= last && first <= end)
                })
            })
            .expect("should find a layer above every mark");
        for columns in untinted {
            let cells = WorldRect::from_coords(columns.0, region.min.y, columns.1, region.max.y);
            marks.push((NodeMark::Tint(cells), style));
            shown.push((columns, color, 0));
        }
        for columns in tinted {
            marks.push((NodeMark::Line { columns, layer }, style));
            shown.push((columns, color, layer));
        }
    }
    marks
}

/// The line over `columns` of the node content `content`, `layer` layers above it.
fn node_line(
    buffer: &WorldBuffer<'_>,
    content: WorldRect,
    (first, last): ColumnSpan,
    layer: usize,
    color: Color,
    line_style: LineStyle,
) -> OverlayPrimitive {
    let top = content.max.y as f64 + 1.0;
    let point = |x: i64| on_layer(buffer.world_to_terminal_continuous((x as f64, top)), layer);
    OverlayPrimitive::Line(StraightSegment {
        from: point(first),
        to: point(last + 1),
        color,
        line_style,
    })
}

/// The circle on `layer` around the minimal node centered at `center`, in terminal cells.
fn highlight_ring(
    (x, y): (f64, f64),
    layer: usize,
    color: Color,
    line_style: LineStyle,
) -> [OverlayPrimitive; 4] {
    let radius = f64::from(HIGHLIGHTED_SYMBOL_RADIUS) + layer as f64 * HIGHLIGHT_LAYER_SPACING;
    let across = radius / LOGICAL_CELL_WIDTH as f64;
    let down = radius / LOGICAL_CELL_HEIGHT as f64;
    // Each quarter runs from one axis direction to the next.
    [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)].map(|(horizontal, vertical)| {
        let side = (x + horizontal * across, y);
        let pole = (x, y + vertical * down);
        OverlayPrimitive::Bezier(BezierCurve {
            from: side,
            control1: (side.0, y + vertical * down * QUARTER_CIRCLE_CONTROL),
            control2: (x + horizontal * across * QUARTER_CIRCLE_CONTROL, pole.1),
            to: pole,
            color,
            line_style,
        })
    })
}

/// The glow for highlighted cells of `rect`. A lone node glyph (minimal detail) gets a halo
/// that follows the round symbol; everything else gets the rectangular glow of [`cell_glow`].
fn highlight_glow(
    buffer: &WorldBuffer<'_>,
    rect: WorldRect,
    container: WorldRect,
    color: Color,
) -> OverlayPrimitive {
    if !is_node_symbol(buffer, rect) {
        return cell_glow(buffer, rect, container, color);
    }
    OverlayPrimitive::SymbolGlow(SymbolGlow {
        center: buffer
            .world_to_terminal_continuous((rect.min.x as f64 + 0.5, rect.min.y as f64 + 0.5)),
        color,
    })
}

/// Plot a routed window graph with resolved highlights and lowlights.
///
/// Returns the overlay primitives of a curved layout mode, which the buffer does not contain; the
/// rectilinear layout mode draws all of its edges into the buffer and returns none.
pub(crate) fn plot_routed_window_graph_with_highlights<V, G>(
    routed_window_graph: &RoutedWindowGraph,
    buffer: &mut WorldBuffer<'_>,
    renderer: &V,
    original_graph: &G,
    decorations: PlotDecorations<'_>,
    theme: &Theme,
    layout_mode: LayoutMode,
) -> Vec<OverlayPrimitive>
where
    V: NodeRenderer<G>,
    G: GraphBase + NodeIndexable,
{
    let PlotDecorations {
        node_highlights,
        edge_highlights,
        hairpin_highlights,
        directed_highlights,
        cell_highlights,
        lowlights,
        node_lowlights,
    } = decorations;

    // Annotation labels reserve layout space beyond the visible sequence. Attach edges to
    // sequence content, not those invisible margins, and use the same endpoints for arrows.
    let content_rects: HashMap<_, _> = routed_window_graph
        .nodes()
        .filter_map(|(position, node)| {
            if !layout_mode.is_curved() {
                return None;
            }
            let NodeRole::Data(domain_index) = node.role else {
                return None;
            };
            let node_id = <G as NodeIndexable>::from_index(original_graph, domain_index.index());
            let content = renderer.content_rect(&node_id);
            let layout = node.vertical_anchor.rect(*position, node.size);
            Some((
                *position,
                WorldRect::from_coords(
                    layout.min.x + content.min.x,
                    layout.min.y + content.min.y,
                    layout.min.x + content.max.x,
                    layout.min.y + content.max.y,
                ),
            ))
        })
        .collect();

    let ordinary_color = theme[0x05];
    let lowlight_color = theme[0x04];
    let visible_cells = buffer.visible_cells();
    // An edge is worth building only if the box around its endpoints, grown by how far a curve
    // can stray from them, meets the viewport. Edges whose endpoints are both off screen still
    // pass when they cross it.
    let may_reach_view = |endpoints: [WorldPos; 2]| {
        let Some(visible) = visible_cells else {
            return false;
        };
        let region = endpoints
            .into_iter()
            .map(|position| {
                content_rects.get(&position).copied().unwrap_or_else(|| {
                    WorldRect::from_coords(position.x, position.y, position.x, position.y)
                })
            })
            .reduce(|first, second| {
                WorldRect::from_coords(
                    first.min.x.min(second.min.x),
                    first.min.y.min(second.min.y),
                    first.max.x.max(second.max.x),
                    first.max.y.max(second.max.y),
                )
            })
            .expect("should have two endpoints");
        let margin = EDGE_REACH_CELLS.max((region.max.y - region.min.y) / 2 + 2);
        visible.intersects(&WorldRect::from_coords(
            region.min.x - margin,
            region.min.y - margin,
            region.max.x + margin,
            region.max.y + margin,
        ))
    };
    let mut overlay_primitives = Vec::new();
    let mut drawn_return_runs: Vec<BezierCurve> = Vec::new();
    let mut stroke =
        |buffer: &mut WorldBuffer<'_>,
         source: WorldPos,
         target: WorldPos,
         color: Color,
         line_style: LineStyle,
         (offsets, loop_side, layer): (EndOffsets, Option<NodeSide>, usize)| {
            if !layout_mode.is_curved() {
                draw_rectilinear_segment(buffer, source, target, color, line_style);
                return;
            }
            let (Some(source_node), Some(target_node)) = (
                routed_window_graph.node_data_by_pos.get(&source),
                routed_window_graph.node_data_by_pos.get(&target),
            ) else {
                return;
            };
            if !may_reach_view([source, target]) {
                return;
            }
            let routed = routed_edge_curve(
                routed_window_graph,
                (source, source_node),
                (target, target_node),
                &content_rects,
                offsets,
                (color, line_style),
                loop_side,
            );
            let to_terminal = |point| on_layer(buffer.world_to_terminal_continuous(point), layer);
            if let Some(stub) = routed.stub {
                overlay_primitives.push(OverlayPrimitive::Line(StraightSegment {
                    from: to_terminal(stub.from),
                    to: to_terminal(stub.to),
                    ..stub
                }));
            }
            overlay_primitives.push(OverlayPrimitive::Bezier(routed.curve.mapped(to_terminal)));
            // Parallel domain edges that differ only at the anchor share one return run.
            if let Some(return_run) = routed.return_run {
                let return_run = return_run.mapped(to_terminal);
                if !drawn_return_runs.contains(&return_run) {
                    overlay_primitives.push(OverlayPrimitive::Bezier(return_run));
                    drawn_return_runs.push(return_run);
                }
            }
        };

    // Draw edges first so nodes appear on top
    let edges: Vec<_> = routed_window_graph.edges().collect();
    // How an edge between two positions is colored: highlights win over lowlights, and a plain
    // edge that stands for no original edge is dashed. [`highlight_layers`] decides what
    // several highlights on one edge look like.
    let segment_highlights = |source: WorldPos, target: WorldPos| {
        edge_highlights
            .iter()
            .filter(move |((first, second), _)| {
                (*first == source && *second == target) || (*first == target && *second == source)
            })
            .map(|(_, style)| *style)
    };
    let edge_look = |source: WorldPos,
                     target: WorldPos,
                     has_data: bool,
                     highlighted_style: Option<PathStyle>| {
        let is_pair = |(s, t): &(WorldPos, WorldPos)| {
            (*s == source && *t == target) || (*s == target && *t == source)
        };
        let is_lowlight = lowlights.iter().any(is_pair);
        if let Some(style) = highlighted_style {
            let edge_color = match style.color {
                Color::Reset => theme[0x07],
                color => color,
            };
            // highlight+lowlight: dashed in the highlight color
            let line_style = if is_lowlight {
                LineStyle::Dashed
            } else {
                style.line_style
            };
            (edge_color, line_style)
        } else if is_lowlight {
            (lowlight_color, LineStyle::Dashed)
        } else if has_data {
            (ordinary_color, LineStyle::Normal)
        } else {
            (ordinary_color, LineStyle::Dashed)
        }
    };
    // Only a curved plot offsets edges. A segment no edge walks is drawn once, on its
    // attachment rows.
    let plain_stroke = [Stroke::default()];
    let strokes_on = |ends: (WorldPos, WorldPos)| {
        routed_window_graph
            .edge_rows
            .strokes
            .get(&ends)
            .filter(|_| layout_mode.is_curved())
            .map_or(&plain_stroke[..], Vec::as_slice)
    };
    // Where a directed highlight runs along a segment, only the strokes of the highlighted
    // edges light there; elsewhere the segment's own highlight does.
    let has_directed_highlight = |ends: (WorldPos, WorldPos)| {
        strokes_on(ends).iter().any(|(_, carried)| {
            directed_highlights
                .iter()
                .any(|(edge, _)| carried.contains(edge))
        })
    };
    let mut strokes = Vec::new();
    for (source, target, bundle) in edges {
        if layout_mode.is_curved() && source == target {
            continue;
        }
        // A segment that carries edges in both directions is drawn once per direction.
        // A segment between a data node and the routing node beside it is drawn as one loop for
        // each side it carries.
        for ((first, second), loop_side) in routed_window_graph.drawings(source, target) {
            let is_covered = has_directed_highlight((first, second));
            for (end_offsets, carried) in strokes_on((first, second)) {
                let layers = if is_covered {
                    let directed = directed_highlights
                        .iter()
                        .filter(|(edge, _)| carried.contains(edge))
                        .copied();
                    highlight_layers(directed, layout_mode, theme)
                } else {
                    let segment = segment_highlights(source, target).map(|style| ((), style));
                    highlight_layers(segment, layout_mode, theme)
                };
                for (layer, highlighted_style) in layers.into_iter().enumerate() {
                    let (color, line_style) =
                        edge_look(source, target, !bundle.is_empty(), highlighted_style);
                    let priority = if highlighted_style.is_some() {
                        2
                    } else if lowlights.iter().any(|&(from, to)| {
                        (from == source && to == target) || (from == target && to == source)
                    }) {
                        0
                    } else {
                        1
                    };
                    strokes.push((
                        priority,
                        (first, second),
                        (color, line_style),
                        (*end_offsets, loop_side, layer),
                    ));
                }
            }
        }
    }
    // Curves are painted in order, so draw dimmed strokes first and highlighted ones last: a
    // highlight is never painted over.
    if layout_mode.is_curved() {
        strokes.sort_by_key(|(priority, ..)| *priority);
    }
    for (_, (first, second), (color, line_style), stroke_offsets) in strokes {
        stroke(buffer, first, second, color, line_style, stroke_offsets);
    }

    if layout_mode.is_curved() {
        let mut hairpins: Vec<_> = routed_window_graph
            .domain_edges
            .iter()
            .filter(|edge| edge.source == edge.target && edge.ports.source == edge.ports.target)
            .collect();
        hairpins.sort_by_key(|edge| {
            hairpin_highlights
                .iter()
                .any(|((node, side), _)| *node == edge.source && *side == edge.ports.source)
        });
        let mut drawn = HashSet::new();
        for edge in hairpins {
            if !drawn.insert((edge.source, edge.ports.source)) {
                continue;
            }
            let Some(&position) = routed_window_graph.node_positions.get(&edge.source) else {
                continue;
            };
            if !routed_window_graph.graph.contains_edge(position, position) {
                continue;
            }
            let Some(node) = routed_window_graph.node_data_by_pos.get(&position) else {
                continue;
            };
            if !may_reach_view([position, position]) {
                continue;
            }
            let highlights = hairpin_highlights
                .iter()
                .filter(|((domain_index, side), _)| {
                    *domain_index == edge.source && *side == edge.ports.source
                })
                .map(|(_, style)| ((), *style));
            let is_lowlight = lowlights
                .iter()
                .any(|&(from, to)| from == position && to == position);
            for (layer, highlighted_style) in highlight_layers(highlights, layout_mode, theme)
                .into_iter()
                .enumerate()
            {
                let (color, line_style) = if let Some(style) = highlighted_style {
                    let color = resolved_color(style.color, theme);
                    let line_style = if is_lowlight {
                        LineStyle::Dashed
                    } else {
                        style.line_style
                    };
                    (color, line_style)
                } else if is_lowlight {
                    (lowlight_color, LineStyle::Dashed)
                } else {
                    (ordinary_color, LineStyle::Normal)
                };
                let hairpin = hairpin_loop(
                    (position, node),
                    edge.ports.source,
                    &content_rects,
                    (color, line_style),
                );
                let to_terminal =
                    |point| on_layer(buffer.world_to_terminal_continuous(point), layer);
                let leg = |segment: StraightSegment| {
                    OverlayPrimitive::Line(StraightSegment {
                        from: to_terminal(segment.from),
                        to: to_terminal(segment.to),
                        ..segment
                    })
                };
                overlay_primitives.push(leg(hairpin.leaving_leg));
                for curve in [hairpin.outward, hairpin.bend, hairpin.inward] {
                    overlay_primitives.push(OverlayPrimitive::Bezier(curve.mapped(to_terminal)));
                }
                overlay_primitives.push(leg(hairpin.returning_leg));
                overlay_primitives.push(OverlayPrimitive::Arrow(ArrowMark {
                    tip: to_terminal(hairpin.tip),
                    direction: hairpin.arrival,
                    color,
                    highlighted: line_style == LineStyle::Bold,
                }));
            }
        }
    }

    // Draw nodes. The layout window holds more nodes than fit on screen, and rendering one reads
    // its sequence from the database, so nodes outside the viewport are left alone.
    let visible_cells = buffer.visible_cells();
    for (world_pos, node) in routed_window_graph.nodes() {
        match &node.role {
            NodeRole::Data(domain_idx) => {
                let node_id = <G as NodeIndexable>::from_index(original_graph, domain_idx.index());
                let world_rect = node.vertical_anchor.rect(*world_pos, node.size);
                let is_on_screen =
                    visible_cells.is_some_and(|visible| visible.intersects(&world_rect));
                let endcap = renderer
                    .endcap(&node_id)
                    .filter(|_| layout_mode.is_curved());
                if let Some(endcap) = endcap {
                    overlay_primitives.extend(endcap_lines(
                        buffer,
                        world_rect,
                        endcap,
                        ordinary_color,
                    ));
                } else if is_on_screen {
                    renderer.render_node(buffer, world_rect, &node_id);
                }
                let content = renderer.content_rect(&node_id);
                let content_rect = WorldRect::from_coords(
                    world_rect.min.x + content.min.x,
                    world_rect.min.y + content.min.y,
                    world_rect.min.x + content.max.x,
                    world_rect.min.y + content.max.y,
                );

                // If lowlighted, dim the node background to theme[0x04].
                // Applied before highlights so highlights take priority.
                if is_on_screen && node_lowlights.contains(world_pos) {
                    tint_cells(buffer, content_rect, lowlight_color);
                }

                // Check if this node is highlighted
                let mut node_styles = node_highlights
                    .iter()
                    .filter(|(pos, _)| pos == world_pos)
                    .map(|(_, style)| *style);
                // The highlighted part of the node's content for each cell highlight.
                // first_cell/last_cell are node-local (col, row) offsets from world_rect.min,
                // both inclusive.
                let cell_regions = cell_highlights
                    .iter()
                    .filter(|(nwp, ..)| nwp == world_pos)
                    .filter_map(|(_, first_cell, last_cell, path_style)| {
                        let x0 = (world_rect.min.x + first_cell.0).max(content_rect.min.x);
                        let x1 = (world_rect.min.x + last_cell.0).min(content_rect.max.x);
                        let y0 = (world_rect.min.y + first_cell.1).max(content_rect.min.y);
                        let y1 = (world_rect.min.y + last_cell.1).min(content_rect.max.y);
                        (x0 <= x1 && y0 <= y1)
                            .then(|| (WorldRect::from_coords(x0, y0, x1, y1), *path_style))
                    });

                // A curved minimal node is a single symbol with no parts to tell apart. Its
                // first highlight tints it and each further color circles it.
                if layout_mode.is_curved() && is_node_symbol(buffer, content_rect) {
                    let styles = node_styles
                        .chain(cell_regions.map(|(_, style)| style))
                        .map(|style| ((), style));
                    let layers = highlight_layers(styles, layout_mode, theme);
                    for (layer, style) in layers.into_iter().flatten().enumerate() {
                        let color = resolved_color(style.color, theme);
                        if layer == 0 {
                            tint_cells(buffer, content_rect, color);
                            overlay_primitives.push(highlight_glow(
                                buffer,
                                content_rect,
                                content_rect,
                                color,
                            ));
                            continue;
                        }
                        let center = buffer.world_to_terminal_continuous((
                            content_rect.min.x as f64 + 0.5,
                            content_rect.min.y as f64 + 0.5,
                        ));
                        overlay_primitives.extend(highlight_ring(
                            center,
                            layer,
                            color,
                            style.line_style,
                        ));
                    }
                    continue;
                }

                // A wider curved node shows every color: see `node_marks`.
                if layout_mode.is_curved() {
                    let highlights = node_styles
                        .map(|style| (content_rect, style))
                        .chain(cell_regions);
                    for (mark, style) in node_marks(highlights, theme) {
                        let color = resolved_color(style.color, theme);
                        match mark {
                            NodeMark::Tint(region) => {
                                if is_on_screen {
                                    tint_cells(buffer, region, color);
                                }
                                overlay_primitives.push(highlight_glow(
                                    buffer,
                                    region,
                                    content_rect,
                                    color,
                                ));
                            }
                            NodeMark::Line { columns, layer } => {
                                overlay_primitives.push(node_line(
                                    buffer,
                                    content_rect,
                                    columns,
                                    layer,
                                    color,
                                    style.line_style,
                                ));
                            }
                        }
                    }
                    continue;
                }

                // If highlighted, apply color directly
                if let Some(path_style) = node_styles.next_back() {
                    let hl = resolved_color(path_style.color, theme);
                    if is_on_screen {
                        tint_cells(buffer, content_rect, hl);
                    }
                }

                // Sub-rect highlight pass: tint only the matched column/row range.
                for (region, path_style) in cell_regions {
                    let hl = resolved_color(path_style.color, theme);
                    if is_on_screen {
                        tint_cells(buffer, region, hl);
                    }
                }
            }
            NodeRole::Routing | NodeRole::Wormhole(_) | NodeRole::Source | NodeRole::Sink => {
                // Straight lines meet at routing points without a junction glyph.
                if layout_mode.is_curved() && !matches!(node.role, NodeRole::Wormhole(_)) {
                    continue;
                }
                let edge_color = ordinary_color;
                let base_glyph =
                    compute_junction_glyph(routed_window_graph.neighbors(*world_pos), *world_pos);

                // Check if this routing node is part of any highlighted edge
                let highlighted_style = edge_highlights
                    .iter()
                    .filter(|((s, t), _)| {
                        if s.x == t.x {
                            world_pos.x == s.x
                                && world_pos.y >= s.y.min(t.y)
                                && world_pos.y <= s.y.max(t.y)
                        } else {
                            world_pos.y == s.y
                                && world_pos.x >= s.x.min(t.x)
                                && world_pos.x <= s.x.max(t.x)
                        }
                    })
                    .map(|(_, style)| *style)
                    .next_back();

                // Collect neighbors once; reused for both glyph primitive and color decisions.
                let all_neighbors: Vec<WorldPos> =
                    routed_window_graph.neighbors(*world_pos).collect();

                // Highlight takes full priority: skip lowlight logic entirely when present.
                let (character, fg_color) = if let Some(style) = highlighted_style {
                    let active_edges: Vec<_> = edge_highlights
                        .iter()
                        .filter(|(_, s)| *s == style)
                        .cloned()
                        .collect();
                    let highlight_graph = RoutedWindowGraph::from_visual_edges(&active_edges);
                    let high_glyph =
                        compute_junction_glyph(highlight_graph.neighbors(*world_pos), *world_pos);
                    let ch = if style.merge_glyphs {
                        let high_char = match style.line_style {
                            LineStyle::Normal => high_glyph.glyph(),
                            LineStyle::Bold => high_glyph.heavy_glyph(),
                            LineStyle::Dashed => high_glyph.dashed_glyph(),
                        };
                        MergeStrategy::Fuzzy
                            .merge(&base_glyph.glyph().to_string(), &high_char.to_string())
                            .chars()
                            .next()
                            .unwrap_or('?')
                    } else {
                        match style.line_style {
                            LineStyle::Normal => high_glyph.glyph(),
                            LineStyle::Bold => high_glyph.heavy_glyph(),
                            LineStyle::Dashed => high_glyph.dashed_glyph(),
                        }
                    };
                    let color = match style.color {
                        Color::Reset => theme[0x07],
                        c => c,
                    };
                    (ch, color)
                } else {
                    // Compute once, share between glyph and color decisions below.
                    let lowlight_mask: Vec<bool> = all_neighbors
                        .iter()
                        .map(|&nb| {
                            is_lowlight_only_connection(*world_pos, nb, lowlights, edge_highlights)
                        })
                        .collect();
                    let all_dim = !lowlight_mask.is_empty() && lowlight_mask.iter().all(|&x| x);
                    let any_dim = lowlight_mask.iter().any(|&x| x);
                    // Mixed junction: exclude lowlight-only arms so the glyph reflects only the
                    // live connections, avoiding spurious branches pointing into dimmed edges.
                    let ch = if any_dim && !all_dim {
                        let lit = all_neighbors
                            .iter()
                            .zip(&lowlight_mask)
                            .filter_map(|(&nb, &dim)| (!dim).then_some(nb));
                        compute_junction_glyph(lit, *world_pos).glyph()
                    } else {
                        base_glyph.glyph()
                    };
                    let color = if all_dim { lowlight_color } else { edge_color };
                    (ch, color)
                };

                // Render each degree-one wormhole as a horizontal direction marker.
                let character = if matches!(node.role, NodeRole::Wormhole(_)) {
                    match routed_window_graph.neighbors(*world_pos).next() {
                        Some(neighbor) if neighbor.x > world_pos.x => '◁',
                        Some(neighbor) if neighbor.x < world_pos.x => '▷',
                        _ => character,
                    }
                } else {
                    character
                };
                buffer.set_char_styled(*world_pos, character, Style::default().fg(fg_color));
            }
        }
    }

    // Curved arrowheads follow the actual copies at the ends of each traced route.
    // Rectilinear arrows mark travel against the flow between representative positions.
    let arrow_route = |edge: &PortedEdge<NodeIndex>| {
        if layout_mode.is_curved() {
            routed_window_graph.routes.get(edge).map(Vec::as_slice)
        } else {
            routed_window_graph.route(edge)
        }
        .filter(|_| {
            [edge.source, edge.target]
                .iter()
                .all(|node| routed_window_graph.node_positions.contains_key(node))
        })
    };
    let obstacles = (!layout_mode.is_curved()).then(|| {
        ArrowObstacles::new(
            routed_window_graph,
            routed_window_graph
                .domain_edges
                .iter()
                .filter_map(arrow_route),
        )
    });
    let mut flank_arrows: Vec<ArrowMark> = Vec::new();
    for edge in &routed_window_graph.domain_edges {
        let Some(route) = arrow_route(edge) else {
            continue;
        };
        if let Some(obstacles) = &obstacles {
            if route_runs_against_flow(routed_window_graph, route) {
                draw_arrows(buffer, route, ARROW_GAPS, obstacles);
            }
            continue;
        }
        // A curved edge shows its direction with one arrowhead on the flank of its target node,
        // decided like the edge's last stroke.
        let [.., before, last] = route else {
            continue;
        };
        let is_covered = routed_window_graph
            .drawings(*before, *last)
            .into_iter()
            .any(|(ends, _)| has_directed_highlight(ends));
        let layers = if is_covered {
            let directed = directed_highlights
                .iter()
                .filter(|(highlighted, _)| highlighted == edge)
                .copied();
            highlight_layers(directed, layout_mode, theme)
        } else {
            let segment = segment_highlights(*before, *last).map(|style| (*edge, style));
            highlight_layers(segment, layout_mode, theme)
        };
        for (layer, highlighted_style) in layers.into_iter().enumerate() {
            let (arrow_color, arrow_line_style) =
                edge_look(*before, *last, true, highlighted_style);
            if let Some(mark) = flank_arrow(
                routed_window_graph,
                (edge, route),
                &content_rects,
                buffer,
                arrow_color,
            ) {
                flank_arrows.push(ArrowMark {
                    tip: on_layer(mark.tip, layer),
                    highlighted: arrow_line_style == LineStyle::Bold,
                    ..mark
                });
            }
        }
    }
    // Edges that arrive at one flank row share an arrowhead position, and the last one drawn
    // shows, so the highlighted arrowheads go on top.
    flank_arrows.sort_by_key(|mark| mark.highlighted);
    overlay_primitives.extend(flank_arrows.into_iter().map(OverlayPrimitive::Arrow));
    overlay_primitives
}

/// The arrowhead that marks where a curved edge ends, or `None` when the edge ends on something
/// other than a data node: a wormhole door or a routing node has no flank to rest on.
///
/// The tip is the end of the route's last curve, which the offsets of its side have already
/// moved to the edge's own row, so a node's arriving and leaving edges never share an arrowhead.
fn flank_arrow(
    routed_window_graph: &RoutedWindowGraph,
    (edge, route): (&PortedEdge<NodeIndex>, &[WorldPos]),
    content_rects: &HashMap<WorldPos, WorldRect>,
    buffer: &WorldBuffer<'_>,
    color: Color,
) -> Option<ArrowMark> {
    let [.., before, last] = route else {
        return None;
    };
    let target_node = routed_window_graph.node_data_by_pos.get(last)?;
    if edge.is_hairpin() || !matches!(target_node.role, NodeRole::Data(_)) {
        return None;
    }
    // An edge that arrives through a loop reaches its node from the side the loop bulges toward.
    let loop_side = routed_window_graph
        .lateral_sides(*before, *last)
        .iter()
        .copied()
        .find(|&side| side == edge.ports.target);
    let offsets = *routed_window_graph.edge_rows.arrivals.get(edge)?;
    let routed = routed_edge_curve(
        routed_window_graph,
        (*before, routed_window_graph.node_data_by_pos.get(before)?),
        (*last, target_node),
        content_rects,
        offsets,
        (color, LineStyle::Normal),
        loop_side,
    );
    // A loopback reaches its node through a flat stub from the node's border to where the
    // turnaround curve starts, so its arrowhead goes at the border end of the stub.
    let tip = routed.stub.map_or(routed.curve.to, |stub| stub.from);
    let travels_east = match loop_side {
        Some(side) => side == NodeSide::West,
        None => last.x >= before.x,
    };
    Some(ArrowMark {
        tip: buffer.world_to_terminal_continuous(tip),
        direction: (if travels_east { 1.0 } else { -1.0 }, 0.0),
        color,
        highlighted: false,
    })
}

/// Recolor the on-screen cells of a node region: sequence glyphs take the color as foreground and
/// everything else as background. Cells outside the viewport are never visited, so a node
/// megabases wide costs no more than the screen.
fn tint_cells(buffer: &mut WorldBuffer<'_>, region: WorldRect, color: Color) {
    let Some(visible) = buffer
        .visible_cells()
        .and_then(|visible| visible.intersection(&region))
    else {
        return;
    };
    for y in visible.min.y..=visible.max.y {
        for x in visible.min.x..=visible.max.x {
            let position = WorldPos::new(x, y);
            if let Some((character, style)) = buffer.get_char_styled(position) {
                let new_style = if character == NODE_GLYPH {
                    style.fg(color)
                } else {
                    style.bg(color)
                };
                buffer.set_char_styled(position, character, new_style);
            }
        }
    }
}

/// Inclusive x-spans per row, sorted and merged. Arrows reason about whole stretches of wire
/// rather than single cells, since a route can run to the center of a node megabases wide.
type RowSpans = HashMap<i64, Vec<(i64, i64)>>;

/// Sort `spans` and merge those that overlap or touch.
fn merge_spans(spans: &mut Vec<(i64, i64)>) {
    spans.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(spans.len());
    for &(first, last) in spans.iter() {
        match merged.last_mut() {
            Some((_, previous_last)) if first <= *previous_last + 1 => {
                *previous_last = (*previous_last).max(last);
            }
            _ => merged.push((first, last)),
        }
    }
    *spans = merged;
}

/// The spans covered by both of two sorted, merged lists.
fn intersect_spans(first: &[(i64, i64)], second: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut overlap = Vec::new();
    let (mut first_index, mut second_index) = (0, 0);
    while first_index < first.len() && second_index < second.len() {
        let low = first[first_index].0.max(second[second_index].0);
        let high = first[first_index].1.min(second[second_index].1);
        if low <= high {
            overlap.push((low, high));
        }
        if first[first_index].1 < second[second_index].1 {
            first_index += 1;
        } else {
            second_index += 1;
        }
    }
    overlap
}

/// What an arrow cannot sit on: the data nodes, and the stretches of wire that routes run
/// through in both horizontal directions, such as the bus a hairpin shares with the edges
/// beside it. An arrow there would point one way along a wire that carries both.
struct ArrowObstacles {
    data_nodes: RowSpans,
    two_way: RowSpans,
}

impl ArrowObstacles {
    fn new<'a>(
        routed_window_graph: &RoutedWindowGraph,
        routes: impl Iterator<Item = &'a [WorldPos]>,
    ) -> Self {
        let mut data_nodes = RowSpans::new();
        for (center, node) in routed_window_graph.nodes() {
            if !matches!(node.role, NodeRole::Data(_)) {
                continue;
            }
            let rect = node.vertical_anchor.rect(*center, node.size);
            for row in rect.min.y..=rect.max.y {
                data_nodes
                    .entry(row)
                    .or_default()
                    .push((rect.min.x, rect.max.x));
            }
        }
        data_nodes.values_mut().for_each(merge_spans);

        let mut rightward = RowSpans::new();
        let mut leftward = RowSpans::new();
        for route in routes {
            for segment in route.windows(2) {
                let (start, end) = (segment[0], segment[1]);
                if start.y != end.y {
                    continue;
                }
                let spans = if end.x > start.x {
                    &mut rightward
                } else {
                    &mut leftward
                };
                spans
                    .entry(start.y)
                    .or_default()
                    .push((start.x.min(end.x), start.x.max(end.x)));
            }
        }
        let mut two_way = RowSpans::new();
        for (row, mut right_spans) in rightward {
            let Some(mut left_spans) = leftward.remove(&row) else {
                continue;
            };
            merge_spans(&mut right_spans);
            merge_spans(&mut left_spans);
            let overlap = intersect_spans(&right_spans, &left_spans);
            if !overlap.is_empty() {
                two_way.insert(row, overlap);
            }
        }
        Self {
            data_nodes,
            two_way,
        }
    }

    /// The spans of `first..=last` on `row` where an arrow may go, in ascending order.
    fn free_spans(&self, row: i64, first: i64, last: i64) -> Vec<(i64, i64)> {
        let mut blocked: Vec<(i64, i64)> = [&self.data_nodes, &self.two_way]
            .into_iter()
            .filter_map(|spans| spans.get(&row))
            .flatten()
            .copied()
            .filter(|&(blocked_first, blocked_last)| blocked_last >= first && blocked_first <= last)
            .collect();
        merge_spans(&mut blocked);
        let mut free = Vec::new();
        let mut next = first;
        for (blocked_first, blocked_last) in blocked {
            if blocked_first > next {
                free.push((next, blocked_first - 1));
            }
            next = next.max(blocked_last + 1);
        }
        if next <= last {
            free.push((next, last));
        }
        free
    }
}

/// How many of `spans`' cells lie west of column `x`.
fn cells_west_of(spans: &[(i64, i64)], x: i64) -> i64 {
    spans
        .iter()
        .map(|&(first, last)| (last.min(x - 1) - first + 1).max(0))
        .sum()
}

/// The column of the `index`th cell, counted from the west, of `spans`.
fn column_of_cell(spans: &[(i64, i64)], index: i64) -> Option<i64> {
    let mut remaining = index;
    for &(first, last) in spans {
        let length = last - first + 1;
        if remaining < length {
            return Some(first + remaining);
        }
        remaining -= length;
    }
    None
}

/// Returns true if both `point_a` and `point_b` lie on the axis-aligned segment
/// from `seg_start` to `seg_end`.
fn both_points_on_segment(
    seg_start: WorldPos,
    seg_end: WorldPos,
    point_a: WorldPos,
    point_b: WorldPos,
) -> bool {
    if seg_start.x == seg_end.x && point_a.x == seg_start.x && point_b.x == seg_start.x {
        let lo = seg_start.y.min(seg_end.y);
        let hi = seg_start.y.max(seg_end.y);
        point_a.y >= lo && point_a.y <= hi && point_b.y >= lo && point_b.y <= hi
    } else if seg_start.y == seg_end.y && point_a.y == seg_start.y && point_b.y == seg_start.y {
        let lo = seg_start.x.min(seg_end.x);
        let hi = seg_start.x.max(seg_end.x);
        point_a.x >= lo && point_a.x <= hi && point_b.x >= lo && point_b.x <= hi
    } else {
        false
    }
}

/// Returns true if the connection from `routing_node` to `neighbor` lies on a lowlight
/// segment but not on any highlight segment — meaning it should be rendered dimmed.
fn is_lowlight_only_connection(
    routing_node: WorldPos,
    neighbor: WorldPos,
    lowlights: &[(WorldPos, WorldPos)],
    edge_highlights: &[((WorldPos, WorldPos), PathStyle)],
) -> bool {
    let on_lowlight = lowlights
        .iter()
        .any(|(start, end)| both_points_on_segment(*start, *end, routing_node, neighbor));
    let on_highlight = edge_highlights
        .iter()
        .any(|((start, end), _)| both_points_on_segment(*start, *end, routing_node, neighbor));
    on_lowlight && !on_highlight
}

/// Compute the junction glyph for a routing node given its neighbors.
fn compute_junction_glyph(
    neighbors: impl Iterator<Item = WorldPos>,
    pos: WorldPos,
) -> JunctionSymbol {
    let mut connections = 0u8;
    for neighbor in neighbors {
        if neighbor.y < pos.y {
            connections |= 0b0010; // South
        } else if neighbor.y > pos.y {
            connections |= 0b1000; // North
        }
        if neighbor.x < pos.x {
            connections |= 0b0001; // West
        } else if neighbor.x > pos.x {
            connections |= 0b0100; // East
        }
    }
    JunctionSymbol::new(connections)
}

/// Draw a rectilinear edge between two world positions (horizontal or vertical only),
/// using the specified line style for box-drawing characters.
fn draw_rectilinear_segment(
    buffer: &mut WorldBuffer,
    source: WorldPos,
    target: WorldPos,
    color: Color,
    line_style: LineStyle,
) {
    let style = Style::default().fg(color);

    let (v_ch, h_ch) = match line_style {
        LineStyle::Normal => ('│', '─'),
        LineStyle::Bold => ('┃', '━'),
        LineStyle::Dashed => ('┊', '╌'),
    };

    if source.x == target.x {
        // Vertical edge
        let (min_y, max_y) = if source.y < target.y {
            (source.y, target.y)
        } else {
            (target.y, source.y)
        };

        for y in min_y..=max_y {
            buffer.set_char_styled(WorldPos::new(source.x, y), v_ch, style);
        }
    } else if source.y == target.y {
        // Horizontal edge
        let (min_x, max_x) = if source.x < target.x {
            (source.x, target.x)
        } else {
            (target.x, source.x)
        };

        for x in min_x..=max_x {
            let pos = WorldPos::new(x, source.y);

            // Don't overwrite a vertical line with a horizontal one.
            // Vertical edges take priority at crossings (normal, heavy, and dashed).
            if !matches!(
                buffer.get_char(pos),
                Some('│') | Some('┃') | Some('┊') | Some('┆')
            ) {
                buffer.set_char_styled(pos, h_ch, style);
            }
        }
    }
}

/// Whether a domain edge's route runs against the layout's left-to-right flow, through a loop or
/// along a segment heading west. Only such edges need arrows: rightward flow is the default
/// reading direction, so an arrow is worth drawing where that implication fails.
fn route_runs_against_flow(routed_window_graph: &RoutedWindowGraph, route: &[WorldPos]) -> bool {
    let passes_loop = route.windows(2).any(|segment| {
        !routed_window_graph
            .lateral_sides(segment[0], segment[1])
            .is_empty()
    });
    passes_loop || route.windows(2).any(|segment| segment[1].x < segment[0].x)
}

/// The runs of a route that go one way in a straight line, so a run split by routing nodes
/// counts once.
fn straight_runs(route: &[WorldPos]) -> Vec<(WorldPos, WorldPos)> {
    let mut runs: Vec<(WorldPos, WorldPos)> = Vec::new();
    for segment in route.windows(2) {
        let (start, end) = (segment[0], segment[1]);
        let direction = WorldPos::new((end.x - start.x).signum(), (end.y - start.y).signum());
        if let Some((run_start, run_end)) = runs.last_mut() {
            let run_direction = WorldPos::new(
                (run_end.x - run_start.x).signum(),
                (run_end.y - run_start.y).signum(),
            );
            if *run_end == start && run_direction == direction {
                *run_end = end;
                continue;
            }
        }
        runs.push((start, end));
    }
    runs
}

/// The horizontal runs of a rectilinear route as drawn, each as its first and last cell in the
/// direction of travel, along one row.
fn horizontal_runs(route: &[WorldPos]) -> Vec<(WorldPos, WorldPos)> {
    straight_runs(route)
        .into_iter()
        .filter(|(start, end)| start.y == end.y)
        .collect()
}

/// Mark the direction of a domain edge on each westward horizontal run of its route (see
/// [`horizontal_runs`]), with `◀`. Eastward runs are the default reading direction and stay
/// bare, so an arrow only appears where that implication fails. A run carries at least one
/// arrow, with additional arrows exactly `gaps` cells apart. The unused distance is split
/// between the two ends. Vertical and slanted stretches are left bare. An arrow replaces only
/// the wire of the route.
///
/// Runs are handled as spans, and only the arrows that fall inside the viewport are visited, so
/// the cost follows the screen and not the length of the run.
fn draw_arrows(
    buffer: &mut WorldBuffer,
    route: &[WorldPos],
    gaps: i64,
    obstacles: &ArrowObstacles,
) {
    let Some(visible) = buffer.visible_cells() else {
        return;
    };
    for (start, end) in horizontal_runs(route) {
        if end.x > start.x || start.y < visible.min.y || start.y > visible.max.y {
            continue;
        }
        let free_spans = obstacles.free_spans(start.y, end.x.min(start.x), end.x.max(start.x));
        let free_count: i64 = free_spans
            .iter()
            .map(|&(first, last)| last - first + 1)
            .sum();
        if free_count == 0 {
            continue;
        }
        // Free cells are numbered from the west. The first and last ones on screen bound the
        // arrows worth looking at: a slot outside the view stays skipped.
        let first_visible = cells_west_of(&free_spans, visible.min.x);
        let last_visible = cells_west_of(&free_spans, visible.max.x + 1) - 1;
        let layout = ArrowLayout::new(free_count, gaps);
        for slot in layout.slots_between(first_visible, last_visible) {
            let Some(column) = column_of_cell(&free_spans, slot) else {
                continue;
            };
            // A slot that lands on a corner or junction moves to the nearest cell that can take
            // the arrow. Leftward travel breaks ties toward the east, where its run begins.
            let accepts_cell = |index: i64| {
                column_of_cell(&free_spans, index)
                    .and_then(|column| buffer.get_char_styled(WorldPos::new(column, start.y)))
                    .is_some_and(|(character, _)| is_horizontal_wire(character))
            };
            if buffer
                .get_char_styled(WorldPos::new(column, start.y))
                .is_none()
            {
                continue;
            }
            let nearest = (0..=gaps)
                .flat_map(|distance| [slot + distance, slot - distance])
                .find(|&index| (0..free_count).contains(&index) && accepts_cell(index));
            let Some(index) = nearest else {
                continue;
            };
            let Some(column) = column_of_cell(&free_spans, index) else {
                continue;
            };
            let position = WorldPos::new(column, start.y);
            if let Some((_, style)) = buffer.get_char_styled(position) {
                buffer.set_char_styled(position, '◀', style);
            }
        }
    }
}

/// Where a run's arrows sit among its free cells, numbered from the west. The leftover
/// distance is split by integer division, so the odd cell always falls on the same physical
/// side: a rightward edge and the leftward edge over the same cells would otherwise round
/// opposite ways and their arrows would sit one cell apart.
struct ArrowLayout {
    first_slot: i64,
    arrow_count: i64,
    gaps: i64,
}

impl ArrowLayout {
    fn new(free_count: i64, gaps: i64) -> Self {
        let arrow_count = ((free_count - 1) / gaps).max(1);
        let first_slot = (free_count - 1 - (arrow_count - 1) * gaps) / 2;
        Self {
            first_slot,
            arrow_count,
            gaps,
        }
    }

    /// The slots among cells `first..=last`, in ascending order.
    fn slots_between(&self, first: i64, last: i64) -> impl Iterator<Item = i64> + use<> {
        let Self {
            first_slot,
            arrow_count,
            gaps,
        } = *self;
        let low = (first - first_slot + gaps - 1).div_euclid(gaps).max(0);
        let high = (last - first_slot).div_euclid(gaps).min(arrow_count - 1);
        (low..=high).map(move |arrow_index| first_slot + arrow_index * gaps)
    }
}

/// Only a plain horizontal stroke can be replaced without hiding a turn or junction.
fn is_horizontal_wire(character: char) -> bool {
    matches!(character, '─' | '━' | '╌' | '┄' | '┈')
}

#[cfg(test)]
mod curved_highlight_tests {
    use petgraph::{graph::NodeIndex, visit::GraphBase};
    use ratatui::{buffer::Buffer, layout::Rect, style::Color};

    use super::{
        Endcap, NodeRenderer, PathStyle, PlotDecorations, plot_routed_window_graph_with_highlights,
    };
    use crate::{
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::{LocalPos, WorldPos, WorldRect},
        layout::{LayoutNode, NodeRole},
        layout_mode::LayoutMode,
        overlay_primitive::OverlayPrimitive,
        routed_window_graph::RoutedWindowGraph,
        theme::current_theme,
        window_geometry::NODE_GLYPH,
        world_buffer::{WorldBuffer, WorldViewport},
    };

    /// Draws every node as a single glyph, regardless of domain data.
    #[derive(Debug, Clone, Copy, Default)]
    struct MinimalNodeRenderer;

    impl<G: GraphBase> NodeRenderer<G> for MinimalNodeRenderer {
        fn get_node_size(&self, _node: &G::NodeId) -> (u64, u64) {
            (1, 1)
        }

        fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, _node_id: &G::NodeId) {
            buffer.set_char(area.left_center(), NODE_GLYPH);
        }
    }

    /// A domain edge between two nodes that attaches east to west.
    fn domain_edge(source: usize, target: usize) -> PortedEdge<NodeIndex> {
        PortedEdge::new(
            NodeIndex::new(source),
            NodeIndex::new(target),
            EdgePorts::default(),
        )
    }

    /// Two plain edges between routing nodes at different coordinates, so each is a diagonal:
    /// edge 0 runs up, edge 1 runs down, and they cross in the middle cells.
    fn crossing_graph() -> (RoutedWindowGraph, [WorldPos; 4]) {
        let points = [
            WorldPos::new(0, 0),
            WorldPos::new(10, 6),
            WorldPos::new(0, 6),
            WorldPos::new(10, 0),
        ];
        let mut graph = RoutedWindowGraph::empty();
        for point in &points {
            graph.node_data_by_pos.insert(
                *point,
                LayoutNode::new(
                    NodeRole::Routing,
                    LocalPos::new_xy(point.x, point.y),
                    (1, 1),
                    None,
                ),
            );
            graph.graph.add_node(*point);
        }
        graph
            .graph
            .add_edge(points[0], points[1], vec![domain_edge(0, 1)]);
        graph
            .graph
            .add_edge(points[2], points[3], vec![domain_edge(2, 3)]);
        (graph, points)
    }

    fn plot(
        graph: &RoutedWindowGraph,
        highlights: &[((WorldPos, WorldPos), PathStyle)],
        lowlights: &[(WorldPos, WorldPos)],
    ) -> (Buffer, Vec<OverlayPrimitive>) {
        let world_viewport = WorldViewport {
            camera_current: WorldPos::new(5, 3),
            viewport_bounds: Rect::new(0, 0, 12, 8),
            ..WorldViewport::default()
        };
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let theme = current_theme();
        let overlay_primitives = {
            let mut world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);
            plot_routed_window_graph_with_highlights::<
                MinimalNodeRenderer,
                petgraph::graph::DiGraph<(), ()>,
            >(
                graph,
                &mut world_buffer,
                &MinimalNodeRenderer,
                &petgraph::graph::DiGraph::new(),
                PlotDecorations {
                    node_highlights: &[],
                    edge_highlights: highlights,
                    hairpin_highlights: &[],
                    directed_highlights: &[],
                    cell_highlights: &[],
                    lowlights,
                    node_lowlights: &[],
                },
                &theme,
                LayoutMode::Curved,
            )
        };
        (buffer, overlay_primitives)
    }

    #[test]
    fn test_overlay_primitives_list_highlights_last_and_lowlights_first() {
        let (graph, points) = crossing_graph();
        let bold_red =
            PathStyle::new(Color::Red).with_line_style(crate::highlight_style::LineStyle::Bold);
        let (buffer, overlay_primitives) = plot(
            &graph,
            &[((points[0], points[1]), bold_red)],
            &[(points[2], points[3])],
        );
        assert!(
            buffer.content.iter().all(|cell| cell.symbol() == " "),
            "curved drawing leaves the buffer empty"
        );
        assert_eq!(overlay_primitives.len(), 2);
        let theme = current_theme();
        let OverlayPrimitive::Bezier(dimmed) = overlay_primitives[0] else {
            panic!("should report a curve");
        };
        let OverlayPrimitive::Bezier(highlighted) = overlay_primitives[1] else {
            panic!("should report a curve");
        };
        assert_eq!(dimmed.color, theme[0x04], "dimmed edge first");
        assert_eq!(dimmed.line_style, crate::highlight_style::LineStyle::Dashed);
        assert_eq!(highlighted.color, Color::Red, "highlight last");
        assert_eq!(
            highlighted.line_style,
            crate::highlight_style::LineStyle::Bold
        );
    }

    /// One edge between two routing points on row 3, which the camera of [`plot`] looks at.
    fn edge_along_row(from_x: i64, to_x: i64) -> RoutedWindowGraph {
        let mut graph = RoutedWindowGraph::empty();
        let points = [WorldPos::new(from_x, 3), WorldPos::new(to_x, 3)];
        for point in &points {
            graph.node_data_by_pos.insert(
                *point,
                LayoutNode::new(
                    NodeRole::Routing,
                    LocalPos::new_xy(point.x, point.y),
                    (1, 1),
                    None,
                ),
            );
            graph.graph.add_node(*point);
        }
        graph
            .graph
            .add_edge(points[0], points[1], vec![domain_edge(0, 1)]);
        graph
    }

    /// Two data nodes joined by an edge and its mirror, which run opposite ways over one
    /// segment: the forward edge east to west, its mirror from the west side of the east node.
    fn mirrored_pair() -> (RoutedWindowGraph, [PortedEdge<NodeIndex>; 2], [WorldPos; 2]) {
        let (west, east) = (WorldPos::new(0, 3), WorldPos::new(10, 3));
        let mut graph = RoutedWindowGraph::empty();
        for (index, position) in [west, east].into_iter().enumerate() {
            graph.node_data_by_pos.insert(
                position,
                LayoutNode::new(
                    NodeRole::Data(NodeIndex::new(index)),
                    LocalPos::new_xy(position.x, position.y),
                    (1, 1),
                    None,
                ),
            );
            graph.node_positions.insert(NodeIndex::new(index), position);
            graph.graph.add_node(position);
        }
        let (first, second) = (NodeIndex::new(0), NodeIndex::new(1));
        let forward = PortedEdge::new(first, second, EdgePorts::default());
        let mirror = PortedEdge::new(
            second,
            first,
            EdgePorts::new(NodeSide::West, NodeSide::East),
        );
        graph.graph.add_edge(west, east, vec![forward, mirror]);
        graph.domain_edges = vec![forward, mirror];
        graph.trace_edges();
        (graph, [forward, mirror], [west, east])
    }

    /// The colors of the curves and of the arrowheads a directed highlight of `highlighted` leaves
    /// on the mirrored pair.
    fn colors_when_highlighting(highlighted: usize) -> (Vec<Color>, Vec<Color>) {
        let (graph, edges, [west, east]) = mirrored_pair();
        let directed = [(edges[highlighted], PathStyle::new(Color::Red))];
        let world_viewport = WorldViewport {
            camera_current: WorldPos::new(5, 3),
            viewport_bounds: Rect::new(0, 0, 12, 8),
            ..WorldViewport::default()
        };
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);
        let primitives = plot_routed_window_graph_with_highlights::<
            MinimalNodeRenderer,
            petgraph::graph::DiGraph<(), ()>,
        >(
            &graph,
            &mut world_buffer,
            &MinimalNodeRenderer,
            &petgraph::graph::DiGraph::new(),
            PlotDecorations {
                node_highlights: &[],
                edge_highlights: &[((west, east), PathStyle::new(Color::Red))],
                hairpin_highlights: &[],
                directed_highlights: &directed,
                cell_highlights: &[],
                lowlights: &[],
                node_lowlights: &[],
            },
            &current_theme(),
            LayoutMode::Curved,
        );
        let curves = primitives
            .iter()
            .filter_map(|primitive| match primitive {
                OverlayPrimitive::Bezier(curve) => Some(curve.color),
                _ => None,
            })
            .collect();
        let arrows = primitives
            .iter()
            .filter_map(|primitive| match primitive {
                OverlayPrimitive::Arrow(mark) => Some(mark.color),
                _ => None,
            })
            .collect();
        (curves, arrows)
    }

    #[test]
    fn test_directed_highlight_lights_one_of_two_opposite_edges_on_a_shared_segment() {
        let ordinary = current_theme()[0x05];
        for highlighted in 0..2 {
            let (colors, arrow_colors) = colors_when_highlighting(highlighted);
            assert_eq!(
                arrow_colors
                    .iter()
                    .filter(|color| **color == Color::Red)
                    .count(),
                1,
                "edge {highlighted} alone should light its arrowhead: {arrow_colors:?}"
            );
            assert!(arrow_colors.contains(&ordinary));
            assert_eq!(
                colors.iter().filter(|color| **color == Color::Red).count(),
                1,
                "edge {highlighted} alone should light: {colors:?}"
            );
            assert!(
                colors.contains(&ordinary),
                "the other edge should stay dark"
            );
        }
    }

    #[test]
    fn test_edge_far_from_the_viewport_builds_no_overlay_primitives() {
        let (_, overlay_primitives) = plot(&edge_along_row(1_000, 1_100), &[], &[]);
        assert!(overlay_primitives.is_empty());
    }

    #[test]
    fn test_edge_crossing_the_viewport_keeps_its_overlay_primitive_when_both_endpoints_are_off_screen()
     {
        let (_, overlay_primitives) = plot(&edge_along_row(-1_000, 1_000), &[], &[]);
        assert!(
            overlay_primitives
                .iter()
                .any(|primitive| matches!(primitive, OverlayPrimitive::Bezier(_)))
        );
    }

    /// Counts how many nodes it is asked to draw.
    struct CountingRenderer {
        rendered: std::cell::Cell<usize>,
    }

    impl NodeRenderer<petgraph::graph::DiGraph<(), ()>> for CountingRenderer {
        fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
            (1, 1)
        }

        fn render_node(&self, _buffer: &mut WorldBuffer, _area: WorldRect, _node_id: &NodeIndex) {
            self.rendered.set(self.rendered.get() + 1);
        }
    }

    #[test]
    fn test_nodes_outside_the_viewport_are_not_rendered() {
        let mut graph = RoutedWindowGraph::empty();
        for (index, x) in [(0, 3), (1, 5_000)] {
            let position = WorldPos::new(x, 3);
            graph.node_data_by_pos.insert(
                position,
                LayoutNode::new(
                    NodeRole::Data(NodeIndex::new(index)),
                    LocalPos::new_xy(position.x, position.y),
                    (1, 1),
                    None,
                ),
            );
            graph.graph.add_node(position);
        }
        let world_viewport = WorldViewport {
            camera_current: WorldPos::new(5, 3),
            viewport_bounds: Rect::new(0, 0, 12, 8),
            ..WorldViewport::default()
        };
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let renderer = CountingRenderer {
            rendered: std::cell::Cell::new(0),
        };
        let mut world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);
        plot_routed_window_graph_with_highlights(
            &graph,
            &mut world_buffer,
            &renderer,
            &petgraph::graph::DiGraph::<(), ()>::new(),
            PlotDecorations {
                node_highlights: &[],
                edge_highlights: &[],
                hairpin_highlights: &[],
                directed_highlights: &[],
                cell_highlights: &[],
                lowlights: &[],
                node_lowlights: &[],
            },
            &current_theme(),
            LayoutMode::Curved,
        );
        assert_eq!(renderer.rendered.get(), 1);
    }

    /// Reports every node as a start or end sentinel.
    struct EndcapRenderer(Endcap);

    impl NodeRenderer<petgraph::graph::DiGraph<(), ()>> for EndcapRenderer {
        fn get_node_size(&self, _node: &NodeIndex) -> (u64, u64) {
            (1, 1)
        }

        fn render_node(&self, buffer: &mut WorldBuffer, area: WorldRect, _node_id: &NodeIndex) {
            buffer.set_char(area.left_center(), 'X');
        }

        fn endcap(&self, _node: &NodeIndex) -> Option<Endcap> {
            Some(self.0)
        }
    }

    /// The x of each overlay line a lone sentinel produces, and whether it also drew a glyph.
    fn endcap_line_xs(endcap: Endcap, layout_mode: LayoutMode) -> (Vec<f64>, bool) {
        let mut graph = RoutedWindowGraph::empty();
        let position = WorldPos::new(5, 3);
        graph.node_data_by_pos.insert(
            position,
            LayoutNode::new(
                NodeRole::Data(NodeIndex::new(0)),
                LocalPos::new_xy(position.x, position.y),
                (1, 1),
                None,
            ),
        );
        graph.graph.add_node(position);
        let world_viewport = WorldViewport {
            camera_current: WorldPos::new(5, 3),
            viewport_bounds: Rect::new(0, 0, 12, 8),
            ..WorldViewport::default()
        };
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);
        let primitives = plot_routed_window_graph_with_highlights(
            &graph,
            &mut world_buffer,
            &EndcapRenderer(endcap),
            &petgraph::graph::DiGraph::<(), ()>::new(),
            PlotDecorations {
                node_highlights: &[],
                edge_highlights: &[],
                hairpin_highlights: &[],
                directed_highlights: &[],
                cell_highlights: &[],
                lowlights: &[],
                node_lowlights: &[],
            },
            &current_theme(),
            layout_mode,
        );
        let drew_glyph = buffer.content.iter().any(|cell| cell.symbol() == "X");
        let xs = primitives
            .iter()
            .filter_map(|primitive| match primitive {
                OverlayPrimitive::Line(segment) => {
                    assert_eq!(segment.from.0, segment.to.0, "should be vertical");
                    assert_eq!((segment.to.1 - segment.from.1).abs(), 1.0);
                    Some(segment.from.0)
                }
                _ => None,
            })
            .collect();
        (xs, drew_glyph)
    }

    #[test]
    fn test_curved_sentinels_draw_two_lines_flush_to_the_attachment_side() {
        let (start, start_glyph) = endcap_line_xs(Endcap::Start, LayoutMode::Curved);
        let (end, end_glyph) = endcap_line_xs(Endcap::End, LayoutMode::Curved);
        assert!(!start_glyph && !end_glyph, "curved sentinels draw no glyph");
        assert_eq!((start.len(), end.len()), (2, 2));
        let cell_left = end[0].floor();
        assert!(
            start
                .iter()
                .all(|x| *x > cell_left && *x <= cell_left + 1.0)
        );
        assert!(start[0] > cell_left + 0.5, "start lines hug the right edge");
        assert!(end[0] < cell_left + 0.5, "end lines hug the left edge");
    }

    #[test]
    fn test_rectilinear_sentinels_keep_their_glyph() {
        let (lines, drew_glyph) = endcap_line_xs(Endcap::Start, LayoutMode::Rectilinear);
        assert!(lines.is_empty());
        assert!(drew_glyph);
    }
}

#[cfg(test)]
mod tests {
    use petgraph::graph::NodeIndex;
    use ratatui::{buffer::Buffer, layout::Rect, style::Color};

    use super::{
        ARROW_GAPS, ArrowLayout, ArrowObstacles, LineStyle, draw_arrows as draw_route_arrows,
        draw_rectilinear_segment,
    };
    use crate::{
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::WorldPos,
        routed_window_graph::RoutedWindowGraph,
        world_buffer::{WorldBuffer, WorldViewport},
    };

    fn ported_edge(
        source: NodeIndex,
        target: NodeIndex,
        ports: EdgePorts,
    ) -> PortedEdge<NodeIndex> {
        PortedEdge {
            source,
            target,
            ports,
        }
    }

    /// Draw the arrows of one domain edge, with the route traced and obstacles gathered the way
    /// painting does for the whole graph.
    fn draw_arrows(
        buffer: &mut WorldBuffer,
        graph: &RoutedWindowGraph,
        edge: &PortedEdge<NodeIndex>,
        gaps: i64,
    ) {
        let route = graph.route(edge);
        let obstacles = ArrowObstacles::new(graph, route.into_iter());
        if let Some(route) = route {
            draw_route_arrows(buffer, route, gaps, &obstacles);
        }
    }

    /// A routed graph holding one domain edge along `points`. A route that leaves westward leaves
    /// its source's west side and arrives on its east side.
    fn routed_edge(points: &[WorldPos]) -> (RoutedWindowGraph, PortedEdge<NodeIndex>) {
        let source = NodeIndex::new(0);
        let target = NodeIndex::new(usize::from(points.first() != points.last()));
        let ports = if points[1].x < points[0].x {
            EdgePorts::new(NodeSide::West, NodeSide::East)
        } else {
            EdgePorts::default()
        };
        let edge = ported_edge(source, target, ports);
        let mut graph = RoutedWindowGraph::empty();
        graph.node_positions.insert(source, points[0]);
        graph
            .node_positions
            .insert(target, points[points.len() - 1]);
        // Reverse insertion order so tracing cannot rely on graph storage order.
        for segment in points.windows(2).rev() {
            graph.graph.add_edge(segment[1], segment[0], vec![edge]);
        }
        graph.domain_edges = vec![edge];
        graph.trace_edges();
        (graph, edge)
    }

    fn rendered_arrows(
        points: &[WorldPos],
        world_viewport: &WorldViewport,
    ) -> Vec<(WorldPos, char)> {
        let (graph, edge) = routed_edge(points);
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, world_viewport);
        for (start, end, _) in graph.edges() {
            draw_rectilinear_segment(&mut world_buffer, start, end, Color::Red, LineStyle::Bold);
        }
        draw_arrows(&mut world_buffer, &graph, &edge, ARROW_GAPS);
        let mut arrows = Vec::new();
        let bounds = world_buffer.visible_world_area();
        for x in bounds.min.x..=bounds.max.x {
            for y in bounds.min.y..=bounds.max.y {
                let position = WorldPos::new(x, y);
                if let Some((character, style)) = world_buffer.get_char_styled(position)
                    && matches!(character, '▶' | '◀' | '▲' | '▼')
                {
                    assert_eq!(style.fg, Some(Color::Red));
                    arrows.push((position, character));
                }
            }
        }
        arrows
    }

    fn viewport() -> WorldViewport {
        WorldViewport {
            viewport_bounds: Rect::new(0, 0, 100, 80),
            ..WorldViewport::default()
        }
    }

    #[test]
    fn test_rectilinear_arrows_preserve_corners_and_junctions() {
        let points = [WorldPos::new(8, 0), WorldPos::new(0, 0)];
        let (graph, edge) = routed_edge(&points);
        let world_viewport = viewport();
        let mut buffer = Buffer::empty(world_viewport.viewport_bounds);
        let mut world_buffer = WorldBuffer::new(&mut buffer, &world_viewport);
        draw_rectilinear_segment(
            &mut world_buffer,
            points[1],
            points[0],
            Color::Red,
            LineStyle::Normal,
        );
        for (x, glyph) in [(2, '╮'), (4, '┼'), (6, '┬')] {
            world_buffer.set_char_styled(
                WorldPos::new(x, 0),
                glyph,
                ratatui::style::Style::default().fg(Color::Red),
            );
        }
        draw_arrows(&mut world_buffer, &graph, &edge, 1);
        for (x, glyph) in [(2, '╮'), (4, '┼'), (6, '┬')] {
            assert_eq!(world_buffer.get_char(WorldPos::new(x, 0)), Some(glyph));
        }
        assert!((0..=8).any(|x| world_buffer.get_char(WorldPos::new(x, 0)) == Some('◀')));
    }

    #[test]
    fn test_edge_route_follows_only_its_bundle() {
        let points = [
            WorldPos::new(0, 0),
            WorldPos::new(20, 0),
            WorldPos::new(20, -10),
            WorldPos::new(-20, -10),
            WorldPos::new(-20, 0),
            WorldPos::new(-10, 0),
        ];
        let (mut graph, edge) = routed_edge(&points);
        let reverse = ported_edge(edge.target, edge.source, EdgePorts::default());
        graph.graph.add_edge(points[0], points[5], vec![reverse]);
        let elsewhere = ported_edge(edge.source, NodeIndex::new(2), EdgePorts::default());
        graph
            .graph
            .add_edge(points[2], WorldPos::new(30, -10), vec![elsewhere]);
        graph.trace_edges();
        assert_eq!(graph.route(&edge), Some(points.as_slice()));
    }

    #[test]
    fn test_edge_route_tells_parallel_edges_apart_by_their_bundles() {
        // Two parallel edges between the same nodes: one leaves and arrives on the east sides
        // through a routing node to the right, the other on the west sides through one to the left.
        let source = NodeIndex::new(0);
        let target = NodeIndex::new(1);
        let (source_pos, target_pos) = (WorldPos::new(0, 0), WorldPos::new(20, 0));
        let (left, right) = (WorldPos::new(-10, 0), WorldPos::new(30, 5));
        let mut graph = RoutedWindowGraph::empty();
        graph.node_positions.insert(source, source_pos);
        graph.node_positions.insert(target, target_pos);
        let east_east = ported_edge(
            source,
            target,
            EdgePorts::new(NodeSide::East, NodeSide::East),
        );
        let west_west = ported_edge(
            source,
            target,
            EdgePorts::new(NodeSide::West, NodeSide::West),
        );
        for (via, edge) in [(right, east_east), (left, west_west)] {
            graph.graph.add_edge(source_pos, via, vec![edge]);
            graph.graph.add_edge(via, target_pos, vec![edge]);
        }
        graph.domain_edges = vec![east_east, west_west];
        graph.trace_edges();
        assert_eq!(
            graph.route(&east_east),
            Some([source_pos, right, target_pos].as_slice())
        );
        assert_eq!(
            graph.route(&west_west),
            Some([source_pos, left, target_pos].as_slice())
        );
    }

    #[test]
    fn test_rectilinear_eastward_route_carries_no_arrows() {
        let points = [WorldPos::new(0, 0), WorldPos::new(60, 0)];
        assert!(rendered_arrows(&points, &viewport()).is_empty());
    }

    #[test]
    fn test_rectilinear_arrows_mark_only_westward_runs() {
        let points = [
            WorldPos::new(0, 0),
            WorldPos::new(40, 0),
            WorldPos::new(40, 10),
            WorldPos::new(-40, 10),
            WorldPos::new(-40, 0),
            WorldPos::new(-20, 0),
        ];
        let arrows = rendered_arrows(&points, &viewport());
        let count_of = |expected: char| arrows.iter().filter(|(_, c)| *c == expected).count();
        // The eastward runs of 40 and 20 cells are implied; the 80 cell westward run carries
        // eight markers.
        assert_eq!(count_of('▶'), 0);
        assert_eq!(count_of('◀'), 8);
        assert_eq!(count_of('▲') + count_of('▼'), 0);
        assert!(
            arrows
                .iter()
                .filter(|(_, c)| *c == '◀')
                .all(|(position, _)| position.y == 10)
        );
    }

    #[test]
    fn test_arrows_are_spread_evenly_and_never_on_a_run_end() {
        for length in [2, 5, 20, 33, 80] {
            let points = [WorldPos::new(length, 0), WorldPos::new(0, 0)];
            let positions: Vec<i64> = rendered_arrows(&points, &viewport())
                .iter()
                .map(|(position, _)| position.x)
                .collect();
            assert!(!positions.is_empty());
            assert!(
                positions.iter().all(|&x| x > 0 && x < length),
                "{positions:?}"
            );
            let gaps: Vec<i64> = positions.windows(2).map(|pair| pair[1] - pair[0]).collect();
            assert!(
                gaps.iter().all(|gap| (gap - gaps[0]).abs() <= 1),
                "{gaps:?}"
            );
        }
    }

    #[test]
    fn test_arrows_are_ten_cells_apart_with_balanced_end_margins() {
        for (length, expected) in [
            (9, vec![4]),
            (19, vec![9]),
            (20, vec![5, 15]),
            (25, vec![7, 17]),
            (30, vec![5, 15, 25]),
        ] {
            // A leftward run marks the same cells as a rightward one over them.
            let points = [WorldPos::new(length, 0), WorldPos::new(0, 0)];
            let positions: Vec<i64> = rendered_arrows(&points, &viewport())
                .into_iter()
                .map(|(position, _)| position.x)
                .collect();
            assert_eq!(positions, expected, "arrow positions for length {length}");
        }
    }

    #[test]
    fn test_arrow_layout_rounds_toward_the_same_physical_side() {
        // Twelve free cells leave an odd cell over: the arrow goes on cell 5 from the west,
        // whichever way the run travels.
        let slots = |free_count| {
            ArrowLayout::new(free_count, 10)
                .slots_between(0, free_count - 1)
                .collect::<Vec<_>>()
        };
        assert_eq!(slots(12), vec![5]);
        assert_eq!(slots(25), vec![7, 17]);
    }

    #[test]
    fn test_arrow_layout_visits_only_slots_in_range() {
        let layout = ArrowLayout::new(1_000_005, 10);
        let visible: Vec<_> = layout.slots_between(500_000, 500_030).collect();
        assert!(visible.len() <= 4);
        assert!(
            visible
                .iter()
                .all(|slot| (500_000..=500_030).contains(slot))
        );
    }

    #[test]
    fn test_arrows_ignore_how_routing_nodes_split_a_run() {
        let points = [WorldPos::new(60, 0), WorldPos::new(0, 0)];
        let split_points = [
            WorldPos::new(60, 0),
            WorldPos::new(33, 0),
            WorldPos::new(7, 0),
            WorldPos::new(0, 0),
        ];
        assert_eq!(
            rendered_arrows(&split_points, &viewport()),
            rendered_arrows(&points, &viewport())
        );
    }

    #[test]
    fn test_arrows_keep_spacing_when_route_is_clipped() {
        let points = [WorldPos::new(40, 0), WorldPos::new(-40, 0)];
        let small_viewport = WorldViewport {
            viewport_bounds: Rect::new(0, 0, 20, 10),
            ..WorldViewport::default()
        };
        let expected: Vec<_> = rendered_arrows(&points, &viewport())
            .into_iter()
            .filter(|(position, _)| small_viewport.world_to_terminal(*position).is_some())
            .collect();
        assert_eq!(rendered_arrows(&points, &small_viewport), expected);
        assert!(!expected.is_empty());
    }

    #[test]
    fn test_edge_route_traces_self_loop_from_outgoing_port() {
        let points = [
            WorldPos::new(0, 0),
            WorldPos::new(20, 0),
            WorldPos::new(20, -20),
            WorldPos::new(-20, -20),
            WorldPos::new(-20, 0),
            WorldPos::new(0, 0),
        ];
        let (graph, edge) = routed_edge(&points);
        assert_eq!(graph.route(&edge), Some(points.as_slice()));
        // Only the 40 cell westward run carries markers, four of them.
        assert_eq!(rendered_arrows(&points, &viewport()).len(), 4);
    }

    #[test]
    fn test_edge_route_does_not_decorate_disconnected_segments() {
        let points = [
            WorldPos::new(0, 0),
            WorldPos::new(20, 0),
            WorldPos::new(40, 0),
        ];
        let (mut graph, edge) = routed_edge(&points);
        graph.graph.remove_edge(points[1], points[2]);
        graph.trace_edges();
        assert!(graph.route(&edge).is_none());
    }

    /// A node at the origin and the route of its hairpin: the bus runs `bus` cells to a
    /// hub that feeds two flat edges, which a bend joins `width` cells further out.
    fn hairpin_route(
        bus: i64,
        width: i64,
    ) -> (RoutedWindowGraph, NodeIndex, [WorldPos; 4], WorldPos) {
        let source = NodeIndex::new(0);
        let origin = WorldPos::new(0, 0);
        let hub = WorldPos::new(bus, 0);
        let direction = if width < 0 { -1 } else { 1 };
        let near = bus + direction * 2;
        let corners = [
            WorldPos::new(near, 1),
            WorldPos::new(near, -1),
            WorldPos::new(near + width, 1),
            WorldPos::new(near + width, -1),
        ];
        let mut graph = RoutedWindowGraph::empty();
        graph.node_positions.insert(source, origin);
        let mut edges = vec![
            (corners[0], corners[2]),
            (corners[1], corners[3]),
            (corners[2], corners[3]),
        ];
        edges.extend([(hub, corners[0]), (hub, corners[1])]);
        if bus != 0 {
            edges.push((origin, hub));
        }
        let side = if width < 0 {
            NodeSide::West
        } else {
            NodeSide::East
        };
        let hairpin = ported_edge(source, source, EdgePorts::new(side, side));
        for (first, second) in edges {
            graph.graph.add_edge(first, second, vec![hairpin]);
        }
        graph.domain_edges = vec![hairpin];
        graph.trace_edges();
        (graph, source, corners, hub)
    }

    #[test]
    fn test_hairpin_route_leaves_by_the_top_leg_and_returns_by_the_bottom() {
        for (width, side) in [(3, NodeSide::East), (-3, NodeSide::West)] {
            let (graph, source, corners, _) = hairpin_route(0, width);
            let route = graph.route(&ported_edge(source, source, EdgePorts::new(side, side)));
            let origin = WorldPos::new(0, 0);
            assert_eq!(
                route,
                Some(
                    [
                        origin, corners[0], corners[2], corners[3], corners[1], origin
                    ]
                    .as_slice()
                )
            );
        }
    }

    #[test]
    fn test_hairpin_route_runs_out_and_back_along_a_shared_bus() {
        let (graph, source, corners, hub) = hairpin_route(4, 3);
        let route = graph.route(&ported_edge(
            source,
            source,
            EdgePorts::new(NodeSide::East, NodeSide::East),
        ));
        let origin = WorldPos::new(0, 0);
        assert_eq!(
            route,
            Some(
                [
                    origin, hub, corners[0], corners[2], corners[3], corners[1], hub, origin
                ]
                .as_slice()
            )
        );
    }
}
