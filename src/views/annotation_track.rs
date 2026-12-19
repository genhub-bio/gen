use std::collections::HashMap;

use gen_annotations::projection::AnnotationSegment;
use gen_core::{HashId, Strand, Workspace, range::Range};
use gen_graph::{GraphNode, GraphNodeSlice};
use gen_models::{db::GraphConnection, locus::GraphLocus, region::ResolvedGenRegion};
use petgraph::graphmap::DiGraphMap;

#[derive(Clone, Debug)]
pub struct AnnotationSpan {
    pub id: HashId,
    pub name: String,
    /// The feature type, such as `CDS`, when the annotation's source states one.
    pub feature_type: Option<String>,
    pub segments: Vec<AnnotationSegment>,
}

#[derive(Clone, Debug)]
pub struct AnnotationTrack {
    pub name: String,
    pub annotations: Vec<AnnotationSpan>,
}

impl AnnotationTrack {
    pub fn new(name: impl Into<String>, annotations: Vec<AnnotationSpan>) -> Self {
        AnnotationTrack {
            name: name.into(),
            annotations,
        }
    }
}

pub fn annotation_span_from_graph_locus(locus: &GraphLocus, name: &str) -> AnnotationSpan {
    let segments = annotation_segments_from_graph_locus(locus);
    AnnotationSpan {
        id: HashId::convert_str(name),
        name: name.to_string(),
        feature_type: None,
        segments,
    }
}

/// Convert a resolved database region into the span representation used by graph overlays.
pub fn annotation_span_from_resolved_region(
    conn: &GraphConnection,
    workspace: &Workspace,
    region: &ResolvedGenRegion,
) -> Result<AnnotationSpan, String> {
    let locus = region
        .graph_locus(conn, workspace)
        .map_err(|error| format!("failed to project region onto graph: {error}"))?;
    let mut span = annotation_span_from_graph_locus(&locus, "");
    span.id = HashId::convert_str(&format!(
        "region-search:{:?}:{}-{}",
        region.kind, region.start, region.end
    ));
    Ok(span)
}

/// The absolute node-coordinate segments a locus covers, the one conversion every viewer and
/// binding uses to turn a locus into annotation segments.
pub fn annotation_segments_from_graph_locus(locus: &GraphLocus) -> Vec<AnnotationSegment> {
    locus
        .slices
        .iter()
        .map(|slice| AnnotationSegment {
            node_id: slice.block.node_id,
            range: Range {
                start: slice.block.sequence_start + slice.start as i64,
                end: slice.block.sequence_start + slice.end as i64,
            },
            strand: slice.strand,
        })
        .collect()
}

/// Every loaded `GraphNode` grouped by the node it slices, in `sequence_start` order: the
/// lookup that maps annotation segments onto a graph. Build it once for a pass over many spans;
/// it only goes stale when the graph grows.
pub struct LoadedNodeSlices(HashMap<HashId, Vec<GraphNode>>);

impl LoadedNodeSlices {
    pub fn new<W>(graph: &DiGraphMap<GraphNode, W>) -> Self {
        let mut by_node_id: HashMap<HashId, Vec<GraphNode>> = HashMap::new();
        for node in graph.nodes() {
            by_node_id.entry(node.node_id).or_default().push(node);
        }
        for candidates in by_node_id.values_mut() {
            candidates.sort_unstable_by_key(|block| block.sequence_start);
        }
        Self(by_node_id)
    }
}

/// Map `span`'s per-node segments onto the graph `loaded` was built from. Returns `None` when a
/// segment that covers bases is not loaded, or no segment covers any: callers can rely on a
/// returned locus having at least one slice.
pub fn graph_locus_from_annotation_span(
    span: &AnnotationSpan,
    loaded: &LoadedNodeSlices,
) -> Option<GraphLocus> {
    let mut slices = Vec::new();
    for segment in covering_segments(span) {
        let mut segment_slices = segment_slices(segment, loaded)?;
        // Candidates are collected in ascending sequence-coordinate order, but a reverse-strand
        // segment traverses split graph fragments from higher to lower coordinates. Reversing
        // the fragment order changes traversal order, not bases or coordinates.
        if segment.strand == Strand::Reverse {
            segment_slices.reverse();
        }
        slices.extend(segment_slices);
    }
    (!slices.is_empty()).then_some(GraphLocus { slices })
}

/// The slices an [`AnnotationSpan`] covers in the order it lists them, along the forward
/// strand whichever strand the feature is on. This is the left-to-right order it is drawn in.
pub fn drawn_slices_from_annotation_span(
    span: &AnnotationSpan,
    loaded: &LoadedNodeSlices,
) -> Option<Vec<GraphNodeSlice>> {
    let mut slices = Vec::new();
    for segment in covering_segments(span) {
        slices.extend(segment_slices(segment, loaded)?);
    }
    (!slices.is_empty()).then_some(slices)
}

/// Zero-width segments, left where a variant splits a feature, cover no bases and so match
/// no loaded slice; they must not discard the rest of the feature.
fn covering_segments(span: &AnnotationSpan) -> impl Iterator<Item = &AnnotationSegment> {
    span.segments
        .iter()
        .filter(|segment| segment.range.start < segment.range.end)
}

fn segment_slices(
    segment: &AnnotationSegment,
    loaded: &LoadedNodeSlices,
) -> Option<Vec<GraphNodeSlice>> {
    let slices = loaded
        .0
        .get(&segment.node_id)?
        .iter()
        .filter_map(|block| {
            let start = segment.range.start.max(block.sequence_start);
            let end = segment.range.end.min(block.sequence_end);
            (start < end).then_some(GraphNodeSlice {
                block: *block,
                start: (start - block.sequence_start) as usize,
                end: (end - block.sequence_start) as usize,
                strand: segment.strand,
            })
        })
        .collect::<Vec<_>>();
    (!slices.is_empty()).then_some(slices)
}

/// Compute the display label for a span, appending a strand arrow when all
/// segments share a single non-ambiguous strand.
pub fn span_label_text(span: &AnnotationSpan) -> String {
    let strand = match span.segments.first() {
        Some(segment)
            if !Strand::is_ambiguous(segment.strand)
                && span
                    .segments
                    .iter()
                    .all(|other| other.strand == segment.strand) =>
        {
            Some(segment.strand)
        }
        _ => None,
    };
    match strand {
        Some(Strand::Forward) => format!("{}›", span.name),
        Some(Strand::Reverse) => format!("‹{}", span.name),
        _ => span.name.clone(),
    }
}

/// Return `true` if every segment of `span` resolves to the same `GraphNode`
/// fragment in `loaded`, i.e. the annotation does not cross a node boundary.
pub fn span_is_single_node(span: &AnnotationSpan, loaded: &LoadedNodeSlices) -> bool {
    graph_locus_from_annotation_span(span, loaded)
        .as_ref()
        .is_none_or(locus_is_single_node)
}

fn locus_is_single_node(locus: &GraphLocus) -> bool {
    match locus.slices.first() {
        Some(first) => locus.slices.iter().all(|slice| slice.block == first.block),
        None => true,
    }
}

/// Return `true` if every segment of `span` at `idx` is fully contained within
/// at least one segment from a later span (higher index = shorter = painted on top).
/// Used to count annotations that are completely obscured by other highlights.
pub fn span_covered_by_later(
    span: &AnnotationSpan,
    idx: usize,
    all_spans: &[&AnnotationSpan],
) -> bool {
    if span.segments.is_empty() {
        return false;
    }
    'outer: for seg in &span.segments {
        for later_span in &all_spans[idx + 1..] {
            for other in &later_span.segments {
                if other.node_id == seg.node_id
                    && other.range.start <= seg.range.start
                    && other.range.end >= seg.range.end
                {
                    continue 'outer;
                }
            }
        }
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use gen_graph::{GenGraph, GraphNode};

    use super::*;

    fn make_node(node_id: &str, seq_start: i64, seq_end: i64) -> GraphNode {
        GraphNode {
            node_id: HashId::convert_str(node_id),
            sequence_start: seq_start,
            sequence_end: seq_end,
        }
    }

    fn make_graph(nodes: &[GraphNode]) -> GenGraph {
        let mut g = GenGraph::new();
        for &n in nodes {
            g.add_node(n);
        }
        g
    }

    #[test]
    fn test_annotation_span_from_graph_locus_preserves_name_and_coordinates() {
        let node = make_node("n1", 100, 200);
        let locus = GraphLocus {
            slices: vec![GraphNodeSlice {
                block: node,
                start: 5,
                end: 15,
                strand: Strand::Forward,
            }],
        };
        let span = annotation_span_from_graph_locus(&locus, "my_gene");
        assert_eq!(span.name, "my_gene");
        assert_eq!(span.segments.len(), 1);
        let segment = &span.segments[0];
        assert_eq!(segment.node_id, node.node_id);
        assert_eq!(segment.range.start, 105); // sequence_start + slice.start
        assert_eq!(segment.range.end, 115); // sequence_start + slice.end
        assert_eq!(segment.strand, Strand::Forward);
    }

    #[test]
    fn test_graph_locus_from_annotation_span_inverts_to_annotation_span() {
        let node = make_node("n1", 100, 200);
        let graph = make_graph(&[node]);
        let locus = GraphLocus {
            slices: vec![GraphNodeSlice {
                block: node,
                start: 5,
                end: 15,
                strand: Strand::Forward,
            }],
        };
        let span = annotation_span_from_graph_locus(&locus, "");
        let recovered =
            graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).unwrap();
        assert_eq!(recovered.slices.len(), 1);
        assert_eq!(recovered.slices[0].block, node);
        assert_eq!(recovered.slices[0].start, 5);
        assert_eq!(recovered.slices[0].end, 15);
        assert_eq!(recovered.slices[0].strand, Strand::Forward);
    }

    #[test]
    fn test_graph_locus_from_annotation_span_skips_zero_width_segments() {
        let node = make_node("n1", 0, 100);
        let graph = make_graph(&[node]);
        let locus = GraphLocus {
            slices: vec![
                GraphNodeSlice {
                    block: node,
                    start: 10,
                    end: 20,
                    strand: Strand::Forward,
                },
                GraphNodeSlice {
                    block: node,
                    start: 20,
                    end: 30,
                    strand: Strand::Forward,
                },
            ],
        };
        let mut span = annotation_span_from_graph_locus(&locus, "split_gene");
        let mut zero_width = span.segments[0].clone();
        zero_width.range.start = 20;
        zero_width.range.end = 20;
        span.segments.insert(1, zero_width);

        let recovered = graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph))
            .expect("should resolve despite the zero-width segment");
        assert_eq!(recovered.slices.len(), 2);
        assert_eq!(recovered.slices[0].start, 10);
        assert_eq!(recovered.slices[1].end, 30);
    }

    #[test]
    fn test_graph_locus_from_annotation_span_returns_none_when_every_segment_is_zero_width() {
        let node = make_node("n1", 0, 100);
        let graph = make_graph(&[node]);
        let span = AnnotationSpan {
            id: HashId::convert_str("deleted_gene"),
            name: "deleted_gene".to_string(),
            feature_type: None,
            segments: vec![AnnotationSegment {
                node_id: node.node_id,
                range: Range { start: 20, end: 20 },
                strand: Strand::Forward,
            }],
        };

        assert!(graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).is_none());
    }

    #[test]
    fn test_graph_locus_from_annotation_span_returns_none_for_empty_span() {
        let graph = make_graph(&[]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![],
        };
        assert!(graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).is_none());
    }

    #[test]
    fn test_graph_locus_from_annotation_span_returns_none_when_node_missing_from_graph() {
        let node = make_node("n1", 0, 100);
        let graph = make_graph(&[]); // node not in graph
        let locus = GraphLocus {
            slices: vec![GraphNodeSlice {
                block: node,
                start: 0,
                end: 10,
                strand: Strand::Forward,
            }],
        };
        let span = annotation_span_from_graph_locus(&locus, "");
        assert!(graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).is_none());
    }

    /// A node that has been split by a later edit (e.g. a library insertion) shows up as
    /// several disjoint `GraphNode`s in the current graph, all sharing the same `node_id`.
    /// A span with one segment per surviving fragment must resolve each segment to the
    /// specific fragment its range overlaps, not to whichever fragment a naive
    /// `node_id`-keyed lookup happens to keep.
    #[test]
    fn test_graph_locus_from_annotation_span_resolves_each_segment_to_its_own_fragment() {
        let node_id = HashId::convert_str("split-node");
        let left_fragment = GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 395,
        };
        let right_fragment = GraphNode {
            node_id,
            sequence_start: 483,
            sequence_end: 2686,
        };
        // Graph iteration order shouldn't matter; put the right fragment first so a
        // naive `HashMap<node_id, GraphNode>` collect would keep it over the left one.
        let graph = make_graph(&[right_fragment, left_fragment]);

        let span = AnnotationSpan {
            id: HashId::convert_str("source"),
            name: "source".into(),
            feature_type: None,
            segments: vec![
                make_segment("split-node", 0, 395, Strand::Forward),
                make_segment("split-node", 483, 2686, Strand::Forward),
            ],
        };

        let locus =
            graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).unwrap();
        assert_eq!(locus.slices.len(), 2);
        assert_eq!(locus.slices[0].block, left_fragment);
        assert_eq!(locus.slices[0].start, 0);
        assert_eq!(locus.slices[0].end, 395);
        assert_eq!(locus.slices[1].block, right_fragment);
        assert_eq!(locus.slices[1].start, 0);
        assert_eq!(locus.slices[1].end, 2203); // 2686 - 483, local to the right fragment
    }

    #[test]
    fn test_graph_locus_from_annotation_span_splits_a_range_across_node_fragments() {
        let node_id = HashId::convert_str("split-node");
        let left_fragment = GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 395,
        };
        let right_fragment = GraphNode {
            node_id,
            sequence_start: 483,
            sequence_end: 2686,
        };
        let graph = make_graph(&[left_fragment, right_fragment]);
        let span = AnnotationSpan {
            id: HashId::convert_str("source"),
            name: "source".into(),
            feature_type: None,
            segments: vec![make_segment("split-node", 300, 600, Strand::Forward)],
        };

        let locus =
            graph_locus_from_annotation_span(&span, &LoadedNodeSlices::new(&graph)).unwrap();
        assert_eq!(locus.slices.len(), 2);
        assert_eq!(locus.slices[0].block, left_fragment);
        assert_eq!(locus.slices[0].start, 300);
        assert_eq!(locus.slices[0].end, 395);
        assert_eq!(locus.slices[1].block, right_fragment);
        assert_eq!(locus.slices[1].start, 0);
        assert_eq!(locus.slices[1].end, 117);
    }

    fn make_segment(node_id: &str, start: i64, end: i64, strand: Strand) -> AnnotationSegment {
        AnnotationSegment {
            node_id: HashId::convert_str(node_id),
            range: Range { start, end },
            strand,
        }
    }

    #[test]
    fn test_span_label_text_appends_forward_arrow() {
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "my_gene".into(),
            feature_type: None,
            segments: vec![make_segment("n1", 0, 10, Strand::Forward)],
        };
        assert_eq!(span_label_text(&span), "my_gene›");
    }

    #[test]
    fn test_span_label_text_prepends_reverse_arrow() {
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "my_gene".into(),
            feature_type: None,
            segments: vec![make_segment("n1", 0, 10, Strand::Reverse)],
        };
        assert_eq!(span_label_text(&span), "‹my_gene");
    }

    #[test]
    fn test_span_label_text_omits_arrow_when_segments_disagree_on_strand() {
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "my_gene".into(),
            feature_type: None,
            segments: vec![
                make_segment("n1", 0, 10, Strand::Forward),
                make_segment("n2", 0, 10, Strand::Reverse),
            ],
        };
        assert_eq!(span_label_text(&span), "my_gene");
    }

    #[test]
    fn test_span_label_text_omits_arrow_for_empty_segments() {
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "my_gene".into(),
            feature_type: None,
            segments: vec![],
        };
        assert_eq!(span_label_text(&span), "my_gene");
    }

    #[test]
    fn test_span_is_single_node_true_for_one_segment() {
        let node = make_node("n1", 0, 10);
        let graph = make_graph(&[node]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![make_segment("n1", 0, 10, Strand::Forward)],
        };
        assert!(span_is_single_node(&span, &LoadedNodeSlices::new(&graph)));
    }

    #[test]
    fn test_span_is_single_node_true_when_all_segments_share_node() {
        let node = make_node("n1", 0, 20);
        let graph = make_graph(&[node]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![
                make_segment("n1", 0, 10, Strand::Forward),
                make_segment("n1", 10, 20, Strand::Forward),
            ],
        };
        assert!(span_is_single_node(&span, &LoadedNodeSlices::new(&graph)));
    }

    #[test]
    fn test_span_is_single_node_false_when_segments_span_multiple_nodes() {
        let node_1 = make_node("n1", 0, 10);
        let node_2 = make_node("n2", 0, 10);
        let graph = make_graph(&[node_1, node_2]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![
                make_segment("n1", 0, 10, Strand::Forward),
                make_segment("n2", 0, 10, Strand::Forward),
            ],
        };
        assert!(!span_is_single_node(&span, &LoadedNodeSlices::new(&graph)));
    }

    #[test]
    fn test_span_is_single_node_true_for_empty_segments() {
        let graph = make_graph(&[]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![],
        };
        assert!(span_is_single_node(&span, &LoadedNodeSlices::new(&graph)));
    }

    /// Segments on different fragments of a split node must not count as single-node,
    /// even though they share a `node_id`.
    #[test]
    fn test_span_is_single_node_false_for_split_fragments() {
        let node_id = HashId::convert_str("split-node");
        let left_fragment = GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 10,
        };
        let right_fragment = GraphNode {
            node_id,
            sequence_start: 10,
            sequence_end: 20,
        };
        let graph = make_graph(&[left_fragment, right_fragment]);
        let span = AnnotationSpan {
            id: HashId::convert_str("x"),
            name: "x".into(),
            feature_type: None,
            segments: vec![
                make_segment("split-node", 5, 10, Strand::Forward),
                make_segment("split-node", 10, 15, Strand::Forward),
            ],
        };
        assert!(!span_is_single_node(&span, &LoadedNodeSlices::new(&graph)));
    }
}
