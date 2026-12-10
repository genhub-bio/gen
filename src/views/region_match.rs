//! The model-region half of region search: turning a query such as `chr1:100-200` or a gene
//! name into regions of a sample's graph, and moving a viewer to one. The terminal viewer adds
//! indexed annotation files and a background worker on top in `region_search`; the browser
//! viewer, which has neither, uses this module directly.

use gen_core::{HashId, Strand, Workspace, region::Region};
use gen_models::{
    db::GraphConnection,
    region::{GenRegionError, ResolvedGenRegion, ResolvedRegionKind, resolve_all},
};
use gen_tui::{LineStyle, highlight_style::PathStyle};
use ratatui::style::Color;

use crate::views::{
    annotation_track::{AnnotationSpan, annotation_span_from_resolved_region},
    gen_graph_controller::GenGraphController,
    graph_overlay::{GraphOverlay, OverlayContent, OverlaySource},
};

/// A model region a query resolved to, with the text to list it by.
#[derive(Clone, Debug)]
pub struct ModelRegionMatch {
    pub label: String,
    pub region: ResolvedGenRegion,
}

/// Match `query` against the model regions of one sample: block groups, paths, accessions and
/// annotations. Positions in the query are 1-based, as a user types them.
pub fn resolve_model_region_matches(
    conn: &GraphConnection,
    collection_name: &str,
    sample_name: &str,
    query: &str,
) -> Result<Vec<ModelRegionMatch>, String> {
    let user_region = Region::parse(query).map_err(|error| error.to_string())?;
    let region = translate_user_region(&user_region);
    let mut errors = Vec::new();
    let matches = resolve_model_matches(
        conn,
        collection_name,
        sample_name,
        &region,
        query,
        &mut errors,
    );
    if matches.is_empty() {
        return Err(errors
            .into_iter()
            .next()
            .unwrap_or_else(|| format!("no region matched {query}")));
    }
    Ok(matches)
}

/// Resolve an already translated `region`, recording a failure other than "not found" in
/// `errors` so a caller with other match sources can report it when nothing else matched.
pub fn resolve_model_matches(
    conn: &GraphConnection,
    collection_name: &str,
    sample_name: &str,
    region: &Region,
    query: &str,
    errors: &mut Vec<String>,
) -> Vec<ModelRegionMatch> {
    let resolved_regions = match resolve_all(region, conn, collection_name, sample_name) {
        Ok(resolved_regions) => resolved_regions,
        Err(GenRegionError::NotFound(_)) => Vec::new(),
        Err(error) => {
            errors.push(error.to_string());
            Vec::new()
        }
    };
    resolved_regions
        .into_iter()
        .map(|region| ModelRegionMatch {
            label: resolved_match_label(query, region.kind),
            region,
        })
        .collect()
}

fn resolved_match_label(query: &str, kind: ResolvedRegionKind) -> String {
    let source = match kind {
        ResolvedRegionKind::Path => "path",
        ResolvedRegionKind::Annotation => "model annotation",
        ResolvedRegionKind::Accession => "accession",
        ResolvedRegionKind::BlockGroup => "block group",
    };
    format!("{query} ({source})")
}

pub fn translate_user_region(region: &Region) -> Region {
    Region {
        name: region.name.clone(),
        start: region.start.map(|coordinate| {
            if coordinate > 0 {
                coordinate - 1
            } else {
                coordinate
            }
        }),
        end: region.end,
    }
}

pub fn replace_search_overlay(overlays: &mut Vec<GraphOverlay>, span: AnnotationSpan) {
    remove_search_overlay(overlays);
    overlays.push(GraphOverlay {
        content: OverlayContent::Span(span),
        source: OverlaySource::Search,
        style: PathStyle::new(Color::LightYellow)
            .with_line_style(LineStyle::Bold)
            .with_merge_glyphs(true),
    });
}

pub fn remove_search_overlay(overlays: &mut Vec<GraphOverlay>) {
    overlays.retain(|overlay| !matches!(&overlay.source, OverlaySource::Search));
}

/// A zero-width region has no span to take a midpoint of, so it resolves to the backing-node
/// coordinate where the region would sit.
fn fallback_position_for_empty_span(
    region: &ResolvedGenRegion,
    conn: &GraphConnection,
    workspace: &Workspace,
) -> Result<(HashId, i64), String> {
    let midpoint = region
        .start
        .saturating_add(region.end.saturating_sub(region.start) / 2);
    let offset = midpoint.saturating_sub(region.start);
    let positioned = region
        .find_graph_positions(conn, workspace, offset, 0)
        .map_err(|error| format!("failed to locate region on graph: {error}"))?;
    let position = positioned
        .start_anchors
        .and_then(|positions| positions.into_iter().next())
        .ok_or_else(|| "region did not map to a graph position".to_string())?;
    Ok((position.graph_node.node_id, position.coordinate()))
}

/// The base halfway through the span in reading order, as a backing-node coordinate. A reverse
/// segment counts down from its end, matching `GraphLocus::midpoint`.
pub fn span_midpoint(span: &AnnotationSpan) -> Option<(HashId, i64)> {
    let length: i64 = span
        .segments
        .iter()
        .map(|segment| segment.range.end - segment.range.start)
        .sum();
    let mut offset = length / 2;
    for segment in &span.segments {
        let width = segment.range.end - segment.range.start;
        if offset < width {
            let coordinate = if segment.strand == Strand::Reverse {
                segment.range.end - 1 - offset
            } else {
                segment.range.start + offset
            };
            return Some((segment.node_id, coordinate));
        }
        offset -= width;
    }
    None
}

/// Move the viewer to a resolved region and highlight it. The target is a backing-node
/// coordinate, so the controller locates it itself and a region in a batch the crawl has not
/// reached opens that batch. The zoom level is left as the user set it.
pub fn activate_region(
    controller: &mut GenGraphController,
    region: &ResolvedGenRegion,
    conn: &GraphConnection,
    workspace: &Workspace,
) -> Result<(), String> {
    let span = annotation_span_from_resolved_region(conn, workspace, region)?;
    let (node_id, coordinate) = if span.segments.is_empty() {
        fallback_position_for_empty_span(region, conn, workspace)?
    } else {
        span_midpoint(&span).ok_or_else(|| "region did not map to a graph position".to_string())?
    };
    controller
        .go_to_coordinate(node_id, coordinate, true)
        .map_err(|error| format!("region did not map to a graph position: {error}"))?;
    replace_search_overlay(controller.overlays_mut(), span);
    Ok(())
}

#[cfg(test)]
mod tests {
    use gen_annotations::projection::AnnotationSegment;
    use gen_core::{HashId, Strand, range::Range, region::Region};
    use gen_tui::highlight_style::PathStyle;
    use ratatui::style::Color;

    use super::{remove_search_overlay, span_midpoint, translate_user_region};
    use crate::views::{
        annotation_track::AnnotationSpan,
        graph_overlay::{GraphOverlay, OverlayContent, OverlaySource, PathMembership},
    };

    #[test]
    fn test_user_region_coordinates_translate_to_zero_based_half_open() {
        assert_eq!(
            translate_user_region(&Region::parse("foo:5-10").expect("should parse range")),
            Region {
                name: "foo".to_string(),
                start: Some(4),
                end: Some(10),
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo:5-5").expect("should parse single base")),
            Region {
                name: "foo".to_string(),
                start: Some(4),
                end: Some(5),
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo:5").expect("should parse point")),
            Region {
                name: "foo".to_string(),
                start: Some(4),
                end: Some(5),
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo:5..").expect("should parse open range")),
            Region {
                name: "foo".to_string(),
                start: Some(4),
                end: None,
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo").expect("should parse name")),
            Region {
                name: "foo".to_string(),
                start: None,
                end: None,
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo:0").expect("should parse zero")),
            Region {
                name: "foo".to_string(),
                start: Some(0),
                end: Some(0),
            }
        );
        assert_eq!(
            translate_user_region(&Region::parse("foo:0-5").expect("should parse mixed range")),
            Region {
                name: "foo".to_string(),
                start: Some(0),
                end: Some(5),
            }
        );
        assert_eq!(
            translate_user_region(
                &Region::parse("foo:-5--1").expect("should parse negative range")
            ),
            Region {
                name: "foo".to_string(),
                start: Some(-5),
                end: Some(-1),
            }
        );
    }

    #[test]
    fn test_remove_search_overlay_preserves_path_and_track_overlays() {
        let span = AnnotationSpan {
            id: gen_core::HashId::convert_str("overlay-span"),
            name: "overlay".to_string(),
            segments: vec![],
        };
        let mut overlays = vec![
            GraphOverlay {
                content: OverlayContent::Span(span.clone()),
                source: OverlaySource::Track("gff".to_string()),
                style: PathStyle::new(Color::Cyan),
            },
            GraphOverlay {
                content: OverlayContent::Path(PathMembership::default()),
                source: OverlaySource::Path,
                style: PathStyle::new(Color::Blue),
            },
            GraphOverlay {
                content: OverlayContent::Span(span),
                source: OverlaySource::Adhoc,
                style: PathStyle::new(Color::Yellow),
            },
            GraphOverlay {
                content: OverlayContent::Span(AnnotationSpan {
                    id: gen_core::HashId::convert_str("search-span"),
                    name: "search".to_string(),
                    segments: vec![],
                }),
                source: OverlaySource::Search,
                style: PathStyle::new(Color::LightYellow),
            },
        ];

        remove_search_overlay(&mut overlays);

        assert_eq!(overlays.len(), 3);
        assert!(
            overlays
                .iter()
                .any(|overlay| matches!(overlay.source, OverlaySource::Track(_)))
        );
        assert!(
            overlays
                .iter()
                .any(|overlay| matches!(overlay.source, OverlaySource::Path))
        );
        assert!(
            overlays
                .iter()
                .any(|overlay| matches!(overlay.source, OverlaySource::Adhoc))
        );
        assert!(
            !overlays
                .iter()
                .any(|overlay| matches!(overlay.source, OverlaySource::Search))
        );
    }

    fn span_of(segments: Vec<(&str, i64, i64, Strand)>) -> AnnotationSpan {
        AnnotationSpan {
            id: HashId::convert_str("span"),
            name: String::new(),
            segments: segments
                .into_iter()
                .map(|(label, start, end, strand)| AnnotationSegment {
                    node_id: HashId::convert_str(label),
                    range: Range { start, end },
                    strand,
                })
                .collect(),
        }
    }

    #[test]
    fn test_span_midpoint_counts_down_from_the_end_of_a_reverse_segment() {
        let forward = span_of(vec![("a", 4, 10, Strand::Forward)]);
        let reverse = span_of(vec![("a", 4, 10, Strand::Reverse)]);
        let odd_reverse = span_of(vec![("a", 4, 9, Strand::Reverse)]);

        assert_eq!(span_midpoint(&forward), Some((HashId::convert_str("a"), 7)));
        assert_eq!(span_midpoint(&reverse), Some((HashId::convert_str("a"), 6)));
        assert_eq!(
            span_midpoint(&odd_reverse),
            Some((HashId::convert_str("a"), 6))
        );
    }

    #[test]
    fn test_span_midpoint_walks_segments_in_reading_order() {
        let span = span_of(vec![
            ("a", 0, 3, Strand::Forward),
            ("b", 10, 15, Strand::Forward),
        ]);

        assert_eq!(span_midpoint(&span), Some((HashId::convert_str("b"), 11)));
    }

    #[test]
    fn test_span_midpoint_is_none_for_an_empty_span() {
        assert_eq!(span_midpoint(&span_of(Vec::new())), None);
    }
}
