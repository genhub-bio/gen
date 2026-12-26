use std::collections::{BTreeMap, HashMap};

use gen_annotations::projection::{AnnotationSegment, annotation_segments};
use gen_core::{HashId, Strand};
use gen_graph::GraphNode;
use gen_models::{
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::{Annotation, AnnotationGroupSample},
    db::GraphConnection,
};
use pyo3::{PyResult, exceptions::PyRuntimeError};

use crate::python_api::block_group::PySequenceGraph;

fn runtime_error(error: impl core::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// The features a graph shows, including those it inherits through sample lineage.
pub(crate) fn graph_annotations(
    conn: &GraphConnection,
    graph: &PySequenceGraph,
) -> PyResult<Vec<Annotation>> {
    Annotation::query_with_lineage(
        conn,
        &graph.collection_name,
        &graph.sample_name,
        &graph.name,
    )
    .map_err(runtime_error)
}

/// Mark only ends lost in the copy, in feature reading order. An internal gap
/// or a split into several blocks leaves both ends intact. Keep any markers
/// from an earlier extraction, including when a later splice adds more bases.
fn mark_clipped_ends(
    name: &mut String,
    segments: &[AnnotationSegment],
    ranges: &BTreeMap<HashId, Vec<(i64, i64)>>,
) {
    let mut bases = segments
        .iter()
        .filter(|segment| segment.range.start < segment.range.end);
    let Some(first) = bases.next() else {
        return;
    };
    let last = bases.next_back().unwrap_or(first);
    let first_base = if first.strand == Strand::Reverse {
        first.range.end - 1
    } else {
        first.range.start
    };
    let last_base = if last.strand == Strand::Reverse {
        last.range.start
    } else {
        last.range.end - 1
    };
    let retained = |node_id: &HashId, coordinate| {
        ranges.get(node_id).is_some_and(|slices| {
            slices
                .iter()
                .any(|&(left, right)| left <= coordinate && coordinate < right)
        })
    };
    if !retained(&first.node_id, first_base) && !name.starts_with("..") {
        name.insert_str(0, "..");
    }
    if !retained(&last.node_id, last_base) && !name.ends_with("..") {
        name.push_str("..");
    }
}

/// Where projected features are stored, and a tag naming the material they came from.
pub(crate) struct AnnotationTarget<'a> {
    pub(crate) block_group_id: &'a HashId,
    pub(crate) sample_name: &'a str,
    /// Distinguishes copies of one source accession, since several pieces may each copy their
    /// own slice of it into the same graph.
    pub(crate) origin: &'a str,
    /// Map source nodes to their copies after clipping in the source coordinates.
    pub(crate) node_ids: Option<&'a HashMap<HashId, HashId>>,
}

/// Clip features to the retained blocks and give each copy its own accession.
/// Separate pieces of the same feature stay distinct when stitched together.
pub(crate) fn project_annotations(
    conn: &GraphConnection,
    target: &AnnotationTarget<'_>,
    blocks: &[GraphNode],
    features: Vec<Annotation>,
    is_extraction: bool,
) -> PyResult<()> {
    let mut ranges = BTreeMap::new();
    for block in blocks {
        ranges
            .entry(block.node_id)
            .or_insert_with(Vec::new)
            .push((block.sequence_start, block.sequence_end));
    }
    for blocks in ranges.values_mut() {
        blocks.sort_unstable();
    }
    for mut feature in features {
        let mut spans = Vec::new();
        let segments = annotation_segments(conn, &feature, None);
        for segment in &segments {
            // A derived graph may inherit a feature extending beyond its bounds.
            let Some(blocks) = ranges.get(&segment.node_id) else {
                continue;
            };
            let node_id = match target.node_ids {
                Some(ids) => *ids.get(&segment.node_id).ok_or_else(|| {
                    PyRuntimeError::new_err("missing copied node for a retained annotation")
                })?,
                None => segment.node_id,
            };
            let first = spans.len();
            for &(start, end) in blocks {
                let mut range = segment.range;
                range.start = range.start.max(start);
                range.end = range.end.min(end);
                if range.start < range.end {
                    spans.push(AccessionSpan {
                        node_id,
                        range,
                        strand: segment.strand,
                    });
                }
            }
            if segment.strand == Strand::Reverse {
                spans[first..].reverse();
            }
        }
        if spans.is_empty() {
            continue;
        }
        if is_extraction {
            mark_clipped_ends(&mut feature.name, &segments, &ranges);
        }
        let accession = Accession::get_or_create(
            conn,
            &NewAccession {
                name: format!("{}@{}", feature.accession_id, target.origin),
                block_group_id: *target.block_group_id,
                parent_accession_id: None,
                spans,
            },
        )
        .map_err(runtime_error)?;
        Annotation::get_or_create(
            conn,
            &feature.name,
            &feature.group,
            &accession.id,
            feature.extra.as_ref(),
        )
        .map_err(runtime_error)?;
        AnnotationGroupSample::create(conn, &feature.group, target.sample_name)
            .map_err(runtime_error)?;
    }
    Ok(())
}
