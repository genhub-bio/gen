use std::collections::{BTreeMap, HashSet};

use gen_annotations::projection::annotation_segments;
use gen_core::{HashId, Strand};
use gen_models::{
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::{Annotation, AnnotationGroupSample},
    db::DbContext,
};
use pyo3::{PyResult, exceptions::PyRuntimeError};

use crate::python_api::{block_group::PySequenceGraph, graph_read::current_graph};

fn runtime_error(error: impl core::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// Clip source features to the material contributed by an insert or retained in a chunk.
pub(crate) fn copy_annotations(
    context: &DbContext,
    destination: &PySequenceGraph,
    insert: &PySequenceGraph,
    material: &HashId,
) -> PyResult<()> {
    let conn = context.graph().conn();
    let annotations = |graph: &PySequenceGraph| {
        Annotation::query_with_lineage(
            conn,
            &graph.collection_name,
            &graph.sample_name,
            &graph.name,
        )
        .map_err(runtime_error)
    };
    let mut features = annotations(insert)?;
    if features.is_empty() {
        return Ok(());
    }
    // Sibling subgraphs inherit the same accession. Once its node slices
    // reconnect, the original feature is visible across the join again.
    let inherited = annotations(destination)?
        .into_iter()
        .map(|annotation| annotation.id)
        .collect::<HashSet<_>>();
    features.retain(|feature| !inherited.contains(&feature.id));
    if features.is_empty() {
        return Ok(());
    }
    let source = current_graph(context, material)?;
    let mut ranges = BTreeMap::new();
    for block in source.nodes() {
        ranges
            .entry(block.node_id)
            .or_insert_with(Vec::new)
            .push((block.sequence_start, block.sequence_end));
    }
    for blocks in ranges.values_mut() {
        blocks.sort_unstable();
    }
    for feature in features {
        let mut spans = Vec::new();
        for segment in annotation_segments(conn, &feature, None) {
            // A derived graph may inherit a feature extending beyond its bounds.
            let Some(blocks) = ranges.get(&segment.node_id) else {
                continue;
            };
            let first = spans.len();
            for &(start, end) in blocks {
                let mut range = segment.range;
                range.start = range.start.max(start);
                range.end = range.end.min(end);
                if range.start < range.end {
                    spans.push(AccessionSpan {
                        node_id: segment.node_id,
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
        // Sibling pieces may copy different slices of the same accession
        // into a third graph. Give each slice its own storage identity.
        let accession = Accession::get_or_create(
            conn,
            &NewAccession {
                name: format!("{}@{}", feature.accession_id, insert.id),
                block_group_id: destination.id,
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
        AnnotationGroupSample::create(conn, &feature.group, &destination.sample_name)
            .map_err(runtime_error)?;
    }
    Ok(())
}
