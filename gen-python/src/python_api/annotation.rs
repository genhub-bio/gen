use std::rc::Rc;

use r#gen::views::{
    annotation_track::annotation_segments_from_graph_locus, annotations::FileFeature,
};
use gen_annotations::projection::AnnotationSegment;
use gen_core::HashId;
use gen_graph::{GraphNode, GraphNodeSlice};
use gen_models::{
    ForeignKeyCache,
    annotations::{Annotation, AnnotationExtra, GffExtra},
    db::DbContext,
    locus::GraphLocus,
};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyAny};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use serde_json::{Map, Value, to_string as json_to_string, to_value as json_to_value};

use super::{block_group::PySequenceGraph, graph_search::PyGraphLocus, hash_id::PyHashId};

/// A named feature on a sequence graph, such as a gene, a promoter or a primer binding site.
///
/// Annotations come from imported GenBank files, from annotation files recorded with
/// `Repository.import_annotations`, and from `SequenceGraph.add_annotation`. Read them from
/// `SequenceGraph.annotations`. Pass an annotation, or its `locus`, to editing methods such as
/// `SequenceGraph.replace` and `SequenceGraph.delete`, or to a widget's ``go_to()``.
///
/// ``Annotation(locus, name)`` makes an annotation in memory only, for example to show a search hit
/// in a plot; `SequenceGraph.add_annotation` stores one in the repository. ``len(annotation)`` is
/// its length in bases.
///
/// Parameters
/// ----------
/// locus : Locus
///     The span to annotate, such as a search hit.
/// name : str
///     Name of the annotation.
///
/// Examples
/// --------
/// >>> bla = next(a for a in plasmid.annotations if a.name == "bla")
/// >>> len(bla), bla.track
/// >>> plasmid.plot(go_to=bla)
#[gen_stub_pyclass]
#[pyclass(name = "Annotation", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyAnnotation {
    pub inner: Annotation,
    pub context: Option<DbContext>,
    pub ann_segments: Vec<AnnotationSegment>,
    pub source_block_group_id: Option<HashId>,
    /// Pre-computed locus; present only for annotations built from a ``Locus``
    /// via the Python constructor.
    pub locus: Option<GraphLocus>,
    /// The sequence graph this annotation was read from, which its `locus` positions step through.
    pub sequence_graph: Option<Rc<PySequenceGraph>>,
}

impl PyAnnotation {
    /// Wrap a feature read from an annotation file so it reads like a database annotation.
    ///
    /// Files carry no accession, so `accession_id` stays zeroed as it does for annotations built
    /// from a `Locus`; the file's display name plays the part of the annotation group.
    pub(crate) fn from_file_feature(
        feature: &FileFeature,
        group: &str,
        sequence_graph: &Rc<PySequenceGraph>,
    ) -> Self {
        let span = &feature.span;
        let extra = feature
            .feature_type
            .as_ref()
            .map(|feature_type| AnnotationExtra {
                gff: Some(GffExtra {
                    ty: feature_type.clone(),
                    ..GffExtra::default()
                }),
                ..AnnotationExtra::default()
            });
        let ann_segments = span.segments.clone();
        PyAnnotation {
            inner: Annotation {
                id: span.id,
                name: span.name.clone(),
                group: group.to_string(),
                accession_id: HashId([0u8; 16]),
                cached_accession: ForeignKeyCache::default(),
                cached_interval_tree: None,
                history_ref: None,
                extra,
            },
            context: sequence_graph.context.clone(),
            ann_segments,
            source_block_group_id: Some(sequence_graph.id),
            locus: None,
            sequence_graph: Some(Rc::clone(sequence_graph)),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyAnnotation {
    /// Make an annotation over a `Locus`, without storing it.
    #[new]
    pub fn from_locus(locus: PyRef<PyGraphLocus>, name: &str) -> Self {
        let graph_locus = locus.graph_locus();
        let ann_segments = annotation_segments_from_graph_locus(&graph_locus);
        PyAnnotation {
            inner: Annotation {
                id: HashId::convert_str(name),
                name: name.to_string(),
                group: String::new(),
                accession_id: HashId([0u8; 16]),
                cached_accession: ForeignKeyCache::default(),
                cached_interval_tree: None,
                history_ref: None,
                extra: None,
            },
            context: locus.context(),
            ann_segments,
            source_block_group_id: None,
            locus: Some(graph_locus),
            sequence_graph: locus.sequence_graph(),
        }
    }

    /// The `Locus` this annotation covers.
    ///
    /// It keeps naming the same bases after edits elsewhere in the graph.
    #[getter]
    fn locus(&self) -> PyGraphLocus {
        PyGraphLocus::with_context(self.graph_locus(), self.context.clone())
            .attached_to(self.sequence_graph.clone())
    }

    /// Hash identifying this annotation.
    #[getter]
    fn id(&self) -> PyHashId {
        PyHashId::new(self.inner.id)
    }

    /// Name of the annotation.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// The group this annotation belongs to, such as the file it was imported from, or ``None`` for
    /// an annotation made with ``Annotation(locus, name)``.
    #[getter]
    fn track(&self) -> Option<&str> {
        if self.inner.group.is_empty() {
            None
        } else {
            Some(&self.inner.group)
        }
    }

    /// The annotation's other data, such as its feature type and qualifiers, as a dict, or
    /// ``None``.
    ///
    /// The keys are the same whatever file the annotation came from. For example, a GenBank feature
    /// gives a dict like::
    ///
    ///     {"kind": "CDS", "location_operator": None,
    ///      "qualifiers": [{"key": "gene", "value": "bla"}, ...]}
    ///
    /// Examples
    /// --------
    /// >>> cds = [a for a in plasmid.annotations if a.metadata and a.metadata["kind"] == "CDS"]
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(ref extra) = self.inner.extra else {
            return Ok(None);
        };

        // GenBank / GFF / BED: flat-merge the non-null source sub-dicts.
        let top = json_to_value(extra).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let mut merged = Map::new();
        if let Value::Object(map) = top {
            for (_, child) in map {
                if let Value::Object(child_map) = child {
                    merged.extend(child_map);
                }
            }
        }
        if merged.is_empty() {
            return Ok(None);
        }
        let json_str =
            json_to_string(&merged).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Some(py.import("json")?.call_method1("loads", (json_str,))?))
    }

    /// Length of the annotation in bases.
    fn __len__(&self) -> usize {
        self.ann_segments
            .iter()
            .map(|s| (s.range.end - s.range.start) as usize)
            .sum()
    }

    fn __hash__(&self) -> isize {
        PyHashId::new(self.inner.id).__hash__()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.extract::<PyRef<PyAnnotation>>().is_ok_and(|other| {
            self.inner.id == other.inner.id
                && self.ann_segments.len() == other.ann_segments.len()
                && self
                    .ann_segments
                    .iter()
                    .zip(&other.ann_segments)
                    .all(|(left, right)| {
                        left.node_id == right.node_id
                            && left.range.start == right.range.start
                            && left.range.end == right.range.end
                            && left.strand == right.strand
                    })
        })
    }

    fn __repr__(&self) -> String {
        let len: usize = self
            .ann_segments
            .iter()
            .map(|s| (s.range.end - s.range.start) as usize)
            .sum();
        let track = if self.inner.group.is_empty() {
            "None".to_string()
        } else {
            format!("{:?}", self.inner.group)
        };
        format!(
            "Annotation(name={:?}, track={track}, len={len})",
            self.inner.name
        )
    }
}

impl PyAnnotation {
    /// The locus this annotation was built from, or one rebuilt from its segments.
    pub fn graph_locus(&self) -> GraphLocus {
        if let Some(locus) = &self.locus {
            return locus.clone();
        }
        GraphLocus {
            slices: self
                .ann_segments
                .iter()
                .map(|segment| {
                    GraphNodeSlice::full(
                        GraphNode {
                            node_id: segment.node_id,
                            sequence_start: segment.range.start,
                            sequence_end: segment.range.end,
                        },
                        segment.strand,
                    )
                })
                .collect(),
        }
    }
}
