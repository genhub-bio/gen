use std::rc::Rc;

use r#gen::views::annotation_track::{
    LoadedNodeSlices, annotation_span_from_graph_locus, graph_locus_from_annotation_span,
};
use gen_core::{HashId, Strand};
use gen_graph::{GraphNode, GraphNodeSlice};
use gen_models::{db::DbContext, locus::GraphLocus};
use pyo3::{
    Bound, Py, PyAny, PyRef, PyResult,
    exceptions::{PyIndexError, PyOverflowError, PyRuntimeError, PyValueError},
    pyclass, pymethods,
    types::{PyAnyMethods as _, PySlice, PySliceMethods as _},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::{
    block_group::PySequenceGraph, graph_node::PyGraphNode, graph_read::current_graph,
    locus::GraphLocusExt as _, position::PyPosition,
};

/// A stretch of sequence in a sequence graph, read in one direction.
///
/// A locus is what `SequenceGraph.search` finds, what `SequenceGraph.region` and
/// `SequenceGraph.locus` name, and what an `Annotation` covers. It can run across node boundaries,
/// through a variant or across an inversion. Use ``(hit.start, hit.end)``
/// as the inclusive span for `SequenceGraph.replace` or `SequenceGraph.delete`.
///
/// A locus behaves like a sequence of positions: ``len(locus)`` is its length in bases,
/// ``locus[i]`` is the `Position` of base ``i`` and ``locus[a:b]`` is a shorter locus, counted in
/// reading order. ``str(locus)`` is its sequence. Loci keep naming the same bases after edits
/// elsewhere in the graph, compare equal when they cover the same bases in the same direction, and
/// work as dict keys.
///
/// A saved locus describes one route as you read it. An edit using its endpoints
/// affects the graph **now**, including any new routes between those bases. Read the
/// region again after edits if you need its current contents. An empty locus has
/// no endpoints and accessing `start` or `end` raises `ValueError`.
///
/// Examples
/// --------
/// >>> graph = repo.import_sequence("AAAACCCCGGGGTTTT", name="demo")
/// >>> locus = graph.locus(4, 12)
/// >>> locus.sequence, len(locus)
/// ('CCCCGGGG', 8)
/// >>> locus[2:4].sequence
/// 'CC'
/// >>> graph.locus(0, 6).reverse_complement().sequence
/// 'GGTTTT'
#[gen_stub_pyclass]
#[pyclass(name = "Locus", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyGraphLocus {
    ranges: Vec<NodeRange>,
    // The original slices preserve reading order for indexing and sequence reads.
    // Attached positions resolve their node and offset against the current graph.
    presentation: GraphLocus,
    // Database connection used to read `.sequence` fresh on every access. `None` only for
    // loci built without a real Repository, such as internal Rust-side tests.
    context: Option<DbContext>,
    // The sequence graph this locus came from, which the positions it hands out step through.
    // `None` for loci built without one, such as an `Annotation` made from a locus.
    sequence_graph: Option<Rc<PySequenceGraph>>,
}

#[derive(Clone, PartialEq, Eq)]
struct NodeRange {
    node_id: HashId,
    start: i64,
    end: i64,
    strand: Strand,
}

impl PyGraphLocus {
    /// Build a locus without a database connection to read its sequence from. Loci handed to
    /// Python should carry a context via [`Self::with_context`] so that `.sequence` works.
    pub fn from_locus(locus: GraphLocus) -> Self {
        Self::with_context(locus, None)
    }

    /// The matcher reports both strands in graph order. Python indexes a hit in
    /// reading order, including when its endpoints become an edit interval.
    pub(crate) fn from_search_hit(mut locus: GraphLocus, context: DbContext) -> Self {
        if locus
            .slices
            .first()
            .is_some_and(|slice| slice.strand == Strand::Reverse)
        {
            locus.slices.reverse();
        }
        Self::with_context(locus, Some(context))
    }

    pub fn with_context(locus: GraphLocus, context: Option<DbContext>) -> Self {
        let ranges = locus
            .canonical()
            .slices
            .iter()
            .map(|slice| NodeRange {
                node_id: slice.block.node_id,
                start: slice.block.sequence_start,
                end: slice.block.sequence_end,
                strand: slice.strand,
            })
            .collect();
        Self {
            ranges,
            presentation: locus,
            context,
            sequence_graph: None,
        }
    }

    /// The database connection `.sequence` reads through, if this locus has one.
    pub(crate) fn context(&self) -> Option<DbContext> {
        self.context.clone()
    }

    /// The sequence graph this locus came from, if it has one.
    pub(crate) fn sequence_graph(&self) -> Option<Rc<PySequenceGraph>> {
        self.sequence_graph.clone()
    }

    /// This locus attached to `sequence_graph`, so its positions can step through it.
    pub(crate) fn attached_to(mut self, sequence_graph: Option<Rc<PySequenceGraph>>) -> Self {
        self.sequence_graph = sequence_graph;
        self
    }

    /// Adapt the absolute address to the graph algorithms' slice representation.
    pub(crate) fn graph_locus(&self) -> GraphLocus {
        GraphLocus {
            slices: self
                .ranges
                .iter()
                .map(|range| {
                    GraphNodeSlice::full(
                        GraphNode {
                            node_id: range.node_id,
                            sequence_start: range.start,
                            sequence_end: range.end,
                        },
                        range.strand,
                    )
                })
                .collect(),
        }
    }

    /// Resolve saved ranges in reading order, including repeated visits. The viewer
    /// allows partially loaded segments, but a Python locus must retain every base.
    pub(crate) fn live_slices(
        &self,
        loaded: &LoadedNodeSlices,
        graph: &PySequenceGraph,
    ) -> PyResult<Vec<GraphNodeSlice>> {
        if self.ranges.is_empty() {
            return Ok(Vec::new());
        }
        let span = annotation_span_from_graph_locus(&self.graph_locus(), "");
        graph_locus_from_annotation_span(&span, loaded)
            .filter(|locus| locus.len() == self.presentation.len())
            .map(|locus| locus.slices)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "graph '{}' of sample '{}' no longer holds all bases of this locus",
                    graph.name, graph.sample_name
                ))
            })
    }

    /// The position to navigate to: the midpoint in reading order when centered, else the first.
    pub(crate) fn target_position(&self, center: bool) -> Option<PyPosition> {
        let offset = if center {
            self.presentation.len() / 2
        } else {
            0
        };
        self.position_at(offset).ok()
    }

    /// Convert a reading-order offset into a stable position using the original slices.
    pub(crate) fn position_at(&self, offset: usize) -> PyResult<PyPosition> {
        let (slice, local_offset) = self
            .presentation
            .slice_at(offset)
            .ok_or_else(|| PyIndexError::new_err("Locus index out of range"))?;
        // in_block adds sequence_start to obtain the stable node coordinate.
        Ok(
            PyPosition::in_block(slice.block, local_offset, slice.strand)
                .attached_to(self.sequence_graph.clone()),
        )
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyGraphLocus {
    /// The first `Position` of the locus, in reading order.
    #[getter]
    pub(crate) fn start(&self) -> PyResult<PyPosition> {
        let slice = self
            .presentation
            .slices
            .iter()
            .find(|slice| slice.start < slice.end)
            .ok_or_else(|| PyValueError::new_err("Locus is empty"))?;
        // A reverse-strand slice reads toward lower offsets, so it starts at its highest one.
        let offset = if slice.strand == Strand::Reverse {
            slice.end - 1
        } else {
            slice.start
        };
        Ok(PyPosition::in_block(slice.block, offset, slice.strand)
            .attached_to(self.sequence_graph.clone()))
    }

    /// The last `Position` of the locus, in reading order.
    #[getter]
    pub(crate) fn end(&self) -> PyResult<PyPosition> {
        let slice = self
            .presentation
            .slices
            .iter()
            .rev()
            .find(|slice| slice.start < slice.end)
            .ok_or_else(|| PyValueError::new_err("Locus is empty"))?;
        let offset = if slice.strand == Strand::Reverse {
            slice.start
        } else {
            slice.end - 1
        };
        Ok(PyPosition::in_block(slice.block, offset, slice.strand)
            .attached_to(self.sequence_graph.clone()))
    }

    /// Length of the locus in bases.
    fn __len__(&self) -> usize {
        self.ranges
            .iter()
            .map(|range| (range.end - range.start) as usize)
            .sum()
    }

    /// The `Position` of one base, or a shorter `Locus` for a slice, counted in reading order.
    ///
    /// Negative indices and open slice bounds work as for Python lists.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If the index is out of range or the slice is empty.
    /// ValueError
    ///     If the slice has a step other than 1.
    pub(crate) fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let python = key.py();
        let length = self.__len__() as isize;
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice.indices(length)?;
            if indices.step != 1 {
                return Err(PyValueError::new_err("Locus slices require a step of 1"));
            }
            return Py::new(
                python,
                self.slice(indices.start as usize, indices.stop as usize)?,
            )
            .map(Py::into_any);
        }
        let index = key.extract::<isize>().map_err(|error| {
            if error.is_instance_of::<PyOverflowError>(python) {
                PyIndexError::new_err("Locus index out of range")
            } else {
                error
            }
        })?;
        let offset = if index < 0 { length + index } else { index };
        if offset < 0 || offset >= length {
            return Err(PyIndexError::new_err("Locus index out of range"));
        }
        Py::new(python, self.position_at(offset as usize)?).map(Py::into_any)
    }

    /// The same bases read on the other strand, from the last to the first.
    pub(crate) fn reverse_complement(&self) -> PyGraphLocus {
        PyGraphLocus::with_context(self.presentation.reverse_complement(), self.context.clone())
            .attached_to(self.sequence_graph.clone())
    }

    /// Return a nonempty interval in reading order, excluding ``end``.
    ///
    /// Both bounds must lie within the locus. Use ``locus[start:end]`` for Python's
    /// negative indices and clipping, or `reverse_complement` to switch strands.
    ///
    /// Parameters
    /// ----------
    /// start : int
    ///     First base of the part.
    /// end : int
    ///     Base just past the end of the part.
    ///
    /// Returns
    /// -------
    /// Locus
    ///     The shorter locus.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If the part is empty or runs past the end of the locus.
    fn slice(&self, start: usize, end: usize) -> PyResult<PyGraphLocus> {
        self.presentation
            .slice(start, end)
            .map(|locus| {
                PyGraphLocus::with_context(locus, self.context.clone())
                    .attached_to(self.sequence_graph.clone())
            })
            .ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "slice {start}:{end} is empty or outside a locus of length {}",
                    self.__len__()
                ))
            })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<PyGraphLocus>>()
            .is_ok_and(|other| other.ranges == self.ranges)
    }

    /// The strand of the bases the locus covers, ``"+"`` or ``"-"``.
    ///
    /// It is ``"mixed"`` when the locus crosses an inversion and ``"."`` when it is empty.
    #[getter]
    pub(crate) fn strand(&self) -> &str {
        let mut iter = self.ranges.iter().map(|range| range.strand);
        match iter.next() {
            None => ".",
            Some(first) => {
                if iter.all(|s| s == first) {
                    match first {
                        Strand::Forward => "+",
                        Strand::Reverse => "-",
                        _ => ".",
                    }
                } else {
                    "mixed"
                }
            }
        }
    }

    fn __repr__(&self) -> String {
        let strand = self.strand();
        let segs: Vec<String> = self
            .presentation
            .slices
            .iter()
            .map(|s| {
                let h = format!("{}", s.block.node_id);
                let hash8 = &h[..8.min(h.len())];
                let block_len = (s.block.sequence_end - s.block.sequence_start) as usize;
                let full_width = s.start == 0 && s.end == block_len;
                if full_width {
                    format!(
                        "{}[{}:{}][:]",
                        hash8, s.block.sequence_start, s.block.sequence_end
                    )
                } else {
                    format!(
                        "{}[{}:{}][{}:{}]",
                        hash8, s.block.sequence_start, s.block.sequence_end, s.start, s.end
                    )
                }
            })
            .collect();
        format!("Locus([{}], strand='{}')", segs.join(", "), strand)
    }

    /// The nodes the locus runs through, in reading order.
    ///
    /// These are whole nodes of the graph as it is now, so the first and last can extend past the
    /// ends of the locus. A node the locus passes through more than once, for example around a
    /// circular sequence, is listed once per pass. Nodes read on the forward strand even when the
    /// locus is on the reverse strand.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the locus has no sequence graph, or the graph no longer holds all of its bases.
    ///
    /// Examples
    /// --------
    /// >>> locus = graph.locus(4, 12)
    /// >>> [node.sequence for node in locus.nodes]
    #[getter]
    fn nodes(&self) -> PyResult<Vec<PyGraphNode>> {
        let sequence_graph = self.sequence_graph.as_ref().ok_or_else(|| {
            PyValueError::new_err("locus has no sequence graph to read its nodes from")
        })?;
        let context = sequence_graph.require_context("Locus.nodes")?;
        let graph = current_graph(context, &sequence_graph.id)?;
        let slices = self.live_slices(&LoadedNodeSlices::new(&graph), sequence_graph)?;
        Ok(slices
            .into_iter()
            .map(|slice| {
                let block = slice.block;
                PyGraphNode::new(block.node_id, block.sequence_start, block.sequence_end)
                    .attached_to(Some(Rc::clone(sequence_graph)))
            })
            .collect())
    }

    /// The sequence this locus covers, in reading order.
    #[getter]
    fn sequence(&self) -> PyResult<String> {
        let context = self.context.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("locus has no database connection to read its sequence from")
        })?;
        let bytes = self
            .presentation
            .sequence(context.graph().conn(), context.workspace());
        Ok(String::from_utf8(bytes).expect("should read valid UTF-8 sequence bytes"))
    }

    fn __str__(&self) -> PyResult<String> {
        self.sequence()
    }

    fn __hash__(&self) -> isize {
        let mut hash: isize = 0;
        for range in &self.ranges {
            for &b in &range.node_id.0 {
                hash = hash.wrapping_mul(31).wrapping_add(b as isize);
            }
            hash = hash.wrapping_mul(31).wrapping_add(range.start as isize);
            hash = hash.wrapping_mul(31).wrapping_add(range.end as isize);
            hash = hash.wrapping_mul(31).wrapping_add(range.strand as isize);
        }
        hash
    }
}

#[cfg(test)]
mod tests {
    use gen_core::{HashId, Strand};
    use gen_graph::{GraphNode, GraphNodeSlice};
    use gen_models::locus::GraphLocus;
    use pyo3::{
        Py, Python,
        ffi::c_str,
        types::{PyDict, PyDictMethods as _},
    };

    use super::PyGraphLocus;
    use crate::python_api::locus::GraphLocusExt as _;

    #[test]
    fn test_locus_identity_ignores_display_node_boundaries() {
        let node_id = HashId::convert_str("same-sequence");
        let whole = GraphLocus {
            slices: vec![GraphNodeSlice {
                block: GraphNode {
                    node_id,
                    sequence_start: 100,
                    sequence_end: 120,
                },
                start: 5,
                end: 18,
                strand: Strand::Forward,
            }],
        };
        let carved = GraphLocus {
            slices: vec![
                GraphNodeSlice {
                    block: GraphNode {
                        node_id,
                        sequence_start: 100,
                        sequence_end: 110,
                    },
                    start: 5,
                    end: 10,
                    strand: Strand::Forward,
                },
                GraphNodeSlice {
                    block: GraphNode {
                        node_id,
                        sequence_start: 110,
                        sequence_end: 120,
                    },
                    start: 0,
                    end: 8,
                    strand: Strand::Forward,
                },
            ],
        };
        // Merging carved blocks back into their whole node is covered by
        // GraphLocusExt::canonical's own tests; here we only check that
        // PyGraphLocus's identity, hashing, and offset resolution agree
        // regardless of which display form produced it.
        for (left, right) in [
            (whole.clone(), carved.clone()),
            (whole.reverse_complement(), carved.reverse_complement()),
        ] {
            let left = PyGraphLocus::from_locus(left);
            let right = PyGraphLocus::from_locus(right);
            assert!(left.ranges == right.ranges);
            assert_eq!(left.__hash__(), right.__hash__());
            assert_eq!(
                right.presentation.slices.len(),
                2,
                "presentation retains the original nodes"
            );
            for offset in 0..13 {
                assert_eq!(
                    left.position_at(offset)
                        .expect("should resolve the offset")
                        .position,
                    right
                        .position_at(offset)
                        .expect("should resolve the offset")
                        .position,
                );
            }
        }
    }

    #[test]
    fn test_python_indexing_empty_loci_and_zero_length_slices() {
        Python::initialize();
        Python::attach(|python| {
            let block = GraphNode {
                node_id: HashId::convert_str("indexing"),
                sequence_start: 100,
                sequence_end: 110,
            };
            let empty_slice = GraphNodeSlice {
                block,
                start: 3,
                end: 3,
                strand: Strand::Forward,
            };
            let locals = PyDict::new(python);
            for (name, slices) in [
                ("empty", vec![]),
                ("zero_length", vec![empty_slice]),
                (
                    "mixed",
                    vec![
                        empty_slice,
                        GraphNodeSlice {
                            start: 2,
                            end: 4,
                            ..empty_slice
                        },
                        empty_slice,
                        GraphNodeSlice {
                            start: 6,
                            end: 9,
                            strand: Strand::Reverse,
                            ..empty_slice
                        },
                        empty_slice,
                    ],
                ),
            ] {
                let locus = Py::new(python, PyGraphLocus::from_locus(GraphLocus { slices }))
                    .expect("should create an internal locus");
                locals
                    .set_item(name, locus)
                    .expect("should expose the locus to Python");
            }
            python
                .run(
                    c_str!(
                        "
for locus in (empty, zero_length):
    assert len(locus) == 0
    for key in (0, -1, slice(None)):
        try:
            locus[key]
        except IndexError:
            pass
        else:
            raise AssertionError('empty loci must reject access')
    for endpoint in ('start', 'end'):
        try:
            getattr(locus, endpoint)
        except ValueError:
            pass
        else:
            raise AssertionError('existing endpoint errors must be preserved')
assert [mixed[i].offset for i in range(len(mixed))] == [2, 3, 8, 7, 6]
assert [mixed[i].strand for i in range(len(mixed))] == ['+', '+', '-', '-', '-']
assert mixed[0] == mixed.start
assert mixed[-1] == mixed.end
assert mixed[2].node._sequence_start + mixed[2].offset == 108
assert [mixed[1:4][i].offset for i in range(3)] == [3, 8, 7]
"
                    ),
                    Some(&locals),
                    Some(&locals),
                )
                .expect("should index empty and mixed-strand loci through Python");
        });
    }
}
