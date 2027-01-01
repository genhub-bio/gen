use std::rc::Rc;

use r#gen::core::HashId;
use gen_core::{Strand, is_terminal};
use gen_graph::{GraphNode, GraphNodeSlice};
use gen_models::{locus::GraphLocus, node::Node};
use pyo3::{exceptions::PyValueError, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::{
    block_group::PySequenceGraph, graph_search::PyGraphLocus, hash_id::PyHashId,
    position::PyPosition,
};

/// A stretch of stored sequence in a sequence graph, usable as a dict key.
///
/// Nodes are the keys of `SequenceGraph.to_dict` and the ``node`` of a `Position`. Two nodes are
/// equal when they cover the same stored sequence, so they work as dict keys. The start and end of
/// a graph are nodes without sequence.
///
/// ``node[i]`` is the `Position` of base ``i`` of the node and ``node[i:j]`` the `Locus` of those
/// bases, both read on the forward strand, so a node can name where to cut or edit. Negative
/// indices count from the end, as for Python lists. ``node.start`` and ``node.end`` are its first
/// and last positions.
///
/// Offsets are local to this node. An edit can split it into smaller nodes. Keep a
/// `Position` on a base you need and read `Position.node` again after the edit.
/// Use `Locus.sequence` for the bases covered by a feature that spans several nodes
/// or only part of one.
///
/// Examples
/// --------
/// >>> node = graph.mandatory_nodes()[0]
/// >>> part = graph.subgraph("from-third-base", node[2], node[-1])
#[gen_stub_pyclass]
#[pyclass(name = "Node", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyGraphNode {
    pub node_id: HashId,
    pub sequence_start: i64,
    pub sequence_end: i64,
    // The graph the node was read from, whose database `.sequence` reads through and whose routes
    // the node's positions step along; `None` for nodes built without a Repository.
    sequence_graph: Option<Rc<PySequenceGraph>>,
}

impl PyGraphNode {
    pub fn new(node_id: HashId, sequence_start: i64, sequence_end: i64) -> Self {
        PyGraphNode {
            node_id,
            sequence_start,
            sequence_end,
            sequence_graph: None,
        }
    }

    /// This node attached to `sequence_graph`, so it can read its sequence and hand out positions.
    pub(crate) fn attached_to(mut self, sequence_graph: Option<Rc<PySequenceGraph>>) -> Self {
        self.sequence_graph = sequence_graph;
        self
    }

    pub(crate) fn block(&self) -> GraphNode {
        GraphNode {
            node_id: self.node_id,
            sequence_start: self.sequence_start,
            sequence_end: self.sequence_end,
        }
    }

    /// The forward-strand locus covering the whole node, which indexing reads from.
    fn locus(&self) -> PyGraphLocus {
        let locus = GraphLocus {
            slices: vec![GraphNodeSlice::full(self.block(), Strand::Forward)],
        };
        let context = self
            .sequence_graph
            .as_ref()
            .and_then(|sequence_graph| sequence_graph.context.clone());
        PyGraphLocus::with_context(locus, context).attached_to(self.sequence_graph.clone())
    }

    /// The source, the sink and junctions hold no bases, so they have no first or last position.
    fn require_bases(&self) -> PyResult<()> {
        if self.length() == 0 {
            return Err(PyValueError::new_err("Node has no bases"));
        }
        Ok(())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyGraphNode {
    /// Inclusive start of this block in the underlying node's sequence.
    #[getter(_sequence_start)]
    #[gen_stub(skip)]
    fn py_sequence_start(&self) -> i64 {
        self.sequence_start
    }

    /// Exclusive end of this block in the underlying node's sequence.
    #[getter(_sequence_end)]
    #[gen_stub(skip)]
    fn py_sequence_end(&self) -> i64 {
        self.sequence_end
    }

    /// Stable ID of the underlying sequence node, independent of block boundaries.
    #[getter(_id)]
    #[gen_stub(skip)]
    fn id(&self) -> PyHashId {
        PyHashId::new(self.node_id)
    }

    /// The first `Position` of the node on the forward strand, the same as ``node[0]``.
    ///
    /// Raises ``ValueError`` if the node has no bases, such as ``graph.source.node``.
    #[getter]
    fn start(&self) -> PyResult<PyPosition> {
        self.require_bases()?;
        self.locus().start()
    }

    /// The last `Position` of the node on the forward strand, the same as ``node[-1]``.
    ///
    /// Raises ``ValueError`` if the node has no bases, such as ``graph.sink.node``.
    #[getter]
    fn end(&self) -> PyResult<PyPosition> {
        self.require_bases()?;
        self.locus().end()
    }

    /// The bases this node holds.
    #[getter]
    fn sequence(&self) -> PyResult<String> {
        if is_terminal(self.node_id) {
            return Ok(String::new());
        }
        let context = self
            .sequence_graph
            .as_ref()
            .and_then(|sequence_graph| sequence_graph.context.as_ref())
            .ok_or_else(|| {
                PyValueError::new_err("node has no database connection to read its sequence from")
            })?;
        let sequences = Node::get_sequences_by_node_ids(
            context.graph().conn(),
            context.workspace(),
            &[self.node_id],
            None,
        );
        let sequence = sequences.get(&self.node_id).ok_or_else(|| {
            PyValueError::new_err(format!("Node with id {:?} not found", self.node_id))
        })?;
        sequence
            .get_sequence(self.sequence_start, self.sequence_end)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn __repr__(&self) -> PyResult<String> {
        let h = format!("{}", self.node_id);
        let hash8 = &h[..8.min(h.len())];
        Ok(format!(
            "Node({}[{}:{}])",
            hash8, self.sequence_start, self.sequence_end
        ))
    }

    fn __str__(&self) -> PyResult<String> {
        let h = format!("{}", self.node_id);
        let hash8 = &h[..8.min(h.len())];
        Ok(format!(
            "{}:{}-{}",
            hash8, self.sequence_start, self.sequence_end
        ))
    }

    fn __hash__(&self) -> PyResult<isize> {
        // Combine all fields for a consistent hash value
        let mut hash: isize = 0;
        for &b in &self.node_id.0 {
            hash = hash.wrapping_mul(31).wrapping_add(b as isize);
        }
        hash = hash
            .wrapping_mul(31)
            .wrapping_add(self.sequence_start as isize);
        hash = hash
            .wrapping_mul(31)
            .wrapping_add(self.sequence_end as isize);
        Ok(hash)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(other_key) = other.extract::<PyRef<PyGraphNode>>() {
            Ok(self.node_id == other_key.node_id
                && self.sequence_start == other_key.sequence_start
                && self.sequence_end == other_key.sequence_end)
        } else {
            Ok(false)
        }
    }

    /// The `Position` of one base, or a `Locus` for a slice, on the forward strand.
    ///
    /// A node indexes like the `Locus` that covers all of it. Negative indices and open slice
    /// bounds work as for Python lists.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If the index is out of range or the slice is empty.
    /// ValueError
    ///     If the slice has a step other than 1.
    #[gen_stub(override_return_type(type_repr = "Position | Locus", imports = ()))]
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.locus().__getitem__(key)
    }

    /// Number of bases in this node.
    fn __len__(&self) -> usize {
        self.length() as usize
    }

    /// Number of bases in this node.
    #[getter]
    fn length(&self) -> i64 {
        self.sequence_end - self.sequence_start
    }
}
