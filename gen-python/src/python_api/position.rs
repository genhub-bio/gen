//! Positions in a sequence graph, alone or in superposition.
//!
//! Python sees a `Position` as an offset into the current node slice holding its base. Internally it is
//! addressed by node coordinate, so it survives the block re-carving later edits cause and can move
//! between sequence graphs that share nodes. A `Position` attached to a sequence graph with `.on()`
//! can step with `+`/`-`: it stays a `Position` while the step lands on a single point, and splits
//! into a `SuperPosition` once the step lands at a fork. A `SuperPosition` holds several positions at
//! once: stepping it further splits one position into one per route, and `|` combines the positions
//! of separate superpositions, so a single edit can attach to every variant a superposition covers.

use std::{collections::HashSet, rc::Rc};

use gen_core::{HashId, Strand, is_end_node, is_start_node, is_terminal};
use gen_graph::{GenGraph, GraphNode};
use gen_models::{db::GraphConnection, port_crawl::PortCrawler};
use petgraph::{
    Direction::{Incoming, Outgoing},
    graphmap::DiGraphMap,
};
use pyo3::{
    Bound, Py, PyAny, PyRef, PyResult, Python,
    exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError},
    pyclass, pymethods,
    types::{PyAnyMethods as _, PyTuple, PyTupleMethods as _},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::{
    block_group::PySequenceGraph,
    editing::junctions,
    graph_node::PyGraphNode,
    graph_read::{current_graph, forward_edge},
};

/// A point in a node's sequence: the node, an offset into its sequence, and the strand it is read
/// on. Inside a superposition the offset names the sequence character at that offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Position {
    pub node_id: HashId,
    pub coordinate: i64,
    pub strand: Strand,
}

impl Position {
    /// The block of `graph` holding this position, if the graph still reaches it.
    pub(crate) fn block<W>(&self, graph: &DiGraphMap<GraphNode, W>) -> Option<GraphNode> {
        graph.nodes().find(|block| {
            block.node_id == self.node_id
                && ((block.sequence_start..block.sequence_end).contains(&self.coordinate)
                    || (self.coordinate == 0 && is_terminal(self.node_id)))
        })
    }

    /// Resolve the base against today's port boundaries, even for a position saved before an edit.
    pub(crate) fn resolve_block(
        &self,
        conn: &GraphConnection,
        crawler: &mut PortCrawler,
    ) -> PyResult<GraphNode> {
        let read_error =
            |error| PyRuntimeError::new_err(format!("cannot resolve position: {error}"));
        let block = if is_terminal(self.node_id) {
            GraphNode {
                node_id: self.node_id,
                sequence_start: 0,
                sequence_end: 0,
            }
        } else {
            crawler
                .find_block(conn, self.node_id, self.coordinate)
                .map_err(read_error)?
                .filter(|block| !is_routing_block(*block))
                .ok_or_else(|| PyValueError::new_err("position is outside this sequence graph"))?
        };
        if !crawler.is_reachable(conn, block).map_err(read_error)? {
            return Err(PyValueError::new_err(
                "position is not reachable in this sequence graph",
            ));
        }
        Ok(block)
    }

    pub(crate) fn points_outside(&self, toward_node_end: bool) -> bool {
        if toward_node_end {
            is_end_node(self.node_id)
        } else {
            is_start_node(self.node_id)
        }
    }

    fn is_reverse(&self) -> bool {
        self.strand == Strand::Reverse
    }

    pub(crate) fn describe(&self) -> String {
        let node_id = self.node_id.to_string();
        format!(
            "{}:{}{}",
            &node_id[..8.min(node_id.len())],
            self.coordinate,
            if self.is_reverse() { '-' } else { '+' }
        )
    }
}

/// Resolves every position against `graph`, failing on the first one the graph does not reach.
pub(crate) fn require_blocks(graph: &GenGraph, positions: &[Position]) -> PyResult<Vec<GraphNode>> {
    positions
        .iter()
        .map(|position| {
            position.block(graph).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid position: {} is not reachable in this sequence graph",
                    position.describe()
                ))
            })
        })
        .collect()
}

/// The blocks one edge away from `block` in node order, toward the node end when
/// `toward_node_end`, including zero-width routing blocks.
///
/// Editing attaches to these blocks as they are, since an edit's edges name the ports of stored
/// edges, which a routing block's coordinate is.
pub(crate) fn adjacent_blocks(
    graph: &GenGraph,
    block: GraphNode,
    toward_node_end: bool,
) -> PyResult<Vec<GraphNode>> {
    let direction = if toward_node_end { Outgoing } else { Incoming };
    let mut adjacent = vec![];
    for neighbor in graph.neighbors_directed(block, direction) {
        let (source, target) = if toward_node_end {
            (block, neighbor)
        } else {
            (neighbor, block)
        };
        if !forward_edge(graph, source, target) {
            return Err(PyValueError::new_err(
                "position cannot step across a reverse-strand edge in this sequence graph",
            ));
        }
        if !adjacent.contains(&neighbor) {
            adjacent.push(neighbor);
        }
    }
    Ok(adjacent)
}

/// Whether a block takes part in routing without holding sequence of its own.
pub(crate) fn is_routing_block(block: GraphNode) -> bool {
    !is_terminal(block.node_id) && block.length() == 0
}

/// The blocks that hold sequence, or are terminal, reached from `block` by crossing only routing
/// blocks. A routing block reached twice is crossed once, so cycles of them end the walk.
pub(crate) fn blocks_past_routing(
    graph: &GenGraph,
    block: GraphNode,
    toward_node_end: bool,
) -> PyResult<Vec<GraphNode>> {
    let mut found = vec![];
    let mut pending = vec![block];
    let mut crossed = HashSet::from([block]);
    while let Some(current) = pending.pop() {
        for neighbor in adjacent_blocks(graph, current, toward_node_end)? {
            if is_routing_block(neighbor) {
                if crossed.insert(neighbor) {
                    pending.push(neighbor);
                }
            } else if !found.contains(&neighbor) {
                found.push(neighbor);
            }
        }
    }
    Ok(found)
}

/// The positions one step from `position` in reading order, toward the reading end when `forward`.
///
/// Inside a block that is the next coordinate. At a block edge it is the first position of every
/// block the graph continues into, so a fork yields several. Routing blocks without sequence are
/// crossed without consuming a base.
pub(crate) fn step(
    graph: &GenGraph,
    position: &Position,
    forward: bool,
) -> PyResult<Vec<Position>> {
    let block = require_blocks(graph, &[*position])?[0];
    let toward_node_end = forward != position.is_reverse();
    if position.points_outside(toward_node_end) {
        let boundary = if toward_node_end { "end" } else { "start" };
        return Err(PyIndexError::new_err(format!(
            "position steps past the {boundary} of the sequence graph"
        )));
    }
    let next = if toward_node_end {
        position.coordinate + 1
    } else {
        position.coordinate - 1
    };
    if block.sequence_start <= next && next < block.sequence_end {
        return Ok(vec![Position {
            coordinate: next,
            ..*position
        }]);
    }
    let mut found = vec![];
    for neighbor in blocks_past_routing(graph, block, toward_node_end)? {
        found.push(Position {
            node_id: neighbor.node_id,
            coordinate: if toward_node_end || is_terminal(neighbor.node_id) {
                neighbor.sequence_start
            } else {
                neighbor.sequence_end - 1
            },
            strand: position.strand,
        });
    }
    Ok(canonical(found))
}

pub(crate) fn canonical(mut positions: Vec<Position>) -> Vec<Position> {
    positions.sort_unstable();
    positions.dedup();
    positions
}

/// One base of a sequence graph, read on one strand.
///
/// A position identifies a node, an offset and a strand. On a `Locus`, ``locus.start``
/// and ``locus.end`` give the first and last base in reading order. Index a locus
/// or a `Node` to get an individual position.
///
/// Use a position with `SequenceGraph.insert` or a widget's ``go_to()``. For
/// `SequenceGraph.replace` and `SequenceGraph.delete`, pass an inclusive pair
/// such as ``(locus[0], locus[2])``. To change one base, pass the position directly,
/// as in ``graph.replace(pos, "A")``.
///
/// A position keeps naming the same base after edits elsewhere split its node, and two positions
/// are equal when they name the same base on the same strand.
///
/// On an attached position, ``position + n`` and ``position - n`` walk the graph
/// along its strand. One distinct endpoint gives a `Position` and several give
/// a `SuperPosition`. Walking follows every route, even when the starting position
/// came from a single search hit. Use ``hit[i]`` to stay on that hit's route.
///
/// Use ``a | b`` to combine positions on the same graph as one boundary. To use
/// a position on a sample copy, first attach it with `on`.
///
/// Examples
/// --------
/// >>> graph = repo.import_sequence("AAAACCCCGGGGTTTT", name="demo")
/// >>> first = graph.locus(4, 8).start
/// >>> first.offset, first.strand
/// (4, '+')
/// >>> (first + 1).offset
/// 5
#[gen_stub_pyclass]
#[pyclass(name = "Position", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PyPosition {
    /// The point by node coordinate, which later edits leave unchanged.
    pub(crate) position: Position,
    /// The block the position was read from; `position` falls in or bounds it.
    pub(crate) block: GraphNode,
    /// The sequence graph this position steps through, or ``None`` when unattached.
    pub(crate) sequence_graph: Option<Rc<PySequenceGraph>>,
}

impl PyPosition {
    /// The position `local_offset` into `block`, read on `strand`.
    pub(crate) fn in_block(block: GraphNode, local_offset: usize, strand: Strand) -> Self {
        let local_offset = local_offset as i64;
        assert!(
            local_offset <= block.length(),
            "position should lie within the block it was read from"
        );
        Self {
            position: Position {
                node_id: block.node_id,
                coordinate: block.sequence_start + local_offset,
                strand: if strand == Strand::Reverse {
                    Strand::Reverse
                } else {
                    Strand::Forward
                },
            },
            block,
            sequence_graph: None,
        }
    }

    /// Path slices can span several current nodes even when only a stacked edit split the graph.
    fn current_block(&self) -> PyResult<GraphNode> {
        let Some(sequence_graph) = &self.sequence_graph else {
            return Ok(self.block);
        };
        let context = sequence_graph.require_context("Position")?;
        let mut crawler = PortCrawler::for_editing(sequence_graph.id);
        self.position
            .resolve_block(context.graph().conn(), &mut crawler)
    }

    /// This position attached to `sequence_graph`, so it can step through it.
    pub(crate) fn attached_to(mut self, sequence_graph: Option<Rc<PySequenceGraph>>) -> Self {
        self.sequence_graph = sequence_graph;
        self
    }

    /// `position` in the block of `graph` holding it.
    pub(crate) fn located(graph: &GenGraph, position: Position) -> PyResult<Self> {
        Ok(Self {
            position,
            block: require_blocks(graph, &[position])?[0],
            sequence_graph: None,
        })
    }

    fn project_onto(&self, graph: &GenGraph, target: &PySequenceGraph) -> PyResult<Self> {
        Self::located(graph, self.position).map_err(|_| {
            PyValueError::new_err(format!(
                "position {} is not reachable in graph '{}' of sample '{}'. \
                 Projection requires a shared base. The samples may be unrelated or the base may have been deleted.",
                self.position.describe(), target.name, target.sample_name
            ))
        })
    }

    /// This position's own sequence graph, needed to step it.
    ///
    /// Mirrors `PySuperPosition::require_graph`'s error wording.
    fn require_graph(&self) -> PyResult<Rc<PySequenceGraph>> {
        self.sequence_graph.clone().ok_or_else(|| {
            PyValueError::new_err(
                "position has no sequence graph to step through; attach one with pos.on(sg)",
            )
        })
    }

    /// The position or superposition `delta` steps away, reusing `SuperPosition::stepped` by
    /// wrapping this position alone. Stays a `Position` when the step lands on a single point,
    /// and becomes a `SuperPosition` once the step lands at a fork.
    pub(crate) fn stepped(&self, python: Python<'_>, delta: i64) -> PyResult<Py<PyAny>> {
        self.require_graph()?;
        PySuperPosition::from(self.clone())
            .stepped(delta)?
            .into_endpoint(python)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyPosition {
    /// Whether this is the zero-width ``graph.source``.
    #[getter]
    fn is_source(&self) -> bool {
        is_start_node(self.position.node_id)
    }

    /// Whether this is the zero-width ``graph.sink``.
    #[getter]
    fn is_sink(&self) -> bool {
        is_end_node(self.position.node_id)
    }

    /// Whether a zero-width junction lies immediately before or after this base
    /// in its attached graph. ``graph.source`` and ``graph.sink`` are never junctions.
    #[getter(_is_adjacent_to_junction)]
    #[gen_stub(skip)]
    fn is_adjacent_to_junction(&self) -> PyResult<bool> {
        junctions::is_adjacent(self.require_graph()?.as_ref(), self.position)
    }

    /// Debugging only. Store direct connections on both sides of this position
    /// and return the number of junctions resolved. A nonzero result records an operation.
    #[pyo3(name = "_resolve_junctions", signature = (*, message=None))]
    #[gen_stub(skip)]
    fn resolve_junctions(&self, message: Option<&str>) -> PyResult<usize> {
        junctions::resolve(
            self.require_graph()?.as_ref(),
            &[self.position],
            &[self.position],
            message,
        )
    }

    /// The current `Node` containing this base. Edits can split a previously returned node.
    ///
    /// Raises ``ValueError`` if the attached graph no longer reaches this base.
    #[getter]
    fn node(&self) -> PyResult<PyGraphNode> {
        let block = self.current_block()?;
        Ok(
            PyGraphNode::new(block.node_id, block.sequence_start, block.sequence_end)
                .attached_to(self.sequence_graph.clone()),
        )
    }

    /// Zero-based offset within the current ``node``, measured on the forward strand.
    ///
    /// Raises ``ValueError`` if the attached graph no longer reaches this base.
    #[getter]
    fn offset(&self) -> PyResult<i64> {
        Ok(self.position.coordinate - self.current_block()?.sequence_start)
    }

    /// The strand this position is read on, ``"+"`` or ``"-"``.
    #[getter]
    pub(crate) fn strand(&self) -> &'static str {
        if self.position.is_reverse() { "-" } else { "+" }
    }

    /// The sequence graph this position steps through, or ``None`` if it is not attached to one.
    #[getter(graph)]
    fn py_graph(&self) -> Option<PySequenceGraph> {
        self.sequence_graph.as_deref().cloned()
    }

    /// This position, attached to another sequence graph that holds the same base.
    ///
    /// Use ``reference[i].on(edited)`` to locate the same base after edits have shifted
    /// its linear coordinate. Both graphs must share the base in the same underlying node.
    /// Equal sequence text alone is insufficient, for example after copying a subgraph
    /// with ``relabel_nodes=True``.
    ///
    /// Parameters
    /// ----------
    /// graph : SequenceGraph
    ///     The sequence graph to attach to.
    ///
    /// Returns
    /// -------
    /// Position
    ///     The attached position.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``graph`` does not hold this base.
    #[pyo3(signature = (graph))]
    fn on(&self, graph: PyRef<'_, PySequenceGraph>) -> PyResult<Self> {
        let sequence_graph = graph;
        let context = sequence_graph.require_context("Position.on")?;
        let graph = current_graph(context, &sequence_graph.id)?;
        Ok(self
            .project_onto(&graph, &sequence_graph)?
            .attached_to(Some(Rc::new(sequence_graph.clone()))))
    }

    /// The position ``delta`` bases further along this position's strand, or back for a negative
    /// ``delta``.
    ///
    /// Returns a `Position` for one distinct endpoint and a `SuperPosition` for several.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If this position is not attached to a sequence graph.
    /// IndexError
    ///     If any route leaves the sequence graph.
    fn __add__(&self, python: Python<'_>, delta: i64) -> PyResult<Py<PyAny>> {
        self.stepped(python, delta)
    }

    /// The position ``delta`` bases back along this position's strand; the same as ``position +
    /// -delta``.
    fn __sub__(&self, python: Python<'_>, delta: i64) -> PyResult<Py<PyAny>> {
        self.stepped(python, -delta)
    }

    /// A `SuperPosition` covering this position and another `Position` or `SuperPosition`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the two are attached to different sequence graphs.
    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<PySuperPosition> {
        PySuperPosition::from(self.clone()).union(&PySuperPosition::from_operand(other)?)
    }

    /// Whether ``other`` names this same position.
    ///
    /// Properties such as ``graph.start`` give a `Position` or a `SuperPosition`, so ``in``
    /// works on both.
    fn __contains__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        PySuperPosition::from(self.clone()).__contains__(other)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<PyPosition>>()
            .is_ok_and(|other| other.position == self.position)
    }

    fn __hash__(&self) -> isize {
        position_hash(0, &self.position)
    }

    fn __repr__(&self) -> String {
        format!("Position({})", self.__str__())
    }

    fn __str__(&self) -> String {
        // Keep deleted positions printable without showing a stale node and offset.
        let Ok(block) = self.current_block() else {
            return self.position.describe();
        };
        let node_id = block.node_id.to_string();
        format!(
            "{}[{}:{}][{}]{}",
            &node_id[..8.min(node_id.len())],
            block.sequence_start,
            block.sequence_end,
            self.position.coordinate - block.sequence_start,
            self.strand()
        )
    }
}

fn position_hash(hash: isize, position: &Position) -> isize {
    let mut hash = hash;
    for &byte in &position.node_id.0 {
        hash = hash.wrapping_mul(31).wrapping_add(byte as isize);
    }
    hash = hash
        .wrapping_mul(31)
        .wrapping_add(position.coordinate as isize);
    hash.wrapping_mul(31)
        .wrapping_add(isize::from(position.is_reverse()))
}

/// Read a single edit boundary from a ``Position`` or ``SuperPosition``.
pub(crate) fn positions_of(value: &Bound<'_, PyAny>) -> PyResult<Vec<Position>> {
    if let Ok(position) = value.extract::<PyRef<PyPosition>>() {
        Ok(vec![position.position])
    } else if let Ok(superposition) = value.extract::<PyRef<PySuperPosition>>() {
        Ok(superposition
            .positions
            .iter()
            .map(|position| position.position)
            .collect())
    } else {
        Err(PyTypeError::new_err(
            "expected a Position or a SuperPosition",
        ))
    }
}

fn canonical_positions(mut positions: Vec<PyPosition>) -> Vec<PyPosition> {
    positions.sort_unstable_by_key(|position| position.position);
    positions.dedup_by_key(|position| position.position);
    positions
}

/// Several positions of a sequence graph, held as one.
///
/// Build one from positions with ``SuperPosition(a, b, ...)``, combine positions
/// or superpositions with ``|``, or step a `Position` to several distinct bases.
///
/// An edit treats a superposition as one boundary. For insertions, the `Allele` has
/// one shared `Locus` for the inserted bases. Every selected source can reach
/// every selected destination through it, even across previously separate branches.
/// To keep those branches independent, edit each position in ``superposition.positions``
/// separately. Either endpoint in an inclusive ``(start, end)`` target for
/// `SequenceGraph.replace` or `SequenceGraph.delete` can also be a superposition.
///
/// ``superposition + n`` and ``superposition - n`` move every position along its strand.
/// A fork adds each possible next base. Routes reaching the same position on the same
/// step merge. The result remains a `SuperPosition` even when only one position remains.
///
/// Stepping needs a sequence graph. Positions taken from loci of one sequence graph are attached to
/// it already, and ``superposition.on(graph)`` attaches them to another graph that holds the same
/// bases.
///
/// Parameters
/// ----------
/// *positions : Position
///     One or more positions to combine.
///
/// Examples
/// --------
/// >>> ends = first.end | second.end
/// >>> tag = graph.insert("ACGT", after=ends)  # one shared node
#[gen_stub_pyclass]
#[pyclass(name = "SuperPosition", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PySuperPosition {
    pub(crate) positions: Vec<PyPosition>,
    pub(crate) sequence_graph: Option<Rc<PySequenceGraph>>,
}

impl From<PyPosition> for PySuperPosition {
    fn from(position: PyPosition) -> Self {
        Self {
            sequence_graph: position.sequence_graph.clone(),
            positions: vec![position],
        }
    }
}

impl PySuperPosition {
    /// The superposition an operand of `|` stands for: a `Position` or a `SuperPosition`.
    pub(crate) fn from_operand(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(position) = value.extract::<PyRef<PyPosition>>() {
            Ok(Self::from(position.clone()))
        } else if let Ok(superposition) = value.extract::<PyRef<Self>>() {
            Ok(superposition.clone())
        } else {
            Err(PyTypeError::new_err(
                "expected a Position or a SuperPosition",
            ))
        }
    }

    /// The sequence graph every position is attached to, or `None` unless they all share one.
    fn shared_graph(positions: &[PyPosition]) -> Option<Rc<PySequenceGraph>> {
        let first = positions.first()?.sequence_graph.as_ref()?;
        positions
            .iter()
            .all(|position| {
                position
                    .sequence_graph
                    .as_ref()
                    .is_some_and(|graph| graph.id == first.id)
            })
            .then(|| first.clone())
    }

    /// A superposition covering the positions of both.
    fn union(&self, other: &Self) -> PyResult<Self> {
        let sequence_graph = match (&self.sequence_graph, &other.sequence_graph) {
            (Some(ours), Some(theirs)) if ours.id != theirs.id => {
                return Err(PyValueError::new_err(
                    "cannot combine positions attached to different sequence graphs",
                ));
            }
            (Some(graph), _) | (None, Some(graph)) => Some(graph.clone()),
            (None, None) => None,
        };
        Ok(Self {
            positions: canonical_positions(
                self.positions
                    .iter()
                    .chain(&other.positions)
                    .cloned()
                    .collect(),
            ),
            sequence_graph,
        })
    }

    fn require_graph(&self) -> PyResult<(GenGraph, &Rc<PySequenceGraph>)> {
        let sequence_graph = self.sequence_graph.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "superposition has no sequence graph to step through; attach one with sp.on(sg)",
            )
        })?;
        let context = sequence_graph.require_context("SuperPosition")?;
        Ok((current_graph(context, &sequence_graph.id)?, sequence_graph))
    }

    pub(crate) fn stepped(&self, delta: i64) -> PyResult<Self> {
        let (graph, sequence_graph) = self.require_graph()?;
        let mut positions = self.positions.clone();
        for _ in 0..delta.unsigned_abs() {
            // Merge after each step so a series of bubbles does not multiply the work
            // by the number of routes through earlier bubbles.
            let mut reached = Vec::new();
            for position in &positions {
                reached.extend(step(&graph, &position.position, delta > 0)?);
            }
            positions = canonical(reached)
                .into_iter()
                .map(|position| PyPosition::located(&graph, position))
                .collect::<PyResult<_>>()?;
        }
        Ok(Self::attached(positions, Rc::clone(sequence_graph)))
    }

    /// Walking a single position and stepping inside span boundaries both
    /// return a plain position when all selected routes meet at one base.
    pub(crate) fn into_endpoint(self, python: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.positions.as_slice() {
            [position] => Py::new(python, position.clone()).map(Py::into_any),
            _ => Py::new(python, self).map(Py::into_any),
        }
    }

    /// A member taken out of a superposition must still resolve and walk its own graph.
    pub(crate) fn attached(
        mut positions: Vec<PyPosition>,
        sequence_graph: Rc<PySequenceGraph>,
    ) -> Self {
        for position in &mut positions {
            position.sequence_graph = Some(Rc::clone(&sequence_graph));
        }
        Self {
            positions,
            sequence_graph: Some(sequence_graph),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySuperPosition {
    /// Combine positions into one superposition, the same as ``a | b``.
    #[new]
    #[pyo3(signature = (*positions))]
    fn new(positions: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let positions = positions
            .iter()
            .map(|position| {
                position
                    .extract::<PyRef<PyPosition>>()
                    .map(|position| position.clone())
                    .map_err(|_| PyTypeError::new_err("SuperPosition() takes Position objects"))
            })
            .collect::<PyResult<Vec<_>>>()?;
        if positions.is_empty() {
            return Err(PyValueError::new_err(
                "SuperPosition() needs at least one Position",
            ));
        }
        Ok(Self {
            sequence_graph: Self::shared_graph(&positions),
            positions: canonical_positions(positions),
        })
    }

    /// Every `Position` this superposition covers.
    #[getter]
    fn positions(&self) -> Vec<PyPosition> {
        self.positions.clone()
    }

    /// The sequence graph this superposition steps through, or ``None`` if it is not attached to
    /// one.
    #[getter(graph)]
    fn py_graph(&self) -> Option<PySequenceGraph> {
        self.sequence_graph.as_deref().cloned()
    }

    /// This superposition, attached to another sequence graph that holds the same bases.
    ///
    /// Parameters
    /// ----------
    /// graph : SequenceGraph
    ///     The sequence graph to attach to.
    ///
    /// Returns
    /// -------
    /// SuperPosition
    ///     The attached superposition.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``graph`` does not hold one of its positions.
    #[pyo3(signature = (graph))]
    fn on(&self, graph: PyRef<'_, PySequenceGraph>) -> PyResult<Self> {
        let sequence_graph = graph;
        let context = sequence_graph.require_context("SuperPosition.on")?;
        let graph = current_graph(context, &sequence_graph.id)?;
        let positions = self
            .positions
            .iter()
            .map(|position| position.project_onto(&graph, &sequence_graph))
            .collect::<PyResult<_>>()?;
        Ok(Self::attached(positions, Rc::new(sequence_graph.clone())))
    }

    /// A superposition covering the positions of both, given another `SuperPosition` or a
    /// `Position`.
    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.union(&Self::from_operand(other)?)
    }

    /// The positions ``delta`` bases further along the strand, or back for a negative ``delta``.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the superposition is not attached to a sequence graph.
    /// IndexError
    ///     If any route leaves the sequence graph.
    fn __add__(&self, delta: i64) -> PyResult<Self> {
        self.stepped(delta)
    }

    /// The positions ``delta`` bases back along the strand; the same as ``superposition + -delta``.
    fn __sub__(&self, delta: i64) -> PyResult<Self> {
        self.stepped(-delta)
    }

    /// Number of distinct positions held together at this step.
    fn __len__(&self) -> usize {
        self.positions.len()
    }

    /// Whether this superposition covers a `Position`, or every position of another
    /// `SuperPosition`.
    fn __contains__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let covered = positions_of(other)?;
        Ok(covered
            .iter()
            .all(|position| self.positions.iter().any(|own| own.position == *position)))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<PySuperPosition>>()
            .is_ok_and(|other| {
                self.positions
                    .iter()
                    .map(|position| position.position)
                    .eq(other.positions.iter().map(|position| position.position))
            })
    }

    fn __hash__(&self) -> isize {
        self.positions
            .iter()
            .fold(0, |hash, position| position_hash(hash, &position.position))
    }

    fn __repr__(&self) -> String {
        format!(
            "SuperPosition([{}])",
            self.positions
                .iter()
                .map(|position| position.__str__())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, rc::Rc};

    use r#gen::test_helpers::{TestContext, create_bg, setup_gen_on_disk};
    use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
    use gen_models::{
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        db::DbContext,
        edge::Edge,
        node::Node,
        path::Path,
        sequence::Sequence,
    };
    use pyo3::Python;

    use super::{Position, PyPosition, PySuperPosition, current_graph};
    use crate::python_api::block_group::PySequenceGraph;

    /// `ABCD` forks into `EFGH` and `IJKL`, which rejoin at `MNOP`. The current path reads
    /// `ABCD`, `EFGH`, `MNOP`, leaving `IJKL` as the other branch of the fork.
    fn bubble() -> (TestContext, PySequenceGraph, HashMap<&'static str, HashId>) {
        let context = setup_gen_on_disk();
        let conn = context.graph().conn();
        Collection::create(conn, "test").expect("should create collection");
        let block_group = create_bg(conn, "test", "test", "chr1");
        let mut nodes = HashMap::new();
        for name in ["ABCD", "EFGH", "IJKL", "MNOP"] {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence(name)
                .save(conn)
                .expect("should save sequence");
            let node_id = Node::create(conn, &sequence.hash, &HashId::convert_str(name))
                .expect("should create node");
            nodes.insert(name, node_id);
        }
        let edges = [
            (PATH_START_NODE_ID, 0, nodes["ABCD"], 0),
            (nodes["ABCD"], 4, nodes["EFGH"], 0),
            (nodes["ABCD"], 4, nodes["IJKL"], 1),
            (nodes["EFGH"], 4, nodes["MNOP"], 0),
            (nodes["IJKL"], 4, nodes["MNOP"], 1),
            (nodes["MNOP"], 4, PATH_END_NODE_ID, 0),
        ];
        let mut path_edge_ids = vec![];
        let mut rows = vec![];
        for (index, (source, source_coordinate, target, chromosome_index)) in
            edges.into_iter().enumerate()
        {
            let edge = Edge::create(
                conn,
                source,
                source_coordinate,
                Strand::Forward,
                target,
                0,
                Strand::Forward,
            )
            .expect("should create edge");
            // The path follows the first branch of the fork (chromosome index 0): ABCD, EFGH, MNOP.
            // Indices 2 and 4 are the IJKL branch, which the current path skips.
            if index != 2 && index != 4 {
                path_edge_ids.push(edge.id);
            }
            rows.push(BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: edge.id,
                chromosome_index,
                phased: 0,
            });
        }
        BlockGroupEdge::bulk_create(conn, &rows);
        Path::create(conn, "chr1", &block_group.id, &path_edge_ids)
            .expect("should create current path");
        let sequence_graph = PySequenceGraph {
            id: block_group.id,
            collection_name: "test".to_string(),
            sample_name: "test".to_string(),
            name: "chr1".to_string(),
            context: Some(context.db_context().clone()),
        };
        (context, sequence_graph, nodes)
    }

    /// The last position of node `node`, attached to `sequence_graph`.
    fn last_position(
        context: &DbContext,
        sequence_graph: &PySequenceGraph,
        nodes: &HashMap<&'static str, HashId>,
        node: &str,
        coordinate: i64,
    ) -> PyPosition {
        let graph = current_graph(context, &sequence_graph.id).expect("should read current graph");
        let mut position = PyPosition::located(
            &graph,
            Position {
                node_id: nodes[node],
                coordinate,
                strand: Strand::Forward,
            },
        )
        .expect("should locate position");
        position.sequence_graph = Some(Rc::new(sequence_graph.clone()));
        position
    }

    #[test]
    fn test_position_add_without_fork_stays_a_position() {
        Python::initialize();
        let (context, sequence_graph, nodes) = bubble();
        let position = last_position(&context, &sequence_graph, &nodes, "ABCD", 0);

        Python::attach(|python| {
            let stepped = position
                .__add__(python, 1)
                .expect("should step within a node");
            let stepped = stepped
                .extract::<PyPosition>(python)
                .expect("should return a Position when a step stays on a single point");
            assert_eq!(stepped.position.coordinate, 1);
            assert_eq!(
                stepped
                    .sequence_graph
                    .as_ref()
                    .expect("should carry the sequence graph")
                    .id,
                sequence_graph.id
            );

            let back = stepped
                .__sub__(python, 1)
                .expect("should step back within a node")
                .extract::<PyPosition>(python)
                .expect("should stay a Position when stepping back");
            assert_eq!(back.position, position.position);
        });
    }

    #[test]
    fn test_position_add_at_fork_becomes_a_superposition() {
        Python::initialize();
        let (context, sequence_graph, nodes) = bubble();
        // The last position of ABCD steps into the first position of both EFGH and IJKL.
        let position = last_position(&context, &sequence_graph, &nodes, "ABCD", 3);

        Python::attach(|python| {
            let stepped = position
                .__add__(python, 1)
                .expect("should step to the fork");
            let superposition = stepped
                .extract::<PySuperPosition>(python)
                .expect("should return a SuperPosition when a step lands at a fork");
            let mut node_ids: Vec<HashId> = superposition
                .positions
                .iter()
                .map(|position| position.position.node_id)
                .collect();
            node_ids.sort();
            let mut expected = vec![nodes["EFGH"], nodes["IJKL"]];
            expected.sort();
            assert_eq!(node_ids, expected);
        });
    }

    #[test]
    fn test_position_add_without_sequence_graph_raises_value_error() {
        Python::initialize();
        let (context, sequence_graph, nodes) = bubble();
        let mut position = last_position(&context, &sequence_graph, &nodes, "ABCD", 0);
        position.sequence_graph = None;

        Python::attach(|python| {
            let error = position
                .__add__(python, 1)
                .expect_err("stepping an unattached position should fail");
            assert!(
                error.to_string().contains("attach one with pos.on(sg)"),
                "unexpected error message: {error}"
            );
        });
    }

    #[test]
    fn test_position_add_past_terminal_raises_index_error() {
        Python::initialize();
        let (context, sequence_graph, nodes) = bubble();
        let position = last_position(&context, &sequence_graph, &nodes, "MNOP", 3);

        Python::attach(|python| {
            let error = position
                .__add__(python, 2)
                .expect_err("stepping past the end of the graph should fail");
            assert!(
                error.is_instance_of::<pyo3::exceptions::PyIndexError>(python),
                "expected an IndexError, got: {error}"
            );
        });
    }
}
