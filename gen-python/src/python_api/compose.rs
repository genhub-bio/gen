//! Compose walks by substituting live blocks into the same path used by graph[:].

use core::ops::Range;
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    rc::Rc,
};

use r#gen::views::annotation_track::LoadedNodeSlices;
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
use gen_graph::{GenGraph, GraphNode, GraphNodeSlice};
use gen_models::locus::GraphLocus;
use pyo3::{Py, PyResult, Python, exceptions::PyValueError, pymethods};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::{
    allele::{AlleleValue, PyAllele},
    block_group::PySequenceGraph,
    editing::TargetInterval,
    graph_read::{current_graph, forward_edge},
    graph_search::PyGraphLocus,
    position::{Position, blocks_past_routing},
};

struct Change {
    range: Range<usize>,
    introduced: Vec<GraphNodeSlice>,
}

type Boundary = HashMap<(HashId, i64), usize>;

struct Reference {
    graph: GenGraph,
    loaded: LoadedNodeSlices,
    slices: Vec<GraphNodeSlice>,
    source: GraphNode,
    sink: GraphNode,
    before: Boundary,
    after: Boundary,
}

impl Reference {
    fn load(owner: &PySequenceGraph) -> PyResult<Self> {
        let path = owner.current_locus()?;
        let graph = current_graph(owner.require_context("compose")?, &owner.id)?;
        let loaded = LoadedNodeSlices::new(&graph);
        let slices = path.live_slices(&loaded, owner)?;
        if slices.is_empty()
            || slices
                .iter()
                .any(|slice| *slice != GraphNodeSlice::full(slice.block, Strand::Forward))
        {
            return Err(PyValueError::new_err(
                "composition requires a nonempty current path of whole forward blocks",
            ));
        }
        let mut before = Boundary::from([((PATH_END_NODE_ID, 0), slices.len())]);
        let mut after = Boundary::from([((PATH_START_NODE_ID, 0), 0)]);
        for (index, slice) in slices.iter().enumerate() {
            let block = slice.block;
            if before
                .insert((block.node_id, block.sequence_start), index)
                .is_some()
            {
                return Err(PyValueError::new_err(
                    "current path visits a block more than once",
                ));
            }
            after.insert((block.node_id, block.sequence_end), index + 1);
        }
        Ok(Self {
            slices,
            source: PySequenceGraph::sentinel(&graph, PATH_START_NODE_ID)?,
            sink: PySequenceGraph::sentinel(&graph, PATH_END_NODE_ID)?,
            graph,
            loaded,
            before,
            after,
        })
    }

    /// Bypasses beside a variant can add edges to more distant reference
    /// blocks. Keep as much of the current path as possible on both sides.
    fn flanks(&self, slices: &[GraphNodeSlice]) -> PyResult<Range<usize>> {
        let first = slices.first().expect("should have introduced bases");
        let last = slices.last().expect("should have introduced bases");
        let start = blocks_past_routing(&self.graph, first.block, false)?
            .into_iter()
            .filter_map(|block| self.after.get(&(block.node_id, block.sequence_end)))
            .max();
        let end = blocks_past_routing(&self.graph, last.block, true)?
            .into_iter()
            .filter_map(|block| self.before.get(&(block.node_id, block.sequence_start)))
            .min();
        match (start, end) {
            (Some(&start), Some(&end)) if start <= end => Ok(start..end),
            _ => Err(PyValueError::new_err(
                "allele flanks are not on the reference in graph order",
            )),
        }
    }

    /// A deletion has no introduced node, and adjacent deletions can share
    /// a single edge. Use its public inclusive span to identify the skipped bases.
    fn deletion(&self, interval: &TargetInterval) -> PyResult<Range<usize>> {
        let lookup = |boundary: &Boundary, positions: &[Position], offset: i64| {
            let mut hits = positions
                .iter()
                .filter_map(|point| boundary.get(&(point.node_id, point.coordinate + offset)));
            match (hits.next(), hits.next()) {
                (Some(&index), None) => Ok(index),
                (None, _) => Err(PyValueError::new_err(
                    "deletion boundary is not on the reference",
                )),
                _ => Err(PyValueError::new_err(
                    "ambiguous deletion boundary on the reference",
                )),
            }
        };
        let (starts, ends) = if interval.starts[0].strand == Strand::Reverse {
            (&interval.ends, &interval.starts)
        } else {
            (&interval.starts, &interval.ends)
        };
        let start = lookup(&self.before, starts, 0)?;
        let end = lookup(&self.after, ends, 1)?;
        if start >= end {
            return Err(PyValueError::new_err(
                "deletion endpoints are out of order on the reference",
            ));
        }
        Ok(start..end)
    }

    fn project(
        &self,
        python: Python<'_>,
        owner: &PySequenceGraph,
        allele: &AlleleValue,
    ) -> PyResult<Change> {
        match allele {
            AlleleValue::Deleted(span) => Ok(Change {
                range: self.deletion(&TargetInterval::from_tuple(span.bind(python))?)?,
                introduced: Vec::new(),
            }),
            AlleleValue::Introduced(locus) => {
                let locus = locus.borrow(python);
                // Reverse edits must also be read in forward graph order.
                let introduced = if locus.strand() == "-" {
                    locus
                        .reverse_complement()
                        .live_slices(&self.loaded, owner)?
                } else {
                    locus.live_slices(&self.loaded, owner)?
                };
                Ok(Change {
                    range: self.flanks(&introduced)?,
                    introduced,
                })
            }
        }
    }

    fn compose(&self, mut edits: Vec<&Change>) -> PyResult<GraphLocus> {
        // Stable sorting preserves the supplied order among insertions at one site.
        edits.sort_by_key(|edit| (edit.range.start, edit.range.end));
        let mut slices = Vec::with_capacity(self.slices.len());
        let mut cursor = 0;
        for edit in edits {
            if edit.range.start < cursor {
                return Err(PyValueError::new_err(
                    "selected alleles overlap on the reference",
                ));
            }
            slices.extend_from_slice(&self.slices[cursor..edit.range.start]);
            slices.extend_from_slice(&edit.introduced);
            // Adjacent deletions advance the cursor twice but require just one join.
            cursor = edit.range.end;
        }
        slices.extend_from_slice(&self.slices[cursor..]);

        // Check the actual neighbors, including both ends of a complete bypass.
        // A route through any other sequence would silently change the selection.
        let mut previous = self.source;
        let mut visited = HashSet::with_capacity(slices.len());
        for next in slices.iter().map(|slice| slice.block).chain([self.sink]) {
            if !visited.insert(next) {
                return Err(PyValueError::new_err(
                    "selection visits a block more than once",
                ));
            }
            if !forward_edge(&self.graph, previous, next)
                && !blocks_past_routing(&self.graph, previous, true)?.contains(&next)
            {
                return Err(PyValueError::new_err(
                    "selected alleles do not form a walk in the live graph",
                ));
            }
            previous = next;
        }
        Ok(GraphLocus { slices })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequenceGraph {
    /// Follow the graph's current path except at the selected alleles.
    ///
    /// Uses the same current path as ``graph[:]``. It must be nonempty and forward.
    /// Introduced bases use the nearest connected flanks on the current path.
    /// Deletions use their inclusive span. Repeated blocks, overlapping intervals
    /// and disconnected selections raise ``ValueError``.
    /// Adjacent deletions may share a bypass. A complete bypass returns an empty locus.
    fn compose(&self, python: Python<'_>, alleles: Vec<Py<PyAllele>>) -> PyResult<PyGraphLocus> {
        let mut loci = self.compose_many(python, vec![alleles])?;
        Ok(loci.pop().expect("should have one locus for one selection"))
    }

    /// Return one locus per selection, projecting the current path once.
    ///
    /// Each selection follows the rules of ``compose``. An empty selection returns
    /// the current path. Supply insertions at the same site in forward graph order.
    /// Other edits can be given in any order.
    ///
    /// Examples
    /// --------
    /// >>> reference = graph[:]
    /// >>> a = graph.add_bypass(reference[1])
    /// >>> b = graph.add_bypass(reference[2])
    /// >>> current, first, both = graph.compose_many([[], [a], [a, b]])
    fn compose_many(
        &self,
        python: Python<'_>,
        combinations: Vec<Vec<Py<PyAllele>>>,
    ) -> PyResult<Vec<PyGraphLocus>> {
        let reference = Reference::load(self)?;
        let graph = Rc::new(self.clone());
        // The batch owns all handles while their addresses identify repeated alleles.
        let mut changes = HashMap::new();
        for allele in combinations.iter().flatten() {
            if let Entry::Vacant(entry) = changes.entry(allele.as_ptr()) {
                entry.insert(reference.project(python, self, &allele.borrow(python).value)?);
            }
        }
        combinations
            .iter()
            .map(|selection| {
                let edits = selection
                    .iter()
                    .map(|allele| &changes[&allele.as_ptr()])
                    .collect();
                let locus = reference.compose(edits)?;
                Ok(PyGraphLocus::with_context(locus, self.context.clone())
                    .attached_to(Some(Rc::clone(&graph))))
            })
            .collect()
    }
}
