//! Import a forward alignment while keeping each row's exact route.
//! The column-wise graph construction algorithm is inspired by
//! https://github.com/fawaz-dabbaghieh/msa_to_gfa
//! (MIT, see python/gen/msa_to_gfa.LICENSE).

use core::fmt::Display;
use std::collections::{HashMap, hash_map::Entry};

use gen_core::{HashId, NO_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
use gen_graph::{GraphNode, GraphNodeSlice};
use gen_models::{
    block_group::{BlockGroup, NewBlockGroup},
    block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
    collection::Collection,
    db::GraphConnection,
    edge::Edge,
    locus::GraphLocus,
    node::Node,
    path::Path,
    sample::{NewSample, Sample},
    sequence::Sequence,
};
use petgraph::{Direction::Incoming, graphmap::DiGraphMap};
use pyo3::{
    Bound, PyAny, PyErr, PyResult,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    types::{PyAnyMethods as _, PyString},
};

use super::imports::{is_seq_record, sequence_text};

const START: usize = 0;
const END: usize = 1;

pub(super) struct Alignment {
    sequences: Vec<String>,
    routes: Vec<Vec<usize>>,
}

pub(super) fn import_error(error: impl Display) -> PyErr {
    PyRuntimeError::new_err(format!("Cannot import alignment: {error}"))
}

impl Alignment {
    pub fn read(alignment: &Bound<'_, PyAny>) -> PyResult<Self> {
        if alignment.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "Expected an alignment or an iterable of gapped rows",
            ));
        }
        // Biopython can display reverse-oriented rows as ordinary text.
        if alignment.hasattr("coordinates")? {
            for (index, row) in alignment.getattr("coordinates")?.try_iter()?.enumerate() {
                let coordinates = row?.extract::<Vec<i64>>()?;
                if !coordinates.is_sorted() {
                    return Err(PyValueError::new_err(format!(
                        "Alignment row at index {index} must be forward-oriented"
                    )));
                }
            }
        }
        // Alignment yields gapped strings (its .sequences omit gaps), while
        // MultipleSeqAlignment keeps the gaps in each SeqRecord's .seq.
        let mut rows = Vec::<String>::new();
        for (index, row) in alignment.try_iter()?.enumerate() {
            let row = row?;
            let row = if row.is_instance_of::<PyString>() {
                row.extract::<String>()?
            } else if is_seq_record(&row)? {
                sequence_text(&row.getattr("seq")?)?
            } else {
                return Err(PyTypeError::new_err(format!(
                    "Alignment row at index {index} must be a string or SeqRecord"
                )));
            };
            if !row
                .bytes()
                .all(|residue| residue.is_ascii_alphabetic() || matches!(residue, b'*' | b'-'))
            {
                return Err(PyValueError::new_err(format!(
                    "Invalid alignment row at index {index}"
                )));
            }
            if row.bytes().all(|residue| residue == b'-') {
                return Err(PyValueError::new_err(format!(
                    "Alignment row at index {index} has no residues"
                )));
            }
            if rows.first().is_some_and(|first| first.len() != row.len()) {
                return Err(PyValueError::new_err(format!(
                    "Alignment row at index {index} has a different width"
                )));
            }
            rows.push(row);
        }
        if rows.is_empty() {
            return Err(PyValueError::new_err("Alignment has no rows"));
        }
        Ok(Self::compact(&rows))
    }

    fn compact(rows: &[String]) -> Self {
        let mut links = DiGraphMap::new();
        let mut routes = vec![vec![START]; rows.len()];
        let mut residues = vec![0, 0];
        for column in 0..rows[0].len() {
            let mut seen = HashMap::new();
            for (row, route) in rows.iter().zip(&mut routes) {
                let residue = row.as_bytes()[column];
                if residue == b'-' {
                    continue;
                }
                let node = *seen.entry(residue).or_insert_with(|| {
                    residues.push(residue);
                    residues.len() - 1
                });
                links.add_edge(*route.last().expect("should have a start"), node, ());
                route.push(node);
            }
        }
        for route in &mut routes {
            links.add_edge(*route.last().expect("should have a residue"), END, ());
            route.push(END);
        }

        // Column order is topological. A sole predecessor can absorb this
        // residue only if no row leaves it by another link, including END.
        let mut sequences = vec![String::new(), String::new()];
        let mut remap = vec![START, END];
        for (node, residue) in residues.into_iter().enumerate().skip(2) {
            let mut incoming = links.neighbors_directed(node, Incoming);
            let previous = incoming.next().expect("should have a preceding link");
            let run = if previous != START
                && incoming.next().is_none()
                && links.neighbors(previous).nth(1).is_none()
            {
                remap[previous]
            } else {
                sequences.push(String::new());
                sequences.len() - 1
            };
            sequences[run].push(char::from(residue));
            remap.push(run);
        }
        for route in &mut routes {
            for node in route.iter_mut() {
                *node = remap[*node];
            }
            route.dedup();
        }
        Self { sequences, routes }
    }

    #[tracing::instrument(skip_all)]
    pub fn save(
        self,
        conn: &GraphConnection,
        collection: &str,
        sample: &str,
        name: &str,
        sequence_type: &str,
    ) -> PyResult<(BlockGroup, Vec<GraphLocus>)> {
        if Sample::get_block_groups(conn, collection, sample, None)
            .iter()
            .any(|graph| graph.name == name)
        {
            return Err(import_error(format!(
                "graph '{name}' already exists in sample '{sample}'"
            )));
        }
        Collection::get_or_create(conn, collection).map_err(import_error)?;
        Sample::get_or_create(
            conn,
            NewSample {
                name: sample,
                is_reference: false,
            },
        )
        .map_err(import_error)?;
        let graph = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: collection,
                sample_name: sample,
                name,
                ..Default::default()
            },
        )
        .map_err(import_error)?;

        let mut nodes = Vec::with_capacity(self.sequences.len());
        for (index, text) in self.sequences.iter().enumerate() {
            let node_id = match index {
                START => PATH_START_NODE_ID,
                END => PATH_END_NODE_ID,
                _ => {
                    let sequence = Sequence::new()
                        .sequence_type(sequence_type)
                        .sequence(text)
                        .save(conn)
                        .map_err(import_error)?;
                    // Equal strings from different columns must remain distinct.
                    let identity = HashId::convert_str(&format!(
                        "alignment:{}:{index}:{}",
                        graph.id, sequence.hash
                    ));
                    Node::create(conn, &sequence.hash, &identity).map_err(import_error)?
                }
            };
            nodes.push(GraphNode {
                node_id,
                sequence_start: 0,
                sequence_end: text.len() as i64,
            });
        }

        let mut edges = HashMap::new();
        let mut loci = Vec::with_capacity(self.routes.len());
        for route in &self.routes {
            for pair in route.windows(2) {
                if let Entry::Vacant(entry) = edges.entry((pair[0], pair[1])) {
                    let source = nodes[pair[0]];
                    let target = nodes[pair[1]];
                    let edge = Edge::create(
                        conn,
                        source.node_id,
                        source.sequence_end,
                        Strand::Forward,
                        target.node_id,
                        0,
                        Strand::Forward,
                    )
                    .map_err(import_error)?;
                    entry.insert(edge.id);
                }
            }
            let slices = route[1..route.len() - 1]
                .iter()
                .map(|&index| GraphNodeSlice::full(nodes[index], Strand::Forward))
                .collect();
            loci.push(GraphLocus { slices });
        }
        let memberships = edges
            .values()
            .map(|&edge_id| BlockGroupEdgeData {
                block_group_id: graph.id,
                edge_id,
                chromosome_index: NO_CHROMOSOME_INDEX,
                phased: 0,
            })
            .collect::<Vec<_>>();
        BlockGroupEdge::bulk_create(conn, &memberships);
        let reference = self.routes[0]
            .windows(2)
            .map(|pair| edges[&(pair[0], pair[1])])
            .collect::<Vec<_>>();
        Path::create(conn, name, &graph.id, &reference).map_err(import_error)?;
        Ok((graph, loci))
    }
}
