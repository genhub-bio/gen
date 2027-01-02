use std::{fs, rc::Rc};

use r#gen::graphs::graph_search::{GenGraphMatcher, SeedIndex, SequenceKind};
use gen_models::block_group::BlockGroup;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use pyo3_stub_gen::derive::gen_stub_pymethods;

use super::PyRepository;
use crate::python_api::{
    block_group::{PySequenceGraph, parse_sequence_kind},
    graph_search::PyGraphLocus,
    utils::block_group_err_to_pyerr,
};

#[gen_stub_pymethods]
#[pymethods]
impl PyRepository {
    /// Build a search index for every sequence graph in the repository.
    ///
    /// Each index stores k-mers, including those that span node junctions, and is saved under
    /// ``.gen/search_index``. `search` and `SequenceGraph.search` load it automatically, which
    /// speeds up repeated searches of large graphs. `SequenceGraph.build_index` indexes a single
    /// graph.
    ///
    /// Parameters
    /// ----------
    /// sequence_kind : {"dna", "ssdna", "exact", "protein"}, default "dna"
    ///     How sequences are read, as in `SequenceGraph.search`. Searches only use an index built
    ///     with the same kind.
    /// k : int, default 16
    ///     Length of the indexed k-mers.
    #[pyo3(signature = (sequence_kind="dna", k=16))]
    pub fn build_index(&self, sequence_kind: &str, k: usize) -> PyResult<()> {
        let kind = parse_sequence_kind(sequence_kind)?;
        let normalized = kind != SequenceKind::Exact;
        let conn = self.context.graph().conn();
        let index_dir = self
            .context
            .workspace()
            .ensure_gen_dir()
            .join("search_index");
        fs::create_dir_all(&index_dir)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create index dir: {e}")))?;

        let bgs: Vec<_> = BlockGroup::select(conn)
            .load()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
            .into_iter()
            .map(|bg| self.to_py_block_group(bg))
            .collect();

        for bg in bgs {
            let graph = BlockGroup::get_graph(conn, self.context.workspace(), &bg.id, None)
                .map_err(block_group_err_to_pyerr)?;
            let matcher = GenGraphMatcher::new_with_sequence_kind(
                conn,
                self.context.workspace(),
                graph,
                kind,
            );
            let index = SeedIndex::build(&matcher, k, normalized);
            let path = index_dir.join(format!("{}.bin", bg.id));
            let bytes = index
                .to_bytes_with_header()
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to serialize index: {e}")))?;
            fs::write(&path, bytes)
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to write index: {e}")))?;
        }
        Ok(())
    }

    /// Find a sequence in several sequence graphs at once.
    ///
    /// Parameters
    /// ----------
    /// query : str
    ///     The sequence to find.
    /// sgs : list of SequenceGraph, optional
    ///     Pass a nonempty list to restrict the search. Both ``None`` and ``[]`` search
    ///     every graph in the repository.
    /// sequence_kind : {"dna", "ssdna", "exact", "protein"}, default "dna"
    ///     How to read the query, as in `SequenceGraph.search`.
    ///
    /// Returns
    /// -------
    /// list of tuple
    ///     One ``(graph, hits)`` pair for each sequence graph with at least one hit: the
    ///     `SequenceGraph` and a list of its `Locus` hits.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``sequence_kind`` is not one of the values above.
    ///
    /// Examples
    /// --------
    /// >>> for graph, hits in repo.search("GGTCTC"):
    /// ...     print(graph.name, len(hits))
    #[pyo3(signature = (query, sgs=None, sequence_kind="dna"))]
    pub fn search(
        &self,
        query: &str,
        sgs: Option<Vec<PySequenceGraph>>,
        sequence_kind: &str,
    ) -> PyResult<Vec<(PySequenceGraph, Vec<PyGraphLocus>)>> {
        let kind = parse_sequence_kind(sequence_kind)?;
        let conn = self.context.graph().conn();

        let sequence_graphs: Vec<_> = match sgs {
            Some(sequence_graphs) if !sequence_graphs.is_empty() => sequence_graphs,
            _ => BlockGroup::select(conn)
                .load()
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?
                .into_iter()
                .map(|bg| self.to_py_block_group(bg))
                .collect(),
        };

        let query_bytes = query.as_bytes();
        let mut results = Vec::new();
        for sequence_graph in sequence_graphs {
            let graph =
                BlockGroup::get_graph(conn, self.context.workspace(), &sequence_graph.id, None)
                    .map_err(block_group_err_to_pyerr)?;
            let matcher = GenGraphMatcher::new_with_sequence_kind(
                conn,
                self.context.workspace(),
                graph,
                kind,
            );

            let index_path = self.context.workspace().find_gen_dir().map(|d| {
                d.join("search_index")
                    .join(format!("{}.bin", sequence_graph.id))
            });
            let index = index_path
                .and_then(|p| fs::read(p).ok())
                .and_then(|bytes| SeedIndex::from_bytes_with_header(&bytes, 16).ok())
                .filter(|index| index.is_valid_for(&matcher));

            let matches = match index {
                Some(idx) => matcher
                    .find_all_with_seed_index(&idx, query_bytes)
                    .unwrap_or_else(|_| matcher.find_all(query_bytes)),
                None => matcher.find_all(query_bytes),
            };

            if !matches.is_empty() {
                let shared_graph = Rc::new(sequence_graph.clone());
                let loci = matches
                    .into_iter()
                    .map(|locus| {
                        PyGraphLocus::from_search_hit(locus, self.context.clone())
                            .attached_to(Some(Rc::clone(&shared_graph)))
                    })
                    .collect();
                results.push((sequence_graph, loci));
            }
        }

        Ok(results)
    }

    /// Remove search indexes built with `build_index`.
    ///
    /// Parameters
    /// ----------
    /// sgs : list of SequenceGraph, optional
    ///     Pass a nonempty list to remove only those graphs' indexes. Both ``None``
    ///     and ``[]`` remove **all** search indexes in the repository.
    #[pyo3(signature = (sgs=None))]
    pub fn clear_index(&self, sgs: Option<Vec<PySequenceGraph>>) -> PyResult<()> {
        let index_dir = self
            .context
            .workspace()
            .find_gen_dir()
            .ok_or_else(|| PyRuntimeError::new_err("No .gen directory found".to_string()))?
            .join("search_index");

        if !index_dir.exists() {
            return Ok(());
        }

        match sgs {
            Some(sequence_graphs) if !sequence_graphs.is_empty() => {
                for sequence_graph in sequence_graphs {
                    let path = index_dir.join(format!("{}.bin", sequence_graph.id));
                    if path.exists() {
                        fs::remove_file(&path).map_err(|e| {
                            PyRuntimeError::new_err(format!("Failed to delete index: {e}"))
                        })?;
                    }
                }
            }
            _ => {
                for entry in fs::read_dir(&index_dir).map_err(|e| {
                    PyRuntimeError::new_err(format!("Failed to read index dir: {e}"))
                })? {
                    let entry = entry.map_err(|e| {
                        PyRuntimeError::new_err(format!("Failed to read entry: {e}"))
                    })?;
                    let path = entry.path();
                    if path.extension().and_then(|s| s.to_str()) == Some("bin") {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(())
    }
}
