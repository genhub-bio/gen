use gen_models::{
    block_group::BlockGroup,
    db::DbContext,
    operations::{OperationInfo, OperationSummary},
    sample::{NewSample, Sample, SampleError},
    sample_lineage::SampleLineage,
};
use pyo3::{
    exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::python_api::{
    block_group::PySequenceGraph,
    jupyter_widget::{
        PlotOptions, PyGraphController, Renderer, WidgetOptions, build_widget, display_widget,
    },
    repository::run_context_operation_write,
    utils::{block_group_err_to_pyerr, listed},
};

mod metadata;

/// A named group of sequence graphs, usually one biological sample, strain or design.
///
/// The records of a multi-record FASTA file, such as the chromosomes of a genome, become the
/// sequence graphs of one sample. Get a sample from an import such as `Repository.import_fasta`,
/// with `Repository.get_sample` or `Repository.new_sample`, or from `SequenceGraph.sample`.
///
/// A sample is a live view of the graphs sharing its name and collection. Indexing,
/// membership tests and ``len(sample)`` see the latest changes. Each iteration uses the
/// graphs present when it began. Use ``"chrI" in sample`` to test for a name and
/// ``sample["chrI"]`` to retrieve a unique match.
///
/// Examples
/// --------
/// >>> sample = repo.import_fasta("genome.fa", sample="S288C")
/// >>> len(sample)
/// 16
/// >>> first = sample[0]
/// >>> chromosome = sample["chrI"]
/// >>> names = [graph.name for graph in sample]
#[gen_stub_pyclass]
#[pyclass(name = "Sample", unsendable, from_py_object)]
#[derive(Clone)]
pub struct PySample {
    /// Collection this sample belongs to.
    #[pyo3(get, name = "collection")]
    pub collection_name: String,
    /// Name of the sample.
    #[pyo3(get, name = "name")]
    pub sample_name: String,
    pub(crate) context: DbContext,
}

impl PySample {
    pub fn new(collection_name: String, sample_name: String, context: DbContext) -> Self {
        PySample {
            collection_name,
            sample_name,
            context,
        }
    }

    fn load_sequence_graphs(&self) -> Vec<PySequenceGraph> {
        Sample::get_block_groups(
            self.context.graph().conn(),
            &self.collection_name,
            &self.sample_name,
            None,
        )
        .into_iter()
        .map(|block_group| PySequenceGraph {
            id: block_group.id,
            collection_name: block_group.collection_name,
            sample_name: block_group.sample_name,
            name: block_group.name,
            context: Some(self.context.clone()),
        })
        .collect()
    }

    /// The only graph called `name`. Graphs derived from different parents can share a name.
    fn graph_named(
        &self,
        sequence_graphs: Vec<PySequenceGraph>,
        name: &str,
    ) -> PyResult<PySequenceGraph> {
        let mut matches = sequence_graphs.iter().filter(|graph| graph.name == name);
        match (matches.next(), matches.next()) {
            (Some(graph), None) => Ok(graph.clone()),
            (Some(_), Some(_)) => Err(PyKeyError::new_err(format!(
                "sample '{}' has several sequence graphs named '{name}'; list them with \
                 get_sequence_graphs(name=, sample=) or index by position",
                self.sample_name
            ))),
            (None, _) if sequence_graphs.is_empty() => Err(PyKeyError::new_err(format!(
                "sample '{}' has no sequence graphs",
                self.sample_name
            ))),
            (None, _) => Err(PyKeyError::new_err(format!(
                "sample '{}' has no sequence graph named '{name}'; its graphs are: {}",
                self.sample_name,
                listed(
                    sequence_graphs
                        .iter()
                        .map(|graph| format!("'{}'", graph.name))
                )
            ))),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySample {
    /// The sequence graphs of this sample, as a list.
    #[getter]
    fn sequence_graphs(&self) -> Vec<PySequenceGraph> {
        self.load_sequence_graphs()
    }

    /// Number of graphs currently in this sample and collection.
    fn __len__(&self) -> usize {
        self.load_sequence_graphs().len()
    }

    /// One sequence graph, by position or by name.
    ///
    /// Negative indices count from the end. Raises ``IndexError`` for an index out of
    /// range and ``KeyError`` for a missing or ambiguous name. To inspect all matches,
    /// use ``repo.get_sequence_graphs(name="chrI", sample=sample)``.
    fn __getitem__(
        &self,
        #[gen_stub(override_type(type_repr = "int | str", imports = ()))] key: &Bound<'_, PyAny>,
    ) -> PyResult<PySequenceGraph> {
        let sequence_graphs = self.load_sequence_graphs();
        if let Ok(name) = key.extract::<String>() {
            return self.graph_named(sequence_graphs, &name);
        }
        let index = key.extract::<isize>().map_err(|_| {
            PyTypeError::new_err("a Sample is indexed by a position or a sequence graph name")
        })?;
        let len = sequence_graphs.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if i < 0 || i >= len {
            return Err(PyIndexError::new_err("Sample index out of range"));
        }
        Ok(sequence_graphs[i as usize].clone())
    }

    /// Whether the sample holds a sequence graph, given as a `SequenceGraph` or by name.
    fn __contains__(&self, item: &Bound<'_, PyAny>) -> bool {
        let sequence_graphs = self.load_sequence_graphs();
        if let Ok(name) = item.extract::<String>() {
            return sequence_graphs.iter().any(|graph| graph.name == name);
        }
        item.extract::<PyRef<PySequenceGraph>>().is_ok_and(|item| {
            sequence_graphs.iter().any(|graph| {
                graph.id == item.id
                    && graph.collection_name == item.collection_name
                    && graph.sample_name == item.sample_name
                    && graph.name == item.name
            })
        })
    }

    /// Iterate over the graphs present at the start of this iteration.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PySampleIter>> {
        let sequence_graphs = slf.load_sequence_graphs();
        Py::new(
            slf.py(),
            PySampleIter {
                block_groups: sequence_graphs,
                index: 0,
            },
        )
    }

    /// Draw this sample as an interactive widget, as text or as a PNG image.
    ///
    /// The text and interactive widgets open on the first graph. Use ``next_page()``
    /// and ``prev_page()`` to switch graphs, and the scroll methods to move within
    /// one graph. Call ``save_png(path)`` on the desired page.
    ///
    /// An image shows only the first graph. Use ``sample["chrI"].plot(renderer="image")``
    /// for a specific graph. Only `SequenceGraph.plot` accepts ``detail``.
    ///
    /// Parameters
    /// ----------
    /// rows : int, optional
    ///     Height of the view in text rows. Text defaults to 24. The widget follows the shape of
    ///     the page unless this is set. An image is cropped to its content, so this only limits how
    ///     much of the graph fits, by default 400 rows.
    /// cols : int, optional
    ///     Width of the view in text columns. Text defaults to 60, and an image to a canvas of 400
    ///     before cropping. The widget fills the width of the notebook cell, or ``cols`` if that is
    ///     narrower. To fit more of the graph in the widget, lower ``font_size`` or ``detail``.
    /// colors : callable or dict or list, optional
    ///     Colors for the annotations, as in `SequenceGraph.plot`.
    /// show_history : bool, default False
    ///     Also draw the connections that edits retired, dimmed.
    /// align_path : bool, default True
    ///     Draw the current path as one straight row, with variants branching above and below it.
    /// renderer : {"widget", "text", "image"}, optional
    ///     What to return, as in `SequenceGraph.plot`. Defaults to ``GEN_PLOT_RENDERER``
    ///     when set, otherwise the widget in Jupyter and text elsewhere.
    /// go_to : Position or SuperPosition or Locus or Annotation, optional
    ///     Move the view to this target before drawing.
    /// font_size : float, default 13
    ///     Text size of the interactive widget in pixels, from 8 to 24. Smaller text fits more of
    ///     the graph in the same space. Text and images ignore it.
    ///
    /// Returns
    /// -------
    /// GraphWidget or TextGraphWidget or PngImage
    ///     The drawing made by the ``"widget"``, ``"text"`` or ``"image"`` renderer.
    ///
    /// Raises
    /// ------
    /// RuntimeError
    ///     If ``renderer="widget"`` is used outside a live Jupyter kernel.
    /// ImportError
    ///     If the widget is drawn in Jupyter without the ``jupyter`` extra.
    #[pyo3(signature = (rows=None, cols=None, colors=None, show_history=false, align_path=true, *, renderer=None, go_to=None, font_size=13.0))]
    #[expect(
        clippy::too_many_arguments,
        reason = "keyword arguments of the Python method"
    )]
    fn plot(
        slf: &Bound<'_, PySample>,
        rows: Option<u32>,
        cols: Option<u32>,
        colors: Option<Py<PyAny>>,
        show_history: bool,
        align_path: bool,
        #[gen_stub(override_type(type_repr = "typing.Literal['text', 'image', 'widget'] | None", imports = ("typing")))]
        renderer: Option<&str>,
        #[gen_stub(override_type(type_repr = "Position | SuperPosition | Locus | Annotation | None", imports = ()))]
        go_to: Option<Py<PyAny>>,
        font_size: f32,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let renderer = Renderer::resolve(py, renderer)?;
        let sequence_graphs = slf.borrow().load_sequence_graphs();
        let ctrl = PyGraphController::for_sample(
            &sequence_graphs,
            PlotOptions {
                show_history,
                align_path,
            },
        )?;
        build_widget(
            py,
            ctrl,
            WidgetOptions {
                rows,
                cols,
                colors,
                renderer,
                go_to,
                font_size,
            },
            &sequence_graphs,
        )
    }

    /// IPython display hook — called when a cell ends with a Sample.
    #[gen_stub(skip)]
    fn _ipython_display_(slf: &Bound<'_, PySample>) -> PyResult<()> {
        display_widget(slf.as_any())
    }

    fn __repr__(&self) -> String {
        let sequence_graphs = self.load_sequence_graphs();
        let mut lines = vec![format!(
            "Sample({:?}, collection={:?}, {} sequence graph{}):",
            self.sample_name,
            self.collection_name,
            sequence_graphs.len(),
            if sequence_graphs.len() == 1 { "" } else { "s" }
        )];
        for (i, sequence_graph) in sequence_graphs.iter().enumerate() {
            lines.push(format!("  {}: {}", i, sequence_graph.name));
        }
        lines.join("\n")
    }

    /// Copy this sample, with all of its sequence graphs, into a new sample.
    ///
    /// Edit the copy independently of its parent. The copy stays in this collection
    /// and inherits annotations. It starts with empty sample metadata. To carry over
    /// the parent's metadata, call ``copy.add_metadata(parent.metadata)`` on the result.
    ///
    /// Parameters
    /// ----------
    /// new_name : str
    ///     Name of the new sample, which must not exist yet.
    /// message : str, optional
    ///     Message for the recorded operation.
    ///
    /// Returns
    /// -------
    /// Sample
    ///     The copy.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``new_name`` is empty or already used by any sample in this repository.
    /// RuntimeError
    ///     If this sample has no sequence graphs in this collection.
    ///
    /// Examples
    /// --------
    /// Group the copy and its edits in one `Repository.transaction` so a failed edit
    /// also discards the new sample.
    ///
    /// >>> parent = repo.get_sample("reference")
    /// >>> with repo.transaction("Copy and edit the first chromosome"):
    /// ...     engineered = parent.copy("engineered")
    /// ...     graph = engineered[0]
    /// ...     change = graph.replace((graph[1000], graph[1005]), "GGATCC")
    #[pyo3(signature = (new_name, message=None))]
    fn copy(&self, new_name: String, message: Option<&str>) -> PyResult<PySample> {
        let context = &self.context;
        let sequence_graphs = self.load_sequence_graphs();
        if sequence_graphs.is_empty() {
            return Err(PyRuntimeError::new_err(
                "copy() requires a sample with sequence graphs",
            ));
        }
        if new_name.is_empty() || new_name == self.sample_name {
            return Err(PyValueError::new_err(
                "copy() requires a different, non-empty sample name",
            ));
        }

        run_context_operation_write(
            context,
            |context| {
                let conn = context.graph().conn();
                let created_sample = Sample::create(
                    conn,
                    NewSample {
                        name: &new_name,
                        is_reference: false,
                    },
                )
                .map_err(|error| match error {
                    SampleError::Duplicate(_) => {
                        PyValueError::new_err(format!(
                            "sample '{new_name}' already exists; fetch it with repo.get_sample() or choose another name"
                        ))
                    }
                    other => PyRuntimeError::new_err(format!("cannot copy sample: {other}")),
                })?;
                for sequence_graph in &sequence_graphs {
                    BlockGroup::get_or_create_sample_block_groups(
                        conn,
                        &self.collection_name,
                        &new_name,
                        &sequence_graph.name,
                        vec![self.sample_name.clone()],
                    )
                    .map_err(block_group_err_to_pyerr)?;
                }
                SampleLineage::create(conn, &self.sample_name, &created_sample.name).map_err(
                    |error| PyRuntimeError::new_err(format!("cannot copy sample: {error}")),
                )?;

                let copied_sample = PySample::new(
                    self.collection_name.clone(),
                    new_name.clone(),
                    self.context.clone(),
                );
                let summary = OperationSummary::new(
                    OperationInfo {
                        files: vec![],
                        description: "sample_copy".to_string(),
                    },
                    message.map_or_else(
                        || format!("copied sample '{}' to '{}'", self.sample_name, new_name),
                        str::to_string,
                    ),
                );
                Ok((copied_sample, summary))
            },
            |error| PyRuntimeError::new_err(format!("failed to copy sample: {error}")),
        )
    }
}

/// Iterator over the sequence graphs of a `Sample`, as of when the iteration started.
#[gen_stub_pyclass]
#[pyclass(name = "SampleIterator", unsendable)]
pub struct PySampleIter {
    block_groups: Vec<PySequenceGraph>,
    index: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl PySampleIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<PySequenceGraph> {
        let bg = slf.block_groups.get(slf.index).cloned();
        slf.index += 1;
        bg
    }
}

#[cfg(test)]
mod tests {
    use r#gen::test_helpers::setup_gen_on_disk;
    use gen_core::HashId;
    use gen_models::{
        block_group::{BlockGroup, NewBlockGroup},
        collection::Collection,
        db::GraphConnection,
        sample::{NewSample, Sample},
    };
    use pyo3::{Python, exceptions::PyKeyError, types::PyString};

    use super::PySample;

    fn create_graph(
        conn: &GraphConnection,
        sample_name: &str,
        parent_block_group_id: Option<&HashId>,
    ) -> BlockGroup {
        BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "test",
                sample_name,
                name: "chr1",
                parent_block_group_id,
                ..Default::default()
            },
        )
        .expect("should create sequence graph")
    }

    /// Graphs derived from several parents can share a name within one sample.
    #[test]
    fn test_graph_name_shared_by_two_parents_is_a_key_error() {
        let test_context = setup_gen_on_disk();
        let context = test_context.db_context();
        let conn = context.graph().conn();
        Collection::create(conn, "test").expect("should create collection");
        for name in ["first", "second", "child"] {
            Sample::get_or_create(
                conn,
                NewSample {
                    name,
                    ..Default::default()
                },
            )
            .expect("should create sample");
        }
        for parent in [
            create_graph(conn, "first", None),
            create_graph(conn, "second", None),
        ] {
            create_graph(conn, "child", Some(&parent.id));
        }

        Python::initialize();
        Python::attach(|python| {
            let name = PyString::new(python, "chr1").into_any();
            let sample = |sample_name: &str| {
                PySample::new("test".to_string(), sample_name.to_string(), context.clone())
            };
            assert!(sample("first").__getitem__(&name).is_ok());

            let child = sample("child");
            assert!(child.__contains__(&name));
            let error = child
                .__getitem__(&name)
                .err()
                .expect("should reject an ambiguous name");
            assert!(error.is_instance_of::<PyKeyError>(python));
            assert!(error.to_string().contains("several sequence graphs"));
        });
    }
}
