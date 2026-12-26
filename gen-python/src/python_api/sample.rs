use gen_models::{
    block_group::BlockGroup,
    db::DbContext,
    operations::{OperationInfo, OperationSummary},
    sample::{NewSample, Sample, SampleError},
    sample_lineage::SampleLineage,
};
use pyo3::{
    exceptions::{PyIndexError, PyRuntimeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::python_api::{
    block_group::PySequenceGraph,
    jupyter_widget::{
        PlotOptions, PyGraphController, Renderer, WidgetOptions, build_widget, display_widget,
    },
    repository::run_context_operation_write,
    utils::block_group_err_to_pyerr,
};

mod metadata;

/// A named group of sequence graphs, usually one biological sample, strain or design.
///
/// The records of a multi-record FASTA file, such as the chromosomes of a genome, become the
/// sequence graphs of one sample. Get a sample from an import such as `Repository.import_fasta`,
/// with `Repository.get_sample` or `Repository.sample`, or from `SequenceGraph.sample`.
///
/// A sample acts like a read-only list of its `SequenceGraph` objects: index it, iterate over it
/// and take its ``len()``. It reads the repository each time, so it sees graphs added after it was
/// created, and it can exist before any graph does.
///
/// Examples
/// --------
/// >>> sample = repo.import_fasta("genome.fa", sample="S288C")
/// >>> len(sample)
/// 16
/// >>> chromosome = sample[0]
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
}

#[gen_stub_pymethods]
#[pymethods]
impl PySample {
    /// The sequence graphs of this sample, as a list.
    #[getter]
    fn sequence_graphs(&self) -> Vec<PySequenceGraph> {
        self.load_sequence_graphs()
    }

    fn __len__(&self) -> usize {
        self.load_sequence_graphs().len()
    }

    fn __getitem__(&self, index: isize) -> PyResult<PySequenceGraph> {
        let sequence_graphs = self.load_sequence_graphs();
        let len = sequence_graphs.len() as isize;
        let i = if index < 0 { index + len } else { index };
        if i < 0 || i >= len {
            return Err(PyIndexError::new_err("Sample index out of range"));
        }
        Ok(sequence_graphs[i as usize].clone())
    }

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
    /// The renderers are those of `SequenceGraph.plot`. The widget and the text drawing page
    /// through the sample's sequence graphs with ``next_page()`` and ``prev_page()``. An image
    /// shows the first graph.
    ///
    /// Parameters
    /// ----------
    /// rows : int, optional
    ///     Height of the view in text rows. Defaults to 24 for an image and 12 otherwise.
    /// cols : int, optional
    ///     Width of the view in text columns. Defaults to 400 for an image and 60
    ///     otherwise.
    /// colors : callable or dict or list, optional
    ///     Colors for the annotations, as in `SequenceGraph.plot`.
    /// show_history : bool, default False
    ///     Also draw the connections that edits retired, dimmed.
    /// align_path : bool, default True
    ///     Draw the current path as one straight row, with variants branching above and below it.
    /// renderer : {"widget", "text", "image"}, optional
    ///     What to return, as in `SequenceGraph.plot`. Defaults to the widget in Jupyter and
    ///     to text elsewhere.
    /// go_to : Position or SuperPosition or Locus or Annotation, optional
    ///     Move the view to this target before drawing.
    /// scale : int, default 2
    ///     Image pixels per screen pixel, from 1 to 8.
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
    #[pyo3(signature = (rows=None, cols=None, colors=None, show_history=false, align_path=true, *, renderer=None, go_to=None, scale=2))]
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
        scale: usize,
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
        let ctrl = Py::new(py, ctrl)?;
        build_widget(
            py,
            ctrl,
            WidgetOptions {
                rows,
                cols,
                colors,
                renderer,
                go_to,
                scale,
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
    /// Edit the copy to keep the original as it was, for example to compare an engineered strain
    /// with its parent.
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
    ///     If ``new_name`` is empty or this sample's own name.
    /// RuntimeError
    ///     If this sample has no sequence graphs, or ``new_name`` is taken.
    ///
    /// Examples
    /// --------
    /// >>> engineered = repo.get_sample("reference").copy("engineered")
    /// >>> graph = engineered[0]
    /// >>> graph.replace((graph[1000], graph[1005]), "GGATCC")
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
