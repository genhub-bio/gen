use pyo3::{
    Bound, Py, PyAny, PyRef, PyResult, Python, pyclass, pymethods,
    types::{PyAnyMethods as _, PyTuple},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use super::graph_search::PyGraphLocus;

/// The result of a sequence insertion, replacement, deletion or alternative edit.
///
/// Insertions and replacements have a ``locus`` covering the introduced bases.
/// Deletions and bypasses have a ``span`` holding the requested inclusive endpoints,
/// even when adjacent deletions share a single stored edge. The other property
/// is ``None``. A single deleted position ``p`` gives ``(p, p)``. Alleles compare
/// and hash by their locus or requested span.
///
/// Pass ``allele.locus`` to `SequenceGraph.add_annotation` for newly introduced bases.
/// A deletion or bypass has no new bases to annotate. Keep alleles from
/// `SequenceGraph.add_variant`, `SequenceGraph.add_insertion` and `SequenceGraph.add_bypass`
/// to select a route with `SequenceGraph.compose`.
///
/// Examples
/// --------
/// >>> variant = graph.add_variant(graph[1], "T")
/// >>> label = graph.add_annotation(variant.locus, "alternative")
/// >>> selected = graph.compose([variant])
#[gen_stub_pyclass]
#[pyclass(name = "Allele", unsendable, frozen, skip_from_py_object)]
pub struct PyAllele {
    pub(super) value: AlleleValue,
}

pub(super) enum AlleleValue {
    Introduced(Py<PyGraphLocus>),
    Deleted(Py<PyTuple>),
}

impl PyAllele {
    pub(crate) fn introduced(python: Python<'_>, locus: PyGraphLocus) -> PyResult<Self> {
        Ok(Self {
            value: AlleleValue::Introduced(Py::new(python, locus)?),
        })
    }

    pub(crate) fn deleted(span: Bound<'_, PyTuple>) -> Self {
        Self {
            value: AlleleValue::Deleted(span.unbind()),
        }
    }

    pub(crate) fn is_introduced(&self) -> bool {
        matches!(self.value, AlleleValue::Introduced(_))
    }

    fn value(&self) -> &Py<PyAny> {
        match &self.value {
            AlleleValue::Introduced(locus) => locus.as_any(),
            AlleleValue::Deleted(span) => span.as_any(),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyAllele {
    /// The introduced bases, or ``None`` for a deletion or bypass.
    #[getter]
    fn locus(&self, python: Python<'_>) -> Option<Py<PyGraphLocus>> {
        match &self.value {
            AlleleValue::Introduced(locus) => Some(locus.clone_ref(python)),
            AlleleValue::Deleted(_) => None,
        }
    }

    /// The requested inclusive deletion or bypass span, or ``None`` for introduced bases.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "tuple[Position | SuperPosition, Position | SuperPosition] | None", imports = ()))]
    fn span(&self, python: Python<'_>) -> Option<Py<PyTuple>> {
        match &self.value {
            AlleleValue::Introduced(_) => None,
            AlleleValue::Deleted(span) => Some(span.clone_ref(python)),
        }
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other_allele) = other.extract::<PyRef<Self>>() else {
            return Ok(false);
        };
        self.value().bind(other.py()).eq(other_allele.value())
    }

    fn __hash__(&self, python: Python<'_>) -> PyResult<isize> {
        self.value().bind(python).hash()
    }

    fn __repr__(&self, python: Python<'_>) -> PyResult<String> {
        let field = match self.value {
            AlleleValue::Introduced(_) => "locus",
            AlleleValue::Deleted(_) => "span",
        };
        Ok(format!(
            "Allele({field}={})",
            self.value().bind(python).repr()?
        ))
    }
}
