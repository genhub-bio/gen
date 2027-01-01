use r#gen::graphs::combinatorial_library::SequencePart;
use gen_core::Strand;
use gen_models::sequence::reverse_complement;
use pyo3::{
    exceptions::{PyIndexError, PyTypeError, PyValueError},
    prelude::*,
    pyclass,
    pyclass::CompareOp,
    types::{PySlice, PyString},
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// A DNA, RNA or protein sequence, with an optional name.
///
/// `SequenceGraph.all_sequences` returns these, and
/// combinatorial libraries are built from named ones with `Repository.import_library`. A `Sequence`
/// behaves like the string of its bases: ``str(sequence)`` gives them, and it compares, sorts,
/// hashes, slices and has a length like that string. Comparisons and hashes use only the bases.
/// Slices keep the strand and drop the name. Pass ``None`` for an unnamed sequence,
/// as in ``gen.Sequence(None, "ACGT")``. Use `Repository.import_sequence` with a
/// string to create a graph you can edit.
///
/// Parameters
/// ----------
/// name : str or None
///     Name of the sequence, such as a part name, or ``None``.
/// sequence : str
///     The bases.
///
/// Examples
/// --------
/// >>> promoter = gen.Sequence("pTet", "TCCCTATCAGTGATAGAGA")
/// >>> len(promoter), promoter[:5]
/// (19, Sequence("TCCCT"))
/// >>> promoter == "TCCCTATCAGTGATAGAGA"
/// True
#[gen_stub_pyclass]
#[pyclass(name = "Sequence", from_py_object)]
#[derive(Clone)]
pub struct PySequence {
    pub name: Option<String>,
    pub sequence: String,
    pub strand: Strand,
}

impl PySequence {
    pub fn unnamed(sequence: String) -> Self {
        Self::new(None, sequence)
    }

    /// The library part this sequence stands for, which needs a name to appear in the graph.
    fn to_part(&self) -> PyResult<SequencePart> {
        let name = self.name.clone().ok_or_else(|| {
            PyValueError::new_err(
                "library parts need a name: build them as Sequence(name, sequence)",
            )
        })?;
        Ok(SequencePart {
            name,
            sequence: self.sequence.clone(),
            sequence_length: self.sequence.len() as i64,
        })
    }
}

/// The columns of a combinatorial library, as the library builders take them.
pub fn library_parts(columns: &[Vec<PySequence>]) -> PyResult<Vec<Vec<SequencePart>>> {
    columns
        .iter()
        .map(|column| column.iter().map(PySequence::to_part).collect())
        .collect()
}

#[gen_stub_pymethods]
#[pymethods]
impl PySequence {
    /// A sequence with a name, such as one part of a combinatorial library.
    #[new]
    #[pyo3(signature = (name, sequence))]
    fn new(name: Option<String>, sequence: String) -> Self {
        Self {
            name,
            sequence,
            strand: Strand::Forward,
        }
    }

    /// Name of this sequence, or ``None``.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// The bases of this sequence, as a string.
    #[getter]
    fn sequence(&self) -> &str {
        &self.sequence
    }

    /// Reading direction of the original part, initially ``"+"`` and ``"-"`` after reversal.
    #[getter]
    fn strand(&self) -> String {
        self.strand.to_string()
    }

    /// Return a new sequence with the same name, reverse-complemented DNA and opposite strand.
    ///
    /// Preserves the case of each base and accepts all IUPAC DNA ambiguity codes.
    /// Raises `ValueError` for uracil or any other character outside that alphabet.
    /// Since `Sequence` has no molecule type, text made of DNA codes is always read as DNA.
    ///
    /// Examples
    /// --------
    /// >>> part = gen.Sequence("first", "AaG").reverse_complement()
    /// >>> part.name, part.sequence, part.strand
    /// ('first', 'CtT', '-')
    fn reverse_complement(&self) -> PyResult<PySequence> {
        let bases = self.sequence.as_bytes();
        if !bases
            .iter()
            .all(|base| b"ACGTRYSWKMBDHVN".contains(&base.to_ascii_uppercase()))
        {
            return Err(PyValueError::new_err(
                "reverse_complement requires IUPAC DNA bases (ACGTRYSWKMBDHVN)",
            ));
        }
        // The helper normalizes to uppercase. Keep case here so reversing twice
        // restores the exact Python sequence.
        let mut sequence = reverse_complement(bases);
        for (base, original) in sequence.iter_mut().zip(bases.iter().rev()) {
            if original.is_ascii_lowercase() {
                base.make_ascii_lowercase();
            }
        }
        Ok(Self {
            name: self.name.clone(),
            sequence: String::from_utf8(sequence).expect("should contain only IUPAC DNA bases"),
            strand: self.strand.complement(),
        })
    }

    fn __str__(&self) -> &str {
        &self.sequence
    }

    fn __repr__(&self) -> String {
        match &self.name {
            Some(name) => format!("Sequence({name:?}, {:?})", self.sequence),
            None => format!("Sequence({:?})", self.sequence),
        }
    }

    /// Number of bases or amino acids in the sequence.
    fn __len__(&self) -> usize {
        self.sequence.len()
    }

    fn __hash__(&self, python: Python<'_>) -> PyResult<isize> {
        // Hash like the equal string so a Sequence and its str are one dict key.
        PyString::new(python, &self.sequence).hash()
    }

    /// Compare the bases with another `Sequence` or a string; the name is not compared.
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, operator: CompareOp) -> PyResult<bool> {
        let other_bases = if let Ok(other) = other.extract::<PyRef<PySequence>>() {
            other.sequence.clone()
        } else if let Ok(other) = other.extract::<String>() {
            other
        } else {
            return match operator {
                CompareOp::Eq => Ok(false),
                CompareOp::Ne => Ok(true),
                _ => Err(PyTypeError::new_err(
                    "Sequence can only be ordered against a Sequence or str",
                )),
            };
        };
        Ok(operator.matches(self.sequence.cmp(&other_bases)))
    }

    /// Whether the sequence contains the literal string, matching case.
    fn __contains__(&self, needle: &str) -> bool {
        self.sequence.contains(needle)
    }

    /// One base as a string, or a slice as a `Sequence`. Slices take a step of 1 only.
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let python = key.py();
        let length = self.sequence.len() as isize;
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice.indices(length)?;
            if indices.step != 1 {
                return Err(PyValueError::new_err("Sequence slices require a step of 1"));
            }
            let start = indices.start as usize;
            let stop = (indices.stop as usize).max(start);
            let part = self
                .sequence
                .get(start..stop)
                .ok_or_else(|| PyValueError::new_err("Sequence is not plain ASCII text"))?;
            let slice = Self {
                name: None,
                sequence: part.to_string(),
                strand: self.strand,
            };
            return Py::new(python, slice).map(Py::into_any);
        }
        let index = key.extract::<isize>()?;
        let offset = if index < 0 { length + index } else { index };
        if offset < 0 || offset >= length {
            return Err(PyIndexError::new_err("Sequence index out of range"));
        }
        let base = self
            .sequence
            .get(offset as usize..offset as usize + 1)
            .ok_or_else(|| PyValueError::new_err("Sequence is not plain ASCII text"))?;
        Ok(base.into_pyobject(python)?.into_any().unbind())
    }
}
