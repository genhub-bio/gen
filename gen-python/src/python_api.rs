use std::path::PathBuf;

use pyo3::{Bound, prelude::*, types::PyModule};
use pyo3_stub_gen::derive::gen_stub_pyfunction;

pub mod allele;
pub mod annotation;
pub(crate) mod annotation_transfer;
pub mod block_group;
mod compose;
pub mod editing;
pub mod graph_node;
pub(crate) mod graph_read;
pub mod graph_search;
pub mod hash_id;
pub mod jupyter_widget;
pub mod locus;
pub mod position;
pub mod repository;
mod reverse_translation;
pub mod sample;
pub mod sequence;
pub(crate) mod subgraph;
pub mod translation;
pub mod utils;

use crate::python_api::{
    allele::PyAllele,
    annotation::PyAnnotation,
    block_group::PySequenceGraph,
    graph_node::PyGraphNode,
    graph_search::PyGraphLocus,
    hash_id::PyHashId,
    jupyter_widget::PyGraphController,
    position::{PyPosition, PySuperPosition},
    repository::{
        PyRepository, clone_repository,
        history::{PyAsset, PyBranch, PyOperation, PyTransaction},
        remote::PyRemote,
    },
    sample::{PySample, PySampleIter},
    sequence::PySequence,
};

/// Install the gen-sequences skill bundled with this version of Gen.
///
/// The skill gives coding agents examples and guidance for using the Python API.
/// Reinstalling replaces the bundled files, including any local edits to them.
///
/// Parameters
/// ----------
/// skills_directory : str or os.PathLike, optional
///     Parent directory for the skill. Defaults to ``.agents/skills`` under the current
///     working directory. Gen creates the directory if needed.
///
/// Returns
/// -------
/// pathlib.Path
///     Absolute path to the installed ``gen-sequences`` directory containing ``SKILL.md``.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (skills_directory=None))]
fn install_skill(skills_directory: Option<PathBuf>) -> PyResult<PathBuf> {
    Ok(::r#gen::skill_install::install_skill(
        skills_directory.as_deref(),
    )?)
}

/// Adds functions and classes to the Python module.
/// Remember to also add them to the __init__.py file
/// to expose them to the user.
#[pymodule]
pub fn r#gen(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ::r#gen::theme::init_theme();
    m.add_class::<PyRepository>()?;
    m.add_class::<PyBranch>()?;
    m.add_class::<PyTransaction>()?;
    m.add_class::<PyOperation>()?;
    m.add_class::<PyAsset>()?;
    m.add_class::<PyRemote>()?;
    m.add_class::<PySequenceGraph>()?;
    m.add_class::<PyAllele>()?;
    m.add_class::<PyAnnotation>()?;
    m.add_class::<PyHashId>()?;
    m.add_class::<PyGraphNode>()?;
    m.add_class::<PyPosition>()?;
    m.add_class::<PyGraphLocus>()?;
    m.add_class::<PySuperPosition>()?;
    m.add_class::<PySequence>()?;
    m.add_class::<PyGraphController>()?;
    m.add_class::<PySample>()?;
    m.add_class::<PySampleIter>()?;
    m.add_function(wrap_pyfunction!(clone_repository, m)?)?;
    m.add_function(wrap_pyfunction!(install_skill, m)?)?;

    Ok(())
}
