use gen_models::{
    block_group::{BlockGroup, BlockGroupError, NewBlockGroup},
    db::DbContext,
    sample::{NewSample, Sample},
    sample_lineage::SampleLineage,
};
use pyo3::{
    PyResult,
    exceptions::{PyRuntimeError, PyValueError},
};

/// Only another instance of the source identity inherits its annotations.
pub(crate) fn create_piece(
    context: &DbContext,
    source: &BlockGroup,
    new_sample_name: &str,
    new_name: &str,
    relabel_nodes: bool,
) -> PyResult<BlockGroup> {
    let conn = context.graph().conn();
    let error =
        |message: String| PyRuntimeError::new_err(format!("Error creating {new_name}: {message}"));
    if !BlockGroup::select(conn)
        .collection_name(&source.collection_name)
        .sample_name(new_sample_name)
        .name(new_name)
        .load()
        .map_err(|e| error(BlockGroupError::from(e).to_string()))?
        .is_empty()
    {
        return Err(PyValueError::new_err(format!(
            "graph '{new_name}' already exists in sample '{new_sample_name}'"
        )));
    }
    let _new_sample = Sample::get_or_create(
        conn,
        NewSample {
            name: new_sample_name,
            ..Default::default()
        },
    );
    if !relabel_nodes && new_name == source.name && new_sample_name != source.sample_name {
        SampleLineage::create(conn, &source.sample_name, new_sample_name)
            .map_err(|e| error(e.to_string()))?;
    }
    BlockGroup::create(
        conn,
        NewBlockGroup {
            collection_name: &source.collection_name,
            sample_name: new_sample_name,
            name: new_name,
            parent_block_group_id: Some(&source.id),
            ..Default::default()
        },
    )
    .map_err(|e| error(e.to_string()))
}
