use std::collections::HashSet;

use r#gen::graphs::{NodePoint, operators::GraphOperationError};
use gen_core::{HashId, NodeIntervalBlock, is_end_node, is_start_node};
use gen_models::{
    block_group::{BlockGroup, BlockGroupError, NewBlockGroup, SubgraphBoundary},
    block_group_edge::BlockGroupEdge,
    db::DbContext,
    path::Path,
    sample::{NewSample, Sample},
    sample_lineage::SampleLineage,
};
use pyo3::{
    PyResult,
    exceptions::{PyRuntimeError, PyValueError},
};

/// Fills `child_id`, a fresh block group from `create_piece`, with every route of the source
/// between `start` and `end`, which need no linear coordinates.
///
/// The new block group gets a current path when the source's own current path runs from `start`
/// to `end`; otherwise it has none, since no single route is the obvious one.
pub(crate) fn derive_subgraph_between(
    context: &DbContext,
    source_block_group_id: &HashId,
    child_id: &HashId,
    start: NodePoint,
    end: NodePoint,
) -> Result<(), GraphOperationError> {
    let conn = context.graph().conn();
    conn.execute_batch("SAVEPOINT derive_subgraph_between")?;
    let result = create_subgraph_between(context, source_block_group_id, child_id, start, end);
    match result {
        Ok(()) => {
            conn.execute_batch("RELEASE derive_subgraph_between")?;
            Ok(())
        }
        Err(error) => {
            conn.execute_batch("ROLLBACK TO derive_subgraph_between")?;
            conn.execute_batch("RELEASE derive_subgraph_between")?;
            Err(error)
        }
    }
}

fn create_subgraph_between(
    context: &DbContext,
    source_block_group_id: &HashId,
    child_id: &HashId,
    start: NodePoint,
    end: NodePoint,
) -> Result<(), GraphOperationError> {
    let conn = context.graph().conn();

    let boundary = |point: &NodePoint| NodeIntervalBlock {
        node_id: point.id,
        start: 0,
        end: 0,
        sequence_start: point.coordinate,
        sequence_end: point.coordinate,
        strand: point.strand,
    };
    let start_block = boundary(&start);
    let end_block = boundary(&end);
    BlockGroup::derive_subgraph(
        conn,
        context.workspace(),
        source_block_group_id,
        SubgraphBoundary {
            block: &start_block,
            sequence_coordinate: start.coordinate,
        },
        SubgraphBoundary {
            block: &end_block,
            sequence_coordinate: end.coordinate,
        },
        child_id,
        true,
    )?;

    if let Ok(current_path) = BlockGroup::get_current_path(conn, source_block_group_id, None) {
        let child_edges = BlockGroupEdge::edges_for_block_group(conn, child_id, None);
        let child_edge_ids = child_edges
            .iter()
            .map(|edge| edge.edge.id)
            .collect::<HashSet<_>>();
        // Sentinel boundaries retain all terminal routes. Follow the parent's
        // own terminal edges when reconstructing its current path.
        let path_edges = Path::edges_for_path(conn, &current_path.id, None);
        let mut start = start;
        let mut end = end;
        if is_start_node(start.id)
            && let Some(edge) = path_edges.first()
        {
            start.id = edge.target_node_id;
            start.coordinate = edge.target_coordinate;
        }
        if is_end_node(end.id)
            && let Some(edge) = path_edges.last()
        {
            end.id = edge.source_node_id;
            end.coordinate = edge.source_coordinate;
        }
        let internal = path_edges
            .into_iter()
            .filter(|edge| {
                !is_start_node(edge.source_node_id)
                    && !is_end_node(edge.target_node_id)
                    && child_edge_ids.contains(&edge.id)
            })
            .collect::<Vec<_>>();
        let chained = internal
            .windows(2)
            .all(|pair| pair[0].target_node_id == pair[1].source_node_id);
        let begins_at_start = internal.first().map_or(start.id == end.id, |edge| {
            edge.source_node_id == start.id && edge.source_coordinate >= start.coordinate
        });
        let ends_at_end = internal.last().map_or(start.id == end.id, |edge| {
            edge.target_node_id == end.id && edge.target_coordinate <= end.coordinate
        });
        let start_edge = child_edges.iter().find(|edge| {
            is_start_node(edge.edge.source_node_id)
                && edge.edge.target_node_id == start.id
                && edge.edge.target_coordinate == start.coordinate
        });
        let end_edge = child_edges.iter().find(|edge| {
            is_end_node(edge.edge.target_node_id)
                && edge.edge.source_node_id == end.id
                && edge.edge.source_coordinate == end.coordinate
        });
        if chained
            && begins_at_start
            && ends_at_end
            && let (Some(start_edge), Some(end_edge)) = (start_edge, end_edge)
        {
            let edge_ids = core::iter::once(start_edge.edge.id)
                .chain(internal.iter().map(|edge| edge.id))
                .chain(core::iter::once(end_edge.edge.id))
                .collect::<Vec<_>>();
            Path::create(conn, &current_path.name, child_id, &edge_ids, false)?;
        }
    }
    Ok(())
}

/// Only another instance of the source identity inherits its annotations.
pub(crate) fn create_piece(
    context: &DbContext,
    source: &BlockGroup,
    new_sample_name: &str,
    new_name: &str,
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
    if new_name == source.name && new_sample_name != source.sample_name {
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
