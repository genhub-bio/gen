use std::collections::{BTreeMap, HashSet};

use gen_annotations::projection::annotation_segments;
use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, PATH_END_NODE_ID, PATH_START_NODE_ID,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, Strand, is_terminal,
};
use gen_graph::GenGraph;
use gen_models::{
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::{Annotation, AnnotationGroupSample},
    block_group_edge::{AugmentedEdge, BlockGroupEdge},
    db::{DbContext, GraphConnection},
    edge::{Edge, EdgeData},
    path::Path,
};
use pyo3::{
    PyResult,
    exceptions::{PyRuntimeError, PyValueError},
};

use super::{
    Anchor, EditMode, EditPlan, InsertSite, Port, create_path, current_path, edit_error,
    edit_summary, insertion_plan, reading_connections, refuse_splits_other_routes_share,
    write_edges,
};
use crate::python_api::{
    block_group::PySequenceGraph,
    graph_read::current_graph,
    position::{Position, adjacent_blocks},
    repository::run_context_operation_write,
};

fn runtime_error(error: impl core::fmt::Display) -> pyo3::PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(crate) enum SpliceSite<'a> {
    At(InsertSite<'a>),
    Between {
        after: &'a [Position],
        before: &'a [Position],
    },
}

/// Follow each flank up to the opposite boundary. Sharing the insert connects
/// every left to every right, so each pairing must already be reachable.
/// When cutting, any route escaping the interval would lose its connection.
fn check_interval(
    graph: &GenGraph,
    starts: &[Anchor],
    ends: &[Anchor],
    forward: bool,
    stack: bool,
) -> PyResult<()> {
    let boundaries = ends
        .iter()
        .map(|anchor| anchor.block)
        .collect::<HashSet<_>>();
    if boundaries.len() != ends.len() {
        return Err(PyValueError::new_err(
            "multiple splice boundaries on one block",
        ));
    }
    for start in starts {
        let mut pending = vec![start.block];
        let mut seen = HashSet::new();
        let mut reached = 0;
        while let Some(block) = pending.pop() {
            if !seen.insert(block) {
                continue;
            }
            if boundaries.contains(&block) {
                reached += 1;
                continue;
            }
            let neighbors = adjacent_blocks(graph, block, forward)?;
            if !stack && neighbors.is_empty() {
                return Err(PyValueError::new_err(
                    "splice boundaries do not enclose every affected route",
                ));
            }
            pending.extend(neighbors);
        }
        if reached != boundaries.len()
            || ends.iter().any(|end| {
                start.block == end.block
                    && if forward {
                        start.coordinate > end.coordinate
                    } else {
                        start.coordinate < end.coordinate
                    }
            })
        {
            return Err(PyValueError::new_err(
                "before must be reachable downstream of after",
            ));
        }
    }
    Ok(())
}

fn splice_plan(
    graph: &GenGraph,
    stored: &[AugmentedEdge],
    site: &SpliceSite<'_>,
    stack: bool,
) -> PyResult<EditPlan> {
    let plan_side = |side: &InsertSite<'_>| {
        let connections = reading_connections(graph, side)?;
        if connections.is_reverse {
            return Err(PyValueError::new_err("splice requires forward positions"));
        }
        refuse_splits_other_routes_share(
            stored,
            &connections.pairs,
            graph,
            matches!(side, InsertSite::After(_)),
        )?;
        Ok(insertion_plan(graph, stored, &connections.pairs, stack))
    };
    match site {
        SpliceSite::At(side) => plan_side(side),
        SpliceSite::Between { after, before } => {
            let mut plan = plan_side(&InsertSite::After(after))?;
            let exit_plan = plan_side(&InsertSite::Before(before))?;
            check_interval(graph, &plan.lefts, &exit_plan.rights, true, stack)?;
            check_interval(graph, &exit_plan.rights, &plan.lefts, false, stack)?;
            // Retire both sets of boundary connections, but attach the new
            // graph only to the outer flanks. Keep interior edges for history.
            plan.rights = exit_plan.rights;
            plan.exit_rows = exit_plan.exit_rows;
            plan.retired_edges.extend(exit_plan.retired_edges);
            plan.split_ports.extend(exit_plan.split_ports);
            plan.cut_ports.extend(exit_plan.cut_ports);
            Ok(plan)
        }
    }
}

/// A stored coordinate is a half-open boundary. Joining base n to base n+1
/// on the same node therefore puts both ports at exactly the same coordinate.
/// The outer graph sentinels do not represent a second sequence flank.
fn validate_joins(
    stored: &[AugmentedEdge],
    insert: &[AugmentedEdge],
    plan: &EditPlan,
) -> PyResult<()> {
    let ids = |rows: &[AugmentedEdge]| {
        rows.iter()
            .flat_map(|row| [row.edge.source_node_id, row.edge.target_node_id])
            .filter(|id| !is_terminal(*id))
            .collect::<HashSet<_>>()
    };
    let destination = ids(stored);
    let mut shared = ids(insert);
    shared.retain(|id| destination.contains(id));
    if shared.is_empty() {
        return Ok(());
    }

    let collision = || {
        PyValueError::new_err(
            "shared nodes require seamless joins at consecutive bases of the same node on every side",
        )
    };
    for row in insert {
        let edge = &row.edge;
        let (anchors, port, strand) = if edge.is_start_edge() {
            (&plan.lefts, Port::target(edge), edge.target_strand)
        } else if edge.is_end_edge() {
            (&plan.rights, Port::source(edge), edge.source_strand)
        } else {
            continue;
        };
        for anchor in anchors {
            if is_terminal(anchor.block.node_id) {
                continue;
            }
            if strand != Strand::Forward || anchor.port() != port {
                return Err(collision());
            }
            shared.remove(&port.node_id);
        }
    }
    // A matching end cannot justify a different collision inside the insert.
    if !shared.is_empty() {
        return Err(collision());
    }
    Ok(())
}

fn attach(mut edge: EdgeData, left: &Port, right: &Port) -> EdgeData {
    if edge.source_node_id == PATH_START_NODE_ID {
        edge.source_node_id = left.node_id;
        edge.source_coordinate = left.coordinate;
    }
    if edge.target_node_id == PATH_END_NODE_ID {
        edge.target_node_id = right.node_id;
        edge.target_coordinate = right.coordinate;
    }
    edge
}

/// Locate a named flank on the reference, which can differ from the live
/// graph after a splice that left the path unchanged. Index i denotes the
/// stretch entered by edge i-1 and exited by edge i, including both sentinels.
fn reference_flank(edges: &[Edge], anchors: &[Anchor], after: bool) -> PyResult<(usize, Port)> {
    let mut found = None;
    for index in 0..=edges.len() {
        let start = index
            .checked_sub(1)
            .map_or_else(|| Port::source(&edges[0]), |i| Port::target(&edges[i]));
        let end = edges.get(index).map_or(start, Port::source);
        for anchor in anchors {
            let port = anchor.port();
            if port.node_id != start.node_id {
                continue;
            }
            let coordinate = port.coordinate - i64::from(after);
            if !is_terminal(port.node_id)
                && !(start.coordinate..end.coordinate).contains(&coordinate)
            {
                continue;
            }
            if found
                .replace((index, port))
                .is_some_and(|previous| previous != (index, port))
            {
                return Err(PyValueError::new_err(
                    "update_path=True requires exactly one splice site on the destination current path",
                ));
            }
        }
    }
    found
        .ok_or_else(|| PyValueError::new_err("splice site is outside the destination current path"))
}

fn splice_reference(
    conn: &GraphConnection,
    destination: &HashId,
    insert: &HashId,
    plan: &EditPlan,
    site: &SpliceSite<'_>,
    additions: &mut Vec<(EdgeData, i64, i64)>,
) -> PyResult<(Path, Vec<HashId>)> {
    let reference = |id, role| {
        current_path(conn, id)?
            .ok_or_else(|| PyValueError::new_err(format!("{role} has no current path")))
    };
    let source = reference(insert, "insert")?;
    let path = reference(destination, "destination")?;
    let edges = Path::edges_for_path(conn, &path.id, None);
    let route = Path::edges_for_path(conn, &source.id, None);
    if edges.is_empty() || route.is_empty() {
        return Err(PyValueError::new_err(
            "splice requires nonempty reference paths",
        ));
    }
    let left = || reference_flank(&edges, &plan.lefts, true);
    let right = || reference_flank(&edges, &plan.rights, false);
    let ((first, entry), (last, exit)) = match site {
        SpliceSite::Between { .. } => (left()?, right()?),
        SpliceSite::At(InsertSite::After(_)) => {
            let (i, port) = left()?;
            let next = edges
                .get(i)
                .filter(|edge| Port::source(edge) == port)
                .map_or((i, port), |edge| (i + 1, Port::target(edge)));
            ((i, port), next)
        }
        SpliceSite::At(InsertSite::Before(_)) => {
            let (i, port) = right()?;
            let previous = i
                .checked_sub(1)
                .filter(|&j| Port::target(&edges[j]) == port)
                .map_or((i, port), |j| (j, Port::source(&edges[j])));
            (previous, (i, port))
        }
    };
    if first > last || (first == last && entry.coordinate > exit.coordinate) {
        return Err(PyValueError::new_err(
            "splice flanks are reversed on the reference path",
        ));
    }

    // Only the path may need retired connections. Record them without
    // opening an extra route through the live sequence graph.
    let live = additions
        .iter()
        .map(|(edge, _, _)| *edge)
        .collect::<HashSet<_>>();
    let mut ids = edges[..first]
        .iter()
        .map(|edge| edge.id)
        .collect::<Vec<_>>();
    for edge in &route {
        let attached = attach(EdgeData::from(edge), &entry, &exit);
        if !live.contains(&attached) {
            additions.push((attached, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, 0));
        }
        ids.push(attached.id_hash());
    }
    ids.extend(edges[last..].iter().map(|edge| edge.id));
    Ok((path, ids))
}

pub(crate) fn splice_graph(
    destination: &PySequenceGraph,
    insert: &PySequenceGraph,
    site: &SpliceSite<'_>,
    mode: EditMode,
    update_path: bool,
) -> PyResult<()> {
    let context = destination.require_context("splice")?;
    if context.gen_db_path().map_err(runtime_error)?
        != insert
            .require_context("splice")?
            .gen_db_path()
            .map_err(runtime_error)?
    {
        return Err(PyValueError::new_err(
            "splice requires graphs from the same repository",
        ));
    }
    run_context_operation_write(
        context,
        |context| {
            let conn = context.graph().conn();
            let graph = current_graph(context, &destination.id)?;
            let stored = BlockGroupEdge::edges_for_block_group(conn, &destination.id, None);
            let plan = splice_plan(&graph, &stored, site, mode.stack)?;
            let mut insert_rows = BlockGroupEdge::edges_for_block_group(conn, &insert.id, None);
            insert_rows.retain(|row| row.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);
            validate_joins(&stored, &insert_rows, &plan)?;
            let mut additions = Vec::new();
            for row in insert_rows {
                let edge = EdgeData::from(&row.edge);
                if !row.edge.is_start_edge() && !row.edge.is_end_edge() {
                    additions.push((edge, row.chromosome_index, row.phased));
                    continue;
                }
                // A terminal edge only depends on the flank it meets, except
                // for a direct start-to-end edge representing an empty route.
                let lefts = if row.edge.is_start_edge() {
                    &plan.lefts[..]
                } else {
                    &plan.lefts[..1]
                };
                let rights = if row.edge.is_end_edge() {
                    &plan.rights[..]
                } else {
                    &plan.rights[..1]
                };
                for left in lefts {
                    for right in rights {
                        additions.push((
                            attach(edge, &left.port(), &right.port()),
                            INDETERMINATE_CHROMOSOME_INDEX,
                            0,
                        ));
                    }
                }
            }
            let reference = update_path
                .then(|| {
                    splice_reference(
                        conn,
                        &destination.id,
                        &insert.id,
                        &plan,
                        site,
                        &mut additions,
                    )
                })
                .transpose()?;
            write_edges(conn, &destination.id, &plan, None, additions)?;
            if let Some((path, ids)) = reference {
                create_path(conn, &path, ids)?;
            }
            copy_annotations(context, destination, insert, &insert.id)?;
            Ok((
                (),
                edit_summary(None, || {
                    format!("Splice {} into {}", insert.name, destination.name)
                }),
            ))
        },
        edit_error,
    )
}

/// Clip source features to the material contributed by an insert or retained in a chunk.
pub(crate) fn copy_annotations(
    context: &DbContext,
    destination: &PySequenceGraph,
    insert: &PySequenceGraph,
    material: &HashId,
) -> PyResult<()> {
    let conn = context.graph().conn();
    let annotations = |graph: &PySequenceGraph| {
        Annotation::query_with_lineage(
            conn,
            &graph.collection_name,
            &graph.sample_name,
            &graph.name,
        )
        .map_err(runtime_error)
    };
    let mut features = annotations(insert)?;
    if features.is_empty() {
        return Ok(());
    }
    // Sibling subgraphs inherit the same accession. Once its node slices
    // reconnect, the original feature is visible across the join again.
    let inherited = annotations(destination)?
        .into_iter()
        .map(|annotation| annotation.id)
        .collect::<HashSet<_>>();
    features.retain(|feature| !inherited.contains(&feature.id));
    if features.is_empty() {
        return Ok(());
    }
    let source = current_graph(context, material)?;
    let mut ranges = BTreeMap::new();
    for block in source.nodes() {
        ranges
            .entry(block.node_id)
            .or_insert_with(Vec::new)
            .push((block.sequence_start, block.sequence_end));
    }
    for blocks in ranges.values_mut() {
        blocks.sort_unstable();
    }
    for feature in features {
        let mut spans = Vec::new();
        for segment in annotation_segments(conn, &feature, None) {
            // A derived graph may inherit a feature extending beyond its bounds.
            let Some(blocks) = ranges.get(&segment.node_id) else {
                continue;
            };
            let first = spans.len();
            for &(start, end) in blocks {
                let mut range = segment.range;
                range.start = range.start.max(start);
                range.end = range.end.min(end);
                if range.start < range.end {
                    spans.push(AccessionSpan {
                        node_id: segment.node_id,
                        range,
                        strand: segment.strand,
                    });
                }
            }
            if segment.strand == Strand::Reverse {
                spans[first..].reverse();
            }
        }
        if spans.is_empty() {
            continue;
        }
        // Sibling pieces may copy different slices of the same accession
        // into a third graph. Give each slice its own storage identity.
        let accession = Accession::get_or_create(
            conn,
            &NewAccession {
                name: format!("{}@{}", feature.accession_id, insert.id),
                block_group_id: destination.id,
                parent_accession_id: None,
                spans,
            },
        )
        .map_err(runtime_error)?;
        Annotation::get_or_create(
            conn,
            &feature.name,
            &feature.group,
            &accession.id,
            feature.extra.as_ref(),
        )
        .map_err(runtime_error)?;
        AnnotationGroupSample::create(conn, &feature.group, &destination.sample_name)
            .map_err(runtime_error)?;
    }
    Ok(())
}
