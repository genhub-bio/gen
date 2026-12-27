//! Derive a DNA graph from live protein variants and a single reference.

use core::fmt::Display;
use std::collections::{HashMap, HashSet};

use gen_core::{HashId, Strand, Workspace, is_terminal};
use gen_graph::GenGraph;
use gen_models::{
    block_group::{BlockGroup, NewBlockGroup},
    block_group_edge::{AugmentedEdge, BlockGroupEdge, BlockGroupEdgeData},
    collection::Collection,
    db::GraphConnection,
    edge::Edge,
    node::Node,
    path::Path,
    sequence::Sequence,
};
use pyo3::{PyErr, PyResult, exceptions::PyRuntimeError};

use super::super::graph_read::{current_graph_with_edges, current_path};

fn graph_error(error: impl Display) -> PyErr {
    PyRuntimeError::new_err(format!("Cannot reverse translate graph: {error}"))
}

/// Keep the graph projection and its stored origins together. A junction can
/// project one stored edge onto several links, but we persist its origin once.
pub(super) struct ProteinGraph {
    pub source: BlockGroup,
    pub graph: GenGraph,
    pub edges: Vec<AugmentedEdge>,
    pub proteins: HashMap<HashId, String>,
    pub reference: Option<Reference>,
}

pub(super) struct Reference {
    pub name: String,
    pub edges: Vec<HashId>,
}

impl ProteinGraph {
    pub fn load(
        conn: &GraphConnection,
        workspace: &Workspace,
        block_group_id: &HashId,
    ) -> PyResult<Self> {
        let source = BlockGroup::get_by_id(conn, block_group_id, None).map_err(graph_error)?;
        let (graph, mut edges) =
            current_graph_with_edges(conn, workspace, block_group_id).map_err(graph_error)?;
        let live = graph
            .all_edges()
            .flat_map(|(_, _, weights)| weights)
            .map(|weight| (weight.edge_id, weight.chromosome_index, weight.phased))
            .collect::<HashSet<_>>();
        edges.retain(|entry| live.contains(&(entry.edge.id, entry.chromosome_index, entry.phased)));
        let proteins = load_protein_nodes(conn, workspace, &edges)?;
        let reference = current_path(conn, block_group_id)?.map(|path| Reference {
            edges: Path::edge_ids_for_path(conn, &path.id, None),
            name: path.name,
        });
        Ok(Self {
            source,
            graph,
            edges,
            proteins,
            reference,
        })
    }
}

/// Check the same identity that BlockGroup::create will use for a derived graph.
pub(super) fn check_destination(
    conn: &GraphConnection,
    collection: &str,
    sample: &str,
    name: &str,
) -> PyResult<()> {
    let id = BlockGroup::get_id(collection, sample, name, None);
    let matches = BlockGroup::select(conn)
        .id(id)
        .load()
        .map_err(graph_error)?;
    if !matches.is_empty() {
        return Err(graph_error(format!(
            "a sequence graph named '{name}' already exists in this sample"
        )));
    }
    Ok(())
}

fn load_protein_nodes(
    conn: &GraphConnection,
    workspace: &Workspace,
    edges: &[AugmentedEdge],
) -> PyResult<HashMap<HashId, String>> {
    if edges.iter().any(|entry| {
        entry.edge.source_strand != Strand::Forward || entry.edge.target_strand != Strand::Forward
    }) {
        return Err(graph_error("protein edges must be forward-oriented"));
    }
    let node_ids: Vec<HashId> = edges
        .iter()
        .flat_map(|entry| [entry.edge.source_node_id, entry.edge.target_node_id])
        .filter(|node_id| !is_terminal(*node_id))
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let sequences = Node::get_sequences_by_node_ids(conn, workspace, &node_ids, None);
    let mut proteins = HashMap::new();
    for (node_id, sequence) in &sequences {
        // The operation determines how to read the residues. Imported and
        // edited nodes on the same path can carry different molecule labels.
        let protein = sequence
            .get_sequence(0, sequence.length)
            .map_err(graph_error)?;
        proteins.insert(*node_id, protein);
    }
    for entry in edges {
        for (node_id, coordinate) in [
            (entry.edge.source_node_id, entry.edge.source_coordinate),
            (entry.edge.target_node_id, entry.edge.target_coordinate),
        ] {
            if !is_terminal(node_id)
                && (coordinate < 0
                    || coordinate > sequences[&node_id].length
                    || coordinate.checked_mul(3).is_none())
            {
                return Err(graph_error(format!(
                    "invalid sequence coordinate {coordinate} for node {node_id}"
                )));
            }
        }
    }
    Ok(proteins)
}

/// Save only live edge memberships and the single reference used for optimization.
/// Node-local coordinates scale by three, including on sliced backing sequences.
#[tracing::instrument(skip_all)]
pub(super) fn reverse_translate_graph(
    conn: &GraphConnection,
    prepared: &ProteinGraph,
    assignments: &HashMap<HashId, String>,
    output_collection: &str,
    name: &str,
) -> PyResult<(BlockGroup, HashMap<HashId, HashId>)> {
    let reference = prepared
        .reference
        .as_ref()
        .ok_or_else(|| graph_error("missing reference route"))?;
    let source = &prepared.source;
    Collection::get_or_create(conn, output_collection).map_err(graph_error)?;
    let target = BlockGroup::create(
        conn,
        NewBlockGroup {
            collection_name: output_collection,
            sample_name: &source.sample_name,
            name,
            parent_block_group_id: None,
            is_default: false,
        },
    )
    .map_err(graph_error)?;
    let mut node_mapping = HashMap::new();
    for (node_id, dna) in assignments {
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence(dna)
            .save(conn)
            .map_err(graph_error)?;
        let identity =
            HashId::convert_str(&format!("reverse-translate:{node_id}:{}", sequence.hash));
        let new_node_id = Node::create(conn, &sequence.hash, &identity).map_err(graph_error)?;
        node_mapping.insert(*node_id, new_node_id);
    }
    let mut edge_mapping = HashMap::new();
    let mut memberships = Vec::with_capacity(prepared.edges.len());
    for entry in &prepared.edges {
        let source = map_endpoint(
            &node_mapping,
            entry.edge.source_node_id,
            entry.edge.source_coordinate,
        );
        let target_endpoint = map_endpoint(
            &node_mapping,
            entry.edge.target_node_id,
            entry.edge.target_coordinate,
        );
        let edge = Edge::create(
            conn,
            source.0,
            source.1,
            Strand::Forward,
            target_endpoint.0,
            target_endpoint.1,
            Strand::Forward,
        )
        .map_err(graph_error)?;
        edge_mapping.insert(entry.edge.id, edge.id);
        memberships.push(BlockGroupEdgeData {
            block_group_id: target.id,
            edge_id: edge.id,
            chromosome_index: entry.chromosome_index,
            phased: entry.phased,
        });
    }
    BlockGroupEdge::bulk_create(conn, &memberships);
    let mapped_edges = reference
        .edges
        .iter()
        .map(|id| {
            edge_mapping
                .get(id)
                .copied()
                .ok_or_else(|| graph_error("reference contains an edge outside the live graph"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Path::create(conn, &reference.name, &target.id, &mapped_edges).map_err(graph_error)?;
    Ok((target, node_mapping))
}

fn map_endpoint(
    mapping: &HashMap<HashId, HashId>,
    node_id: HashId,
    coordinate: i64,
) -> (HashId, i64) {
    if is_terminal(node_id) {
        (node_id, coordinate)
    } else {
        (mapping[&node_id], coordinate * 3)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use r#gen::test_helpers::{create_bg, get_connection, test_workspace};
    use gen_core::{
        HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, Strand,
    };
    use gen_models::{
        block_group::BlockGroup,
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        edge::Edge,
        node::Node,
        path::Path,
        sequence::Sequence,
    };

    use super::{ProteinGraph, check_destination, reverse_translate_graph};

    #[test]
    fn test_reverse_translation_graph_preserves_slices_branches_and_only_the_reference() {
        let conn = get_connection(None).unwrap();
        Collection::get_or_create(&conn, "proteins").unwrap();
        let protein_graph = create_bg(&conn, "proteins", "sample", "protein");
        let sequence = Sequence::new()
            .sequence_type("AA")
            .sequence("MFK")
            .save(&conn)
            .unwrap();
        let node_id =
            Node::create(&conn, &sequence.hash, &HashId::convert_str("protein-node")).unwrap();
        let start = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            node_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let short_end = Edge::create(
            &conn,
            node_id,
            2,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .unwrap();
        let lysine_sequence = Sequence::new()
            .sequence_type("AA")
            .sequence("K")
            .save(&conn)
            .unwrap();
        let lysine_node = Node::create(
            &conn,
            &lysine_sequence.hash,
            &HashId::convert_str("lysine-node"),
        )
        .unwrap();
        let branch = Edge::create(
            &conn,
            node_id,
            2,
            Strand::Forward,
            lysine_node,
            0,
            Strand::Forward,
        )
        .unwrap();
        let long_end = Edge::create(
            &conn,
            lysine_node,
            1,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .unwrap();
        // An older connection and a preservation marker must not reappear
        // when all live memberships receive a new timestamp in the DNA graph.
        let retired = Edge::create(
            &conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            lysine_node,
            0,
            Strand::Forward,
        )
        .unwrap();
        BlockGroupEdge::bulk_create(
            &conn,
            &[1, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX].map(|chromosome_index| BlockGroupEdgeData {
                block_group_id: protein_graph.id,
                edge_id: retired.id,
                chromosome_index,
                phased: 1,
            }),
        );
        let memberships = [
            (&start, 1),
            (&start, 2),
            (&short_end, 1),
            (&branch, 2),
            (&long_end, 2),
        ]
        .map(|(edge, chromosome_index)| BlockGroupEdgeData {
            block_group_id: protein_graph.id,
            edge_id: edge.id,
            chromosome_index,
            phased: 1,
        });
        BlockGroupEdge::bulk_create(&conn, &memberships);
        Path::create(&conn, "short", &protein_graph.id, &[start.id, short_end.id]).unwrap();
        Path::create(
            &conn,
            "long",
            &protein_graph.id,
            &[start.id, branch.id, long_end.id],
        )
        .unwrap();
        let prepared = ProteinGraph::load(&conn, test_workspace(), &protein_graph.id).unwrap();
        let assignments = HashMap::from([
            (node_id, "ATGTTCAAA".to_string()),
            (lysine_node, "AAA".to_string()),
        ]);
        let name = "protein (DNA)";
        check_destination(&conn, "dna", "sample", name).unwrap();
        let (dna_graph, _) =
            reverse_translate_graph(&conn, &prepared, &assignments, "dna", name).unwrap();
        let sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &dna_graph.id, false).unwrap();
        assert_eq!(
            sequences,
            HashSet::from(["TTC".to_string(), "TTCAAA".to_string()])
        );
        let path = BlockGroup::get_current_path(&conn, &dna_graph.id, None).unwrap();
        assert_eq!(
            Path::select(&conn)
                .block_group_id(dna_graph.id)
                .load()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(path.name, "long");
        assert_eq!(
            path.sequence(&conn, test_workspace(), None).unwrap(),
            "TTCAAA"
        );
        assert_eq!(prepared.edges.len(), memberships.len());
        let target_edges = BlockGroupEdge::edges_for_block_group(&conn, &dna_graph.id, None);
        assert_eq!(memberships.len(), target_edges.len());
        for entry in &prepared.edges {
            assert!(target_edges.iter().any(|target| target.chromosome_index
                == entry.chromosome_index
                && target.phased == entry.phased
                && target.edge.source_coordinate == entry.edge.source_coordinate * 3
                && target.edge.target_coordinate == entry.edge.target_coordinate * 3));
        }
        assert!(check_destination(&conn, "dna", "sample", name).is_err());
        assert_eq!(
            BlockGroup::get_all_sequences(&conn, test_workspace(), &protein_graph.id, false)
                .unwrap(),
            HashSet::from(["F".to_string(), "FK".to_string()])
        );
    }
}
