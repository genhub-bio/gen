//! Derive a DNA graph without flattening protein variants or their stored paths.

use std::collections::{HashMap, HashSet};

use gen_core::{HashId, Strand, Workspace, is_terminal};
use gen_models::{
    Direction,
    block_group::{BlockGroup, NewBlockGroup},
    block_group_edge::{AugmentedEdge, BlockGroupEdge, BlockGroupEdgeData},
    collection::Collection,
    db::GraphConnection,
    edge::Edge,
    node::Node,
    path::{Path, PathSelect},
    sequence::Sequence,
};
use rusqlite::params;
use thiserror::Error;

use super::codon_usage::{CodonUsage, ReverseTranslationError};

/// Errors while deriving DNA from a protein sequence graph.
#[derive(Debug, Error)]
pub enum ReverseTranslationGraphError {
    /// A protein residue or codon usage entry cannot be translated.
    #[error(transparent)]
    Translation(#[from] ReverseTranslationError),
    /// The graph is invalid, unsupported, or could not be persisted.
    #[error("Cannot reverse translate graph: {0}")]
    Graph(String),
}

/// Load whole backing sequences and validate the protein graph's oriented endpoints.
pub fn load_protein_nodes(
    conn: &GraphConnection,
    workspace: &Workspace,
    edges: &[AugmentedEdge],
) -> Result<HashMap<HashId, String>, ReverseTranslationGraphError> {
    if edges.iter().any(|entry| {
        entry.edge.source_strand != Strand::Forward || entry.edge.target_strand != Strand::Forward
    }) {
        return Err(ReverseTranslationGraphError::Graph(
            "protein edges must be forward-oriented".to_string(),
        ));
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
        if sequence.sequence_type != "AA" {
            return Err(ReverseTranslationGraphError::Graph(format!(
                "node {node_id} has sequence type '{}', expected AA",
                sequence.sequence_type
            )));
        }
        let protein = sequence
            .get_sequence(0, sequence.length)
            .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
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
                return Err(ReverseTranslationGraphError::Graph(format!(
                    "invalid sequence coordinate {coordinate} for node {node_id}"
                )));
            }
        }
    }
    Ok(proteins)
}

/// Derive a DNA graph from one complete DNA assignment per source node.
///
/// Each assignment is keyed by the source node ID and contains a codon for
/// every residue in the backing protein sequence, including outside edge slices.
///
/// Nodes retain distinct identities even when their resulting DNA is identical.
/// Node-local edge coordinates are multiplied by three, preserving slices,
/// branches, chromosome indices, phasing, and named paths. Stored nodes must
/// contain protein (`AA`) and all edges must be forward-oriented. Annotations
/// are not copied because their coordinate system and biological meaning change.
/// Call within a write transaction so persistence failures can be rolled back.
#[tracing::instrument(skip_all)]
pub fn reverse_translate_with_edges(
    conn: &GraphConnection,
    workspace: &Workspace,
    block_group_id: &HashId,
    usage: &CodonUsage,
    assignments: &HashMap<HashId, String>,
    output_collection: &str,
    name: Option<&str>,
) -> Result<(BlockGroup, HashMap<HashId, HashId>), ReverseTranslationGraphError> {
    let source = BlockGroup::get_by_id(conn, block_group_id, None)
        .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
    let default_name = format!("{} (DNA)", source.name);
    let name = name.unwrap_or(&default_name);
    let target_id = BlockGroup::get_id(output_collection, &source.sample_name, name, None);
    if BlockGroup::get_by_id(conn, &target_id, None).is_ok() {
        return Err(ReverseTranslationGraphError::Graph(format!(
            "a sequence graph named '{name}' already exists in this sample"
        )));
    }
    let edges = BlockGroupEdge::edges_for_block_group(conn, block_group_id, None);
    let proteins = load_protein_nodes(conn, workspace, &edges)?;
    // Translate each backing sequence in full so sliced edges keep their local coordinates.
    if assignments.len() != proteins.len() {
        return Err(ReverseTranslationGraphError::Graph(
            "expected one DNA assignment per nonterminal protein node".to_string(),
        ));
    }
    for (node_id, protein) in proteins {
        let dna = assignments.get(&node_id).ok_or_else(|| {
            ReverseTranslationGraphError::Graph(format!(
                "missing DNA assignment for node {node_id}"
            ))
        })?;
        usage.validate(&protein, dna)?;
    }
    let paths = Path::select(conn)
        .block_group_id(*block_group_id)
        .order_by(PathSelect::CreatedOn, Direction::Asc)
        .order_by(PathSelect::Id, Direction::Asc)
        .load()
        .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
    Collection::get_or_create(conn, output_collection)
        .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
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
    .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
    let mut node_mapping = HashMap::new();
    for (node_id, dna) in assignments {
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence(dna)
            .save(conn)
            .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
        let identity =
            HashId::convert_str(&format!("reverse-translate:{node_id}:{}", sequence.hash));
        let new_node_id = Node::create(conn, &sequence.hash, &identity)
            .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
        node_mapping.insert(*node_id, new_node_id);
    }
    let mut edge_mapping = HashMap::new();
    for entry in &edges {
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
        .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
        edge_mapping.insert(entry.edge.id, edge.id);
        let membership = BlockGroupEdgeData {
            block_group_id: target.id,
            edge_id: edge.id,
            chromosome_index: entry.chromosome_index,
            phased: entry.phased,
        };
        // Pruning depends on relative edit timestamps, so preserve them instead
        // of assigning the single timestamp used by bulk_create.
        conn.execute(
            "INSERT INTO block_group_edges (id, block_group_id, edge_id, chromosome_index, phased, created_on) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![membership.id_hash(), membership.block_group_id, membership.edge_id,
                membership.chromosome_index, membership.phased, entry.created_on],
        ).map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
    }
    let mut previous_path_timestamp: Option<i64> = None;
    for path in paths {
        let mapped_edges = Path::edges_for_path(conn, &path.id, None)
            .iter()
            .map(|edge| {
                edge_mapping.get(&edge.id).copied().ok_or_else(|| {
                    ReverseTranslationGraphError::Graph(format!(
                        "path '{}' contains an edge outside its sequence graph",
                        path.name
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let copied_path = Path::create(conn, &path.name, &target.id, &mapped_edges)
            .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
        // Preserve the source's current-path ordering even when source or newly
        // generated timestamps tie and the copied path hashes sort differently.
        let timestamp = match previous_path_timestamp {
            Some(previous) => path.created_on.max(previous.checked_add(1).ok_or_else(|| {
                ReverseTranslationGraphError::Graph("path timestamp overflow".to_string())
            })?),
            None => path.created_on,
        };
        conn.execute(
            "UPDATE paths SET created_on = ?1 WHERE id = ?2",
            params![timestamp, copied_path.id],
        )
        .map_err(|error| ReverseTranslationGraphError::Graph(error.to_string()))?;
        previous_path_timestamp = Some(timestamp);
    }
    Ok((target, edge_mapping))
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

    use r#gen::{
        graphs::translation::CodonTable,
        test_helpers::{create_bg, get_connection, test_workspace},
    };
    use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand};
    use gen_models::{
        block_group::BlockGroup,
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        edge::Edge,
        node::Node,
        path::Path,
        sequence::Sequence,
    };

    use super::{super::codon_usage::CodonUsage, reverse_translate_with_edges};

    #[test]
    fn test_reverse_translation_graph_preserves_slices_branches_and_paths() {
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
        let usage = CodonUsage::from_kazusa(
            "AUG 1(1) UUC 2(2) UUU 1(1) AAA 1(1)",
            CodonTable::standard(),
        )
        .unwrap();
        let assignments = HashMap::from([
            (node_id, "ATGTTCAAA".to_string()),
            (lysine_node, "AAA".to_string()),
        ]);
        let invalid_assignments = HashMap::from([
            (node_id, "ATGTTCAAA".to_string()),
            (lysine_node, "ATG".to_string()),
        ]);
        assert!(
            reverse_translate_with_edges(
                &conn,
                test_workspace(),
                &protein_graph.id,
                &usage,
                &invalid_assignments,
                "dna",
                None,
            )
            .is_err()
        );
        // The rejected assignment must not reserve the target graph name.
        let (dna_graph, _) = reverse_translate_with_edges(
            &conn,
            test_workspace(),
            &protein_graph.id,
            &usage,
            &assignments,
            "dna",
            None,
        )
        .unwrap();
        let sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &dna_graph.id, false).unwrap();
        assert_eq!(
            sequences,
            HashSet::from(["TTC".to_string(), "TTCAAA".to_string()])
        );
        let path = BlockGroup::get_current_path(&conn, &dna_graph.id, None).unwrap();
        assert_eq!(path.name, "long");
        assert_eq!(
            path.sequence(&conn, test_workspace(), None).unwrap(),
            "TTCAAA"
        );
        let source_edges = BlockGroupEdge::edges_for_block_group(&conn, &protein_graph.id, None);
        let target_edges = BlockGroupEdge::edges_for_block_group(&conn, &dna_graph.id, None);
        assert_eq!(source_edges.len(), target_edges.len());
        for entry in &source_edges {
            assert!(target_edges.iter().any(|target| target.chromosome_index
                == entry.chromosome_index
                && target.phased == entry.phased
                && target.created_on == entry.created_on
                && target.edge.source_coordinate == entry.edge.source_coordinate * 3
                && target.edge.target_coordinate == entry.edge.target_coordinate * 3));
        }
        assert!(
            reverse_translate_with_edges(
                &conn,
                test_workspace(),
                &protein_graph.id,
                &usage,
                &assignments,
                "dna",
                None
            )
            .is_err()
        );
        assert_eq!(
            BlockGroup::get_all_sequences(&conn, test_workspace(), &protein_graph.id, false)
                .unwrap(),
            HashSet::from(["F".to_string(), "FK".to_string()])
        );
    }
}
