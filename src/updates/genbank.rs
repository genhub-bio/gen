use std::{io::Read, str};

use gb_io::reader;
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, PathBlock, Strand};
use gen_models::{
    block_group::{BlockGroup, BlockGroupChange, NewBlockGroup},
    block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
    collection::Collection,
    db::DbContext,
    edge::Edge,
    errors::CollectionError,
    interval_tree::IntervalTreeSource as _,
    node::Node,
    operations::{OperationInfo, OperationSummary},
    path::Path,
    region::ResolvedGenRegion,
    sequence::Sequence,
};
use itertools::Itertools;

use crate::genbank::{EditType, GenBankError, close_circular_block_group, process_sequence};

pub fn update_with_genbank<'a, R>(
    context: &DbContext,
    data: R,
    collection: impl Into<Option<&'a str>>,
    sample_name: &str,
    create_missing: bool,
    operation_info: &OperationInfo,
) -> Result<OperationSummary, GenBankError>
where
    R: Read,
{
    let conn = context.graph().conn();
    let reader = reader::SeqReader::new(data);
    let collection = match Collection::create(conn, collection.into().unwrap_or_default()) {
        Ok(c) => c,
        Err(CollectionError::Duplicate(c)) => c,
        Err(e) => return Err(GenBankError::CollectionError(e)),
    };
    for result in reader {
        match result {
            Ok(seq) => {
                let locus = process_sequence(seq)?;
                let original_sequence = locus.original_sequence();
                let mut seq_model = Sequence::new().sequence(&original_sequence);
                if !locus.name.is_empty() {
                    seq_model = seq_model.name(&locus.name);
                }
                let sequence_type = if locus.circular {
                    locus
                        .molecule_type
                        .as_ref()
                        .map(|mol_type| format!("circular {mol_type}"))
                        .unwrap_or_else(|| "circular".to_string())
                } else {
                    locus
                        .molecule_type
                        .clone()
                        .unwrap_or_else(|| "DNA".to_string())
                };
                seq_model = seq_model.sequence_type(&sequence_type);
                let sequence = seq_model.save(conn)?;
                let wt_node_id = Node::create(
                    conn,
                    &sequence.hash,
                    &HashId::convert_str(&format!(
                        "{collection}.{contig}:{hash}",
                        contig = locus.name,
                        collection = collection.name,
                        hash = sequence.hash
                    )),
                )?;

                let block_group = if let Ok(block_group) =
                    BlockGroup::get_by_name(conn, &collection.name, sample_name, &locus.name, None)
                {
                    block_group
                } else {
                    if !create_missing {
                        return Err(GenBankError::LookupError(format!(
                            "No block group named {contig} exists. Try importing first or pass --create-missing.",
                            contig = locus.name
                        )));
                    }
                    BlockGroup::create(
                        conn,
                        NewBlockGroup {
                            collection_name: &collection.name,
                            sample_name,
                            name: &locus.name,
                            ..Default::default()
                        },
                    )?
                };
                let mut path = if let Some(path) =
                    BlockGroup::get_path_by_name(conn, &block_group.id, &locus.name)?
                {
                    path
                } else {
                    if !create_missing {
                        return Err(GenBankError::LookupError(format!(
                            "No path named {contig} exists. Try importing first or pass --create-missing.",
                            contig = locus.name
                        )));
                    }
                    let edge_into = Edge::create(
                        conn,
                        PATH_START_NODE_ID,
                        0,
                        Strand::Forward,
                        wt_node_id,
                        0,
                        Strand::Forward,
                    )?;
                    let edge_out_of = Edge::create(
                        conn,
                        wt_node_id,
                        sequence.length,
                        Strand::Forward,
                        PATH_END_NODE_ID,
                        0,
                        Strand::Forward,
                    )?;
                    BlockGroupEdge::bulk_create(
                        conn,
                        &[
                            BlockGroupEdgeData {
                                block_group_id: block_group.id,
                                edge_id: edge_into.id,
                                chromosome_index: 0,
                                phased: 0,
                            },
                            BlockGroupEdgeData {
                                block_group_id: block_group.id,
                                edge_id: edge_out_of.id,
                                chromosome_index: 0,
                                phased: 0,
                            },
                        ],
                    );
                    if locus.circular {
                        close_circular_block_group(
                            conn,
                            &block_group.id,
                            &wt_node_id,
                            sequence.length,
                        )?;
                    }
                    Path::create(
                        conn,
                        &locus.name,
                        &block_group.id,
                        &[edge_into.id, edge_out_of.id],
                    )?
                };
                let changes = locus.changes_to_wt();
                if !changes.is_empty() {
                    // Regions clone the Path, so attach its tree once before resolving the edits.
                    let interval_tree = path.intervaltree(conn)?;
                    path.set_cached_interval_tree(Some(interval_tree));
                }
                for edit in changes {
                    let start = edit.start;
                    let end = edit.end;
                    let region = ResolvedGenRegion::from_path(conn, &path, start, end)?;
                    let change = match edit.edit_type {
                        EditType::Insertion | EditType::Replacement => {
                            let change_seq = Sequence::new()
                                .sequence(&edit.new_sequence)
                                .name(&format!(
                                    "Geneious type: Editing History {edit_type}",
                                    edit_type = edit.edit_type
                                ))
                                .sequence_type("DNA")
                                .save(conn)?;
                            let change_node = Node::create(
                                conn,
                                &change_seq.hash,
                                &HashId::convert_str(&format!(
                                    "{parent_hash}:{start}-{end}->{new_hash}",
                                    parent_hash = sequence.hash,
                                    new_hash = change_seq.hash,
                                )),
                            )?;
                            BlockGroupChange {
                                region: region.clone(),
                                path_accession: None,
                                block: PathBlock {
                                    node_id: change_node,
                                    block_sequence: edit.new_sequence.clone(),
                                    sequence_start: 0,
                                    sequence_end: change_seq.length,
                                    path_start: start,
                                    path_end: end + change_seq.length,
                                    strand: Strand::Forward,
                                },
                                chromosome_index: 1,
                                phased: 0,
                                preserve_chromosome_index: Some(0),
                            }
                        }
                        EditType::Deletion => BlockGroupChange {
                            region,
                            path_accession: None,
                            block: PathBlock {
                                node_id: wt_node_id,
                                block_sequence: "".to_string(),
                                sequence_start: 0,
                                sequence_end: 0,
                                path_start: start,
                                path_end: end,
                                strand: Strand::Forward,
                            },
                            chromosome_index: 1,
                            phased: 0,
                            preserve_chromosome_index: Some(0),
                        },
                    };
                    BlockGroup::insert_change(conn, context.workspace(), &change).unwrap();
                }
            }
            Err(e) => return Err(GenBankError::ParseError(format!("Failed to parse {e}"))),
        }
    }
    Ok(OperationSummary::new(
        operation_info.clone(),
        format!(
            "Update with GenBank {files}.",
            files = operation_info
                .files
                .iter()
                .map(|f| f.file_path.clone())
                .join(",")
        ),
    ))
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, fs::File, io::BufReader, path::PathBuf};

    use gen_models::{
        assets::{OperationKind, OperationLog},
        file_types::FileTypes,
        history::{HistoryStore, dolt::DoltHistoryStore},
        operations::{OperationFile, commit_operation_summary},
        sample::{NewSample, Sample},
    };
    use noodles::fasta;

    use super::*;
    use crate::test_helpers::setup_gen;

    fn get_unmodified_sequence() -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/geneious_genbank/unmodified.fa");
        let mut reader = fasta::io::reader::Builder.build_from_path(path).unwrap();
        let mut records = reader.records();
        let record = records.next().unwrap().unwrap();
        let seq = record.sequence();
        str::from_utf8(seq.as_ref()).unwrap().to_string()
    }

    #[test]
    fn test_error_on_invalid_file() {
        let context = setup_gen();
        let _conn = context.graph().conn();
        assert_eq!(
            update_with_genbank(
                &context,
                BufReader::new("this is not valid".as_bytes()),
                None,
                Sample::DEFAULT_NAME,
                false,
                &OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                }
            ),
            Err(GenBankError::ParseError(
                "Failed to parse Syntax error: Error MapRes while parsing [this is not valid]"
                    .to_string()
            ))
        )
    }

    #[test]
    fn test_records_operation() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/geneious_genbank/insertion.gb");
        let file = File::open(&path).unwrap();
        Sample::create(
            conn,
            gen_models::sample::NewSample {
                name: Sample::DEFAULT_NAME,
                is_reference: false,
            },
        )
        .unwrap();
        let operation_summary = update_with_genbank(
            &context,
            BufReader::new(file),
            None,
            Sample::DEFAULT_NAME,
            true,
            &OperationInfo {
                files: vec![
                    OperationFile::new(path.to_str().unwrap().to_string())
                        .set_file_type(FileTypes::GenBank),
                ],
                description: "test".to_string(),
            },
        )
        .unwrap();
        let history_store = DoltHistoryStore::new(conn);
        let commit_hash = commit_operation_summary(&context, &operation_summary).unwrap();
        assert_eq!(history_store.current_head().unwrap(), Some(commit_hash));
        let mut operation_logs = OperationLog::all(conn).expect("should load operation logs");
        operation_logs.sort_by_key(|operation_log| std::cmp::Reverse(operation_log.created_on));
        assert_eq!(
            operation_logs[0].operation_kind,
            OperationKind::Other("test".to_string())
        );
    }

    #[test]
    fn test_create_missing_closes_only_circular_records() {
        let context = setup_gen();
        let conn = context.graph().conn();
        Sample::create(
            conn,
            NewSample {
                name: Sample::DEFAULT_NAME,
                is_reference: false,
            },
        )
        .expect("should create the sample");
        for topology in ["linear", "circular"] {
            let record = format!(
                "LOCUS       {topology:<8}                   4 bp    DNA     {topology:<8} SYN 15-DEC-2025\nORIGIN\n        1 acgt\n//\n"
            );
            // The second update finds the block group and must not add anything to it.
            for _ in 0..2 {
                update_with_genbank(
                    &context,
                    record.as_bytes(),
                    None,
                    Sample::DEFAULT_NAME,
                    true,
                    &OperationInfo {
                        files: vec![],
                        description: "test".to_string(),
                    },
                )
                .expect("should update with the GenBank record");
                let block_group_id = BlockGroup::get_id("", Sample::DEFAULT_NAME, topology, None);
                let edges = BlockGroupEdge::edges_for_block_group(conn, &block_group_id, None);
                let has_closure = edges.iter().any(|row| {
                    row.edge.source_node_id == row.edge.target_node_id
                        && row.edge.source_coordinate == 4
                        && row.edge.target_coordinate == 0
                });
                let has_marker = edges.iter().any(|row| {
                    row.edge.source_node_id == PATH_END_NODE_ID
                        && row.edge.target_node_id == PATH_START_NODE_ID
                });
                let is_circular = topology == "circular";
                assert_eq!(edges.len(), if is_circular { 4 } else { 2 });
                assert_eq!(has_closure, is_circular);
                assert_eq!(has_marker, is_circular);
            }
        }
    }

    #[cfg(test)]
    mod geneious_genbanks {
        use gen_models::{operations::OperationFile, sample::Sample};

        use super::*;
        use crate::{
            imports::genbank::{GenBankImportOptions, import_genbank},
            test_helpers::setup_gen,
        };

        #[test]
        fn test_incorporates_updates() {
            // This tests that we are able to take a genbank that has been further modified
            // and update it, mimicking a workflow of going between gen <-> 3rd party tool <-> gen
            let context = setup_gen();
            let conn = context.graph().conn();
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/insertion.gb");
            let file = File::open(&path).unwrap();
            let _ = import_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
                GenBankImportOptions::default().annotation_name_from_path(&path),
            );

            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/multiple_insertions_deletions.gb");
            let file = File::open(&path).unwrap();
            let _ = update_with_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                true,
                &OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
            );

            let f = reader::parse_file(&path).unwrap();
            let mod_seq = str::from_utf8(&f[0].seq).unwrap().to_string();
            let block_group_id = BlockGroup::get_id("", Sample::DEFAULT_NAME, "insertion", None);
            let sequences: HashSet<String> = BlockGroup::get_all_sequences(
                conn,
                crate::test_helpers::test_workspace(),
                &block_group_id,
                false,
            )
            .unwrap()
            .iter()
            .map(|s| s.to_lowercase())
            .collect();
            let unchanged_seq = get_unmodified_sequence();
            assert!(sequences.contains(&mod_seq));
            assert!(sequences.contains(&unchanged_seq));
        }

        #[test]
        fn test_creates_missing_entries() {
            // This tests that we are able to take a genbank that has been further modified
            // and includes new sequences and update it.
            let context = setup_gen();
            let conn = context.graph().conn();
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/insertion.gb");
            let file = File::open(&path).unwrap();
            let _ = import_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
                GenBankImportOptions::default().annotation_name_from_path(&path),
            );

            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/concat.gb");
            let file = File::open(&path).unwrap();
            let _ = update_with_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                true,
                &OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
            );

            let f = reader::parse_file(&path).unwrap();
            let block_group_id = BlockGroup::get_id("", Sample::DEFAULT_NAME, "insertion", None);
            let sequences: HashSet<String> = BlockGroup::get_all_sequences(
                conn,
                crate::test_helpers::test_workspace(),
                &block_group_id,
                false,
            )
            .unwrap()
            .iter()
            .map(|s| s.to_lowercase())
            .collect();
            let unchanged_seq = get_unmodified_sequence();
            assert!(sequences.contains(&unchanged_seq));
            let mod_seq = str::from_utf8(&f[0].seq).unwrap().to_string();
            assert!(sequences.contains(&mod_seq));

            // we have a new blockgroup called deletion that uses the same base sequence but
            // has a deletion in it.
            let block_group_id = BlockGroup::get_id("", Sample::DEFAULT_NAME, "deletion", None);
            let sequences: HashSet<String> = BlockGroup::get_all_sequences(
                conn,
                crate::test_helpers::test_workspace(),
                &block_group_id,
                false,
            )
            .unwrap()
            .iter()
            .map(|s| s.to_lowercase())
            .collect();
            let mod_seq = str::from_utf8(&f[1].seq).unwrap().to_string();
            assert!(sequences.contains(&unchanged_seq));
            assert!(sequences.contains(&mod_seq));
        }

        #[test]
        fn test_errors_on_missing_locus() {
            // This tests that if a genbank file has sequences we are missing, it's an error. This
            // is an attempt to avoid updating the database with the wrong file.
            let context = setup_gen();
            let _conn = context.graph().conn();
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/insertion.gb");
            let file = File::open(&path).unwrap();
            let _ = import_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
                GenBankImportOptions::default().annotation_name_from_path(&path),
            );

            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/geneious_genbank/concat.gb");
            let file = File::open(&path).unwrap();
            let op = update_with_genbank(
                &context,
                BufReader::new(file),
                None,
                Sample::DEFAULT_NAME,
                false,
                &OperationInfo {
                    files: vec![
                        OperationFile::new("".to_string()).set_file_type(FileTypes::GenBank),
                    ],
                    description: "test".to_string(),
                },
            );
            assert!(op.is_err());
            assert_eq!(op, Err(GenBankError::LookupError("No block group named deletion exists. Try importing first or pass --create-missing.".to_string())));
        }
    }
}
