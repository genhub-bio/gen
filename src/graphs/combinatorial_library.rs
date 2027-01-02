use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::BufReader,
    str,
};

use anyhow::Result;
use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID, Strand, range::Range};
use gen_models::{
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::{Annotation, AnnotationGroupSample, NewAnnotation},
    db::GraphConnection,
    errors::{BlockGroupError, NodeError, PathError, SequenceError},
    node::Node,
    path::Path,
    sequence::Sequence,
};
use noodles::fasta;
use thiserror::Error;

use crate::graphs::{BlockGroupChunk, GraphError, NodePoint, stitch};

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SequencePart {
    pub name: String,
    pub sequence: String,
    pub sequence_length: i64,
}

/// A part node placed into a library's assembled chunk, along with the
/// slot (column) and option (alternative-within-slot) indices it
/// occupies, so callers can build accession identities that distinguish
/// options sharing identical content or position-relative offsets.
#[derive(Clone, Debug)]
pub struct PartNode {
    pub node_id: HashId,
    pub part: SequencePart,
    pub slot: usize,
    pub option: usize,
    /// The route spelling this part, including any ends shared on the first option.
    pub spans: Vec<AccessionSpan>,
}

#[derive(Error, Debug)]
pub enum CombinatorialLibraryParseError {
    #[error("Failed to parse fasta")]
    FastaParseFailed(String),
    #[error("Failed to parse library CSV")]
    CSVParseFailed(String),
}

#[derive(Error, Debug)]
pub enum CombinatorialLibraryCreationError {
    #[error("Failed to create library: {0}")]
    CreationFailed(String),
    #[error("Failed to create library: No parts provided")]
    NoParts(String),
    #[error("shared ends leave no middle in column {0}")]
    EmptyMiddle(usize),
    #[error("Graph error: {0}")]
    GraphError(#[from] GraphError),
    #[error("Node creation error: {0}")]
    NodeError(#[from] NodeError),
    #[error("Path creation error: {0}")]
    PathError(#[from] PathError),
    #[error("Sequence save error: {0}")]
    SequenceError(#[from] SequenceError),
}

pub fn parse_library(
    parts_filename: &str,
    design_filename: &str,
) -> Result<Vec<Vec<SequencePart>>, CombinatorialLibraryParseError> {
    let mut sequence_parts_by_name = HashMap::new();

    let mut parts_reader = fasta::io::reader::Builder
        .build_from_path(parts_filename)
        .map_err(|e| CombinatorialLibraryParseError::FastaParseFailed(e.to_string()))?;
    for result in parts_reader.records() {
        let record =
            result.map_err(|e| CombinatorialLibraryParseError::FastaParseFailed(e.to_string()))?;
        let sequence = str::from_utf8(record.sequence().as_ref())
            .map_err(|e| CombinatorialLibraryParseError::FastaParseFailed(e.to_string()))?;
        let name = String::from_utf8(record.name().to_vec()).unwrap();
        let part = SequencePart {
            name: name.to_string(),
            sequence: sequence.to_string(),
            sequence_length: sequence.len() as i64,
        };
        sequence_parts_by_name.insert(name.clone(), part);
    }

    let library_file = File::open(design_filename).map_err(|e| {
        CombinatorialLibraryParseError::CSVParseFailed(format!(
            "Failed to open library file {design_filename}: {}",
            e
        ))
    })?;
    let library_reader = BufReader::new(library_file);

    let mut parts_by_index = HashMap::new();
    let mut library_csv_reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(library_reader);
    let mut max_index = 0;
    for result in library_csv_reader.records() {
        let record =
            result.map_err(|e| CombinatorialLibraryParseError::CSVParseFailed(e.to_string()))?;
        for (index, part_name) in record.iter().enumerate() {
            if !part_name.is_empty() {
                let part = sequence_parts_by_name.get(part_name).ok_or_else(|| {
                    CombinatorialLibraryParseError::CSVParseFailed(format!(
                        "Part {part_name} missing."
                    ))
                })?;
                parts_by_index
                    .entry(index)
                    .or_insert(vec![])
                    .push(part.clone());
                if index >= max_index {
                    max_index = index + 1;
                }
            }
        }
    }

    let mut parts_list = vec![];
    for index in 0..max_index {
        let parts = parts_by_index.get(&index).ok_or_else(|| {
            CombinatorialLibraryParseError::CSVParseFailed(format!("Missing index {index}."))
        })?;
        parts_list.push(parts.clone());
    }

    Ok(parts_list)
}

fn matching_bytes(left: impl Iterator<Item = char>, right: impl Iterator<Item = char>) -> i64 {
    left.zip(right)
        .take_while(|(a, b)| a == b)
        .map(|(base, _)| base.len_utf8() as i64)
        .sum()
}

fn shared_ends(parts: &[SequencePart], first: bool, last: bool) -> (i64, i64) {
    if parts.len() < 2 {
        return (0, 0);
    }
    let reference = &parts[0].sequence;
    let mut prefix = if first { 0 } else { reference.len() as i64 };
    let mut suffix = if last { 0 } else { reference.len() as i64 };
    for part in &parts[1..] {
        if prefix > 0 {
            prefix = prefix.min(matching_bytes(reference.chars(), part.sequence.chars()));
        }
        if suffix > 0 {
            suffix = suffix.min(matching_bytes(
                reference.chars().rev(),
                part.sequence.chars().rev(),
            ));
        }
    }
    (prefix, suffix)
}

fn span(node_id: HashId, start: i64, end: i64) -> AccessionSpan {
    AccessionSpan {
        node_id,
        range: Range { start, end },
        strand: Strand::Forward,
    }
}

// A layer describes edge endpoints on existing nodes. Stitching adjacent layers
// also records the first option's continuation at each internal split.
fn layer_chunk(layer: &[AccessionSpan], with_path: bool) -> BlockGroupChunk {
    let point = |span: &AccessionSpan, coordinate| NodePoint {
        id: span.node_id,
        coordinate,
        strand: span.strand,
    };
    let entry_node_points: Vec<_> = layer
        .iter()
        .map(|span| point(span, span.range.start))
        .collect();
    let exit_node_points: Vec<_> = layer
        .iter()
        .map(|span| point(span, span.range.end))
        .collect();
    BlockGroupChunk {
        path_start_point: with_path.then(|| entry_node_points[0].clone()),
        path_end_point: with_path.then(|| exit_node_points[0].clone()),
        entry_node_points,
        exit_node_points,
        path_edges: vec![],
    }
}

pub fn create_library(
    conn: &GraphConnection,
    block_group_id: HashId,
    library_name: &str,
    parts_list: Vec<Vec<SequencePart>>,
    create_block_group: bool,
) -> Result<(BlockGroupChunk, Vec<PartNode>), CombinatorialLibraryCreationError> {
    build_library(
        conn,
        block_group_id,
        library_name,
        parts_list,
        create_block_group,
        false,
    )
}

/// Build the library layers and their connections, optionally adding a default path.
/// With no default path, the caller attaches the returned chunk to the surrounding graph.
pub fn build_library(
    conn: &GraphConnection,
    block_group_id: HashId,
    library_name: &str,
    parts_list: Vec<Vec<SequencePart>>,
    create_block_group: bool,
    merge_ends: bool,
) -> Result<(BlockGroupChunk, Vec<PartNode>), CombinatorialLibraryCreationError> {
    if parts_list.is_empty() {
        return Err(CombinatorialLibraryCreationError::NoParts(
            "No parts provided for library creation.".to_string(),
        ));
    }

    let mut parts_set = HashSet::new();
    for parts in &parts_list {
        parts_set.extend(parts);
    }

    let mut cleaned_parts_list = vec![];
    for parts in &parts_list {
        let mut unique_parts = HashSet::new();
        let mut result_parts = parts.clone();
        result_parts.retain(|part| unique_parts.insert(part.clone()));
        cleaned_parts_list.push(result_parts);
    }

    let mut sequence_hashes_by_part = HashMap::new();
    for part in parts_set {
        let seq = Sequence::new()
            .sequence_type("DNA")
            .sequence(&part.sequence)
            .save(conn)?;

        sequence_hashes_by_part.insert(part, seq.hash);
    }

    let mut layers = Vec::new();
    let mut part_nodes = vec![];
    if create_block_group {
        layers.push(vec![span(PATH_START_NODE_ID, 0, 0)]);
    }

    let count = cleaned_parts_list.len();
    for (slot, parts) in cleaned_parts_list.into_iter().enumerate() {
        if parts.is_empty() {
            return Err(CombinatorialLibraryCreationError::NoParts(format!(
                "Empty column {}",
                slot + 1
            )));
        }
        let (prefix, suffix) = if merge_ends {
            shared_ends(&parts, slot == 0, slot + 1 == count)
        } else {
            (0, 0)
        };
        if prefix + suffix > 0
            && parts
                .iter()
                .any(|part| part.sequence_length <= prefix + suffix)
        {
            return Err(CombinatorialLibraryCreationError::EmptyMiddle(slot + 1));
        }
        let mut middles = Vec::new();
        let mut shared_prefix = None;
        let mut shared_suffix = None;
        for (option, part) in parts.into_iter().enumerate() {
            let part_hash = sequence_hashes_by_part.get(&part).ok_or_else(|| {
                CombinatorialLibraryCreationError::CreationFailed(format!(
                    "Part {} missing.",
                    part.name
                ))
            })?;
            let part_node_id = Node::create(
                conn,
                part_hash,
                &HashId::convert_str(&format!(
                    "{library_name}:{part_name}:{ref_start}-{ref_end}->{sequence_hash}-column-{slot}",
                    part_name = part.name,
                    ref_start = 0,
                    ref_end = part.sequence_length,
                    sequence_hash = part_hash
                )),
            )?;
            let end = part.sequence_length - suffix;
            if option == 0 {
                shared_prefix = (prefix > 0).then(|| span(part_node_id, 0, prefix));
                shared_suffix = (suffix > 0).then(|| span(part_node_id, end, part.sequence_length));
            }
            let middle = span(part_node_id, prefix, end);
            middles.push(middle);
            let spans = shared_prefix
                .into_iter()
                .chain([middle])
                .chain(shared_suffix)
                .collect();
            part_nodes.push(PartNode {
                node_id: part_node_id,
                part,
                slot,
                option,
                spans,
            });
        }
        if let Some(prefix) = shared_prefix {
            layers.push(vec![prefix]);
        }
        layers.push(middles);
        if let Some(suffix) = shared_suffix {
            layers.push(vec![suffix]);
        }
    }
    if create_block_group {
        layers.push(vec![span(PATH_END_NODE_ID, 0, 0)]);
    }

    let mut result_block_group_chunk = layer_chunk(&layers[0], create_block_group);
    for layer in &layers[1..] {
        result_block_group_chunk = stitch(
            conn,
            &result_block_group_chunk,
            &layer_chunk(layer, create_block_group),
            block_group_id,
        )?;
    }

    if create_block_group {
        let path_edge_ids = result_block_group_chunk
            .clone()
            .path_edges
            .into_iter()
            .map(|edge| edge.id)
            .collect::<Vec<HashId>>();

        Path::create(
            conn,
            format!("{library_name} default path").as_str(),
            &block_group_id,
            &path_edge_ids,
        )?;
    }

    Ok((result_block_group_chunk, part_nodes))
}

/// Annotate each part along its complete route, including any shared ends.
pub fn create_part_annotations(
    conn: &GraphConnection,
    block_group_id: HashId,
    parent_accession_id: Option<HashId>,
    group_name: &str,
    sample_name: &str,
    part_nodes: &[PartNode],
) -> Result<(), BlockGroupError> {
    AnnotationGroupSample::create(conn, group_name, sample_name)?;
    let mut annotations = Vec::with_capacity(part_nodes.len());
    for part_node in part_nodes {
        let part = &part_node.part;
        let accession_name = format!("slot-{}-option-{}", part_node.slot, part_node.option);
        let accession = Accession::get_or_create(
            conn,
            &NewAccession {
                name: accession_name,
                block_group_id,
                parent_accession_id,
                spans: part_node.spans.clone(),
            },
        )?;
        annotations.push(NewAnnotation {
            name: &part.name,
            accession_id: accession.id,
            extra: None,
        });
    }
    Annotation::bulk_create(conn, group_name, &annotations)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use gen_models::{
        block_group::{BlockGroup, NewBlockGroup},
        sample::Sample,
    };

    use super::*;
    use crate::test_helpers::setup_gen;

    #[test]
    fn no_parts_in_list() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let collection = "test";
        let sample_name = "test-sample";
        let _sample = Sample::get_or_create(
            conn,
            gen_models::sample::NewSample {
                name: sample_name,
                ..Default::default()
            },
        );
        let block_group = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: collection,
                sample_name,
                name: "test-block-group",
                ..Default::default()
            },
        )
        .unwrap();

        match create_library(conn, block_group.id, "library", vec![], false) {
            Ok(_) => {
                panic!("expected Err(CombinatorialLibraryCreationError::CreationFailed), got Ok")
            }
            Err(CombinatorialLibraryCreationError::NoParts(_)) => (),
            Err(_) => panic!(
                "expected Err(CombinatorialLibraryCreationError::CreationFailed), got Err(_)"
            ),
        }
    }
}
