use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    fmt::Debug,
    io, str,
};

use chrono::Utc;
use gen_core::{HashId, PathBlock, Strand, is_terminal};
use gen_models::{
    block_group::{BlockGroup, BlockGroupChange, BlockGroupData, IntervalTreeCache},
    block_group_edge::BlockGroupEdge,
    db::{DbContext, GraphConnection},
    edge::EdgeData,
    errors::{BlockGroupError, NodeError, OperationError, PathError, SampleError, SequenceError},
    file_types::FileTypes,
    interval_tree::IntervalTreeSource as _,
    node::Node,
    operations::{OperationFile, OperationInfo, OperationSummary},
    path::Path,
    reference_alias::ReferenceAlias,
    region::{Region, ResolvedGenRegion, ResolvedRegionKind, resolve_path},
    sample::Sample,
    sample_metadata::{MetadataValue, SampleMetadata, SampleMetadataError},
    sequence::Sequence,
};
use noodles::{
    vcf,
    vcf::{
        header::{FileFormat, record::value::Collection as HeaderCollection},
        variant::{
            Record,
            record::{
                AlternateBases,
                info::field::{Value as InfoValue, value::Array as InfoArray},
                samples::{
                    Sample as NoodlesSample,
                    series::{Value, value::genotype::Phasing},
                },
            },
        },
    },
};
use regex::{self, Regex};
use thiserror::Error;

use crate::{
    parse_genotype,
    progress_bar::{add_saving_operation_bar, get_handler, get_progress_bar},
};

const VCF_CHANGE_APPLY_CHUNK_SIZE: usize = 5_000;

#[derive(Debug)]
struct BlockGroupCache<'a> {
    pub cache: HashMap<BlockGroupData<'a>, Vec<HashId>>,
    pub conn: &'a GraphConnection,
}

impl<'a> BlockGroupCache<'_> {
    pub fn new(conn: &GraphConnection) -> BlockGroupCache<'_> {
        BlockGroupCache {
            cache: HashMap::<BlockGroupData, Vec<HashId>>::new(),
            conn,
        }
    }

    pub fn lookup(
        block_group_cache: &mut BlockGroupCache<'a>,
        collection_name: &'a str,
        sample_name: &'a str,
        name: String,
        parent_samples: &[String],
    ) -> Result<Vec<HashId>, BlockGroupError> {
        let block_group_key = BlockGroupData {
            collection_name,
            sample_name,
            name: name.clone(),
        };
        let block_group_lookup = block_group_cache.cache.get(&block_group_key);
        if let Some(block_group_id) = block_group_lookup {
            Ok(block_group_id.clone())
        } else {
            let result = BlockGroup::get_or_create_sample_block_groups(
                block_group_cache.conn,
                collection_name,
                sample_name,
                &name,
                parent_samples.to_vec(),
            )?;

            let block_group_ids = result
                .iter()
                .map(|block_group| block_group.id)
                .collect::<Vec<_>>();
            block_group_cache
                .cache
                .insert(block_group_key, block_group_ids.clone());
            Ok(block_group_ids)
        }
    }
}

fn path_for_update(
    paths: &mut HashMap<(HashId, String), Path>,
    conn: &GraphConnection,
    block_group_id: &HashId,
    name: &str,
) -> Result<Path, PathError> {
    let key = (*block_group_id, name.to_string());
    if let Some(path) = paths.get(&key) {
        return Ok(path.clone());
    }

    let mut path = Path::select(conn)
        .block_group_id(*block_group_id)
        .name(name)
        .load()
        .expect("should load path for VCF update cache")[0]
        .clone();
    // Keep the pre-edit coordinates for accessions created after this VCF update changes the graph.
    let interval_tree = path.intervaltree(conn)?;
    path.set_cached_interval_tree(Some(interval_tree));
    paths.insert(key, path.clone());
    Ok(path)
}

/// Whether ALT repeats the first base of REF, the padding base VCF puts in front of insertions and
/// deletions. A complex substitution such as `C` to `GA` has no such base, so all of it applies.
fn shares_first_base(reference: &str, alternate: &str) -> bool {
    reference
        .bytes()
        .zip(alternate.bytes())
        .next()
        .is_some_and(|(reference, alternate)| reference.eq_ignore_ascii_case(&alternate))
}

/// Whether an ALT allele is `<DUP:TANDEM>`. VCF 4.1 through 4.5 reserve this ID for a duplication
/// whose extra copy sits next to the original, which a bare copy number never says.
fn is_tandem_duplication(alt: &str) -> bool {
    alt.strip_prefix('<')
        .and_then(|id| id.strip_suffix('>'))
        .is_some_and(|id| id == "DUP:TANDEM" || id.starts_with("DUP:TANDEM:"))
}

/// The zero-based, end-exclusive interval a symbolic SV record covers. It starts after the padding
/// base at POS and runs to `END` before VCF 4.5 or for `SVLEN` bases from VCF 4.5. noodles'
/// `variant_end` is not used because it ignores `END` from 4.5 on and counts the padding base.
fn symbolic_span(record: &vcf::Record, header: &vcf::Header) -> Option<(i64, i64)> {
    let start = i64::try_from(record.variant_start()?.ok()?.get()).ok()?;
    let end = if header.file_format() < FileFormat::new(4, 5) {
        match record.info().get(header, "END")?.ok()?? {
            InfoValue::Integer(end) => i64::from(end),
            _ => return None,
        }
    } else {
        match record.info().get(header, "SVLEN")?.ok()?? {
            InfoValue::Array(InfoArray::Integer(lengths)) => {
                start
                    + lengths
                        .iter()
                        .filter_map(|length| length.ok()?)
                        .max()
                        .map(i64::from)?
            }
            _ => return None,
        }
    };
    (end > start).then_some((start, end))
}

/// Identify incomplete, conflicting, or unsupported calls that prevent path inference.
fn ambiguous_call(
    alleles: &[Option<usize>],
    alternates: &[&str],
    cnv: &Regex,
    has_tandem_span: bool,
) -> bool {
    let Some(Some(allele)) = alleles.first() else {
        return true;
    };
    alleles.iter().any(|value| value != &Some(*allele))
        || (*allele != 0
            && alternates.get(*allele - 1).is_none_or(|sequence| {
                *sequence == "*"
                    || sequence.contains(['[', ']'])
                    || (sequence.starts_with('<')
                        && !cnv.is_match(sequence)
                        && !(has_tandem_span && is_tandem_duplication(sequence)))
            }))
}

// Stitch parent sequence between sorted edits, advancing through sequence blocks
// once. Keep the current block available when a range ends partway through it.
fn append_parent_range(
    blocks: &[PathBlock],
    block_index: &mut usize,
    start: i64,
    end: i64,
    output: &mut Vec<PathBlock>,
) {
    while blocks
        .get(*block_index)
        .is_some_and(|block| block.path_end <= start)
    {
        *block_index += 1;
    }
    // Adjacent edits return to and leave the same parent coordinate. Keep that
    // zero-length slice so their existing edges meet without a new shortcut edge.
    // At the sequence boundaries the variant edges already connect to terminals.
    if start == end && start > 0 {
        if let Some(block) = blocks.get(*block_index) {
            let mut junction = block.clone();
            junction.sequence_start += start - block.path_start;
            junction.sequence_end = junction.sequence_start;
            junction.path_start = start;
            junction.path_end = end;
            output.push(junction);
        }
        return;
    }
    while let Some(block) = blocks.get(*block_index) {
        if block.path_start >= end {
            break;
        }
        let mut slice = block.clone();
        slice.sequence_start += start.max(block.path_start) - block.path_start;
        slice.sequence_end -= block.path_end - end.min(block.path_end);
        if slice.sequence_start <= slice.sequence_end {
            output.push(slice);
        }
        if block.path_end > end {
            break;
        }
        *block_index += 1;
    }
}

// Terminal coordinates do not describe sequence. Existing edges may use different
// sentinel coordinates for the same start or end connection.
fn path_edge_key(mut edge: EdgeData) -> EdgeData {
    if is_terminal(edge.source_node_id) {
        edge.source_coordinate = 0;
    }
    if is_terminal(edge.target_node_id) {
        edge.target_coordinate = 0;
    }
    edge
}

/// Creates a path for a new sample that consists of the segments of the parent
/// sample's current path that remain in the child, interleaved with the changes
/// specific to the child.  This assumes that the --create-homozygous-paths flag
/// is enabled and that a unique path for the child is inferrable from the
/// edits.
///
/// Reject overlapping edits, unsupported parent strands, out-of-bounds edits,
/// and missing or invalid connections rather than retaining the inherited path.
/// Adjacent edits retain zero-length parent junctions so existing variant edges
/// can form a path. This method never creates edges or their associations.
///
/// To build the child path, we build up a list of blocks by iterating over the
/// variants of the child, in order by position.  For each variant, we append
/// the blocks of the parent path that occur before the variant block but
/// haven't been added yet, then add the variant block.  Then we convert the
/// list of blocks to a list of edges and create the path from that.
fn record_sample_path(
    conn: &GraphConnection,
    path: &Path,
    changes: &[BlockGroupChange],
) -> Result<(), VcfError> {
    let mut edits = changes.iter().collect::<Vec<_>>();
    edits.sort_by_key(|change| (change.region.start, change.region.end, change.block.node_id));
    edits.dedup_by_key(|change| (change.region.start, change.region.end, change.block.node_id));
    // An insertion consumes no parent bases, so one change to the following bases may share its
    // start. Sorting by end puts the insertion first.
    if edits.windows(2).any(|pair| {
        let (first, second) = (&pair[0].region, &pair[1].region);
        second.start < first.end
            || (second.start == first.start
                && (first.start < first.end || second.start == second.end))
    }) {
        return Err(VcfError::PathInference(
            "edits overlap or share a start coordinate".to_string(),
        ));
    }
    let parent_blocks = path.coordinate_blocks(conn, None);
    if parent_blocks
        .iter()
        .any(|block| block.strand != Strand::Forward)
    {
        return Err(VcfError::PathInference(
            "parent path contains a non-forward strand".to_string(),
        ));
    }
    let (start_block, remaining_blocks) = parent_blocks
        .split_first()
        .expect("should have a start block");
    let (end_block, sequence_blocks) = remaining_blocks
        .split_last()
        .expect("should have an end block");
    let length = end_block.path_start;
    // The first block is the sequence-free start sentinel, retained even for
    // edits at coordinate zero. Parent sequence is appended only between edits.
    let mut blocks = vec![start_block.clone()];
    let mut block_index = 0;
    let mut position = 0;
    for change in edits {
        if change.region.start < position || change.region.end > length {
            return Err(VcfError::PathInference(
                "edit lies outside the parent path".to_string(),
            ));
        }
        append_parent_range(
            sequence_blocks,
            &mut block_index,
            position,
            change.region.start,
            &mut blocks,
        );
        if change.block.sequence_start < change.block.sequence_end {
            blocks.push(change.block.clone());
        }
        position = change.region.end;
    }
    append_parent_range(
        sequence_blocks,
        &mut block_index,
        position,
        length,
        &mut blocks,
    );
    blocks.push(end_block.clone());
    let mut existing_edges = HashMap::new();
    for augmented_edge in BlockGroupEdge::edges_for_block_group(conn, &path.block_group_id, None) {
        let edge = augmented_edge.edge;
        existing_edges
            .entry(path_edge_key(EdgeData::from(&edge)))
            // Genotype copies and equivalent terminal connections can share a key.
            .and_modify(|edge_id: &mut HashId| *edge_id = (*edge_id).min(edge.id))
            .or_insert(edge.id);
    }
    let mut edge_ids = Vec::new();
    for pair in blocks.windows(2) {
        let source = &pair[0];
        let target = &pair[1];
        let key = path_edge_key(EdgeData {
            source_node_id: source.node_id,
            source_coordinate: source.sequence_end,
            source_strand: source.strand,
            target_node_id: target.node_id,
            target_coordinate: target.sequence_start,
            target_strand: target.strand,
        });
        let Some(edge_id) = existing_edges.get(&key) else {
            return Err(VcfError::PathInference(
                "required connection is absent from the sample graph".to_string(),
            ));
        };
        edge_ids.push(*edge_id);
    }
    match path.update_edges(conn, &edge_ids) {
        Ok(()) => {}
        Err(PathError::Invalid(reason)) => {
            return Err(VcfError::PathInference(format!(
                "invalid inferred path: {reason}"
            )));
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SequenceKey<'a> {
    sequence_type: &'a str,
    sequence: String,
}

#[derive(Debug)]
pub struct SequenceCache<'a> {
    pub cache: HashMap<SequenceKey<'a>, Sequence>,
    pub conn: &'a GraphConnection,
}

impl<'a> SequenceCache<'_> {
    pub fn new(conn: &GraphConnection) -> SequenceCache<'_> {
        SequenceCache {
            cache: HashMap::<SequenceKey, Sequence>::new(),
            conn,
        }
    }

    pub fn lookup(
        sequence_cache: &mut SequenceCache<'a>,
        sequence_type: &'a str,
        sequence: String,
    ) -> Result<Sequence, SequenceError> {
        let sequence_key = SequenceKey {
            sequence_type,
            sequence: sequence.clone(),
        };
        let sequence_lookup = sequence_cache.cache.get(&sequence_key);
        if let Some(found_sequence) = sequence_lookup {
            Ok(found_sequence.clone())
        } else {
            let new_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence(&sequence)
                .save(sequence_cache.conn)?;

            sequence_cache
                .cache
                .insert(sequence_key, new_sequence.clone());
            Ok(new_sequence)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_change(
    mut region: ResolvedGenRegion,
    ids: Option<String>,
    ref_start: i64,
    ref_end: i64,
    chromosome_index: i64,
    phased: i64,
    block_sequence: String,
    sequence_length: i64,
    node_id: HashId,
    preserve_chromosome_index: Option<i64>,
) -> Result<BlockGroupChange, BlockGroupError> {
    let (start, end) = region
        .offset_range(ref_start, ref_end)
        .map_err(|err| BlockGroupError::ChangeOutOfBounds(err.to_string()))?;
    region.start = start;
    region.end = end;
    let new_block = PathBlock {
        node_id,
        block_sequence,
        sequence_start: 0,
        sequence_end: sequence_length,
        path_start: ref_start,
        path_end: ref_end,
        strand: Strand::Forward,
    };
    Ok(BlockGroupChange {
        region,
        path_accession: ids,
        block: new_block,
        chromosome_index,
        phased,
        preserve_chromosome_index,
    })
}

#[cfg_attr(
    feature = "profiling",
    tracing::instrument(skip(
        path_region_cache,
        parent_bg_cache,
        sequence_cache,
        conn,
        collection_name,
        sample_name,
        sample_bg_id,
        seq_name,
        ids,
        alt_seq
    ))
)]
#[allow(clippy::too_many_arguments)]
fn prepare_vcf_entry(
    path_region_cache: &mut HashMap<(HashId, String), ResolvedGenRegion>,
    parent_bg_cache: &mut HashMap<HashId, Option<HashId>>,
    sequence_cache: &mut SequenceCache<'_>,
    conn: &GraphConnection,
    collection_name: &str,
    sample_name: &str,
    sample_bg_id: &HashId,
    seq_name: &str,
    ids: Option<String>,
    ref_start: i64,
    ref_end: i64,
    chromosome_index: i64,
    phased: i64,
    alt_seq: String,
    reference_chromosome_index: Option<i64>,
) -> Result<VcfEntry, VcfError> {
    let path_region = lookup_path_region(
        path_region_cache,
        conn,
        collection_name,
        sample_name,
        sample_bg_id,
        seq_name,
    )?;
    let source_bg_id = lookup_parent_bg_id(parent_bg_cache, conn, sample_bg_id)?;
    let source_region = lookup_path_region(
        path_region_cache,
        conn,
        collection_name,
        sample_name,
        source_bg_id.as_ref().unwrap_or(sample_bg_id),
        seq_name,
    )?;
    let sequence = SequenceCache::lookup(sequence_cache, "DNA", alt_seq)?;
    let sequence_string = sequence.get_sequence(None, None)?;
    let source_path_id = source_region.path.as_ref().unwrap().id;
    let node_id = Node::create(
        conn,
        &sequence.hash,
        &HashId::convert_str(&format!(
            "{path_id}:{ref_start}-{ref_end}->{sequence_hash}",
            path_id = source_path_id,
            sequence_hash = sequence.hash
        )),
    )?;
    let change = prepare_change(
        path_region,
        ids,
        ref_start,
        ref_end,
        chromosome_index,
        phased,
        sequence_string.clone(),
        sequence_string.len() as i64,
        node_id,
        reference_chromosome_index,
    )?;
    Ok(VcfEntry {
        sample_name: sample_name.to_string(),
        change,
    })
}

/// Where a tandem duplication's copied bases live: the sample's path and the span on it.
struct ReferenceSpan<'a> {
    collection_name: &'a str,
    sample_name: &'a str,
    sample_bg_id: &'a HashId,
    seq_name: &'a str,
    span: (i64, i64),
}

/// The reference bases a tandem duplication copies. `<DUP:TANDEM>` carries no sequence, so it is
/// read from the path the coordinates refer to, which is the parent's path for a child sample.
fn reference_span_sequence(
    path_region_cache: &mut HashMap<(HashId, String), ResolvedGenRegion>,
    parent_bg_cache: &mut HashMap<HashId, Option<HashId>>,
    path_sequences: &mut HashMap<HashId, String>,
    context: &DbContext,
    reference_span: &ReferenceSpan<'_>,
) -> Result<String, VcfError> {
    let ReferenceSpan {
        collection_name,
        sample_name,
        sample_bg_id,
        seq_name,
        span,
    } = *reference_span;
    let conn = context.graph().conn();
    let source_bg_id = lookup_parent_bg_id(parent_bg_cache, conn, sample_bg_id)?;
    let source_region = lookup_path_region(
        path_region_cache,
        conn,
        collection_name,
        sample_name,
        source_bg_id.as_ref().unwrap_or(sample_bg_id),
        seq_name,
    )?;
    let source_path = source_region.path.as_ref().unwrap();
    let path_sequence = match path_sequences.entry(source_path.id) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            entry.insert(source_path.sequence(conn, context.workspace(), None)?)
        }
    };
    usize::try_from(span.0)
        .ok()
        .zip(usize::try_from(span.1).ok())
        .and_then(|(start, end)| path_sequence.get(start..end))
        .map(str::to_string)
        .ok_or_else(|| {
            VcfError::InvalidRecord(format!(
                "tandem duplication {}:{}-{} lies outside the reference path",
                seq_name, span.0, span.1
            ))
        })
}

fn lookup_parent_bg_id(
    parent_bg_cache: &mut HashMap<HashId, Option<HashId>>,
    conn: &GraphConnection,
    sample_bg_id: &HashId,
) -> Result<Option<HashId>, VcfError> {
    if let Some(parent_bg_id) = parent_bg_cache.get(sample_bg_id) {
        return Ok(*parent_bg_id);
    }

    let parent_bg_id = BlockGroup::get_by_id(conn, sample_bg_id, None)?.parent_block_group_id;
    parent_bg_cache.insert(*sample_bg_id, parent_bg_id);
    Ok(parent_bg_id)
}

fn lookup_path_region(
    path_region_cache: &mut HashMap<(HashId, String), ResolvedGenRegion>,
    conn: &GraphConnection,
    collection_name: &str,
    sample_name: &str,
    block_group_id: &HashId,
    seq_name: &str,
) -> Result<ResolvedGenRegion, BlockGroupError> {
    let cache_key = (*block_group_id, seq_name.to_string());
    Ok(match path_region_cache.entry(cache_key) {
        Entry::Occupied(entry) => entry.get().clone(),
        Entry::Vacant(entry) => entry
            .insert(
                resolve_path(
                    &Region {
                        name: seq_name.to_string(),
                        start: None,
                        end: None,
                    },
                    conn,
                    collection_name,
                    sample_name,
                )
                .map_err(|err| BlockGroupError::ChangeOutOfBounds(err.to_string()))?,
            )
            .clone(),
    })
}

#[derive(Debug)]
struct VcfEntry {
    sample_name: String,
    change: BlockGroupChange,
}

#[derive(Error, Debug, PartialEq)]
pub enum VcfError {
    /// The requested sample path cannot be inferred safely.
    #[error("Cannot infer a path with --create-homozygous-paths: {0}")]
    PathInference(String),
    #[error("Operation Error: {0}")]
    OperationError(#[from] OperationError),
    #[error("Sample Error: {0}")]
    SampleError(#[from] SampleError),
    #[error("Sample metadata error: {0}")]
    SampleMetadata(#[from] SampleMetadataError),
    #[error("Invalid Record: {0}")]
    InvalidRecord(String),
    #[error("Node creation error: {0}")]
    NodeError(#[from] NodeError),
    #[error("Block group creation error: {0}")]
    BlockGroupError(#[from] BlockGroupError),
    #[error("Sequence save error: {0}")]
    SequenceError(#[from] SequenceError),
    #[error("Path error: {0}")]
    PathError(#[from] PathError),
}

/// Read SAMPLE header fields once so metadata can be saved independently of variant counts.
fn parse_sample_metadata(
    header: &vcf::Header,
) -> Result<HashMap<String, Vec<(String, MetadataValue)>>, VcfError> {
    let mut metadata = HashMap::new();
    let Some(records) = header.other_records().get("SAMPLE") else {
        return Ok(metadata);
    };
    let HeaderCollection::Structured(samples) = records else {
        return Err(VcfError::InvalidRecord(
            "SAMPLE metadata must be a structured header record with an ID".to_string(),
        ));
    };
    for (sample_name, fields) in samples {
        let mut values = Vec::new();
        for (key, value) in fields.other_fields() {
            // SAMPLE fields have no declared type; preserve boolean and numeric values when possible.
            let value = if let Ok(boolean) = value.parse::<bool>() {
                MetadataValue::Boolean(boolean)
            } else if let Ok(integer) = value.parse::<i64>() {
                MetadataValue::Integer(integer)
            } else if let Ok(float) = value.parse::<f64>() {
                if !float.is_finite() {
                    return Err(VcfError::InvalidRecord(format!(
                        "non-finite SAMPLE metadata for sample {sample_name}, key {key}"
                    )));
                }
                MetadataValue::Float(float)
            } else {
                MetadataValue::Text(value.clone())
            };
            values.push((key.to_string(), value));
        }
        metadata.insert(sample_name.clone(), values);
    }
    Ok(metadata)
}

/// Options controlling how a VCF update selects samples and records inferred paths.
#[derive(Debug, Default)]
pub struct VcfUpdateOptions {
    /// Genotype to use when the VCF has no sample genotype.
    pub fixed_genotype: String,
    /// Sample name to assign when the VCF has no sample columns.
    pub fixed_sample: Option<String>,
    /// Parent sample names used as the coordinate reference.
    pub parent_samples: Vec<String>,
    /// Apply variants using coordinates in the existing sample graph.
    pub in_place: bool,
    /// Read SAMPLE header fields as typed sample metadata.
    pub read_metadata: bool,
    /// Require an inferred path for a new sample, returning an error if inference fails.
    pub create_homozygous_paths: bool,
}

fn resolve_parent_samples(
    conn: &GraphConnection,
    sample_name: &str,
    explicit_parent_samples: &[String],
    resolved_parent_samples: &mut HashMap<String, Vec<String>>,
) -> Vec<String> {
    resolved_parent_samples
        .entry(sample_name.to_string())
        .or_insert_with(|| {
            if explicit_parent_samples.is_empty() {
                Sample::get_parent_names(conn, sample_name, None)
            } else {
                explicit_parent_samples.to_vec()
            }
        })
        .clone()
}

/// Update sequences from VCF without reading sample metadata.
pub fn update_with_vcf(
    context: &DbContext,
    vcf_path: &String,
    collection_name: &str,
    fixed_genotype: String,
    fixed_sample: Option<&str>,
    parent_samples: Vec<String>,
    in_place: bool,
) -> Result<(OperationSummary, Vec<String>), VcfError> {
    update_with_vcf_options(
        context,
        vcf_path,
        collection_name,
        VcfUpdateOptions {
            fixed_genotype,
            fixed_sample: fixed_sample.map(str::to_string),
            parent_samples,
            in_place,
            read_metadata: false,
            create_homozygous_paths: false,
        },
    )
}

/// Update sequences from VCF with optional sample metadata reading.
#[cfg_attr(
    feature = "profiling",
    tracing::instrument(skip(context, vcf_path, options))
)]
pub fn update_with_vcf_options(
    context: &DbContext,
    vcf_path: &String,
    collection_name: &str,
    options: VcfUpdateOptions,
) -> Result<(OperationSummary, Vec<String>), VcfError> {
    let VcfUpdateOptions {
        fixed_genotype,
        fixed_sample,
        parent_samples,
        in_place,
        read_metadata,
        create_homozygous_paths,
    } = options;
    let fixed_sample = fixed_sample.as_deref();
    let conn = context.graph().conn();
    let progress_bar = get_handler();
    // Copy-number gains only say how many copies a haplotype carries, not where the extra copies
    // sit, so only `<CN0>` (the span is gone) is applied; other `<CN>` alleles are skipped like any
    // other unsupported symbolic allele. Tandem duplications are read from `<DUP:TANDEM>` instead.
    let cnv_re = Regex::new(r"(?x)<CN(?P<count>0)>").unwrap();

    let mut reader = vcf::io::reader::Builder::default()
        .build_from_path(vcf_path)
        .expect("Unable to parse");
    let header = reader
        .read_header()
        .map_err(|error| VcfError::InvalidRecord(format!("invalid VCF header: {error}")))?;
    let sample_metadata = if read_metadata {
        parse_sample_metadata(&header)?
    } else {
        HashMap::new()
    };
    let sample_names = header.sample_names();
    let mut genotype = vec![];
    if !fixed_genotype.is_empty() {
        genotype = parse_genotype(&fixed_genotype);
    }

    // Cache a bunch of data ahead of making changes
    let mut block_group_cache = BlockGroupCache::new(conn);
    let mut paths_by_block_group_and_name = HashMap::<(HashId, String), Path>::new();
    let mut sequence_cache = SequenceCache::new(conn);
    #[expect(
        clippy::mutable_key_type,
        reason = "Path equality and hashing ignore runtime-only caches"
    )]
    let mut accession_cache = HashMap::new();
    let mut path_region_cache: HashMap<(HashId, String), ResolvedGenRegion> = HashMap::new();
    let mut parent_bg_cache: HashMap<HashId, Option<HashId>> = HashMap::new();
    let mut path_sequences: HashMap<HashId, String> = HashMap::new();

    let existing_block_groups = BlockGroup::select(conn)
        .collection_name(collection_name)
        .load()
        .map_err(BlockGroupError::from)?
        .into_iter()
        .map(|block_group| block_group.id)
        .collect::<HashSet<_>>();
    let mut ambiguous_samples = HashSet::<(String, String)>::new();
    let mut called_regions = HashMap::<(String, String), Vec<(i64, i64, String)>>::new();
    let mut paths_to_record = Vec::new();
    #[expect(
        clippy::mutable_key_type,
        reason = "Path equality and hashing ignore runtime-only caches"
    )]
    let mut changes: HashMap<(Path, String), Vec<BlockGroupChange>> = HashMap::new();

    let mut resolved_parent_samples: HashMap<String, Vec<String>> = HashMap::new();
    let mut created_samples: HashSet<&str> = HashSet::new();

    let mut block_group_names = vec![];
    for parent_sample in &parent_samples {
        let block_groups = Sample::get_block_groups(conn, collection_name, parent_sample, None);
        block_group_names.extend(block_groups.iter().map(|bg| bg.name.clone()));
    }
    let references_by_alias =
        ReferenceAlias::get_references_by_alias(conn, block_group_names, None).unwrap();

    let _ = progress_bar.println("Parsing VCF for changes.");

    let bar = progress_bar.add(get_progress_bar(None));

    bar.set_message("Records Parsed");
    for result in reader.records() {
        let record = result.unwrap();
        let seq_name: String = record.reference_sequence_name().to_string();
        let seq_name = references_by_alias
            .get(&seq_name)
            .unwrap_or(&seq_name)
            .to_string();
        let ref_seq = record.reference_bases();
        // this converts the coordinates to be zero based, start inclusive, end exclusive
        let ref_end = record.variant_end(&header).unwrap().get() as i64;
        let alt_bases = record.alternate_bases();
        let alt_alleles: Vec<_> = alt_bases.iter().collect::<io::Result<_>>().unwrap();
        let tandem_span = alt_alleles
            .iter()
            .any(|alt| is_tandem_duplication(alt))
            .then(|| symbolic_span(&record, &header))
            .flatten();
        let mut vcf_entries = vec![];
        let accession_name: Option<String> = match record.info().get(&header, "GAN") {
            Some(v) => match v.unwrap().unwrap() {
                InfoValue::String(v) => Some(v.to_string()),
                _ => None,
            },
            _ => None,
        };
        let accession_allele: i32 = match record.info().get(&header, "GAA") {
            Some(v) => match v.unwrap().unwrap() {
                InfoValue::Integer(v) => v,
                _ => 0,
            },
            _ => 0,
        };

        if let Some(fixed_sample) = fixed_sample.filter(|_| !genotype.is_empty()) {
            let sample_parent_samples = resolve_parent_samples(
                conn,
                fixed_sample,
                &parent_samples,
                &mut resolved_parent_samples,
            );
            if !created_samples.contains(fixed_sample) {
                Sample::get_or_create_child(
                    conn,
                    collection_name,
                    fixed_sample,
                    sample_parent_samples.clone(),
                )?;
                created_samples.insert(fixed_sample);
            }
            let sample_bg_ids = BlockGroupCache::lookup(
                &mut block_group_cache,
                collection_name,
                fixed_sample,
                seq_name.clone(),
                &sample_parent_samples,
            )
            .expect("can't find sample bg....check this out more");
            if create_homozygous_paths {
                let alleles = genotype
                    .iter()
                    .map(|call| {
                        call.as_ref()
                            .and_then(|call| usize::try_from(call.allele).ok())
                    })
                    .collect::<Vec<_>>();
                if ambiguous_call(&alleles, &alt_alleles, &cnv_re, tandem_span.is_some()) {
                    ambiguous_samples.insert((fixed_sample.to_string(), seq_name.clone()));
                } else {
                    let allele = alleles[0].expect("should have a called allele");
                    let sequence = if allele == 0 {
                        ref_seq
                    } else {
                        alt_alleles[allele - 1]
                    };
                    // A tandem duplication only touches its copied span, not the padding base.
                    let (region_start, region_end) = tandem_span
                        .filter(|_| is_tandem_duplication(sequence))
                        .unwrap_or((
                            (record.variant_start().unwrap().unwrap().get() - 1) as i64,
                            ref_end,
                        ));
                    called_regions
                        .entry((fixed_sample.to_string(), seq_name.clone()))
                        .or_default()
                        .push((region_start, region_end, sequence.to_string()));
                }
            }
            // The marker edge keeps the reference allele on the copy whose GT slot is 0, which
            // is not necessarily the copy being edited (1|0 edits copy 0, reference is copy 1).
            let reference_chromosome_index = genotype
                .iter()
                .position(|gt| gt.as_ref().is_some_and(|gt| gt.allele == 0))
                .map(|index| index as i64);
            for (chromosome_index, genotype) in genotype.iter().enumerate() {
                if let Some(gt) = genotype {
                    let allele_accession = accession_name
                        .clone()
                        .filter(|_| gt.allele as i32 == accession_allele);
                    let mut ref_start = (record.variant_start().unwrap().unwrap().get() - 1) as i64;
                    if gt.allele != 0 {
                        let allele_index = usize::try_from(gt.allele - 1)
                            .expect("alternate genotype allele should be positive");
                        let mut alt_seq = alt_alleles[allele_index].to_string();
                        let mut is_cnv = false;
                        let mut tandem_span = None;
                        if alt_seq.starts_with("<") {
                            if let Some(cap) = cnv_re.captures(&alt_seq) {
                                let count: usize =
                                    cap["count"].parse().expect("Invalid CN specification");
                                alt_seq = ref_seq.to_string().repeat(count);
                                is_cnv = true;
                            } else if is_tandem_duplication(&alt_seq) {
                                tandem_span = symbolic_span(&record, &header);
                                if tandem_span.is_none() {
                                    continue;
                                }
                            } else {
                                continue;
                            };
                        }
                        // If the alt sequence is a deletion or insertion, we want to remove the base in common in the VCF spec.
                        // So if VCF says ATC -> A or A -> ATTC, we don't want to include the `A` in the alt_seq.
                        if tandem_span.is_none()
                            && alt_seq != "*"
                            && alt_seq.len() != ref_seq.len()
                            && shares_first_base(ref_seq, &alt_seq)
                        {
                            if is_cnv {
                                // move past the common regions
                                // ref_start += ref_seq.len() as i64;
                                // alt_seq = alt_seq[ref_seq.len()..].to_string();
                            } else {
                                ref_start += 1;
                                alt_seq = alt_seq[1..].to_string();
                            }
                        }
                        let phased = match gt.phasing {
                            Phasing::Phased => 1,
                            Phasing::Unphased => 0,
                        };
                        if alt_seq == "*" {
                            continue;
                        }
                        for sample_bg_id in &sample_bg_ids {
                            let (entry_start, entry_end, entry_seq) = match tandem_span {
                                Some(span) => (
                                    span.0,
                                    span.1,
                                    reference_span_sequence(
                                        &mut path_region_cache,
                                        &mut parent_bg_cache,
                                        &mut path_sequences,
                                        context,
                                        &ReferenceSpan {
                                            collection_name,
                                            sample_name: fixed_sample,
                                            sample_bg_id,
                                            seq_name: &seq_name,
                                            span,
                                        },
                                    )?
                                    .repeat(2),
                                ),
                                None => (ref_start, ref_end, alt_seq.clone()),
                            };
                            let entry = prepare_vcf_entry(
                                &mut path_region_cache,
                                &mut parent_bg_cache,
                                &mut sequence_cache,
                                conn,
                                collection_name,
                                fixed_sample,
                                sample_bg_id,
                                &seq_name,
                                allele_accession.clone(),
                                entry_start,
                                entry_end,
                                chromosome_index as i64,
                                phased,
                                entry_seq,
                                reference_chromosome_index,
                            )?;
                            vcf_entries.push(entry);
                        }
                    } else if let Some(ref_accession) = allele_accession {
                        for sample_bg_id in &sample_bg_ids {
                            let sample_path = path_for_update(
                                &mut paths_by_block_group_and_name,
                                conn,
                                sample_bg_id,
                                &seq_name,
                            )?;

                            let key = (sample_path, ref_accession.clone());

                            accession_cache.entry(key).or_insert_with(|| {
                                (ref_start, ref_start + record.reference_bases().len() as i64)
                            });
                        }
                    }
                }
            }
        } else {
            for (sample_index, sample) in record.samples().iter().enumerate() {
                let sample_name: &str = sample_names[sample_index].as_ref();
                let sample_parent_samples = resolve_parent_samples(
                    conn,
                    sample_name,
                    &parent_samples,
                    &mut resolved_parent_samples,
                );
                if !created_samples.contains(sample_name) {
                    Sample::get_or_create_child(
                        conn,
                        collection_name,
                        sample_name,
                        sample_parent_samples.clone(),
                    )?;
                    created_samples.insert(sample_name);
                }
                let sample_bg_ids = BlockGroupCache::lookup(
                    &mut block_group_cache,
                    collection_name,
                    sample_name,
                    seq_name.clone(),
                    &sample_parent_samples,
                )
                .expect("can't find sample bg....check this out more");
                let genotype = sample.get(&header, "GT");
                if create_homozygous_paths {
                    let alleles = match &genotype {
                        Some(Ok(Some(Value::Genotype(calls)))) => calls
                            .iter()
                            .map(|call| call.ok().and_then(|(allele, _)| allele))
                            .collect::<Vec<_>>(),
                        _ => Vec::new(),
                    };
                    if ambiguous_call(&alleles, &alt_alleles, &cnv_re, tandem_span.is_some()) {
                        ambiguous_samples.insert((sample_name.to_string(), seq_name.clone()));
                    } else {
                        let allele = alleles[0].expect("should have a called allele");
                        let sequence = if allele == 0 {
                            ref_seq
                        } else {
                            alt_alleles[allele - 1]
                        };
                        // A tandem duplication only touches its copied span, not the padding base.
                        let (region_start, region_end) = tandem_span
                            .filter(|_| is_tandem_duplication(sequence))
                            .unwrap_or((
                                (record.variant_start().unwrap().unwrap().get() - 1) as i64,
                                ref_end,
                            ));
                        called_regions
                            .entry((sample_name.to_string(), seq_name.clone()))
                            .or_default()
                            .push((region_start, region_end, sequence.to_string()));
                    }
                }
                if let Some(Ok(Some(Value::Genotype(genotypes)))) = genotype {
                    // what needs to be done is when it is a cnv, we need to check that ref_start is the same for all variants
                    // and calculate is_ref for each variant at the same ref_start. So we need to have 2 end list of of variants
                    // here that is passed to vcf_entry that knows about ref_start.
                    let reference_chromosome_index = genotypes
                        .iter()
                        .position(|gt| matches!(gt, Ok((Some(0), _))))
                        .map(|index| index as i64);
                    for (chromosome_index, gt) in genotypes.iter().enumerate() {
                        if let Ok((allele, phasing)) = gt {
                            let phased = match phasing {
                                Phasing::Phased => 1,
                                Phasing::Unphased => 0,
                            };
                            let mut ref_start =
                                (record.variant_start().unwrap().unwrap().get() - 1) as i64;
                            if let Some(allele) = allele {
                                let allele_accession = accession_name
                                    .clone()
                                    .filter(|_| allele as i32 == accession_allele);
                                if allele != 0 {
                                    let mut alt_seq = alt_alleles[allele - 1].to_string();
                                    let mut is_cnv = false;
                                    let mut tandem_span = None;
                                    if alt_seq.starts_with("<") {
                                        if let Some(cap) = cnv_re.captures(&alt_seq) {
                                            let count: usize = cap["count"]
                                                .parse()
                                                .expect("Invalid CN specification");
                                            is_cnv = true;
                                            // our ref sequence will be something like "ATC" and our new alt
                                            // sequence will be (ATC)*count. The position provided will be
                                            // the left most base, so the A here.
                                            alt_seq = ref_seq.to_string().repeat(count);
                                        } else if is_tandem_duplication(&alt_seq) {
                                            tandem_span = symbolic_span(&record, &header);
                                            if tandem_span.is_none() {
                                                continue;
                                            }
                                        } else {
                                            continue;
                                        }
                                    }
                                    if tandem_span.is_none()
                                        && alt_seq != "*"
                                        && alt_seq.len() != ref_seq.len()
                                        && shares_first_base(ref_seq, &alt_seq)
                                    {
                                        if is_cnv {
                                            // ref_start += ref_seq.len() as i64;
                                            // alt_seq = alt_seq[ref_seq.len()..].to_string();
                                        } else {
                                            ref_start += 1;
                                            alt_seq = alt_seq[1..].to_string();
                                        }
                                    }
                                    if alt_seq == "*" {
                                        continue;
                                    }
                                    for sample_bg_id in &sample_bg_ids {
                                        let (entry_start, entry_end, entry_seq) = match tandem_span
                                        {
                                            Some(span) => (
                                                span.0,
                                                span.1,
                                                reference_span_sequence(
                                                    &mut path_region_cache,
                                                    &mut parent_bg_cache,
                                                    &mut path_sequences,
                                                    context,
                                                    &ReferenceSpan {
                                                        collection_name,
                                                        sample_name,
                                                        sample_bg_id,
                                                        seq_name: &seq_name,
                                                        span,
                                                    },
                                                )?
                                                .repeat(2),
                                            ),
                                            None => (ref_start, ref_end, alt_seq.clone()),
                                        };
                                        let entry = prepare_vcf_entry(
                                            &mut path_region_cache,
                                            &mut parent_bg_cache,
                                            &mut sequence_cache,
                                            conn,
                                            collection_name,
                                            sample_name,
                                            sample_bg_id,
                                            &seq_name,
                                            allele_accession.clone(),
                                            entry_start,
                                            entry_end,
                                            chromosome_index as i64,
                                            phased,
                                            entry_seq,
                                            reference_chromosome_index,
                                        )?;
                                        vcf_entries.push(entry);
                                    }
                                } else if let Some(ref_accession) = allele_accession {
                                    for sample_bg_id in &sample_bg_ids {
                                        let sample_path = path_for_update(
                                            &mut paths_by_block_group_and_name,
                                            conn,
                                            sample_bg_id,
                                            &seq_name,
                                        )?;

                                        let key = (sample_path, ref_accession.clone());

                                        accession_cache.entry(key).or_insert_with(|| {
                                            (
                                                ref_start,
                                                ref_start + record.reference_bases().len() as i64,
                                            )
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for vcf_entry in vcf_entries {
            changes
                .entry((
                    vcf_entry.change.region.path.clone().unwrap(),
                    vcf_entry.sample_name,
                ))
                .or_default()
                .push(vcf_entry.change);
        }
        bar.inc(1);
    }
    bar.finish();

    // Include reference calls so a second record cannot silently contradict an edit.
    for (key, mut regions) in called_regions {
        regions.sort_unstable();
        regions.dedup();
        if regions.windows(2).any(|pair| pair[1].0 < pair[0].1) {
            ambiguous_samples.insert(key);
        }
    }

    if create_homozygous_paths {
        if in_place {
            return Err(VcfError::PathInference(
                "--inplace updates are unsupported".to_string(),
            ));
        }
        if let Some((sample_name, path_name)) = ambiguous_samples.iter().next() {
            return Err(VcfError::PathInference(format!(
                "sample {sample_name}, path {path_name} has ambiguous, conflicting, or unsupported calls"
            )));
        }
        for (block_group, block_group_ids) in &block_group_cache.cache {
            if block_group_ids.len() != 1 || existing_block_groups.contains(&block_group_ids[0]) {
                return Err(VcfError::PathInference(format!(
                    "sample {}, path {} requires a new block group with a single parent",
                    block_group.sample_name, block_group.name
                )));
            }
            let child = BlockGroup::get_by_id(conn, &block_group_ids[0], None)?;
            let Some(parent_id) = child.parent_block_group_id else {
                return Err(VcfError::PathInference(
                    "sample has no parent block group".to_string(),
                ));
            };
            let parent_paths = Path::select(conn)
                .block_group_id(parent_id)
                .load()
                .map_err(BlockGroupError::from)?;
            if parent_paths.len() != 1 {
                return Err(VcfError::PathInference(
                    "parent block group must have exactly one path".to_string(),
                ));
            }
            let path = path_for_update(
                &mut paths_by_block_group_and_name,
                conn,
                &block_group_ids[0],
                &block_group.name,
            )?;
            changes
                .entry((path, block_group.sample_name.to_string()))
                .or_default();
        }
    }

    let bar = progress_bar.add(get_progress_bar(
        changes.values().map(|c| c.len() as u64).sum::<u64>(),
    ));
    bar.set_message("Changes applied");
    let mut summary: HashMap<String, HashMap<String, i64>> = HashMap::new();
    let mut tree_map = IntervalTreeCache::new();
    // All records apply to the same reference at once. Pruning keeps every edge tied for the newest
    // `created_on`, so the chunks below must not stamp adjacent records with different times.
    let created_on = Utc::now()
        .timestamp_nanos_opt()
        .expect("should represent the current time in nanoseconds");
    for ((path, sample_name), path_changes) in changes {
        for chunk in path_changes.chunks(VCF_CHANGE_APPLY_CHUNK_SIZE) {
            if in_place {
                let in_place_changes = chunk
                    .iter()
                    .map(|change| {
                        let mut region = change.region.clone();
                        region.kind = ResolvedRegionKind::BlockGroup;
                        region.remove_ambiguous_positions = true;
                        BlockGroupChange {
                            region,
                            path_accession: change.path_accession.clone(),
                            block: change.block.clone(),
                            chromosome_index: change.chromosome_index,
                            phased: change.phased,
                            preserve_chromosome_index: change.preserve_chromosome_index,
                        }
                    })
                    .collect::<Vec<_>>();
                BlockGroup::insert_changes(
                    conn,
                    context.workspace(),
                    &in_place_changes,
                    Some(&mut tree_map),
                    created_on,
                )
                .unwrap();
            } else {
                BlockGroup::insert_changes(
                    conn,
                    context.workspace(),
                    chunk,
                    Some(&mut tree_map),
                    created_on,
                )
                .unwrap();
            }
            bar.inc(chunk.len() as u64);
        }
        let change_count = path_changes.len() as i64;
        if create_homozygous_paths {
            paths_to_record.push((path.clone(), path_changes));
        }
        summary
            .entry(sample_name)
            .or_default()
            .entry(path.name)
            .or_insert(change_count);
    }
    bar.finish();
    for ((path, accession_name), (acc_start, acc_end)) in accession_cache.iter() {
        BlockGroup::add_accession(conn, path, accession_name, *acc_start, *acc_end)?;
    }
    // Save metadata once per updated sample, including samples with reference-only genotypes.
    // A fixed sample receives only metadata whose header ID matches its name.
    for sample_name in &created_samples {
        if let Some(values) = sample_metadata.get(*sample_name) {
            for (key, value) in values {
                SampleMetadata::upsert(conn, sample_name, key, value)?;
            }
        }
    }
    for (path, path_changes) in paths_to_record {
        record_sample_path(conn, &path, &path_changes)?;
    }
    let mut summary_str = "".to_string();
    for (sample_name, sample_changes) in summary.iter() {
        summary_str.push_str(&format!("Sample {sample_name}\n"));
        for (path_name, change_count) in sample_changes.iter() {
            summary_str.push_str(&format!(" {path_name}: {change_count} changes.\n"));
        }
    }

    let bar = add_saving_operation_bar(&progress_bar);
    bar.set_message("Saving operation");
    let operation_summary = OperationSummary::new(
        OperationInfo {
            files: vec![OperationFile::new(vcf_path.to_string()).set_file_type(FileTypes::VCF)],
            description: "vcf_addition".to_string(),
        },
        summary_str,
    );
    bar.finish();
    let output_samples: Vec<String> = created_samples.into_iter().map(String::from).collect();
    Ok((operation_summary, output_samples))
}

#[cfg(test)]
mod tests {
    // Note this useful idiom: importing names from outer (for mod tests) scope.
    #[allow(unused_imports)]
    use std::time;
    use std::{collections::HashSet, path::PathBuf};

    use gen_models::{
        accession::Accession,
        edge::Edge,
        node::Node,
        port_crawl::PortCrawler,
        sample::Sample,
        sample_lineage::SampleLineage,
        sample_metadata::{MetadataValue, SampleMetadata},
    };
    use noodles::vcf;

    use super::*;
    use crate::{
        imports::fasta::import_fasta,
        test_helpers::{TestContext, get_sample_bg, setup_gen},
    };
    #[test]
    fn test_update_vcf_stores_sample_metadata_scores() {
        let context = setup_gen();
        let fixture_directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let fasta_path = fixture_directory
            .join("simple.fa")
            .to_str()
            .expect("should have UTF-8 path")
            .to_string();
        let vcf_path = fixture_directory
            .join("simple-metadata.vcf")
            .to_str()
            .expect("should have UTF-8 path")
            .to_string();
        import_fasta(
            &context,
            &fasta_path,
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import reference");
        let conn = context.graph().conn();
        for _ in 0..2 {
            update_with_vcf_options(
                &context,
                &vcf_path,
                "test",
                VcfUpdateOptions {
                    parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                    read_metadata: true,
                    ..Default::default()
                },
            )
            .expect("should update variants and metadata");
            for (sample_name, score) in [("sample_001", 90.68), ("sample_002", 27.79)] {
                let metadata = SampleMetadata::select(conn)
                    .sample_name(sample_name)
                    .load()
                    .expect("should load sample metadata");
                assert_eq!(metadata.len(), 1);
                assert_eq!(metadata[0].key, "Score");
                assert_eq!(metadata[0].value, MetadataValue::Float(score));
            }
        }
        assert!(
            SampleMetadata::select(conn)
                .sample_name(Sample::DEFAULT_NAME)
                .load()
                .expect("should load reference metadata")
                .is_empty()
        );
    }

    #[test]
    fn test_update_vcf_metadata_matches_fixed_sample_id() {
        let context = setup_gen();
        let fixture_directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let fasta_path = fixture_directory
            .join("simple.fa")
            .to_str()
            .expect("should have UTF-8 path")
            .to_string();
        let vcf_path = fixture_directory
            .join("simple-metadata.vcf")
            .to_str()
            .expect("should have UTF-8 path")
            .to_string();
        import_fasta(
            &context,
            &fasta_path,
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import reference");
        for sample_name in ["sample_001", "custom"] {
            update_with_vcf_options(
                &context,
                &vcf_path,
                "test",
                VcfUpdateOptions {
                    fixed_genotype: "0".to_string(),
                    fixed_sample: Some(sample_name.to_string()),
                    parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                    read_metadata: true,
                    ..Default::default()
                },
            )
            .expect("should update fixed sample");
        }
        let metadata = SampleMetadata::select(context.graph().conn())
            .load()
            .expect("should load metadata");
        assert_eq!(metadata.len(), 1);
        assert_eq!(metadata[0].sample_name, "sample_001");
        assert_eq!(metadata[0].value, MetadataValue::Float(90.68));
    }

    #[test]
    fn test_parse_vcf_sample_metadata_types() {
        let input = b"##fileformat=VCFv4.2\n##SAMPLE=<ID=sample,Score=90.68,Count=42,Label=\"a,b\",Scientific=1e-3,Enabled=true,Disabled=false>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n";
        let mut reader = vcf::io::Reader::new(&input[..]);
        let header = reader.read_header().expect("should parse header");
        let metadata = parse_sample_metadata(&header).expect("should parse metadata");
        assert_eq!(
            metadata["sample"],
            vec![
                ("Score".to_string(), MetadataValue::Float(90.68)),
                ("Count".to_string(), MetadataValue::Integer(42)),
                ("Label".to_string(), MetadataValue::Text("a,b".to_string())),
                ("Scientific".to_string(), MetadataValue::Float(0.001)),
                ("Enabled".to_string(), MetadataValue::Boolean(true)),
                ("Disabled".to_string(), MetadataValue::Boolean(false)),
            ]
        );
    }

    #[test]
    fn test_parse_vcf_sample_metadata_rejects_non_finite_values() {
        for value in ["NaN", "inf", "-inf", "1e999"] {
            let input = format!(
                "##fileformat=VCFv4.2\n##SAMPLE=<ID=sample,Score={value}>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            );
            let mut reader = vcf::io::Reader::new(input.as_bytes());
            let header = reader.read_header().expect("should parse header");
            assert!(parse_sample_metadata(&header).is_err());
        }
    }

    fn setup_sample_path_changes(alternate: &str) -> (TestContext, Path, [BlockGroupChange; 2]) {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        Sample::get_or_create_child(
            conn,
            "test",
            "child",
            vec![Sample::DEFAULT_NAME.to_string()],
        )
        .unwrap();
        let block_groups = BlockGroup::get_or_create_sample_block_groups(
            conn,
            "test",
            "child",
            "m123",
            vec![Sample::DEFAULT_NAME.to_string()],
        )
        .unwrap();
        let path = Path::select(conn)
            .block_group_id(block_groups[0].id)
            .load()
            .unwrap()
            .remove(0);
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence(alternate)
            .save(conn)
            .unwrap();
        let node_id = Node::create(
            conn,
            &sequence.hash,
            &HashId::convert_str("path test variant"),
        )
        .unwrap();
        let change = BlockGroupChange {
            region: ResolvedGenRegion::from_path(conn, &path, 1, 2).unwrap(),
            path_accession: None,
            block: PathBlock {
                node_id,
                block_sequence: alternate.to_string(),
                sequence_start: 0,
                sequence_end: alternate.len() as i64,
                path_start: 1,
                path_end: 2,
                strand: Strand::Forward,
            },
            chromosome_index: 0,
            phased: 0,
            preserve_chromosome_index: None,
        };
        let mut adjacent_change = change.clone();
        adjacent_change.region.start = 2;
        adjacent_change.region.end = 3;
        adjacent_change.block.path_start = 2;
        adjacent_change.block.path_end = 3;
        let changes = [change, adjacent_change];
        (context, path, changes)
    }

    fn assert_sample_path_edges_unchanged(
        conn: &GraphConnection,
        path: &Path,
        changes: &[BlockGroupChange],
    ) -> Result<(), VcfError> {
        let edges_before = Edge::select(conn)
            .load()
            .unwrap()
            .into_iter()
            .collect::<HashSet<_>>();
        let associations_before = BlockGroupEdge::select(conn)
            .load()
            .unwrap()
            .into_iter()
            .collect::<HashSet<_>>();
        let result = record_sample_path(conn, path, changes);
        assert_eq!(
            Edge::select(conn)
                .load()
                .unwrap()
                .into_iter()
                .collect::<HashSet<_>>(),
            edges_before
        );
        assert_eq!(
            BlockGroupEdge::select(conn)
                .load()
                .unwrap()
                .into_iter()
                .collect::<HashSet<_>>(),
            associations_before
        );
        result
    }

    fn assert_sample_path_inference_rejected(
        conn: &GraphConnection,
        path: &Path,
        changes: &[BlockGroupChange],
    ) {
        let original_edge_ids = Path::edge_ids_for_path(conn, &path.id, None);
        assert!(matches!(
            assert_sample_path_edges_unchanged(conn, path, changes),
            Err(VcfError::PathInference(_))
        ));
        assert_eq!(
            Path::edge_ids_for_path(conn, &path.id, None),
            original_edge_ids
        );
    }

    #[test]
    fn test_record_sample_path_rejects_missing_connections() {
        for alternate in ["C", ""] {
            let (context, path, changes) = setup_sample_path_changes(alternate);
            assert_sample_path_inference_rejected(context.graph().conn(), &path, &changes);
        }
    }

    #[test]
    fn test_record_sample_path_rejects_edges_outside_child_block_group() {
        for alternate in ["C", ""] {
            let (context, path, changes) = setup_sample_path_changes(alternate);
            let conn = context.graph().conn();
            // Database edges must also belong to the child to qualify as connections.
            let parent_tree = path.intervaltree(conn).unwrap();
            let planned = changes
                .iter()
                .flat_map(|change| BlockGroup::set_up_new_edges(change, &parent_tree).unwrap())
                .collect::<Vec<_>>();
            Edge::bulk_create(
                conn,
                &planned
                    .iter()
                    .map(|edge| edge.edge_data)
                    .collect::<Vec<_>>(),
            );
            assert_sample_path_inference_rejected(conn, &path, &changes);
        }
    }

    #[test]
    fn test_record_sample_path_uses_existing_child_connections() {
        for alternate in ["C", ""] {
            let (context, path, changes) = setup_sample_path_changes(alternate);
            let conn = context.graph().conn();
            BlockGroup::insert_changes(conn, context.workspace(), &changes, None, 0).unwrap();
            assert_sample_path_edges_unchanged(conn, &path, &changes).unwrap();
            let blocks = path.coordinate_blocks(conn, None);
            assert!(
                blocks
                    .iter()
                    .any(|block| !is_terminal(block.node_id) && block.path_start == block.path_end)
            );
            assert_eq!(
                path.length(conn, None).unwrap(),
                32 + 2 * alternate.len() as i64
            );
            let tree = path.intervaltree(conn).unwrap();
            assert_eq!(tree.query_point(1).count(), 1);
            assert_eq!(
                path.sequence(conn, context.workspace(), None).unwrap(),
                if alternate.is_empty() {
                    "AGATCGATCGATCGATCGGGAACACACAGAGA"
                } else {
                    "ACCGATCGATCGATCGATCGGGAACACACAGAGA"
                }
            );
        }
    }

    #[test]
    fn test_vcf_path_connects_adjacent_variants_through_parent_junction() {
        assert_sample_path(
            "m123\t2\t.\tT\tC\t.\t.\t.\tGT\t1/1\nm123\t3\t.\tC\tG\t.\t.\t.\tGT\t1/1\n",
            "",
            "ACGGATCGATCGATCGATCGGGAACACACAGAGA",
        );
    }

    #[test]
    fn test_vcf_sample_paths() {
        let cases = [
            ("1/1", "1/1", "1/1", "ACCGGGAGATCGATCGATCGGGAACACACAGAGA"),
            ("1", "1", "1", "ACCGGGAGATCGATCGATCGGGAACACACAGAGA"),
            ("0/0", "0/0", "0/0", "ATCGATCGATCGATCGATCGGGAACACACAGAGA"),
            ("0/1", "1/1", "1/1", ""),
            ("1/2", "1/1", "1/1", ""),
            ("./1", "1/1", "1/1", ""),
            (".", "1/1", "1/1", ""),
            (".", ".", ".", ""),
            ("0/1", "0/1", "0/1", ""),
        ];
        for (first, second, third, expected) in cases {
            let records = format!(
                "m123\t2\t.\tT\tC,G\t.\t.\t.\tGT\t{first}\nm123\t4\t.\tG\tGGG\t.\t.\t.\tGT\t{second}\nm123\t5\t.\tATC\tA\t.\t.\t.\tGT\t{third}\n"
            );
            assert_sample_path(&records, "", expected);
        }
    }

    fn assert_sample_path(records: &str, fixed_genotype: &str, expected: &str) {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let vcf_path = directory.path().join("paths.vcf");
        std::fs::write(&vcf_path, format!(
            "##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n{records}"
        )).unwrap();
        let result = update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                fixed_genotype: fixed_genotype.to_string(),
                fixed_sample: Some("sample".to_string()),
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                create_homozygous_paths: true,
                ..VcfUpdateOptions::default()
            },
        );
        if expected.is_empty() {
            assert!(
                matches!(result, Err(VcfError::PathInference(_))),
                "records: {records}, result: {result:?}"
            );
            return;
        }
        result.unwrap();
        let paths = Path::query_for_collection_and_sample(conn, "test", "sample");
        assert_eq!(paths.len(), 1);
        assert_eq!(
            paths[0].sequence(conn, context.workspace(), None).unwrap(),
            expected,
            "records: {records}, fixed genotype: {fixed_genotype}"
        );
        let parent_paths =
            Path::query_for_collection_and_sample(conn, "test", Sample::DEFAULT_NAME);
        assert_eq!(
            parent_paths[0]
                .sequence(conn, context.workspace(), None)
                .unwrap(),
            "ATCGATCGATCGATCGATCGGGAACACACAGAGA"
        );
    }

    #[test]
    fn test_vcf_path_boundaries_and_duplicate_calls() {
        let records = "m123\t1\t.\tA\tC\t.\t.\t.\tGT\t1/1\nm123\t1\t.\tA\tC\t.\t.\t.\tGT\t1/1\nm123\t34\t.\tA\tAT\t.\t.\t.\tGT\t1/1\n";
        assert_sample_path(records, "", "CTCGATCGATCGATCGATCGGGAACACACAGAGAT");
        assert_sample_path(records, "1/1", "CTCGATCGATCGATCGATCGGGAACACACAGAGAT");
        assert_sample_path(records, "0/1", "");
    }

    #[test]
    fn test_vcf_alleles_are_trimmed_only_when_they_share_their_first_base() {
        let cases = [
            ("11\t.\tC\tGA", "ATCGATCGATGAGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tT\tAC", "ATCGATCGAACCGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tTC\tA", "ATCGATCGAAGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tTC\tTGA", "ATCGATCGATGAGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tT\tTG", "ATCGATCGATGCGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tT\ttG", "ATCGATCGATGCGATCGATCGGGAACACACAGAGA"),
            ("10\t.\tTC\tT", "ATCGATCGATGATCGATCGGGAACACACAGAGA"),
        ];
        for (change, expected) in cases {
            let record = format!("m123\t{change}\t.\t.\t.\tGT\t1/1\n");
            assert_sample_path(&record, "", expected);
            assert_sample_path(&record, "1/1", expected);
        }
    }

    #[test]
    fn test_vcf_path_conflicting_and_unsupported_calls() {
        for record in [
            "m123\t2\t.\tT\tG\t.\t.\t.\tGT\t1/1\n",
            "m123\t2\t.\tT\tC\t.\t.\t.\tGT\t0/0\n",
            "m123\t1\t.\tATC\tA\t.\t.\t.\tGT\t1/1\n",
            "m123\t5\t.\tA\t<DEL>\t.\t.\t.\tGT\t1/1\n",
            "m123\t5\t.\tA\t*\t.\t.\t.\tGT\t1/1\n",
        ] {
            let records = format!("m123\t2\t.\tT\tC\t.\t.\t.\tGT\t1/1\n{record}");
            assert_sample_path(&records, "", "");
        }
    }

    /// The VCF 4.5 spec's worked examples: a symbolic record covers the bases after POS, so
    /// POS=100 with SVLEN=30 is positions 101-130, and `TGC -> T` is the same deletion as
    /// `<DEL>` with SVLEN=2. Spans are zero-based and end-exclusive, like the edits they become.
    #[test]
    fn test_symbolic_span_follows_vcf_4_5_examples() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/spans_v45.vcf");
        let mut reader = vcf::io::reader::Builder::default()
            .build_from_path(path)
            .unwrap();
        let header = reader.read_header().unwrap();
        let spans = reader
            .records()
            .map(|record| {
                let record = record.unwrap();
                let alternate_bases = record.alternate_bases();
                let alternate = alternate_bases.iter().next().unwrap().unwrap();
                let span = if alternate.starts_with('<') {
                    symbolic_span(&record, &header).unwrap()
                } else {
                    // Sequence records keep the padding base in REF, so the span starts after it.
                    (
                        record.variant_start().unwrap().unwrap().get() as i64,
                        record.variant_end(&header).unwrap().get() as i64,
                    )
                };
                (record.ids().as_ref().to_string(), span)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            spans,
            vec![
                ("cnv".to_string(), (100, 130)),
                ("tandem".to_string(), (100, 103)),
                ("del_sequence".to_string(), (2, 4)),
                ("del_symbolic".to_string(), (2, 4)),
            ]
        );
    }

    /// noodles' `variant_end` counts SVLEN from POS, so for VCF 4.5 symbolic records it is one
    /// short of the spec's interval (129 vs 130, 102 vs 103, 3 vs 4). This pins that behavior so
    /// a noodles fix fails here, which is the cue to drop `symbolic_span` for `variant_end`.
    #[test]
    fn test_noodles_variant_end_is_one_short_for_vcf_4_5_symbolic_records() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/spans_v45.vcf");
        let mut reader = vcf::io::reader::Builder::default()
            .build_from_path(path)
            .unwrap();
        let header = reader.read_header().unwrap();
        let ends = reader
            .records()
            .map(|record| {
                let record = record.unwrap();
                (
                    record.ids().as_ref().to_string(),
                    record.variant_end(&header).unwrap().get(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            ends,
            vec![
                ("cnv".to_string(), 129),
                ("tandem".to_string(), 102),
                ("del_sequence".to_string(), 4),
                ("del_symbolic".to_string(), 3),
            ]
        );
    }

    #[test]
    fn test_vcf_path_tandem_duplication() {
        let tandem = "m123\t12\t.\tG\t<DUP:TANDEM>\t.\t.\tEND=15\tGT\t1/1\n";
        assert_sample_path(tandem, "", "ATCGATCGATCGATCATCGATCGGGAACACACAGAGA");
        // The padding base is outside the copied span, so a call on it does not conflict.
        let with_padding_call = format!("m123\t12\t.\tG\tC\t.\t.\t.\tGT\t1/1\n{tandem}");
        assert_sample_path(
            &with_padding_call,
            "",
            "ATCGATCGATCCATCATCGATCGGGAACACACAGAGA",
        );
        // A call inside the copied span conflicts with the duplication.
        let with_inside_call = format!("{tandem}m123\t14\t.\tC\tG\t.\t.\t.\tGT\t1/1\n");
        assert_sample_path(&with_inside_call, "", "");
        // Without END or SVLEN the span is unknown, so the path cannot be inferred.
        assert_sample_path("m123\t12\t.\tG\t<DUP:TANDEM>\t.\t.\t.\tGT\t1/1\n", "", "");
    }

    #[test]
    fn test_update_fasta_with_vcf() -> Result<(), VcfError> {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/simple.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let _operation = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )?;
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, Sample::DEFAULT_NAME).id,
                false,
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
        // `G1` genotype has no changes
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "G1").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
        // `foo` is homozygous for the first variant and does not contain the second
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "foo").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCATCGATCGATCGATCGGGAACACACAGAGA".to_string(),])
        );

        Ok(())
    }

    #[test]
    fn test_update_fasta_with_complex_vcf() {
        let context = setup_gen();
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/vcfs/complex.vcf");
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let _operation = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, Sample::DEFAULT_NAME).id,
                false,
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
        // `bar` sample has the refrence + a deletion of the C
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "bar").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(vec![
                "ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCGATCGATGATCGATCGGGAACACACAGAGA".to_string()
            ])
        );
        // `baz` sample has a deletion of CG and an insertion of A
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "baz").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(vec![
                "ATCGATCGATATCGATCGGGAACACACAGAGA".to_string(),
                "ATCGATCGATCAGATCGATCGGGAACACACAGAGA".to_string(),
            ])
        );
    }

    #[test]
    fn test_update_fasta_with_vcf_custom_genotype() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/general.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();
        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let _operation = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0/1".to_string(),
            Some("sample 1"),
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, Sample::DEFAULT_NAME).id,
                false,
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "sample 1").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(
                [
                    "ATCGATCGATAGAGATCGATCGGGAACACACAGAGA",
                    "ATCATCGATAGAGATCGATCGGGAACACACAGAGA",
                    "ATCGATCGATCGATCGATCGGGAACACACAGAGA",
                    "ATCATCGATCGATCGATCGGGAACACACAGAGA"
                ]
                .iter()
                .map(|v| v.to_string())
            )
        );
    }

    #[test]
    fn test_update_fasta_with_vcf_homozygous_custom_genotype() {
        let context = setup_gen();
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/general.vcf");
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "1/1".to_string(),
            Some("sample 1"),
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "sample 1").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCATCGATAGAGATCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    #[test]
    fn test_error_when_vcf_has_changes_out_of_bounds() {
        let context = setup_gen();
        let _conn = context.graph().conn();

        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let vcf_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/vcfs/out_of_bounds.vcf");
        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let res = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0/1".to_string(),
            Some("sample 1"),
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        );
        assert!(matches!(
            res,
            Err(VcfError::BlockGroupError(
                BlockGroupError::ChangeOutOfBounds(_)
            ))
        ));
    }

    #[test]
    fn test_handles_missing_allele() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/simple_missing_allele.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();
        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let _operation = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "unknown").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(
                ["ATCGATCGATAGACGATCGATCGGGAACACACAGAGA",]
                    .iter()
                    .map(|v| v.to_string())
            )
        );
    }

    #[test]
    fn test_handles_overlap_allele() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/simple_overlap.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();
        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "foo").id,
                false
            )
            .unwrap(),
            HashSet::from_iter(
                ["ATCATCGATCGATCGATCGGGAACACACAGAGA",]
                    .iter()
                    .map(|v| v.to_string())
            )
        );
    }

    /// The `1/3` call applies `<CN0>` as a deletion of REF on one chromatid and skips `<CN3>`.
    #[test]
    fn test_parses_cnvs() {
        let context = setup_gen();
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple_cnv.vcf");
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "foo").id,
                true
            )
            .unwrap(),
            HashSet::from(["ATCGATCGATCGGATCGGGAACACACAGAGA".to_string()])
        );
    }

    fn sequences_after_dup_vcf(fixture: &str) -> HashSet<String> {
        let context = setup_gen();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let conn = context.graph().conn();
        let collection = "test".to_string();
        import_fasta(
            &context,
            &fixtures.join("simple.fa").to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &fixtures.join(fixture).to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        BlockGroup::get_all_sequences(
            conn,
            context.workspace(),
            &get_sample_bg(conn, &collection, "dup").id,
            true,
        )
        .unwrap()
    }

    /// `<DUP:TANDEM>` is the one duplication that says the extra copy sits next to the original.
    /// Before VCF 4.5 the copied span is POS+1 through END, after the padding base.
    #[test]
    fn test_applies_tandem_duplication_with_end() {
        assert_eq!(
            sequences_after_dup_vcf("simple_dup_tandem_end.vcf"),
            HashSet::from(["ATCGATCGATCGATCATCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    /// From VCF 4.5 the copied span is the `SVLEN` bases after the padding base, with no `END`.
    #[test]
    fn test_applies_tandem_duplication_with_svlen() {
        assert_eq!(
            sequences_after_dup_vcf("simple_dup_tandem_svlen.vcf"),
            HashSet::from(["ATCGATCGATCGATCATCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    /// A `<CN2>` only gives a copy count, so it is skipped even when REF could be repeated.
    #[test]
    fn test_skips_copy_number_gain_without_location() {
        assert_eq!(
            sequences_after_dup_vcf("simple_cn2_untagged.vcf"),
            HashSet::from(["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    /// A `<CN2>` with an END span only says the haplotype carries two copies of POS+1..END, not
    /// where the second copy sits. REF is the single padding base, so repeating REF would replace
    /// the span with `AA` and delete it instead. The record is skipped like other symbolic alleles.
    #[test]
    fn test_skips_copy_number_gain_with_symbolic_span() {
        let context = setup_gen();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let conn = context.graph().conn();
        let collection = "test".to_string();
        import_fasta(
            &context,
            &fixtures.join("simple.fa").to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &fixtures
                .join("simple_cn2_span.vcf")
                .to_str()
                .unwrap()
                .to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "dup").id,
                true
            )
            .unwrap(),
            HashSet::from(["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    #[test]
    fn test_deduplicates_nodes() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/simple.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        let nodes = Node::select(conn).load().expect("should load nodes");
        assert_eq!(nodes.len(), 5);

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            Node::select(conn).load().expect("should load nodes").len(),
            5
        );
    }

    #[test]
    fn test_deduplicates_nodes_multiple_paths() {
        let context = setup_gen();
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/multiseq.vcf");
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/multiseq.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            Node::select(conn).load().expect("should load nodes").len(),
            5
        );

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        let nodes = Node::select(conn).load().expect("should load nodes");
        assert_eq!(nodes.len(), 8);

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            Node::select(conn).load().expect("should load nodes").len(),
            8
        );
    }

    #[test]
    #[cfg(feature = "benchmark")]
    #[ignore = "manual benchmark; large fixture is not stable in the all-features test suite"]
    fn test_vcf_import_benchmark() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/chr22_100k_no_samples.vcf.gz");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/chr22.fa.gz");
        let _conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        let s = time::Instant::now();
        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0|1".to_string(),
            Some("test"),
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        let elapsed = s.elapsed().as_secs();
        let max_elapsed = if cfg!(debug_assertions) { 120 } else { 20 };
        assert!(
            elapsed < max_elapsed,
            "VCF import benchmark failed: Elapsed time is {elapsed}."
        );
    }

    #[test]
    #[cfg(feature = "benchmark")]
    #[ignore = "manual benchmark; creates 100,000 variants and a sample path"]
    fn test_vcf_sample_path_benchmark() {
        let context = setup_gen();
        let directory = tempfile::tempdir().expect("should create benchmark directory");
        let fasta_path = directory.path().join("reference.fa");
        let vcf_path = directory.path().join("sample.vcf");
        let variant_count = 100_000;
        let reference = "AAAAAAAAAA".repeat(variant_count);

        // Spaced homozygous SNPs ensure every call contributes to an unambiguous path.
        // Generate fixtures and import the parent outside the timed update, as above.
        std::fs::write(&fasta_path, format!(">benchmark\n{reference}\n"))
            .expect("should write benchmark reference");
        let mut records = format!(
            "##fileformat=VCFv4.3\n##contig=<ID=benchmark,length={}>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n",
            reference.len()
        );
        for index in 0..variant_count {
            records.push_str(&format!(
                "benchmark\t{}\t.\tA\tC\t.\tPASS\t.\tGT\t1/1\n",
                index * 10 + 5
            ));
        }
        std::fs::write(&vcf_path, records).expect("should write benchmark variants");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import benchmark reference");

        let start = time::Instant::now();
        // Match the CLI transaction so individual writes do not commit catalog snapshots.
        let transaction = context
            .graph()
            .conn()
            .unchecked_transaction()
            .expect("should begin benchmark update transaction");
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                create_homozygous_paths: true,
                ..VcfUpdateOptions::default()
            },
        )
        .expect("should update benchmark sample");
        transaction
            .commit()
            .expect("should commit benchmark update");
        let elapsed = start.elapsed().as_secs_f64();
        #[cfg(feature = "profiling")]
        tracing::info!(variant_count, elapsed, "VCF sample path benchmark");

        // Verify inference actually ran, without charging sequence retrieval to the update.
        let conn = context.graph().conn();
        let paths = Path::query_for_collection_and_sample(conn, "test", "sample");
        assert_eq!(paths.len(), 1);
        assert_eq!(
            paths[0]
                .sequence(conn, context.workspace(), None)
                .expect("should read inferred sample path"),
            "AAAACAAAAA".repeat(variant_count)
        );
        let max_elapsed = if cfg!(debug_assertions) { 120.0 } else { 60.0 };
        assert!(
            elapsed < max_elapsed,
            "VCF sample path benchmark failed: Elapsed time is {elapsed:.3}s."
        );
    }

    #[test]
    fn test_creates_accession_nodes() {
        let context = setup_gen();
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/accession.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();
        assert_eq!(
            Accession::select(conn)
                .name("del1")
                .load()
                .expect("should load the named accession")
                .len(),
            1
        );

        assert_eq!(
            Accession::select(conn)
                .name("lp1")
                .load()
                .expect("should load the named accession")
                .len(),
            1
        );
    }

    #[test]
    fn test_disallows_creating_accession_nodes_that_exist() {
        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        vcf_path.push("fixtures/accession.vcf");
        let mut fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        fasta_path.push("fixtures/simple.fa");
        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        let _operation = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        assert_eq!(
            Accession::select(conn)
                .name("lp1")
                .load()
                .expect("should load the named accession")
                .len(),
            1
        );

        let mut vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // This is invalid because lp1 already exists from accession.vcf
        vcf_path.push("fixtures/accession_2_invalid.vcf");

        let err = update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            VcfError::BlockGroupError(BlockGroupError::AccessionError(
                gen_models::accession::AccessionError::Duplicate(_)
            ))
        ));
    }

    #[test]
    fn test_changes_in_child_samples() {
        let f0_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple_iterative_engineering_1.vcf");
        let f1_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple_iterative_engineering_2.vcf");
        let f2_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple_iterative_engineering_3.vcf");
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test".to_string();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &f0_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            true,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &f1_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec!["f1".to_string()],
            true,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &f2_path.to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec!["f2".to_string()],
            true,
        )
        .unwrap();

        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, Sample::DEFAULT_NAME).id,
                true,
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string()])
        );
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "f1").id,
                true
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCTCGATCGATCGCGGGAACACACAGAGA".to_string()])
        );
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "f2").id,
                true
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCTGGATCGATCGCGGAATCAGAACACACAGGA".to_string()])
        );
        assert_eq!(
            BlockGroup::get_all_sequences(
                conn,
                context.workspace(),
                &get_sample_bg(conn, &collection, "f3").id,
                true
            )
            .unwrap(),
            HashSet::from_iter(vec!["ATCGGGATCGATCGCTCAGAACACACAGGA".to_string()])
        );
    }

    #[test]
    fn test_update_vcf_uses_lineage_parent_when_parent_sample_is_omitted() {
        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.vcf");

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            "reference",
            None,
            None,
        )
        .unwrap();

        Sample::get_or_create(
            conn,
            gen_models::sample::NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();
        SampleLineage::create(conn, "reference", "child").unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0/1".to_string(),
            Some("child"),
            vec![],
            false,
        )
        .unwrap();

        let child_sequences = BlockGroup::get_all_sequences(
            conn,
            context.workspace(),
            &get_sample_bg(conn, &collection, "child").id,
            true,
        )
        .unwrap();
        assert_eq!(
            child_sequences,
            HashSet::from_iter(vec![
                "ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCATCGATCGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCGATCGATAGACGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCATCGATAGACGATCGATCGGGAACACACAGAGA".to_string()
            ])
        );
    }

    #[test]
    fn test_update_vcf_with_parents_having_same_reference_names() {
        // Ensure if we have a child sample with multiple parents with the same contig names it works
        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.vcf");

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            "parent-a",
            None,
            None,
        )
        .unwrap();

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            "parent-b",
            None,
            None,
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0/1".to_string(),
            Some("child"),
            vec!["parent-a".to_string(), "parent-b".to_string()],
            false,
        )
        .unwrap();

        let child_sequences = BlockGroup::get_all_sequences(
            conn,
            context.workspace(),
            &get_sample_bg(conn, &collection, "child").id,
            true,
        )
        .unwrap();
        assert_eq!(
            child_sequences,
            HashSet::from_iter(vec![
                "ATCGATCGATCGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCATCGATCGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCGATCGATAGACGATCGATCGGGAACACACAGAGA".to_string(),
                "ATCATCGATAGACGATCGATCGGGAACACACAGAGA".to_string()
            ])
        );
    }

    #[test]
    fn test_update_vcf_does_not_overwrite_parent_lineage_for_existing_sample() {
        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.vcf");

        import_fasta(
            &context,
            &fasta_path.to_str().unwrap().to_string(),
            &collection,
            "reference",
            None,
            None,
        )
        .unwrap();

        Sample::get_or_create(
            conn,
            gen_models::sample::NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();

        update_with_vcf(
            &context,
            &vcf_path.to_str().unwrap().to_string(),
            &collection,
            "0/1".to_string(),
            Some("child"),
            vec!["reference".to_string()],
            false,
        )
        .unwrap();

        assert!(SampleLineage::get_parents(conn, "child", None).is_empty());
    }

    /// Separated deletions from one VCF spell the sequence with both deleted regions removed.
    #[test]
    fn test_separated_deletions_in_one_vcf_add_each_deletion_and_their_combination() {
        let context = setup_gen();
        let collection = "test".to_string();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        import_fasta(
            &context,
            &fixtures.join("simple.fa").to_str().unwrap().to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &fixtures
                .join("simple_separated_deletions.vcf")
                .to_str()
                .unwrap()
                .to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        let conn = context.graph().conn();
        let block_group = get_sample_bg(conn, &collection, "separated");
        let sequences =
            BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, false)
                .unwrap();
        assert_eq!(
            sequences,
            HashSet::from(["ATCGATCGAGCGATCGGGAACACACAGAGA".to_string()])
        );
    }

    /// Every single-record change at every genotype, imported through the VCF path so the edges
    /// are exactly what users store. The crawler's reachability must agree with what the eager
    /// graph keeps after pruning, for every block of the stored graph.
    #[test]
    fn test_vcf_single_changes_are_reachable_exactly_where_pruning_keeps_them() {
        let changes = [
            ("snp", "10\t.\tT\tG"),
            ("insertion", "10\t.\tT\tTG"),
            ("deletion", "9\t.\tAT\tA"),
            ("replacement", "9\t.\tAT\tGCC"),
        ];
        let genotypes = ["0/1", "1/0", "1/1", "0|1", "1|0", "1|1"];
        let mut problems = Vec::new();
        for (change_name, change) in changes {
            for genotype in genotypes {
                let context = setup_gen();
                let conn = context.graph().conn();
                let fasta_path =
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
                import_fasta(
                    &context,
                    &fasta_path.to_string_lossy().into_owned(),
                    "test",
                    Sample::DEFAULT_NAME,
                    None,
                    None,
                )
                .expect("should import reference");
                let directory = tempfile::tempdir().expect("should create temporary directory");
                let vcf_path = directory.path().join("change.vcf");
                std::fs::write(
                    &vcf_path,
                    format!("##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\nm123\t{change}\t.\t.\t.\tGT\t{genotype}\n"),
                )
                .expect("should write VCF");
                update_with_vcf_options(
                    &context,
                    &vcf_path.to_string_lossy().into_owned(),
                    "test",
                    VcfUpdateOptions {
                        fixed_genotype: genotype.to_string(),
                        fixed_sample: Some("sample".to_string()),
                        parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                        ..VcfUpdateOptions::default()
                    },
                )
                .expect("should apply the change");

                let block_group = get_sample_bg(conn, "test", "sample");
                let everything =
                    BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None)
                        .expect("should build the stored graph");
                let mut pruned = everything.clone();
                BlockGroup::prune_graph(&mut pruned);
                let mut crawler = PortCrawler::new(block_group.id, true);
                for node in everything.nodes() {
                    let reachable = crawler
                        .is_reachable(conn, node)
                        .expect("should check reachability");
                    if reachable != pruned.contains_node(node) {
                        problems.push(format!(
                            "{change_name} {genotype}: {node:?} reachable={reachable} but pruning keeps={}",
                            pruned.contains_node(node)
                        ));
                    }
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// Imports records for one sample into `simple.fa` and returns every sequence of its graph.
    fn adjacent_variant_sequences(records: &str) -> HashSet<String> {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import reference");
        let directory = tempfile::tempdir().expect("should create temporary directory");
        let vcf_path = directory.path().join("adjacent.vcf");
        std::fs::write(&vcf_path, format!(
            "##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n{records}"
        ))
        .expect("should write VCF");
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                ..VcfUpdateOptions::default()
            },
        )
        .expect("should apply the records");
        let block_group = get_sample_bg(conn, "test", "sample");
        BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true)
            .expect("should list sample sequences")
    }

    /// An insertion followed by a change to the next base, with every sequence the sample's graph
    /// should spell. The graph does not track phase, so heterozygous calls also combine the edits.
    #[test]
    fn test_vcf_insertion_and_adjacent_variant_spell_exactly_the_called_sequences() {
        let reference = "ATCGATCGATCGATCGATCGGGAACACACAGAGA";
        let insertion = "ATCGATCGATGCGATCGATCGGGAACACACAGAGA";
        let substitution = "ATCGATCGATAGATCGATCGGGAACACACAGAGA";
        let insertion_substitution = "ATCGATCGATGAGATCGATCGGGAACACACAGAGA";
        let deletion = "ATCGATCGATGATCGATCGGGAACACACAGAGA";
        let insertion_deletion = "ATCGATCGATGGATCGATCGGGAACACACAGAGA";
        let all_substitutions = [reference, insertion, substitution, insertion_substitution];
        let all_deletions = [reference, insertion, deletion, insertion_deletion];
        let substitution_record = "11\t.\tC\tA";
        let deletion_record = "10\t.\tTC\tT";
        let cases: [(&str, &str, &str, &[&str]); 10] = [
            ("1/1", substitution_record, "1/1", &[insertion_substitution]),
            (
                "1|1",
                substitution_record,
                "0|1",
                &[insertion, insertion_substitution],
            ),
            (
                "1|0",
                substitution_record,
                "1|1",
                &[substitution, insertion_substitution],
            ),
            (
                "1|0",
                substitution_record,
                "0|1",
                &[insertion, substitution, insertion_substitution],
            ),
            ("1|0", substitution_record, "1|0", &all_substitutions),
            ("0|1", substitution_record, "0|1", &all_substitutions),
            ("0/1", substitution_record, "0/1", &all_substitutions),
            ("1/1", deletion_record, "1/1", &[insertion_deletion]),
            ("1|0", deletion_record, "1|0", &all_deletions),
            ("0|1", deletion_record, "0|1", &all_deletions),
        ];
        for (insertion_genotype, second_record, second_genotype, expected) in cases {
            let records = format!(
                "m123\t10\t.\tT\tTG\t.\t.\t.\tGT\t{insertion_genotype}\nm123\t{second_record}\t.\t.\t.\tGT\t{second_genotype}\n"
            );
            assert_eq!(
                adjacent_variant_sequences(&records),
                expected.iter().map(ToString::to_string).collect(),
                "records: {records}"
            );
        }
    }

    /// A later import in reference coordinates can describe the same site again, replacing an
    /// earlier insertion. Its edge looks like a substitution beside that insertion, so only its age
    /// shows that it wins, which samples copying these edges must keep.
    #[test]
    fn test_vcf_later_replacement_of_an_insertion_wins_in_descendant_samples() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import reference");
        let directory = tempfile::tempdir().expect("should create temporary directory");
        let updates = [
            (
                Sample::DEFAULT_NAME,
                "parent",
                "10\t.\tT\tTG",
                "ATCGATCGATGCGATCGATCGGGAACACACAGAGA",
            ),
            (
                Sample::DEFAULT_NAME,
                "parent",
                "11\t.\tCG\tTT",
                "ATCGATCGATTTATCGATCGGGAACACACAGAGA",
            ),
            (
                "parent",
                "child",
                "31\t.\tG\tT",
                "ATCGATCGATTTATCGATCGGGAACACACATAGA",
            ),
        ];
        for (update, (parent, sample, change, expected)) in updates.into_iter().enumerate() {
            let vcf_path = directory.path().join(format!("{update}.vcf"));
            std::fs::write(&vcf_path, format!(
                "##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\nm123\t{change}\t.\t.\t.\tGT\t1/1\n"
            ))
            .expect("should write VCF");
            update_with_vcf_options(
                &context,
                &vcf_path.to_string_lossy().into_owned(),
                "test",
                VcfUpdateOptions {
                    parent_samples: vec![parent.to_string()],
                    ..VcfUpdateOptions::default()
                },
            )
            .expect("should apply the change");
            let block_group = get_sample_bg(conn, "test", sample);
            assert_eq!(
                BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true)
                    .expect("should list sample sequences"),
                HashSet::from([expected.to_string()]),
                "update {update} of sample {sample}"
            );
        }
    }

    #[test]
    fn test_vcf_path_applies_an_insertion_before_the_substitution_after_it() {
        for (substitution, expected) in [
            ("11\t.\tC\tA", "ATCGATCGATGAGATCGATCGGGAACACACAGAGA"),
            ("11\t.\tCG\tAA", "ATCGATCGATGAAATCGATCGGGAACACACAGAGA"),
        ] {
            let records = format!(
                "m123\t10\t.\tT\tTG\t.\t.\t.\tGT\t1/1\nm123\t{substitution}\t.\t.\t.\tGT\t1/1\n"
            );
            assert_sample_path(&records, "", expected);
        }
    }

    #[test]
    fn test_vcf_changes_in_separate_apply_chunks_share_created_on() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let directory = tempfile::tempdir().unwrap();
        // Each 1/1 row is two changes, so the filler rows fill the first apply chunk up to the
        // insertion and the adjacent SNP starts the second chunk.
        let filler_rows = VCF_CHANGE_APPLY_CHUNK_SIZE / 2 - 1;
        let reference = "ACG".repeat(filler_rows + 10);
        let fasta_path = directory.path().join("chunked.fa");
        std::fs::write(&fasta_path, format!(">chr\n{reference}\n")).unwrap();
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let mut vcf = format!(
            "##fileformat=VCFv4.3\n##contig=<ID=chr,length={length}>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n",
            length = reference.len()
        );
        let mut expected = reference.chars().map(String::from).collect::<Vec<_>>();
        for row in 0..filler_rows {
            vcf.push_str(&format!(
                "chr\t{}\t.\tA\tT\t.\t.\t.\tGT\t1/1\n",
                3 * row + 1
            ));
            expected[3 * row] = "T".to_string();
        }
        let insertion = 3 * filler_rows + 2;
        vcf.push_str(&format!("chr\t{insertion}\t.\tC\tCT\t.\t.\t.\tGT\t1/1\n"));
        vcf.push_str(&format!(
            "chr\t{}\t.\tG\tA\t.\t.\t.\tGT\t1/1\n",
            insertion + 1
        ));
        expected[insertion - 1] = "CT".to_string();
        expected[insertion] = "A".to_string();
        let vcf_path = directory.path().join("chunked.vcf");
        std::fs::write(&vcf_path, vcf).unwrap();
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                fixed_genotype: "1/1".to_string(),
                fixed_sample: Some("sample".to_string()),
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                ..VcfUpdateOptions::default()
            },
        )
        .unwrap();

        // The insertion and the SNP leave the same junction. They only tie for newest when the
        // whole import shares one `created_on`; otherwise pruning drops one and strands the rest.
        let block_group = get_sample_bg(conn, "test", "sample");
        let sequences =
            BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true)
                .unwrap();
        let expected = expected.concat();
        let tails = sequences
            .iter()
            .map(|sequence| &sequence[sequence.len() - 30..])
            .collect::<Vec<_>>();
        assert!(sequences.contains(&expected), "{tails:?}");
    }

    fn heterozygous_snp_sequences(vcf_name: &str) -> HashSet<String> {
        let context = setup_gen();
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let conn = context.graph().conn();
        let collection = "test".to_string();

        import_fasta(
            &context,
            &fixtures
                .join("first_haplotype_variant.fa")
                .to_str()
                .unwrap()
                .to_string(),
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf(
            &context,
            &fixtures.join(vcf_name).to_str().unwrap().to_string(),
            &collection,
            "".to_string(),
            None,
            vec![Sample::DEFAULT_NAME.to_string()],
            false,
        )
        .unwrap();

        BlockGroup::get_all_sequences(
            conn,
            context.workspace(),
            &get_sample_bg(conn, &collection, "S").id,
            false,
        )
        .unwrap()
    }

    #[test]
    fn test_heterozygous_snp_alt_on_second_copy_keeps_both_alleles() {
        assert_eq!(
            heterozygous_snp_sequences("second_haplotype_variant.vcf"),
            HashSet::from_iter(["AAGAAAAAAA".to_string(), "AACAAAAAAA".to_string()])
        );
    }

    #[test]
    fn test_heterozygous_snp_alt_on_first_copy_keeps_both_alleles() {
        assert_eq!(
            heterozygous_snp_sequences("first_haplotype_variant.vcf"),
            HashSet::from_iter(["AAGAAAAAAA".to_string(), "AACAAAAAAA".to_string()])
        );
    }

    #[test]
    fn test_heterozygous_snp_alt_on_third_copy_keeps_both_alleles() {
        assert_eq!(
            heterozygous_snp_sequences("third_haplotype_variant.vcf"),
            HashSet::from_iter(["AAGAAAAAAA".to_string(), "AACAAAAAAA".to_string()])
        );
    }

    #[test]
    fn test_vcf_partially_overlapping_homozygous_deletions_stay_reachable() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let vcf_path = directory.path().join("overlap.vcf");
        std::fs::write(&vcf_path, "##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">\n##ALT=<ID=CN0,Description=\"Deletion\">\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\nm123\t5\t.\tC\t<CN0>\t.\t.\tEND=15\tGT\t1/1\nm123\t10\t.\tT\t<CN0>\t.\t.\tEND=22\tGT\t1/1\n").unwrap();
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                fixed_genotype: "1/1".to_string(),
                fixed_sample: Some("sample".to_string()),
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                ..VcfUpdateOptions::default()
            },
        )
        .unwrap();

        // Both deletions apply to the reference together, so the sample keeps only the bases
        // before the first and after the second.
        let block_group = get_sample_bg(conn, "test", "sample");
        let sequences =
            BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true)
                .unwrap();
        let reference = "ATCGATCGATCGATCGATCGGGAACACACAGAGA";
        let expected = format!("{}{}", &reference[..4], &reference[22..]);
        assert!(sequences.contains(&expected), "{sequences:?}");
    }

    #[test]
    fn test_vcf_deletion_overlapped_by_replacement_stays_reachable() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fixture_directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let fasta_path = fixture_directory.join("homopolymer_overlap.fa");
        let vcf_path = fixture_directory.join("homopolymer_overlap.vcf");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                fixed_genotype: "1/1".to_string(),
                fixed_sample: Some("sample".to_string()),
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                ..VcfUpdateOptions::default()
            },
        )
        .unwrap();

        // `TAAAAA>T` deletes [22, 27) and `AAAAAG>AAAAAGAAAAG` replaces [26, 31) after its padding
        // base, so the deletion removes the replacement's first base. Applied together, the
        // sample keeps the bases before the deletion, the replacement and the bases after it.
        let block_group = get_sample_bg(conn, "test", "sample");
        let sequences =
            BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true)
                .unwrap();
        let reference = "CTCCTGGCGGAAACTTCCCTTTAAAAAAAAGAAAAGAAAAGAAAAGCAACAGCACTTTTG";
        let expected = format!("{}AAAAGAAAAG{}", &reference[..22], &reference[31..]);
        assert_eq!(sequences, HashSet::from([expected]));
    }

    /// Applies `rows` for the VCF sample `sample` on top of `simple.fa` and spells its sequences.
    fn overlap_sample_sequences(rows: &str) -> HashSet<String> {
        let context = setup_gen();
        let conn = context.graph().conn();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        import_fasta(
            &context,
            &fasta_path.to_string_lossy().into_owned(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let vcf_path = directory.path().join("overlap.vcf");
        std::fs::write(&vcf_path, format!("##fileformat=VCFv4.3\n##contig=<ID=m123,length=34>\n##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n{rows}")).unwrap();
        update_with_vcf_options(
            &context,
            &vcf_path.to_string_lossy().into_owned(),
            "test",
            VcfUpdateOptions {
                parent_samples: vec![Sample::DEFAULT_NAME.to_string()],
                ..VcfUpdateOptions::default()
            },
        )
        .unwrap();
        let block_group = get_sample_bg(conn, "test", "sample");
        BlockGroup::get_all_sequences(conn, context.workspace(), &block_group.id, true).unwrap()
    }

    #[test]
    fn test_vcf_overlapping_edit_groups_spell_every_edit_together() {
        let reference = "ATCGATCGATCGATCGATCGGGAACACACAGAGA";
        // An edit of [start, end) after its padding base, replaced by `inserted`.
        let row = |(start, end, inserted): &(usize, usize, &str)| {
            format!(
                "m123\t{start}\t.\t{}\t{}{inserted}\t.\t.\t.\tGT\t1/1\n",
                &reference[start - 1..*end],
                &reference[start - 1..*start]
            )
        };
        let cases = [
            (
                "three deletions",
                [(4, 12, ""), (8, 16, ""), (10, 20, "")],
                "ATCGGGAACACACAGAGA",
            ),
            (
                "replacement between deletions",
                [(4, 12, ""), (8, 16, "GGG"), (10, 20, "")],
                "ATCGGGGGGAACACACAGAGA",
            ),
            (
                "deletion between replacements",
                [(4, 12, "TTT"), (8, 16, ""), (10, 20, "CCC")],
                "ATCGTTTCCCGGAACACACAGAGA",
            ),
            (
                "chain with disjoint ends",
                [(4, 10, ""), (8, 16, "GG"), (14, 20, "")],
                "ATCGGGGGAACACACAGAGA",
            ),
            (
                "three replacements",
                [(4, 10, "TT"), (8, 16, "GG"), (14, 20, "CC")],
                "ATCGTTGGCCGGAACACACAGAGA",
            ),
            (
                "second inside the first",
                [(4, 20, ""), (8, 12, ""), (16, 24, "")],
                "ATCGCACACAGAGA",
            ),
        ];
        let four_edit_cases = [
            (
                "four deletions in a chain",
                [(4, 10, ""), (8, 14, ""), (12, 18, ""), (16, 22, "")],
                "ATCGAACACACAGAGA",
            ),
            (
                "alternating deletions and replacements",
                [(4, 10, ""), (8, 14, "TT"), (12, 18, ""), (16, 22, "CC")],
                "ATCGTTCCAACACACAGAGA",
            ),
            (
                "four edits that all overlap",
                [(4, 16, "GG"), (6, 18, ""), (8, 20, "TT"), (10, 22, "")],
                "ATCGGGTTAACACACAGAGA",
            ),
            (
                "chain with a nested replacement",
                [(4, 12, ""), (6, 8, "C"), (10, 18, "AA"), (16, 22, "")],
                "ATCGAAAACACACAGAGA",
            ),
        ];
        let cases = cases
            .iter()
            .map(|(name, edits, expected)| (*name, edits.to_vec(), *expected))
            .chain(
                four_edit_cases
                    .iter()
                    .map(|(name, edits, expected)| (*name, edits.to_vec(), *expected)),
            );
        for (name, edits, expected) in cases {
            let rows = edits.iter().map(row).collect::<String>();
            let sequences = overlap_sample_sequences(&rows);
            // Every edit applies to the reference at once: the bases before the group, each
            // inserted sequence in order, and the bases after it. Phasing is not enforced, so
            // other combinations of the edits may be spelled too.
            assert!(sequences.contains(expected), "{name}: {sequences:?}");
        }
    }

    #[test]
    fn test_vcf_snp_inside_merged_deletions_on_other_chromatid_is_kept() {
        let sequences = overlap_sample_sequences(
            "m123\t4\t.\tGATCGATCG\tG\t.\t.\t.\tGT\t1|0\nm123\t8\t.\tGATCGATCG\tG\t.\t.\t.\tGT\t1|0\nm123\t11\t.\tC\tA\t.\t.\t.\tGT\t0|1\n",
        );

        // The overlapping deletions join on the first chromatid; the SNP nested in them is on
        // the second chromatid and keeps its own path.
        let reference = "ATCGATCGATCGATCGATCGGGAACACACAGAGA";
        let merged = format!("{}{}", &reference[..4], &reference[16..]);
        let snp = format!("{}A{}", &reference[..10], &reference[11..]);
        assert!(
            sequences.contains(&merged) && sequences.contains(&snp),
            "{sequences:?}"
        );
    }
}
