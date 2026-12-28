//! Annotation track loading resolves local files first and materializes remote indexes and data
//! only when the selected workflow requires them. A remote coordinate index is downloaded in full,
//! cached under `.gen/cache/annotation-indexes`, and parsed before the annotation is queried. With
//! an index and a query, the annotation is read through OpenDAL range requests; if ranged access
//! fails, the complete file is cached and the query is retried locally. Remote annotations without
//! a usable index are cached in full before parsing. Cached compressed bytes remain compressed and
//! are decoded only at the parser boundary, while downloads are streamed through checksum
//! verification and atomically published for later reuse.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    error::Error,
    fs::{self, File},
    io::{self, BufRead, BufReader, Cursor, Read, Seek, Write},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, LazyLock},
};

use flate2::read::MultiGzDecoder;
use gen_annotations::{
    projection::AnnotationSegment,
    translate::{bed::translate_bed, gff::translate_gff},
};
use gen_core::{
    AssetReadRequest, AssetReadSeek, HashId, Sha256Hash, Strand, Workspace, range::Range,
};
use gen_graph::{GraphEdge, GraphNode};
use gen_models::{
    accession::AccessionNode,
    annotations::{Annotation, AnnotationError},
    assets::{AssetUri, ChecksummedReader, LocalAssetUri},
    db::GraphConnection,
    file_types::FileTypes,
    reference_alias::ReferenceAlias,
};
use noodles::{
    bed, bgzf,
    core::{Position, Region, region::Interval},
    csi::{self, BinningIndex as _, binning_index::index::reference_sequence::bin::Chunk},
    gff, tabix,
};
use petgraph::graphmap::DiGraphMap;
use tempfile::NamedTempFile;

use crate::views::{
    annotation_files::{AnnotationAssetEntry, AnnotationFileEntry},
    annotation_groups::AnnotationGroupEntry,
    annotation_track::{AnnotationSpan, AnnotationTrack},
    block_cache::{CachedBlockReader, RecentBytes},
};

/// The records of recently read index chunks, keyed by file, reference name, chunk width and
/// chunk number.
static CHUNKS: LazyLock<RecentBytes<(Sha256Hash, String, i64, i64)>> =
    LazyLock::new(|| RecentBytes::new(64));

/// Which part of an indexed annotation file to read, in positions along the block group's
/// current path, the coordinates the file's records are written in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnnotationQuery {
    /// Every record overlapping this window.
    Window(i64, i64),
    /// The records of the index chunk holding `position` and of the chunk on each side. A
    /// viewer can't size a window from what is on screen: compact nodes are laid out by the
    /// annotations they carry, so those have to be read first.
    Around { position: i64, path_length: i64 },
}

impl AnnotationQuery {
    /// The position an [`Self::Around`] query is centered on.
    pub fn position(&self) -> Option<i64> {
        match *self {
            Self::Window(..) => None,
            Self::Around { position, .. } => Some(position),
        }
    }

    /// Whether the answer to this query will serve a reader at `position`.
    pub fn covers(&self, position: i64) -> bool {
        match *self {
            Self::Window(start, end) => start <= position && position <= end,
            Self::Around {
                position: requested,
                ..
            } => requested == position,
        }
    }
}

/// What to ask an indexed annotation file for.
struct IndexedRead<'a> {
    reference_name: &'a str,
    file_type: FileTypes,
    /// Identifies the file's content, so its chunks can be cached.
    checksum: Option<Sha256Hash>,
    query: AnnotationQuery,
}

/// The records an indexed read returned, as text, and the positions they serve: a reader that
/// leaves `covered_positions` needs another read.
struct IndexedRecords {
    bytes: Vec<u8>,
    covered_positions: (i64, i64),
}

pub struct AnnotationGroupTrackRequest<'a, W = Vec<GraphEdge>> {
    pub conn: &'a GraphConnection,
    pub history_ref: Option<&'a str>,
    pub entry: &'a AnnotationGroupEntry,
    /// The graph the viewer has loaded so far, which the annotations are clipped onto. A lazily
    /// crawled graph only carries the slices crawled so far, so segments over unloaded slices
    /// are dropped until the crawl loads them and the groups reload.
    pub projection_graph: &'a DiGraphMap<GraphNode, W>,
    /// Node IDs to restrict results to — typically the viewport's visible nodes.
    pub node_ids: &'a HashSet<HashId>,
}

/// Clip `accession_segments` (stored in per-node absolute sequence coordinates, from
/// whenever the annotation was created) onto every node currently present in the block
/// group's full graph — every branch, not just one arbitrarily selected path. Unlike
/// `gen_annotations::projection::project_annotation_segments`, coordinates stay in
/// per-node absolute space rather than being shifted into path space, matching what
/// `AnnotationSegment`/`graph_locus_from_annotation_span` expect elsewhere in the TUI and
/// Jupyter viewers.
///
/// A `node_id` is stable across later edits, so scanning every node for one whose
/// `node_id` overlaps a stored segment already produces one clipped segment per
/// surviving fragment, with no segment at all over whatever unrelated sequence (e.g. a
/// library insertion) was spliced into the gap. Scanning the whole graph rather than a
/// single selected path additionally means an annotation still shows up on every branch
/// that carries a fragment of it — e.g. every candidate in a combinatorial library, not
/// only whichever one happens to be "the" current path.
fn clip_segments_to_graph(
    accession_segments: &[AnnotationSegment],
    graph: &DiGraphMap<GraphNode, impl Sized>,
) -> Vec<AnnotationSegment> {
    let mut clipped = Vec::new();
    for node in graph.nodes() {
        for segment in accession_segments {
            if segment.node_id != node.node_id {
                continue;
            }
            let overlap_start = segment.range.start.max(node.sequence_start);
            let overlap_end = segment.range.end.min(node.sequence_end);
            if overlap_end <= overlap_start {
                continue;
            }
            clipped.push(AnnotationSegment {
                node_id: node.node_id,
                range: Range {
                    start: overlap_start,
                    end: overlap_end,
                },
                strand: segment.strand,
            });
        }
    }
    clipped
}

/// True for a feature the viewers leave out: a GenBank or GFF `source` feature describes the
/// whole record (organism, molecule type) rather than a region of it, so drawing it only buries
/// the features under it. Every viewer loads group annotations through
/// [`load_annotations_for_group`], so skipping them there also keeps them out of the `w`/`b`
/// annotation stops. File tracks leave them out through [`drawn_spans`].
fn is_hidden_feature(annotation: &Annotation) -> bool {
    is_hidden_feature_type(annotation.feature_type())
}

fn is_hidden_feature_type(feature_type: Option<&str>) -> bool {
    feature_type.is_some_and(|feature_type| feature_type.eq_ignore_ascii_case("source"))
}

pub fn load_annotations_for_group(
    request: &AnnotationGroupTrackRequest<'_, impl Sized>,
) -> Result<Vec<AnnotationSpan>, AnnotationError> {
    let AnnotationGroupTrackRequest {
        conn,
        history_ref,
        entry,
        projection_graph,
        node_ids,
    } = *request;
    // The entry identifies the block group that owns the annotations. The projection graph
    // below is only the graph onto which those annotations are projected.
    let annotations = Annotation::query_by_group_and_block_group(
        conn,
        &entry.name,
        &entry.source_block_group_id,
        history_ref,
    )?;

    // Annotations are stored against the node(s) they were created on, which may since
    // have been split by later edits (a library insertion, a sequence update, ...), or may
    // live on a branch other than whichever one is "the" current path (e.g. one option in
    // a combinatorial library). Clip them onto every loaded slice of the viewed graph so an
    // annotation still covers every surviving fragment of its original range, on every
    // branch, with a gap wherever an edit spliced in unrelated sequence.
    //
    // The accessions' nodes come in one query: a genome carries thousands of annotations, and a
    // query each is slow when the graph is read through the cloud. An accession with no nodes
    // has nothing to draw, so it drops out below with the others.
    let visible_annotations = annotations
        .into_iter()
        .filter(|annotation| !is_hidden_feature(annotation))
        .collect::<Vec<_>>();
    let accession_ids = visible_annotations
        .iter()
        .map(|annotation| annotation.accession_id)
        .collect::<Vec<_>>();
    let nodes_by_accession = AccessionNode::query_accessions_at(conn, &accession_ids, history_ref)?;
    Ok(visible_annotations
        .into_iter()
        .filter_map(|annotation| {
            let accession_segments: Vec<AnnotationSegment> = nodes_by_accession
                .get(&annotation.accession_id)
                .map(|nodes| nodes.iter().map(AnnotationSegment::from).collect())
                .unwrap_or_default();
            let clipped_segments = clip_segments_to_graph(&accession_segments, projection_graph);
            let full_segments = if clipped_segments.is_empty() {
                accession_segments
            } else {
                clipped_segments
            };
            let segments = full_segments
                .into_iter()
                .filter(|segment| node_ids.contains(&segment.node_id))
                .collect::<Vec<_>>();
            if segments.is_empty() {
                None
            } else {
                Some(AnnotationSpan {
                    id: annotation.id,
                    feature_type: annotation.feature_type().map(str::to_string),
                    name: annotation.name,
                    segments,
                })
            }
        })
        .collect())
}

fn gff_attribute_value_to_string(
    attrs: &gff::feature::record_buf::Attributes,
    key: &str,
) -> Option<String> {
    let key_bytes = key.as_bytes();
    attrs.as_ref().iter().find_map(|(tag, value)| {
        let tag_bytes: &[u8] = tag.as_ref();
        if !tag_bytes.eq_ignore_ascii_case(key_bytes) {
            return None;
        }
        if let Some(value) = value.as_string() {
            Some(String::from_utf8_lossy(value.as_ref()).to_string())
        } else {
            value
                .iter()
                .next()
                .map(|item| String::from_utf8_lossy(item.as_ref()).to_string())
        }
    })
}

/// One feature read from an annotation file.
pub struct FileFeature {
    /// The feature as it lies on the loaded nodes.
    pub span: AnnotationSpan,
    /// The GFF type column. BED records have none.
    pub feature_type: Option<String>,
    /// Every segment of the feature, on loaded nodes or not.
    extent: BTreeSet<String>,
}

/// The features of a file, in the order they first appear.
#[derive(Default)]
struct FeatureGroups {
    features: Vec<(String, FileFeature)>,
    index_by_key: HashMap<String, usize>,
}

impl FeatureGroups {
    /// Add `segment` to the feature identified by `key`. Translation writes one record per node
    /// a feature crosses, all with the same key. `loaded` says whether its node is in the graph
    /// being drawn.
    fn add(
        &mut self,
        key: String,
        name: String,
        feature_type: Option<String>,
        segment: AnnotationSegment,
        loaded: bool,
    ) {
        let index = *self.index_by_key.entry(key.clone()).or_insert_with(|| {
            let span = AnnotationSpan {
                id: HashId::default(),
                name,
                feature_type: feature_type.clone(),
                segments: Vec::new(),
            };
            let feature = FileFeature {
                span,
                feature_type,
                extent: BTreeSet::new(),
            };
            self.features.push((key, feature));
            self.features.len() - 1
        });
        let feature = &mut self.features[index].1;
        let new_segment = feature.extent.insert(format!(
            "{} {}-{} {:?}",
            segment.node_id, segment.range.start, segment.range.end, segment.strand
        ));
        if new_segment && loaded {
            feature.span.segments.push(segment);
        }
    }

    /// The features with something on the loaded nodes.
    fn into_features(self, track_label: &str) -> Vec<FileFeature> {
        self.features
            .into_iter()
            .filter(|(_, feature)| !feature.span.segments.is_empty())
            .map(|(key, mut feature)| {
                feature.span.id = HashId::convert_str(&format!("{track_label}:{key}"));
                feature
            })
            .collect()
    }
}

/// The spans a viewer draws for `features`: no `source` features, and one bar for features that
/// share a name and cover exactly the same bases, such as a gene and its coding sequence. A
/// feature that is longer, shorter or on the other strand keeps its own bar.
fn drawn_spans(features: &[FileFeature]) -> Vec<AnnotationSpan> {
    let mut drawn = HashSet::new();
    features
        .iter()
        .filter(|feature| !is_hidden_feature_type(feature.feature_type.as_deref()))
        .filter(|feature| drawn.insert((&feature.span.name, &feature.extent)))
        .map(|feature| feature.span.clone())
        .collect()
}

/// Mark every record that nothing else tells apart with the coordinates it has in the file, so
/// that after translation splits it by node its pieces can be put back together without joining
/// them to another record of the same name. GFF records with an `ID` are left alone, since
/// records sharing one are parts of one feature.
fn tag_records(reader: impl BufRead, file_type: FileTypes) -> io::Result<Vec<u8>> {
    let mut tagged = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let columns = line.split('\t').collect::<Vec<_>>();
        let is_comment = line.starts_with('#');
        match file_type {
            FileTypes::Gff3
                if !is_comment
                    && columns.len() == 9
                    && !columns[8].split(';').any(|field| field.starts_with("ID=")) =>
            {
                let attributes = match columns[8].trim_end_matches(';') {
                    "." | "" => String::new(),
                    attributes => format!("{attributes};"),
                };
                writeln!(
                    tagged,
                    "{}\t{attributes}gen_record={}-{}",
                    columns[..8].join("\t"),
                    columns[3],
                    columns[4]
                )?;
            }
            FileTypes::Bed if !is_comment && columns.len() >= 6 => {
                writeln!(tagged, "{line}\t{}-{}", columns[1], columns[2])?;
            }
            _ => writeln!(tagged, "{line}")?,
        }
    }
    Ok(tagged)
}

/// Parse a translated GFF3 file from a filesystem path.
pub fn parse_translated_gff_file(
    path: &std::path::Path,
    node_filter: &HashSet<HashId>,
    track_label: &str,
) -> Result<Vec<AnnotationSpan>, Box<dyn std::error::Error>> {
    let reader = BufReader::new(File::open(path)?);
    Ok(parse_translated_gff(
        reader,
        node_filter,
        track_label,
        HashMap::new(),
    ))
}

/// Parse a translated BED file from a filesystem path.
pub fn parse_translated_bed_file(
    path: &std::path::Path,
    node_filter: &HashSet<HashId>,
    track_label: &str,
) -> Result<Vec<AnnotationSpan>, Box<dyn std::error::Error>> {
    let reader = BufReader::new(File::open(path)?);
    Ok(parse_translated_bed(
        reader,
        node_filter,
        track_label,
        HashMap::new(),
    ))
}

pub fn parse_translated_gff<R: BufRead>(
    reader: R,
    node_filter: &HashSet<HashId>,
    track_label: &str,
    references_by_alias: HashMap<String, String>,
) -> Vec<AnnotationSpan> {
    drawn_spans(&parse_gff_features(
        reader,
        node_filter,
        track_label,
        references_by_alias,
    ))
}

fn parse_gff_features<R: BufRead>(
    reader: R,
    node_filter: &HashSet<HashId>,
    track_label: &str,
    references_by_alias: HashMap<String, String>,
) -> Vec<FileFeature> {
    let mut features = FeatureGroups::default();
    let mut reader = gff::io::Reader::new(reader);
    for result in reader.record_bufs() {
        let record = match result {
            Ok(record) => record,
            Err(_) => continue,
        };
        let ref_name = record.reference_sequence_name();
        let ref_name = references_by_alias
            .get(&ref_name.to_string())
            .unwrap_or(&ref_name.to_string())
            .to_string();
        let node_id = match HashId::try_from(ref_name) {
            Ok(id) => id,
            Err(_) => continue,
        };
        let start = record.start().get() as i64;
        let end = record.end().get() as i64;
        if end <= 0 {
            continue;
        }
        let start = start.saturating_sub(1);
        let (seg_start, seg_end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let attrs = record.attributes();
        let id = gff_attribute_value_to_string(attrs, "ID");
        let name = gff_attribute_value_to_string(attrs, "Name")
            .or_else(|| id.clone())
            .or_else(|| gff_attribute_value_to_string(attrs, "gene"))
            .or_else(|| gff_attribute_value_to_string(attrs, "db_xref"))
            .unwrap_or_else(|| record.ty().to_string());
        // Records sharing an ID and type are the parts of one discontinuous feature. Without an
        // ID, each record is its own feature, told apart by its attributes and `tag_records`.
        let key = match id {
            Some(id) => format!("{id}\t{}", record.ty()),
            None => format!("{}\t{:?}\t{attrs:?}", record.ty(), record.strand()),
        };
        features.add(
            key,
            name,
            Some(record.ty().to_string()),
            AnnotationSegment {
                node_id,
                range: Range {
                    start: seg_start,
                    end: seg_end,
                },
                strand: record.strand().into(),
            },
            node_filter.contains(&node_id),
        );
    }
    features.into_features(track_label)
}

pub fn parse_translated_bed<R: BufRead>(
    reader: R,
    node_filter: &HashSet<HashId>,
    track_label: &str,
    references_by_alias: HashMap<String, String>,
) -> Vec<AnnotationSpan> {
    drawn_spans(&parse_bed_features(
        reader,
        node_filter,
        track_label,
        references_by_alias,
    ))
}

fn parse_bed_features<R: BufRead>(
    reader: R,
    node_filter: &HashSet<HashId>,
    track_label: &str,
    references_by_alias: HashMap<String, String>,
) -> Vec<FileFeature> {
    let mut features = FeatureGroups::default();
    let mut bed_reader = bed::io::reader::Builder::<6>.build_from_reader(reader);
    let mut record = bed::Record::<6>::default();
    while let Ok(read) = bed_reader.read_record(&mut record) {
        if read == 0 {
            break;
        }
        let ref_name = String::from_utf8_lossy(record.reference_sequence_name().as_ref());
        let ref_name = references_by_alias
            .get(&ref_name.to_string())
            .unwrap_or(&ref_name.to_string())
            .to_string();
        let node_id = match HashId::try_from(ref_name.to_string()) {
            Ok(id) => id,
            Err(_) => continue,
        };
        let start = match record.feature_start() {
            Ok(pos) => pos.get() as i64,
            Err(_) => continue,
        };
        let end = match record.feature_end() {
            Some(Ok(pos)) => pos.get() as i64,
            _ => continue,
        };
        if end <= 0 {
            continue;
        }
        let start = start.saturating_sub(1);
        let (seg_start, seg_end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let name = record
            .name()
            .and_then(|value| std::str::from_utf8(value.as_ref()).ok())
            .filter(|value| !value.is_empty())
            .unwrap_or("feature")
            .to_string();
        let strand = match record.strand() {
            Ok(Some(bed::feature::record::Strand::Forward)) => Strand::Forward,
            Ok(Some(bed::feature::record::Strand::Reverse)) => Strand::Reverse,
            Ok(None) | Err(_) => Strand::Unknown,
        };
        let key = format!(
            "{name}\t{strand:?}\t{:?}\t{:?}",
            record.score().ok(),
            record.other_fields().iter().collect::<Vec<_>>()
        );
        features.add(
            key,
            name,
            None,
            AnnotationSegment {
                node_id,
                range: Range {
                    start: seg_start,
                    end: seg_end,
                },
                strand,
            },
            node_filter.contains(&node_id),
        );
    }
    features.into_features(track_label)
}

/// Finds an annotation or explicit index sidecar that should already exist in the workspace.
///
/// Track loading calls this first for the annotation itself, and index loading reuses it for a
/// configured local index. Remote URIs deliberately return `None` so the caller can choose between
/// ranged access and the remote cache instead of treating the URI as a filesystem path.
fn resolve_local_annotation_file_path(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
) -> Option<PathBuf> {
    if !LocalAssetUri::is_local_path_or_file_uri(&file_addition.asset_uri) {
        return None;
    }

    // Use the versioned asset first. The local file may be replaced or updated since it was committed
    if let Some(hashed_filename) = file_addition.hashed_filename() {
        let asset_path = workspace.asset_dir().ok()?.join(hashed_filename);
        return asset_path.exists().then_some(asset_path);
    }

    // This is a failthrough if for whatever reason the versioned store is not available.
    let repo_root = workspace.repo_root().ok()?;
    let repo_path = repo_root.join(file_addition.file_path());
    if repo_path.exists() {
        Some(repo_path)
    } else {
        None
    }
}

/// Local paths for an annotation source and its coordinate and attribute indexes.
/// Returns a local path to an asset that has to be read whole, such as an index, fetching it
/// into `cache_subdirectory` from the asset reader source or its remote URI when needed.
pub(super) fn materialize_annotation_asset(
    workspace: &Workspace,
    asset: &AnnotationAssetEntry,
    cache_subdirectory: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    if !LocalAssetUri::is_local_path_or_file_uri(&asset.asset_uri) {
        return cache_remote_annotation_asset(workspace, asset, cache_subdirectory);
    }
    if let Some(path) = resolve_local_annotation_file_path(workspace, asset) {
        return Ok(path);
    }
    cache_asset_from_source(workspace, asset, cache_subdirectory)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("annotation index asset is unavailable: {}", asset.asset_uri),
        )
        .into()
    })
}

/// The records of an indexed annotation file overlapping `start..end` of one reference, as
/// text. Only the blocks holding them are read.
pub(super) fn read_annotation_window(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    index: AnnotationCoordinateIndex,
    reference_name: &str,
    (start, end): (i64, i64),
) -> Result<Vec<u8>, Box<dyn Error>> {
    let local_path = resolve_local_annotation_file_path(workspace, file_addition);
    let read = IndexedRead {
        reference_name,
        file_type: file_addition.file_type,
        checksum: file_addition.checksum,
        query: AnnotationQuery::Window(start, end),
    };
    load_indexed_annotation_bytes(
        workspace,
        file_addition,
        local_path.as_deref(),
        index,
        &read,
    )
    .map(|records| records.bytes)
}

/// Builds the stable filename used when a remote annotation or index is cached locally.
///
/// Cache path construction calls this for both data and index files. A known content checksum is
/// the preferred identity; checksumless assets use the URI for stable reuse, and retaining the
/// suffix lets the parser recognize compressed annotation files after they are cached.
fn remote_cache_filename(file_addition: &AnnotationAssetEntry) -> String {
    let cache_key = file_addition
        .checksum
        .map(|checksum| checksum.to_string())
        .unwrap_or_else(|| format!("uri-{}", HashId::convert_str(&file_addition.asset_uri)));
    let suffix = <dyn AssetUri>::from_uri(&file_addition.asset_uri)
        .suffix()
        .unwrap_or_default();
    if suffix.is_empty() {
        cache_key
    } else {
        format!("{cache_key}.{suffix}")
    }
}

/// Resolves the cache destination before reading or downloading a remote annotation asset.
///
/// Index loading uses the `annotation-indexes` subdirectory, while annotation loading uses
/// `annotations`. Keeping those namespaces separate lets both files retain their original suffix
/// and prevents an index from being mistaken for annotation data.
fn remote_annotation_cache_path(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    cache_subdirectory: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    let cache_dir = workspace.ensure_cache_dir()?.join(cache_subdirectory);
    fs::create_dir_all(&cache_dir)?;
    Ok(cache_dir.join(remote_cache_filename(file_addition)))
}

/// Materializes an entire remote annotation or index when the workflow needs a local file.
///
/// This is called unconditionally for remote indexes, for unindexed remote annotations, and as the
/// fallback when an indexed remote annotation cannot satisfy ranged reads. Existing cache entries
/// are reused; new downloads are checksummed while streaming and published atomically only after
/// the complete file has arrived.
fn cache_remote_annotation_asset(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    cache_subdirectory: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    if LocalAssetUri::is_local_path_or_file_uri(&file_addition.asset_uri) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "local annotation assets must not be copied into the remote cache",
        )
        .into());
    }

    let cache_path = remote_annotation_cache_path(workspace, file_addition, cache_subdirectory)?;
    if cache_path.exists() {
        return Ok(cache_path);
    }
    let asset_uri = <dyn AssetUri>::from_uri(&file_addition.asset_uri);
    cache_from_reader(asset_uri.reader(workspace)?, file_addition, &cache_path)
}

/// Copies `reader` into `cache_path`, checking the asset's recorded checksum while streaming.
///
/// Both remote downloads and reads through the workspace's asset reader source finish here, so a
/// cached file is only ever published whole and verified, and a concurrent loader that loses the
/// race reuses the winner's file.
fn cache_from_reader<R: Read + 'static>(
    reader: R,
    file_addition: &AnnotationAssetEntry,
    cache_path: &FsPath,
) -> Result<PathBuf, Box<dyn Error>> {
    let cache_dir = cache_path
        .parent()
        .expect("should have cache parent directory");
    let mut reader = ChecksummedReader::new(reader);
    let checksum_handle = reader.checksum_handle();
    let mut cache_file = NamedTempFile::new_in(cache_dir)?;
    io::copy(&mut reader, &mut cache_file)?;
    cache_file.flush()?;
    if let Some(expected_checksum) = file_addition.checksum
        && checksum_handle.checksum() != Some(expected_checksum)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "annotation asset checksum mismatch: {}",
                file_addition.asset_uri
            ),
        )
        .into());
    }

    // Emscripten's in-memory filesystem has no hard links, so the file is renamed into place.
    // The content is checksum-verified, so a concurrent writer of the same path stores
    // identical bytes.
    if !cache_path.exists() {
        cache_file
            .persist(cache_path)
            .map_err(|error| error.error)?;
    }
    Ok(cache_path.to_path_buf())
}

/// Opens an archived asset through the workspace's asset reader source, the way a browser
/// graph reads repository files it has no local copy of. `None` when the workspace has no
/// such source, so callers can report the asset as unavailable.
fn open_from_asset_source(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
) -> Option<io::Result<Box<dyn AssetReadSeek>>> {
    let source = workspace.asset_reader_source()?;
    let Some(checksum) = file_addition.checksum else {
        return Some(Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "annotation asset has no checksum for repository lookup",
        )));
    };
    Some(source.open(&AssetReadRequest {
        id: file_addition.id,
        checksum,
        uri: &file_addition.asset_uri,
    }))
}

/// Materializes a repository-stored asset that is missing locally from the asset reader
/// source, for files that must be read whole, such as a coordinate index. `None` when the
/// workspace has no source.
fn cache_asset_from_source(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    cache_subdirectory: &str,
) -> Result<Option<PathBuf>, Box<dyn Error>> {
    if workspace.asset_reader_source().is_none() {
        return Ok(None);
    }
    let cache_path = remote_annotation_cache_path(workspace, file_addition, cache_subdirectory)?;
    if cache_path.exists() {
        return Ok(Some(cache_path));
    }
    match open_from_asset_source(workspace, file_addition) {
        Some(opened) => Ok(Some(cache_from_reader(
            opened?,
            file_addition,
            &cache_path,
        )?)),
        None => Ok(None),
    }
}

#[derive(Clone)]
pub(super) enum AnnotationCoordinateIndex {
    Csi(csi::Index),
    Tabix(tabix::Index),
}

impl AnnotationCoordinateIndex {
    /// The reference names the index covers, in the order that numbers them. An attribute
    /// index refers to references by that number.
    pub(super) fn reference_names(&self) -> Vec<String> {
        let header = match self {
            Self::Csi(index) => index.header(),
            Self::Tabix(index) => index.header(),
        };
        header
            .map(|header| {
                header
                    .reference_sequence_names()
                    .iter()
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// How many bases the index's smallest chunk spans.
    pub(super) fn chunk_width(&self) -> i64 {
        let min_shift = match self {
            Self::Csi(index) => index.min_shift(),
            Self::Tabix(index) => index.min_shift(),
        };
        1 << min_shift
    }
}

/// Finds a conventional sibling CSI or TBI index for a local annotation.
///
/// Index loading calls this only after the primary annotation has resolved to a local path. An
/// explicit index entry, including a remote index URI, takes the other branch of that workflow.
fn coordinate_index_path(file_path: &FsPath) -> PathBuf {
    let csi_path = PathBuf::from(format!("{}.csi", file_path.display()));
    if csi_path.exists() {
        return csi_path;
    }

    let tbi_path = PathBuf::from(format!("{}.tbi", file_path.display()));
    if tbi_path.exists() {
        return tbi_path;
    }

    csi_path
}

/// Reports whether track loading should use the explicitly recorded coordinate index.
///
/// Other index file types do not enter indexed query loading and leave local sibling discovery to
/// `load_annotation_index`.
fn annotation_index_is_coordinate_index(entry: &AnnotationFileEntry) -> bool {
    entry
        .index_file_addition
        .as_ref()
        .is_some_and(|index_file_addition| index_file_addition.file_type == FileTypes::Tabix)
}

/// Loads a CSI or TBI index before track loading decides how to access the annotation data.
///
/// A configured remote index is downloaded in full and cached, while a configured local index is
/// resolved from the workspace. Without an explicit coordinate-index asset, local annotations are
/// checked for a conventional sibling index. The resulting BGZF-compressed index is parsed into
/// memory before any local or remote annotation query begins.
fn load_annotation_index(
    workspace: &Workspace,
    entry: &AnnotationFileEntry,
    annotation_path: Option<&FsPath>,
) -> Result<Option<AnnotationCoordinateIndex>, Box<dyn Error>> {
    let index_path = if annotation_index_is_coordinate_index(entry) {
        let index_file_addition = entry
            .index_file_addition
            .as_ref()
            .expect("should have coordinate index file addition");
        materialize_annotation_asset(workspace, index_file_addition, "annotation-indexes")?
    } else {
        let Some(annotation_path) = annotation_path else {
            return Ok(None);
        };
        let index_path = coordinate_index_path(annotation_path);
        if !index_path.exists() {
            return Ok(None);
        }
        index_path
    };
    Ok(Some(read_coordinate_index(&index_path)?))
}

pub(super) fn read_coordinate_index(
    index_path: &FsPath,
) -> Result<AnnotationCoordinateIndex, Box<dyn Error>> {
    let mut reader = bgzf::io::Reader::new(File::open(index_path)?);
    let mut magic = [0; 4];
    reader.read_exact(&mut magic)?;

    match &magic {
        b"CSI\x01" => Ok(AnnotationCoordinateIndex::Csi(csi::fs::read(index_path)?)),
        b"TBI\x01" => Ok(AnnotationCoordinateIndex::Tabix(tabix::fs::read(
            index_path,
        )?)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unrecognized coordinate index format: {}",
                index_path.display()
            ),
        )
        .into()),
    }
}

/// Adapts wide CSI bin calculations that noodles cannot represent with 32-bit `usize` shifts.
#[derive(Clone)]
struct PortableCsiIndex(csi::Index);

impl csi::BinningIndex for PortableCsiIndex {
    fn min_shift(&self) -> u8 {
        self.0.min_shift()
    }

    fn depth(&self) -> u8 {
        self.0.depth()
    }

    fn header(&self) -> Option<&csi::binning_index::index::Header> {
        self.0.header()
    }

    fn reference_sequences(
        &self,
    ) -> Box<dyn Iterator<Item = &dyn csi::binning_index::ReferenceSequence> + '_> {
        csi::BinningIndex::reference_sequences(&self.0)
    }

    fn unplaced_unmapped_record_count(&self) -> Option<u64> {
        self.0.unplaced_unmapped_record_count()
    }

    fn query(&self, reference_sequence_id: usize, interval: Interval) -> io::Result<Vec<Chunk>> {
        let total_shift = u32::from(self.min_shift()) + 3 * u32::from(self.depth());
        if total_shift < usize::BITS {
            return self.0.query(reference_sequence_id, interval);
        }

        query_wide_csi_index(&self.0, reference_sequence_id, interval)
    }

    fn last_first_record_start_position(&self) -> Option<bgzf::VirtualPosition> {
        self.0.last_first_record_start_position()
    }
}

/// Selects CSI chunks without overflowing `usize` on wasm32.
fn query_wide_csi_index(
    index: &csi::Index,
    reference_sequence_id: usize,
    interval: Interval,
) -> io::Result<Vec<Chunk>> {
    let start = interval.start().unwrap_or(Position::MIN);
    let end = interval.end().unwrap_or(Position::MAX);
    let depth = index.depth();
    if depth > 10 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unsupported CSI depth",
        ));
    }

    let reference_sequence = index
        .reference_sequences()
        .get(reference_sequence_id)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid reference sequence ID: {reference_sequence_id}"),
            )
        })?;
    let min_shift = u32::from(index.min_shift());
    let start_leaf = (start.get() - 1).checked_shr(min_shift).unwrap_or(0);
    let end_leaf = (end.get() - 1).checked_shr(min_shift).unwrap_or(0);
    // The synthetic coordinates preserve the original CSI bins: 2L >> (1 + 3n) ==
    // L >> 3n, where L is the original coordinate's leaf number.
    let synthetic_position = |leaf: usize| {
        leaf.checked_mul(2)
            .and_then(|coordinate| coordinate.checked_add(1))
            .and_then(Position::new)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid CSI leaf position"))
    };
    let query_start = synthetic_position(start_leaf)?;
    let query_end = synthetic_position(end_leaf)?;
    let query_bins = reference_sequence
        .query(1, depth, query_start..=query_end)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let chunks: Vec<_> = query_bins
        .iter()
        .flat_map(|bin| bin.chunks())
        .copied()
        .collect();
    let min_offset = reference_sequence.min_offset(1, depth, query_start);
    Ok(csi::binning_index::optimize_chunks(&chunks, min_offset))
}

/// Returns the inclusive coordinate maximum supported by CSI and platform positions.
fn maximum_coordinate_inclusive(min_shift: u8, depth: u8, max_position: usize) -> i64 {
    let shift = u32::from(min_shift) + 3 * u32::from(depth);
    let index_maximum = 1u64
        .checked_shl(shift)
        .map(|exclusive| exclusive - 1)
        .unwrap_or(u64::MAX);
    let platform_maximum = u64::try_from(max_position).unwrap_or(u64::MAX);
    let maximum = index_maximum.min(platform_maximum).min(i64::MAX as u64);
    i64::try_from(maximum).unwrap_or(i64::MAX)
}

/// Clamps a 0-based query window before converting it to platform-sized positions.
fn coordinate_window_bounds(window: (i64, i64), maximum: i64) -> Option<(i64, i64)> {
    let start = window.0.saturating_add(1).max(1);
    if start > maximum {
        return None;
    }

    Some((start, window.1.max(start).min(maximum)))
}

/// Executes an indexed coordinate query after selecting a seekable annotation source.
///
/// Local files, cached files, and OpenDAL remote readers all enter here as raw BGZF streams. The
/// noodles indexed reader applies the parsed index's virtual offsets and decompresses only the
/// blocks needed to return records intersecting the requested window.
fn load_coordinate_region_bytes<R, I>(
    reader: R,
    index: I,
    read: &IndexedRead<'_>,
) -> Result<IndexedRecords, Box<dyn Error>>
where
    R: Read + Seek,
    I: csi::BinningIndex,
{
    // A window can run past what the index can address, and the index rejects such a query
    // rather than returning what it does cover.
    let min_shift = index.min_shift();
    let maximum = maximum_coordinate_inclusive(min_shift, index.depth(), usize::MAX);
    let mut reader = csi::io::IndexedReader::new(reader, index);
    let mut query_window = |window: (i64, i64)| -> Result<Vec<u8>, Box<dyn Error>> {
        let Some((start, end)) = coordinate_window_bounds(window, maximum) else {
            return Ok(Vec::new());
        };
        let region = format!("{}:{start}-{end}", read.reference_name).parse::<Region>()?;
        let mut bytes = Vec::new();
        for result in reader.query(&region)? {
            let record = result?;
            bytes.extend_from_slice(record.as_ref().as_bytes());
            bytes.push(b'\n');
        }
        Ok(bytes)
    };

    let (position, path_length) = match read.query {
        AnnotationQuery::Window(start, end) => {
            return Ok(IndexedRecords {
                bytes: query_window((start, end))?,
                covered_positions: (start, end),
            });
        }
        AnnotationQuery::Around {
            position,
            path_length,
        } => (position.clamp(0, path_length.max(0)), path_length),
    };

    // The index divides the reference into chunks of this many bases, the smallest stretch it
    // can look up.
    let width = 1i64 << min_shift;
    let mut chunk = |number: i64| -> Result<Arc<Vec<u8>>, Box<dyn Error>> {
        let key = read
            .checksum
            .map(|checksum| (checksum, read.reference_name.to_string(), width, number));
        if let Some(records) = key.as_ref().and_then(|key| CHUNKS.get(key)) {
            return Ok(records);
        }
        let records = Arc::new(query_window((number * width, (number + 1) * width))?);
        if let Some(key) = key {
            CHUNKS.insert(key, Arc::clone(&records));
        }
        Ok(records)
    };
    let last = (path_length - 1).max(0) / width;
    let current = position / width;
    let current = current.min(last);
    let starts_in = |records: &[u8], number: i64| {
        record_starts(records, read.file_type)
            .any(|start| (number * width..(number + 1) * width).contains(&start))
    };

    // One chunk on each side, and further across empty ones: a compact node folds a stretch
    // without annotations into one cell, which the reader could only jump across.
    let mut first = current;
    while first > 0 {
        first -= 1;
        if starts_in(&chunk(first)?, first) {
            break;
        }
    }
    let mut end = current;
    while end < last {
        end += 1;
        if starts_in(&chunk(end)?, end) {
            break;
        }
    }

    let mut bytes = Vec::new();
    for number in first..=end {
        let records = chunk(number)?;
        for line in records.split_inclusive(|byte| *byte == b'\n') {
            // A record reaching in from the chunk before was already taken from there.
            let repeated = number > first
                && record_starts(line, read.file_type).any(|start| start < number * width);
            if !repeated {
                bytes.extend_from_slice(line);
            }
        }
    }
    let low = if current == 0 {
        i64::MIN
    } else {
        current * width
    };
    let high = if current == last {
        i64::MAX
    } else {
        (current + 1) * width - 1
    };
    Ok(IndexedRecords {
        bytes,
        covered_positions: (low, high),
    })
}

/// The 0-based start of every GFF or BED record in `bytes`.
fn record_starts(bytes: &[u8], file_type: FileTypes) -> impl Iterator<Item = i64> + '_ {
    // GFF counts from one in its fourth column, BED from zero in its second.
    let (column, origin) = if file_type == FileTypes::Bed {
        (1, 0)
    } else {
        (3, 1)
    };
    bytes.split(|byte| *byte == b'\n').filter_map(move |line| {
        let field = line.split(|byte| *byte == b'\t').nth(column)?;
        let start: i64 = str::from_utf8(field).ok()?.parse().ok()?;
        Some(start - origin)
    })
}

/// Chooses how to obtain annotation records once an index and query window are available.
///
/// Local and previously cached files are queried directly. A remote uncached annotation is first
/// queried through its seekable OpenDAL reader so range-capable storage transfers only the needed
/// blocks; if that query fails, the complete file is cached and the same query is retried locally.
fn load_indexed_annotation_bytes(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    local_file_path: Option<&FsPath>,
    index: AnnotationCoordinateIndex,
    read: &IndexedRead<'_>,
) -> Result<IndexedRecords, Box<dyn Error>> {
    match index {
        AnnotationCoordinateIndex::Csi(index) => load_indexed_annotation_bytes_with_index(
            workspace,
            file_addition,
            local_file_path,
            PortableCsiIndex(index),
            read,
        ),
        AnnotationCoordinateIndex::Tabix(index) => load_indexed_annotation_bytes_with_index(
            workspace,
            file_addition,
            local_file_path,
            index,
            read,
        ),
    }
}

fn load_indexed_annotation_bytes_with_index<I>(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    local_file_path: Option<&FsPath>,
    index: I,
    read: &IndexedRead<'_>,
) -> Result<IndexedRecords, Box<dyn Error>>
where
    I: csi::BinningIndex + Clone,
{
    if let Some(path) = local_file_path {
        return load_coordinate_region_bytes(File::open(path)?, index, read);
    }
    if LocalAssetUri::is_local_path_or_file_uri(&file_addition.asset_uri) {
        return load_indexed_annotation_bytes_from_asset_source(
            workspace,
            file_addition,
            index,
            read,
        );
    }

    let cache_path = remote_annotation_cache_path(workspace, file_addition, "annotations")?;
    if cache_path.exists() {
        return load_coordinate_region_bytes(File::open(cache_path)?, index, read);
    }

    // The indexed query itself is the range-support check. This tests the actual read behavior
    // instead of trusting an optional Accept-Ranges header.
    let asset_uri = <dyn AssetUri>::from_uri(&file_addition.asset_uri);
    let ranged_result = asset_uri
        .reader(workspace)
        .map_err(|error| Box::new(error) as Box<dyn Error>)
        .and_then(|reader| load_coordinate_region_bytes(reader, index.clone(), read));
    match ranged_result {
        Ok(bytes) => Ok(bytes),
        Err(_) => {
            let cache_path =
                cache_remote_annotation_asset(workspace, file_addition, "annotations")?;
            load_coordinate_region_bytes(File::open(cache_path)?, index, read)
        }
    }
}

/// Runs an indexed query against a repository-stored annotation the local store lacks, reading
/// it through the workspace's asset reader source.
///
/// The source's reader is seekable and requires range support, so a browser transfers only
/// the blocks the window needs.
fn load_indexed_annotation_bytes_from_asset_source<I>(
    workspace: &Workspace,
    file_addition: &AnnotationAssetEntry,
    index: I,
    read: &IndexedRead<'_>,
) -> Result<IndexedRecords, Box<dyn Error>>
where
    I: csi::BinningIndex,
{
    let reader = open_from_asset_source(workspace, file_addition)
        .ok_or("Annotation file not found in repo or assets")??;
    let checksum = file_addition
        .checksum
        .expect("should have the checksum the asset was opened by");
    load_coordinate_region_bytes(CachedBlockReader::new(reader, checksum), index, read)
}

/// Adapts the selected annotation representation for translation and parsing.
///
/// Track loading calls this after indexed access has produced in-memory record bytes or after a
/// complete local/cached file has been selected. Indexed bytes are already decompressed text;
/// complete `.gz` and `.bgz` files are decompressed here at the parser boundary.
fn annotation_reader<'a>(
    file_path: Option<&FsPath>,
    indexed_bytes: Option<&'a [u8]>,
) -> Result<Box<dyn BufRead + 'a>, Box<dyn Error>> {
    if let Some(bytes) = indexed_bytes {
        return Ok(Box::new(BufReader::new(Cursor::new(bytes))));
    }
    let file_path = file_path.ok_or("Annotation file not found in repo or assets")?;
    let file = File::open(file_path)?;
    match file_path
        .extension()
        .and_then(|extension| extension.to_str())
    {
        Some("gz" | "bgz") => Ok(Box::new(BufReader::new(MultiGzDecoder::new(file)))),
        _ => Ok(Box::new(BufReader::new(file))),
    }
}

pub struct AnnotationFileTrackLoadResult {
    /// What a viewer draws; see [`drawn_spans`].
    pub track: AnnotationTrack,
    /// Every feature read, including those left out of `track`.
    pub features: Vec<FileFeature>,
    pub index_available: bool,
    /// The path positions an indexed read serves; `None` when nothing was read through an
    /// index.
    pub covered_positions: Option<(i64, i64)>,
}

pub struct AnnotationFileTrackRequest<'a> {
    pub conn: &'a GraphConnection,
    pub history_ref: Option<&'a str>,
    pub workspace: &'a Workspace,
    pub collection_name: &'a str,
    pub sample_name: &'a str,
    // Used as the tabix reference/contig name. translate_gff/translate_bed re-project the file's
    // reference-relative coordinates onto each sample's own current path
    // (BlockGroup::get_current_path), so edits/indels within a lineage don't break the mapping.
    // Matching purely by name is only ambiguous for unrelated samples that happen to share a
    // contig name with no common ancestry (e.g. two independently-imported genomes both naming a
    // contig "chr1"). File-based annotations are linear-space by nature, so the robust fix is to
    // anchor a file to the node_id of its original reference sequence rather than to a name:
    // node identity already survives the whole derivation lineage for free (copy_contents_from
    // rebinds existing edges/nodes rather than duplicating them), so "is this node present in the
    // current block group" answers applicability correctly without needing a sample_lineage walk
    // or relying on lineage having been explicitly registered.
    pub block_group_name: Option<&'a str>,
    pub query: Option<AnnotationQuery>,
    pub node_filter: &'a HashSet<HashId>,
    pub entry: &'a AnnotationFileEntry,
}

/// Loads an annotation track from the cheapest available local or remote representation.
///
/// The workflow first resolves local data and loads any tabix index, caching a remote index when
/// necessary. An indexed track without a reference or viewport stops after index discovery. With
/// a complete query window, the loader attempts an indexed local, cached, or ranged remote read;
/// without an index it materializes remote data before parsing. Both paths finish by adapting the
/// selected bytes or file into the same translation and graph-projection pipeline.
pub fn load_annotation_file_track(
    request: &AnnotationFileTrackRequest<'_>,
) -> Result<AnnotationFileTrackLoadResult, Box<dyn Error>> {
    let mut file_path =
        resolve_local_annotation_file_path(request.workspace, &request.entry.file_addition);
    let index = load_annotation_index(request.workspace, request.entry, file_path.as_deref())?;
    let index_available = index.is_some();

    if index_available && (request.block_group_name.is_none() || request.query.is_none()) {
        return Ok(AnnotationFileTrackLoadResult {
            track: AnnotationTrack::new(request.entry.display_name.clone(), Vec::new()),
            features: Vec::new(),
            index_available,
            covered_positions: None,
        });
    }

    let (indexed_source_bytes, covered_positions) = if let Some(index) = index {
        let read = IndexedRead {
            reference_name: request
                .block_group_name
                .expect("indexed annotation should have a reference name"),
            file_type: request.entry.file_addition.file_type,
            checksum: request.entry.file_addition.checksum,
            query: request
                .query
                .expect("indexed annotation should have a query"),
        };
        let records = load_indexed_annotation_bytes(
            request.workspace,
            &request.entry.file_addition,
            file_path.as_deref(),
            index,
            &read,
        )?;
        (Some(records.bytes), Some(records.covered_positions))
    } else {
        if file_path.is_none() {
            if LocalAssetUri::is_local_path_or_file_uri(&request.entry.file_addition.asset_uri) {
                // Import indexes every local annotation and the reader source serves bounded
                // ranges, so a record without an index has nothing to read it with.
                let reason = if request.workspace.asset_reader_source().is_some() {
                    "it has no coordinate index to read ranges with; add the file again"
                } else {
                    "it is not in the local asset store"
                };
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "annotation asset is unavailable: {} ({reason})",
                        request.entry.file_addition.asset_uri
                    ),
                )
                .into());
            } else {
                file_path = Some(cache_remote_annotation_asset(
                    request.workspace,
                    &request.entry.file_addition,
                    "annotations",
                )?);
            }
        }
        (None, None)
    };

    let mut buffer = Vec::new();
    let reader = Cursor::new(tag_records(
        annotation_reader(file_path.as_deref(), indexed_source_bytes.as_deref())?,
        request.entry.file_addition.file_type,
    )?);
    match request.entry.file_addition.file_type {
        FileTypes::Gff3 => translate_gff(
            request.conn,
            request.workspace,
            request.collection_name,
            request.sample_name,
            request.history_ref,
            reader,
            &mut buffer,
        )?,
        FileTypes::Bed => translate_bed(
            request.conn,
            request.workspace,
            request.collection_name,
            request.sample_name,
            request.history_ref,
            reader,
            &mut buffer,
        )?,
        other => {
            return Err(format!("Unsupported annotation file type: {other:?}").into());
        }
    }

    let references_by_alias = ReferenceAlias::get_references_by_alias(
        request.conn,
        vec![request.block_group_name.unwrap_or_default().to_string()],
        request.history_ref,
    )?;
    // A file whose references are already node ids has nothing to translate.
    let records: Box<dyn BufRead> = if buffer.is_empty() {
        annotation_reader(file_path.as_deref(), indexed_source_bytes.as_deref())?
    } else {
        Box::new(Cursor::new(buffer))
    };
    let parse = match request.entry.file_addition.file_type {
        FileTypes::Bed => parse_bed_features,
        _ => parse_gff_features,
    };
    let features = parse(
        records,
        request.node_filter,
        &request.entry.display_name,
        references_by_alias,
    );
    Ok(AnnotationFileTrackLoadResult {
        track: AnnotationTrack::new(request.entry.display_name.clone(), drawn_spans(&features)),
        features,
        index_available,
        covered_positions,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        fs,
        io::{Cursor, Read as _, Write as _},
        net::TcpListener,
        path::PathBuf,
        thread,
        time::{Duration, Instant},
    };

    use flate2::{Compression, write::GzEncoder};
    use gen_annotations::projection::AnnotationSegment;
    use gen_core::{HashId, PATH_START_NODE_ID, Sha256Hash, Strand, range::Range};
    use gen_graph::{GenGraph, GraphNode};
    use gen_models::{
        ForeignKeyCache,
        annotations::{
            Annotation, AnnotationExtra, AnnotationFileChecksumOverrides, GenBankExtra, GffExtra,
            add_annotation, add_annotation_file,
        },
        block_group::BlockGroup,
        db::GraphConnection,
        file_types::FileTypes,
        history::{HistoryStore, dolt::DoltHistoryStore},
        operations::commit_operation_summary,
        port_crawl::PortCrawler,
        sample::Sample,
    };
    use noodles::{
        bgzf,
        core::{Position, Region},
        csi, tabix,
    };
    use petgraph::Direction;
    use tempfile::{NamedTempFile, tempdir};

    use super::{
        AnnotationCoordinateIndex, AnnotationFileTrackRequest, AnnotationGroupTrackRequest,
        AnnotationQuery, IndexedRead, PortableCsiIndex, annotation_index_is_coordinate_index,
        coordinate_index_path, coordinate_window_bounds, is_hidden_feature,
        load_annotation_file_track, load_annotation_index, load_annotations_for_group,
        load_coordinate_region_bytes, load_indexed_annotation_bytes, maximum_coordinate_inclusive,
        parse_translated_bed, parse_translated_gff, query_wide_csi_index, record_starts,
        remote_annotation_cache_path,
    };
    use crate::{
        graphs::combinatorial_library::parse_library,
        imports::fasta::import_fasta,
        test_helpers::{TestContext, setup_gen, setup_gen_on_disk},
        updates::{library::update_with_library, sequence::update_with_sequence},
        views::{
            annotation_files::{
                AnnotationAssetEntry, AnnotationFileEntry, load_annotation_file_entries,
            },
            annotation_groups::load_annotation_group_entries,
        },
    };

    /// The part of a block group a viewer has loaded after walking `budget` nodes past
    /// `PATH_START`'s first content slices, the way a lazy crawl grows its graph.
    fn crawl_from_path_start(
        conn: &GraphConnection,
        block_group_id: &HashId,
        budget: usize,
    ) -> GenGraph {
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let mut graph = GenGraph::new();
        graph.add_node(start);
        PortCrawler::new(*block_group_id, false)
            .expand(conn, &mut graph, &[start], Direction::Outgoing, budget)
            .expect("should crawl from PATH_START");
        graph
    }

    fn serve_http_content(
        contents: &[u8],
        expected_get_count: usize,
    ) -> (String, thread::JoinHandle<()>) {
        let contents = contents.to_vec();
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("should bind test HTTP listener");
        listener
            .set_nonblocking(true)
            .expect("should configure test HTTP listener");
        let address = listener.local_addr().expect("should read listener address");
        let handle = thread::spawn(move || {
            let started = Instant::now();
            let mut served_get_count = 0;
            while served_get_count < expected_get_count
                && started.elapsed() < Duration::from_secs(5)
            {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                stream
                    .set_nonblocking(false)
                    .expect("should configure test HTTP stream");
                let mut request = [0; 1024];
                let length = stream.read(&mut request).expect("should read request");
                let request = String::from_utf8_lossy(&request[..length]);
                if request.starts_with("GET ") {
                    served_get_count += 1;
                    let response = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        contents.len()
                    )
                    .and_then(|()| stream.write_all(&contents));
                    if let Err(error) = response {
                        assert!(
                            matches!(
                                error.kind(),
                                std::io::ErrorKind::BrokenPipe
                                    | std::io::ErrorKind::ConnectionReset
                            ),
                            "should only fail when the range probe disconnects: {error}"
                        );
                    }
                } else {
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        contents.len()
                    )
                    .expect("should write metadata response");
                }
            }
            assert_eq!(served_get_count, expected_get_count);
        });
        (format!("http://{address}/asset"), handle)
    }

    /// Files commonly name a gene and its CDS alike. Rows of one type still join into one feature.
    #[test]
    fn test_parse_translated_gff_separates_feature_types_that_share_a_name() {
        let node_id = HashId::convert_str("node-1");
        let gff = format!(
            "{node_id}\tx\tgene\t1\t30\t.\t+\t.\tName=abc\n\
             {node_id}\tx\tCDS\t1\t9\t.\t+\t0\tName=abc\n\
             {node_id}\tx\tCDS\t19\t27\t.\t+\t0\tName=abc\n"
        );
        let spans = parse_translated_gff(
            Cursor::new(gff),
            &HashSet::from([node_id]),
            "track",
            HashMap::new(),
        );

        let mut features: Vec<_> = spans
            .iter()
            .map(|span| (span.feature_type.as_deref(), span.segments.len()))
            .collect();
        features.sort_unstable();
        assert_eq!(features, [(Some("CDS"), 2), (Some("gene"), 1)]);
        assert!(spans.iter().all(|span| span.name == "abc"));
        assert_ne!(spans[0].id, spans[1].id);
    }

    #[test]
    fn test_parse_translated_bed_preserves_strand() {
        let node_id = HashId::convert_str("node-1");
        let bed = format!("{node_id}\t5\t8\tfeature-a\t0\t-\n");
        let spans = parse_translated_bed(
            Cursor::new(bed),
            &HashSet::from([node_id]),
            "bed",
            HashMap::new(),
        );

        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].name, "feature-a");
        assert_eq!(spans[0].segments.len(), 1);
        assert_eq!(spans[0].segments[0].node_id, node_id);
        assert_eq!(spans[0].segments[0].range.start, 5);
        assert_eq!(spans[0].segments[0].range.end, 8);
        assert_eq!(spans[0].segments[0].strand, Strand::Reverse);
    }

    /// A node that gets split by a later edit (e.g. a library insertion in the middle)
    /// should keep every surviving fragment of an annotation that used to cover the
    /// whole thing, with a gap over whatever unrelated sequence was spliced in.
    #[test]
    fn test_clip_segments_to_graph_leaves_a_gap_over_an_inserted_block() {
        use gen_graph::{GenGraph, GraphNode};

        use super::clip_segments_to_graph;

        let original_node_id = HashId::convert_str("original");
        let inserted_node_id = HashId::convert_str("inserted");

        // The annotation was created before the split, covering the whole original node.
        let accession_segments = vec![AnnotationSegment {
            node_id: original_node_id,
            range: Range {
                start: 0,
                end: 2686,
            },
            strand: Strand::Forward,
        }];

        // The current graph has since been split: left fragment of the original node,
        // an unrelated inserted block, then the right fragment of the original node.
        let mut graph = GenGraph::new();
        graph.add_node(GraphNode {
            node_id: original_node_id,
            sequence_start: 0,
            sequence_end: 395,
        });
        graph.add_node(GraphNode {
            node_id: inserted_node_id,
            sequence_start: 0,
            sequence_end: 50,
        });
        graph.add_node(GraphNode {
            node_id: original_node_id,
            sequence_start: 483,
            sequence_end: 2686,
        });

        let mut segments = clip_segments_to_graph(&accession_segments, &graph);
        segments.sort_by_key(|s| s.range.start);

        assert_eq!(segments.len(), 2, "no segment over the inserted block");
        assert_eq!(segments[0].node_id, original_node_id);
        assert_eq!(segments[0].range.start, 0);
        assert_eq!(segments[0].range.end, 395);
        assert_eq!(segments[1].node_id, original_node_id);
        assert_eq!(segments[1].range.start, 483);
        assert_eq!(segments[1].range.end, 2686);
    }

    /// pUC19's `source 1..2686` feature describes the whole record and is hidden by its type,
    /// while `ori`, which wraps the origin, and the other features are shown.
    #[test]
    fn test_load_annotations_for_group_hides_puc19_source_and_shows_origin_feature() {
        use std::{fs::File, io::BufReader, path::PathBuf};

        use gen_models::{
            block_group::BlockGroup,
            file_types::FileTypes,
            operations::{OperationFile, OperationInfo},
            sample::Sample,
        };

        use super::{AnnotationGroupTrackRequest, load_annotations_for_group};
        use crate::{
            imports::genbank::{GenBankImportOptions, import_genbank},
            test_helpers::setup_gen,
            views::annotation_groups::{AnnotationGroupEntry, AnnotationGroupOrigin},
        };

        let context = setup_gen();
        let conn = context.graph().conn();

        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/puc19.gb");
        let file = File::open(&path).unwrap();
        import_genbank(
            &context,
            BufReader::new(file),
            Some("fixtures"),
            "puc19-sample",
            OperationInfo {
                files: vec![
                    OperationFile::new(path.to_str().unwrap().to_string())
                        .set_file_type(FileTypes::GenBank),
                ],
                description: "test".to_string(),
            },
            GenBankImportOptions::default().annotation_name_from_path(&path),
        )
        .unwrap();

        let block_groups = Sample::get_block_groups(conn, "fixtures", "puc19-sample", None);
        let block_group = &block_groups[0];
        let graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None).unwrap();
        let node_ids: HashSet<HashId> = graph.nodes().map(|n| n.node_id).collect();

        let groups =
            gen_models::annotations::AnnotationGroup::query_by_sample(conn, "puc19-sample", None);
        let entry = AnnotationGroupEntry {
            id: groups[0].name.clone(),
            name: groups[0].name.clone(),
            sample_name: "puc19-sample".to_string(),
            source_block_group_id: block_group.id,
            origin: AnnotationGroupOrigin::CurrentSample,
        };

        // The plasmid's own start only, as a lazily crawling viewer first loads it.
        let partial_graph = crawl_from_path_start(conn, &block_group.id, 0);
        assert!(partial_graph.node_count() < graph.node_count());

        for projection_graph in [&graph, &partial_graph] {
            let spans = load_annotations_for_group(&AnnotationGroupTrackRequest {
                conn,
                history_ref: None,
                entry: &entry,
                projection_graph,
                node_ids: &node_ids,
            })
            .unwrap();

            let names: Vec<_> = spans.iter().map(|s| s.name.as_str()).collect();
            assert!(
                !names.contains(&"source"),
                "the `source` feature should be hidden, got {names:?}"
            );
            let ori = spans
                .iter()
                .find(|span| span.name == "ori")
                .unwrap_or_else(|| panic!("the `ori` feature should be shown, got {names:?}"));
            // `join(2315..2686,1..217)`: the half running off the end comes first, so it is
            // drawn without an end cap and the half at the start without a start cap.
            assert_eq!(
                ori.segments
                    .iter()
                    .map(|segment| (segment.range.start, segment.range.end))
                    .collect::<Vec<_>>(),
                vec![(2314, 2686), (0, 217)]
            );
            assert!(
                names.contains(&"AmpR"),
                "real features should still resolve, got {names:?}"
            );
        }
    }

    /// Each option in a combinatorial library gets its own annotation on its own graph
    /// branch. `load_annotations_for_group` must resolve every one of them — not just
    /// whichever candidate happens to end up on the block group's current path — since
    /// every candidate is a real, visible branch in the graph.
    #[test]
    fn test_load_annotations_for_group_finds_every_combinatorial_branch() {
        use std::path::PathBuf;

        use gen_models::{block_group::BlockGroup, sample::Sample};

        use super::{AnnotationGroupTrackRequest, load_annotations_for_group};
        use crate::{
            graphs::combinatorial_library::parse_library,
            imports::library::import_library,
            test_helpers::setup_gen,
            views::annotation_groups::{AnnotationGroupEntry, AnnotationGroupOrigin},
        };

        let context = setup_gen();
        let conn = context.graph().conn();

        let collection = "test";
        let library_name = "m123";

        let parts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/parts.fa");
        let library_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/combinatorial_design.csv");
        let parts_list =
            parse_library(parts_path.to_str().unwrap(), library_path.to_str().unwrap()).unwrap();

        import_library(
            &context,
            collection,
            Sample::DEFAULT_NAME,
            library_name,
            parts_list,
            Some(parts_path.to_str().unwrap()),
            Some(library_path.to_str().unwrap()),
        )
        .unwrap();

        let block_groups = Sample::get_block_groups(conn, collection, Sample::DEFAULT_NAME, None);
        let block_group = &block_groups[0];

        let graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None).unwrap();
        let node_ids: HashSet<HashId> = graph.nodes().map(|n| n.node_id).collect();

        let entry = AnnotationGroupEntry {
            id: library_name.to_string(),
            name: library_name.to_string(),
            sample_name: Sample::DEFAULT_NAME.to_string(),
            source_block_group_id: block_group.id,
            origin: AnnotationGroupOrigin::CurrentSample,
        };

        let spans = load_annotations_for_group(&AnnotationGroupTrackRequest {
            conn,
            history_ref: None,
            entry: &entry,
            projection_graph: &graph,
            node_ids: &node_ids,
        })
        .unwrap();

        let mut names: Vec<_> = spans.iter().map(|s| s.name.as_str()).collect();
        names.sort();
        assert_eq!(
            names,
            ["cds1", "cds2", "cds3", "p1", "p2", "p3"],
            "every combinatorial candidate's annotation should resolve, not just the one \
             on the current path"
        );
    }

    /// A viewer only loads part of the graph at a time. Projected onto that partial graph, the
    /// annotations over its fully loaded nodes come out exactly as they do on the full graph.
    #[test]
    fn test_load_annotations_for_group_on_partial_graph_matches_full_graph() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let parts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/parts.fa");
        let library_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/combinatorial_design.csv");
        let fasta_path = fasta_path.to_str().unwrap().to_string();
        let parts_path = parts_path.to_str().unwrap().to_string();
        let library_path = library_path.to_str().unwrap().to_string();
        import_fasta(
            &context,
            &fasta_path,
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        add_annotation(
            &context,
            &collection,
            "SITE",
            None,
            Sample::DEFAULT_NAME,
            "m123:7-20",
        )
        .unwrap();
        // Annotates the sequence end to end.
        add_annotation(
            &context,
            &collection,
            "WHOLE",
            None,
            Sample::DEFAULT_NAME,
            "m123:0-34",
        )
        .unwrap();
        update_with_library(
            &context,
            &collection,
            Sample::DEFAULT_NAME,
            "design",
            "SITE",
            parse_library(&parts_path, &library_path).unwrap(),
            Some(&parts_path),
            Some(&library_path),
        )
        .unwrap();

        let block_group = Sample::get_block_groups(conn, &collection, "design", None)
            .into_iter()
            .find(|block_group| block_group.name == "m123")
            .expect("should contain the design m123 block group");
        let full_graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None).unwrap();
        let partial_graph = crawl_from_path_start(conn, &block_group.id, 3);
        assert!(
            partial_graph.node_count() < full_graph.node_count(),
            "the crawl should stop short of the whole graph"
        );
        let fully_loaded_node_ids: HashSet<HashId> = partial_graph
            .nodes()
            .map(|node| node.node_id)
            .filter(|node_id| {
                full_graph
                    .nodes()
                    .filter(|node| node.node_id == *node_id)
                    .all(|node| partial_graph.contains_node(node))
            })
            .collect();
        assert!(!fully_loaded_node_ids.is_empty());

        let entries = load_annotation_group_entries(conn, &block_group, None);
        assert!(
            entries.iter().any(|entry| entry.name == "default"),
            "the group holding the end-to-end annotation should be listed"
        );
        let mut compared_span_count = 0;
        for entry in entries {
            let load = |projection_graph: &GenGraph| {
                let mut spans = load_annotations_for_group(&AnnotationGroupTrackRequest {
                    conn,
                    history_ref: None,
                    entry: &entry,
                    projection_graph,
                    node_ids: &fully_loaded_node_ids,
                })
                .unwrap()
                .into_iter()
                .map(|span| {
                    let mut segments = span
                        .segments
                        .iter()
                        .map(|segment| (segment.node_id, segment.range.start, segment.range.end))
                        .collect::<Vec<_>>();
                    segments.sort();
                    (span.name, segments)
                })
                .collect::<Vec<_>>();
                spans.sort();
                spans
            };
            let full_spans = load(&full_graph);
            let partial_spans = load(&partial_graph);
            assert_eq!(
                partial_spans, full_spans,
                "group {} should project the same onto the loaded nodes",
                entry.name
            );
            compared_span_count += full_spans.len();
        }
        assert!(
            compared_span_count > 0,
            "some annotation should land on the loaded nodes"
        );
    }

    /// Only the feature type decides what is hidden, in any case, whether it came from GenBank
    /// or GFF; an annotation without a type is always shown.
    #[test]
    fn test_is_hidden_feature_matches_source_type_case_insensitively() {
        let annotation = |extra: Option<AnnotationExtra>| Annotation {
            id: HashId::convert_str("annotation"),
            name: "source".to_string(),
            group: "group".to_string(),
            accession_id: HashId::convert_str("accession"),
            cached_accession: ForeignKeyCache::default(),
            cached_interval_tree: None,
            history_ref: None,
            extra,
        };
        let genbank = |kind: &str| {
            Some(AnnotationExtra {
                genbank: Some(GenBankExtra {
                    kind: kind.to_string(),
                    ..GenBankExtra::default()
                }),
                ..AnnotationExtra::default()
            })
        };
        let gff = |ty: &str| {
            Some(AnnotationExtra {
                gff: Some(GffExtra {
                    ty: ty.to_string(),
                    ..GffExtra::default()
                }),
                ..AnnotationExtra::default()
            })
        };

        assert!(is_hidden_feature(&annotation(genbank("source"))));
        assert!(is_hidden_feature(&annotation(genbank("Source"))));
        assert!(is_hidden_feature(&annotation(gff("SOURCE"))));
        assert!(!is_hidden_feature(&annotation(genbank("CDS"))));
        assert!(!is_hidden_feature(&annotation(gff("region"))));
        assert!(
            !is_hidden_feature(&annotation(None)),
            "an annotation named `source` without a feature type is shown"
        );
    }

    /// An annotation covering the whole sequence end to end is shown when its type is not
    /// `source`.
    #[test]
    fn test_load_annotations_for_group_shows_whole_length_non_source_annotation() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures/simple.fa")
            .to_str()
            .unwrap()
            .to_string();
        import_fasta(
            &context,
            &fasta_path,
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        add_annotation(
            &context,
            &collection,
            "WHOLE",
            None,
            Sample::DEFAULT_NAME,
            "m123:0-34",
        )
        .unwrap();

        let block_group = Sample::get_block_groups(conn, &collection, Sample::DEFAULT_NAME, None)
            .into_iter()
            .find(|block_group| block_group.name == "m123")
            .expect("should contain the m123 block group");
        let graph =
            BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None).unwrap();
        let node_ids: HashSet<HashId> = graph.nodes().map(|node| node.node_id).collect();

        let names: Vec<String> = load_annotation_group_entries(conn, &block_group, None)
            .iter()
            .flat_map(|entry| {
                load_annotations_for_group(&AnnotationGroupTrackRequest {
                    conn,
                    history_ref: None,
                    entry,
                    projection_graph: &graph,
                    node_ids: &node_ids,
                })
                .unwrap()
            })
            .map(|span| span.name)
            .collect();
        assert_eq!(names, vec!["WHOLE".to_string()]);
    }

    #[test]
    fn test_load_annotations_for_group_uses_entry_source_block_group_id() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let collection = "test".to_string();
        let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
        let parts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/parts.fa");
        let library_path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/combinatorial_design.csv");
        let fasta_path = fasta_path.to_str().unwrap().to_string();
        let parts_path = parts_path.to_str().unwrap().to_string();
        let library_path = library_path.to_str().unwrap().to_string();

        import_fasta(
            &context,
            &fasta_path,
            &collection,
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .unwrap();
        add_annotation(
            &context,
            &collection,
            "SITE",
            None,
            Sample::DEFAULT_NAME,
            "m123:7-20",
        )
        .unwrap();
        update_with_library(
            &context,
            &collection,
            Sample::DEFAULT_NAME,
            "design",
            "SITE",
            parse_library(&parts_path, &library_path).unwrap(),
            Some(&parts_path),
            Some(&library_path),
        )
        .unwrap();
        update_with_sequence(
            &context,
            &collection,
            "design",
            "deleted",
            "cds1:0-1",
            "",
            false,
        )
        .unwrap();

        let selected_block_group = Sample::get_block_groups(conn, &collection, "deleted", None)
            .into_iter()
            .find(|block_group| block_group.name == "m123")
            .expect("should contain the deleted m123 block group");
        let entry = load_annotation_group_entries(conn, &selected_block_group, None)
            .into_iter()
            .find(|entry| entry.name == "design" && entry.sample_name == "design")
            .expect("should list the design annotation group entry");
        assert_ne!(
            entry.source_block_group_id, selected_block_group.id,
            "the entry source should differ from the currently selected block group"
        );
        let selected_graph =
            BlockGroup::get_graph(conn, context.workspace(), &selected_block_group.id, None)
                .unwrap();
        let node_ids = selected_graph
            .nodes()
            .map(|node| node.node_id)
            .collect::<HashSet<_>>();

        let spans = load_annotations_for_group(&AnnotationGroupTrackRequest {
            conn,
            history_ref: None,
            entry: &entry,
            projection_graph: &selected_graph,
            node_ids: &node_ids,
        })
        .unwrap();
        let mut names = spans
            .iter()
            .map(|span| span.name.as_str())
            .collect::<Vec<_>>();
        names.sort_unstable();

        assert_eq!(
            names,
            ["cds1", "cds2", "cds3", "p1", "p2", "p3"],
            "annotations should be queried with the entry source ID and projected onto the selected graph"
        );
    }

    #[test]
    fn test_annotation_index_is_coordinate_index_for_csi_and_tbi_sidecars() {
        let annotation_entry = AnnotationFileEntry {
            file_addition: AnnotationAssetEntry {
                id: HashId::convert_str("annotation"),
                asset_uri: "file:///tmp/annotation.gff3".to_string(),
                file_type: FileTypes::Gff3,
                checksum: Some(Sha256Hash::convert_str("annotation-checksum")),
            },
            index_file_addition: Some(AnnotationAssetEntry {
                id: HashId::convert_str("index"),
                asset_uri: "file:///tmp/annotation.csi".to_string(),
                file_type: FileTypes::None,
                checksum: Some(Sha256Hash::convert_str("index-checksum")),
            }),
            attribute_index_file_addition: None,
            name: None,
            display_name: "annotation".to_string(),
        };
        assert!(!annotation_index_is_coordinate_index(&annotation_entry));

        let tabix_entry = AnnotationFileEntry {
            index_file_addition: Some(AnnotationAssetEntry {
                file_type: FileTypes::Tabix,
                ..annotation_entry
                    .index_file_addition
                    .clone()
                    .expect("should have index sidecar")
            }),
            ..annotation_entry
        };
        assert!(annotation_index_is_coordinate_index(&tabix_entry));
    }

    #[test]
    fn test_coordinate_index_path_prefers_csi_and_falls_back_to_tbi() {
        let directory = tempdir().expect("should create index directory");
        let annotation_path = directory.path().join("genes.gff3.gz");
        let csi_path = PathBuf::from(format!("{}.csi", annotation_path.display()));
        let tbi_path = PathBuf::from(format!("{}.tbi", annotation_path.display()));
        fs::write(&csi_path, b"csi").expect("should write CSI sidecar");
        fs::write(&tbi_path, b"tbi").expect("should write TBI sidecar");

        assert_eq!(coordinate_index_path(&annotation_path), csi_path);

        fs::remove_file(&csi_path).expect("should remove CSI sidecar");
        assert_eq!(coordinate_index_path(&annotation_path), tbi_path);
    }

    #[test]
    fn test_load_annotation_index_sniffs_csi_with_an_arbitrary_suffix() {
        let context = setup_gen();
        let cache_dir = context
            .workspace()
            .ensure_cache_dir()
            .expect("should resolve workspace cache directory");
        let temp_dir = tempfile::tempdir_in(cache_dir)
            .expect("should create a workspace-contained temporary directory");
        let input_path = temp_dir.path().join("annotations.gff3");
        let output_path = temp_dir.path().join("annotations.bgz");
        let coordinate_index_path = temp_dir.path().join("custom.index-data");
        fs::write(
            &input_path,
            b"##gff-version 3\nchr1\tsource\tgene\t600000000\t600000010\t.\t+\t.\tName=GENE1\n",
        )
        .expect("should write GFF annotation");
        gai::compress_file(&input_path, &output_path, Some(&coordinate_index_path))
            .expect("should write BGZF and CSI outputs");

        let entry = AnnotationFileEntry {
            file_addition: AnnotationAssetEntry {
                id: HashId::convert_str("annotation"),
                asset_uri: format!("file://{}", output_path.display()),
                file_type: FileTypes::Gff3,
                checksum: None,
            },
            index_file_addition: Some(AnnotationAssetEntry {
                id: HashId::convert_str("coordinate-index"),
                asset_uri: format!("file://{}", coordinate_index_path.display()),
                file_type: FileTypes::Tabix,
                checksum: None,
            }),
            attribute_index_file_addition: None,
            name: None,
            display_name: "annotation".to_string(),
        };

        let index = load_annotation_index(context.workspace(), &entry, None)
            .expect("should load recorded coordinate index")
            .expect("should find recorded coordinate index");
        assert!(matches!(index, AnnotationCoordinateIndex::Csi(_)));

        let query = |index, window: (i64, i64)| {
            load_indexed_annotation_bytes(
                context.workspace(),
                &entry.file_addition,
                Some(&output_path),
                index,
                &IndexedRead {
                    reference_name: "chr1",
                    file_type: FileTypes::Gff3,
                    checksum: None,
                    query: AnnotationQuery::Window(window.0, window.1),
                },
            )
        };
        let matching = query(index.clone(), (599_999_999, 600_000_010))
            .expect("should query the large coordinate through the CSI track loader");
        assert_eq!(
            matching.bytes,
            b"chr1\tsource\tgene\t600000000\t600000010\t.\t+\t.\tName=GENE1\n"
        );

        let nonoverlapping =
            query(index, (0, 5)).expect("should query an empty nonoverlapping window");
        assert!(nonoverlapping.bytes.is_empty());
    }

    #[test]
    fn test_indexed_remote_annotation_downloads_index_without_query_window() {
        let context = setup_gen();
        let index_contents = include_bytes!("../../fixtures/chr22_100k_no_samples.vcf.gz.tbi");
        let (index_uri, server) = serve_http_content(index_contents, 1);
        let index_file_addition = AnnotationAssetEntry {
            id: HashId::convert_str("remote-index"),
            asset_uri: index_uri,
            file_type: FileTypes::Tabix,
            checksum: None,
        };
        let entry = AnnotationFileEntry {
            file_addition: AnnotationAssetEntry {
                id: HashId::convert_str("remote-annotation"),
                asset_uri: "http://127.0.0.1:1/annotation.gff3.gz".to_string(),
                file_type: FileTypes::Gff3,
                checksum: None,
            },
            index_file_addition: Some(index_file_addition.clone()),
            attribute_index_file_addition: None,
            name: Some("remote-track".to_string()),
            display_name: "remote-track".to_string(),
        };
        let node_filter = HashSet::new();
        let request = AnnotationFileTrackRequest {
            conn: context.graph().conn(),
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "collection",
            sample_name: "sample",
            block_group_name: None,
            query: None,
            node_filter: &node_filter,
            entry: &entry,
        };

        let result = load_annotation_file_track(&request)
            .expect("metadata-only indexed track load should cache the index");
        server.join().expect("should finish HTTP server");
        let cached_result =
            load_annotation_file_track(&request).expect("should reuse the cached index");

        assert!(result.index_available);
        assert!(cached_result.index_available);
        assert!(result.track.annotations.is_empty());
        assert_eq!(result.covered_positions, None);
        let cache_path = remote_annotation_cache_path(
            context.workspace(),
            &index_file_addition,
            "annotation-indexes",
        )
        .expect("should resolve annotation index cache path");
        assert_eq!(
            fs::read(cache_path).expect("should read cached annotation index"),
            index_contents
        );
    }

    #[test]
    fn test_unindexed_remote_annotation_is_cached_and_reused() {
        let context = setup_gen();
        let contents = b"##gff-version 3\n";
        let (asset_uri, server) = serve_http_content(contents, 1);
        let entry = AnnotationFileEntry {
            file_addition: AnnotationAssetEntry {
                id: HashId::convert_str("unindexed-remote-annotation"),
                asset_uri,
                file_type: FileTypes::Gff3,
                checksum: None,
            },
            index_file_addition: None,
            attribute_index_file_addition: None,
            name: None,
            display_name: "remote-track".to_string(),
        };
        let node_filter = HashSet::new();
        let request = AnnotationFileTrackRequest {
            conn: context.graph().conn(),
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "collection",
            sample_name: "sample",
            block_group_name: None,
            query: None,
            node_filter: &node_filter,
            entry: &entry,
        };

        let first_result =
            load_annotation_file_track(&request).expect("should load remote annotation");
        server.join().expect("should finish HTTP server");
        let second_result =
            load_annotation_file_track(&request).expect("should reuse cached remote annotation");

        assert!(!first_result.index_available);
        assert!(first_result.track.annotations.is_empty());
        assert!(second_result.track.annotations.is_empty());
        let cache_dir = context
            .workspace()
            .ensure_cache_dir()
            .expect("should resolve cache directory")
            .join("annotations");
        let cached_paths = fs::read_dir(&cache_dir)
            .expect("should read annotation cache")
            .map(|entry| entry.expect("should read cached entry").path())
            .collect::<Vec<_>>();
        assert_eq!(cached_paths.len(), 1);
        assert_eq!(
            fs::read(&cached_paths[0]).expect("should read cached annotation"),
            contents
        );
    }

    #[test]
    fn test_unindexed_remote_gzip_annotation_is_decompressed_from_cache() {
        let context = setup_gen();
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(b"##gff-version 3\n")
            .expect("should compress annotation");
        let compressed = encoder
            .finish()
            .expect("should finish compressed annotation");
        let (asset_uri, server) = serve_http_content(&compressed, 1);
        let file_addition = AnnotationAssetEntry {
            id: HashId::convert_str("unindexed-remote-gzip-annotation"),
            asset_uri: format!("{asset_uri}.gff3.gz"),
            file_type: FileTypes::Gff3,
            checksum: None,
        };
        let entry = AnnotationFileEntry {
            file_addition: file_addition.clone(),
            index_file_addition: None,
            attribute_index_file_addition: None,
            name: None,
            display_name: "remote-gzip-track".to_string(),
        };
        let node_filter = HashSet::new();
        let request = AnnotationFileTrackRequest {
            conn: context.graph().conn(),
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "collection",
            sample_name: "sample",
            block_group_name: None,
            query: None,
            node_filter: &node_filter,
            entry: &entry,
        };

        let result =
            load_annotation_file_track(&request).expect("should decode remote gzip annotation");
        server.join().expect("should finish HTTP server");
        let cached_result =
            load_annotation_file_track(&request).expect("should decode cached gzip annotation");

        assert!(result.track.annotations.is_empty());
        assert!(cached_result.track.annotations.is_empty());
        let cache_path =
            remote_annotation_cache_path(context.workspace(), &file_addition, "annotations")
                .expect("should resolve annotation cache path");
        assert_eq!(
            fs::read(cache_path).expect("should read compressed annotation cache"),
            compressed
        );
    }

    #[test]
    fn test_indexed_remote_annotation_without_range_support_uses_cache_fallback() {
        let context = setup_gen();
        let contents = include_bytes!("../../fixtures/chr22_100k_no_samples.vcf.gz");
        let (asset_uri, server) = serve_http_content(contents, 3);
        let file_addition = AnnotationAssetEntry {
            id: HashId::convert_str("remote-indexed-annotation"),
            asset_uri,
            file_type: FileTypes::Gff3,
            checksum: None,
        };
        let index_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("chr22_100k_no_samples.vcf.gz.tbi");

        let bytes = load_indexed_annotation_bytes(
            context.workspace(),
            &file_addition,
            None,
            AnnotationCoordinateIndex::Tabix(
                tabix::fs::read(&index_path).expect("should read tabix index"),
            ),
            &IndexedRead {
                reference_name: "chr22",
                // The fixture's records put their position in the second column, as BED does.
                file_type: FileTypes::Bed,
                checksum: None,
                query: AnnotationQuery::Window(16_050_074, 16_050_120),
            },
        )
        .expect("should retry the indexed query from a cached file");
        server.join().expect("should finish HTTP server");

        let records = String::from_utf8(bytes.bytes).expect("should return text records");
        assert!(records.contains("chr22\t16050075"));
        assert!(records.contains("chr22\t16050115"));

        let cache_path =
            remote_annotation_cache_path(context.workspace(), &file_addition, "annotations")
                .expect("should resolve annotation cache path");
        assert_eq!(
            fs::read(&cache_path).expect("should read cached annotation"),
            contents
        );

        let cached_bytes = load_indexed_annotation_bytes(
            context.workspace(),
            &file_addition,
            None,
            AnnotationCoordinateIndex::Tabix(
                tabix::fs::read(index_path).expect("should reread tabix index"),
            ),
            &IndexedRead {
                reference_name: "chr22",
                // The fixture's records put their position in the second column, as BED does.
                file_type: FileTypes::Bed,
                checksum: None,
                query: AnnotationQuery::Window(16_050_074, 16_050_120),
            },
        )
        .expect("should reuse the cached file");
        assert!(!cached_bytes.bytes.is_empty());
    }

    fn setup_versioned_annotation_assets() -> (TestContext, tempfile::TempDir, String, String) {
        let context = setup_gen_on_disk();
        let mut fasta_file = NamedTempFile::new().expect("should create temporary FASTA file");
        fasta_file
            .write_all(b">m123\nATCGATCGATCGATCGATCGGGAACACACAGAGA\n")
            .expect("should write FASTA");
        let fasta_path = fasta_file
            .path()
            .to_str()
            .expect("should encode FASTA path")
            .to_string();
        let operation_summary = import_fasta(
            &context,
            &fasta_path,
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import FASTA");
        commit_operation_summary(&context, &operation_summary).expect("should commit FASTA");

        let annotation_directory = tempdir().expect("should create annotation directory");
        let annotation_path = annotation_directory.path().join("genes.gff3.gz");
        let index_path = annotation_directory.path().join("genes.gff3.gz.tbi");
        let mut annotation_writer = fs::File::create(&annotation_path)
            .map(bgzf::io::Writer::new)
            .expect("should create compressed GFF");
        let mut indexer = tabix::index::Indexer::default();
        indexer.set_header(csi::binning_index::index::header::Builder::gff().build());
        let start_position = annotation_writer.virtual_position();
        writeln!(
            annotation_writer,
            "##gff-version 3\nm123\tgen-test\tgene\t5\t20\t.\t+\t.\tID=gene-a0001"
        )
        .expect("should write GFF annotation");
        let end_position = annotation_writer.virtual_position();
        annotation_writer
            .finish()
            .expect("should finish compressed GFF");
        indexer
            .add_record(
                "m123",
                Position::try_from(5).expect("should create GFF start position"),
                Position::try_from(20).expect("should create GFF end position"),
                csi::binning_index::index::reference_sequence::bin::Chunk::new(
                    start_position,
                    end_position,
                ),
            )
            .expect("should index GFF annotation");
        let index = indexer.build();
        let mut index_writer = fs::File::create(&index_path)
            .map(tabix::io::Writer::new)
            .expect("should create tabix index");
        index_writer
            .write_index(&index)
            .expect("should write tabix index");
        index_writer
            .try_finish()
            .expect("should finish tabix index");
        let annotation_path = annotation_path
            .to_str()
            .expect("should encode annotation path")
            .to_string();
        let index_path = index_path
            .to_str()
            .expect("should encode index path")
            .to_string();

        let operation_summary = add_annotation_file(
            &context,
            &annotation_path,
            Some("gff3"),
            Some(&index_path),
            Some("genes"),
            Some("add genes"),
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record annotation file metadata");
        DoltHistoryStore::new(context.graph().conn())
            .commit_all(&operation_summary.summary)
            .expect("should commit annotation file metadata");
        (context, annotation_directory, annotation_path, index_path)
    }

    #[test]
    fn test_annotations_use_versioned_assets_after_source_removal() {
        let (context, _annotation_directory, annotation_path, index_path) =
            setup_versioned_annotation_assets();
        fs::remove_file(annotation_path).expect("should remove original annotation source");
        fs::remove_file(index_path).expect("should remove original annotation index");
        let conn = context.graph().conn();
        let entry = load_annotation_file_entries(conn, None)
            .into_iter()
            .find(|entry| entry.name.as_deref() == Some("genes"))
            .expect("should find committed annotation entry");
        let block_group = Sample::get_block_groups(conn, "test", Sample::DEFAULT_NAME, None)
            .into_iter()
            .find(|block_group| block_group.name == "m123")
            .expect("should find imported block group");
        let graph = BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None)
            .expect("should load block group graph");
        let node_filter = graph
            .nodes()
            .map(|node| node.node_id)
            .collect::<HashSet<_>>();
        let result = load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "test",
            sample_name: Sample::DEFAULT_NAME,
            block_group_name: Some("m123"),
            query: Some(AnnotationQuery::Window(0, 34)),
            node_filter: &node_filter,
            entry: &entry,
        })
        .expect("should load annotation from the retained asset");
        assert!(
            result.index_available,
            "retained tabix index should be detected"
        );
        assert!(
            result
                .track
                .annotations
                .iter()
                .any(|annotation| annotation.name == "gene-a0001"),
            "retained annotation should contain gene-a0001"
        );
    }

    #[test]
    fn test_annotation_query_window_past_the_index_range_is_clamped() {
        let (context, _annotation_directory, _annotation_path, _index_path) =
            setup_versioned_annotation_assets();
        let conn = context.graph().conn();
        let entry = load_annotation_file_entries(conn, None)
            .into_iter()
            .find(|entry| entry.name.as_deref() == Some("genes"))
            .expect("should find committed annotation entry");
        let node_filter = HashSet::new();
        let result = load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "test",
            sample_name: Sample::DEFAULT_NAME,
            block_group_name: Some("m123"),
            query: Some(AnnotationQuery::Window(0, 1 << 40)),
            node_filter: &node_filter,
            entry: &entry,
        });
        assert!(
            result.is_ok(),
            "a window past the index's range should not fail: {:?}",
            result.err()
        );
    }

    /// An indexed BED of `features`, given as sorted `(start, end)` pairs. The index's chunks
    /// are 16,384 bp wide.
    fn indexed_bed(features: &[(usize, usize)]) -> (Vec<u8>, tabix::Index) {
        let mut writer = bgzf::io::Writer::new(Vec::new());
        let mut indexer = tabix::index::Indexer::default();
        indexer.set_header(csi::binning_index::index::header::Builder::bed().build());
        for &(start, end) in features {
            let chunk_start = writer.virtual_position();
            writeln!(writer, "chr1\t{start}\t{end}\tfeature").expect("should write the BED record");
            indexer
                .add_record(
                    "chr1",
                    Position::try_from(start + 1).expect("should create the start"),
                    Position::try_from(end).expect("should create the end"),
                    csi::binning_index::index::reference_sequence::bin::Chunk::new(
                        chunk_start,
                        writer.virtual_position(),
                    ),
                )
                .expect("should index the BED record");
        }
        let bytes = writer.finish().expect("should finish the BED file");
        (bytes, indexer.build())
    }

    fn read_around(features: &[(usize, usize)], position: i64) -> (Vec<i64>, (i64, i64)) {
        let (bytes, index) = indexed_bed(features);
        let read = IndexedRead {
            reference_name: "chr1",
            file_type: FileTypes::Bed,
            checksum: None,
            query: AnnotationQuery::Around {
                position,
                path_length: 1_000_000,
            },
        };
        let records = load_coordinate_region_bytes(Cursor::new(bytes), index, &read)
            .expect("should query the BED file");
        (
            record_starts(&records.bytes, FileTypes::Bed).collect(),
            records.covered_positions,
        )
    }

    fn evenly_spaced() -> Vec<(usize, usize)> {
        (0..1_000)
            .map(|feature| (feature * 1_000, feature * 1_000 + 10))
            .collect()
    }

    #[test]
    fn test_read_around_a_position_takes_its_index_chunk_and_both_neighbors() {
        let (starts, covered) = read_around(&evenly_spaced(), 500_000);
        // Position 500,000 is in chunk 30, so chunks 29 to 31 are read.
        let expected: Vec<i64> = (476..525).map(|feature| feature * 1_000).collect();
        assert_eq!(starts, expected);
        assert_eq!(covered, (30 * 16_384, 31 * 16_384 - 1));
    }

    #[test]
    fn test_read_around_the_ends_of_the_path_never_reloads_past_them() {
        let (starts, (low, high)) = read_around(&evenly_spaced(), 0);
        assert_eq!((starts[0], starts.last()), (0, Some(&32_000)));
        assert_eq!(low, i64::MIN);
        assert_eq!(high, 16_383);

        let (starts, (low, high)) = read_around(&evenly_spaced(), 1_000_000);
        assert_eq!(starts.last(), Some(&999_000));
        assert_eq!(low, 61 * 16_384);
        assert_eq!(high, i64::MAX);
    }

    #[test]
    fn test_read_around_a_position_reaches_across_empty_chunks() {
        let features = [(100, 200), (500_000, 500_100), (900_000, 900_100)];
        let (starts, _) = read_around(&features, 500_000);
        assert_eq!(starts, [100, 500_000, 900_000]);
    }

    #[test]
    fn test_read_around_a_position_returns_a_record_spanning_chunks_once() {
        let features = [(470_000, 530_000), (500_000, 500_100)];
        let (starts, _) = read_around(&features, 500_000);
        assert_eq!(starts, [470_000, 500_000]);
    }

    #[test]
    fn test_annotations_ignore_altered_local_sources() {
        let (context, _annotation_directory, annotation_path, index_path) =
            setup_versioned_annotation_assets();
        fs::write(annotation_path, b"altered local annotation")
            .expect("should alter original annotation source");
        fs::write(index_path, b"altered local index")
            .expect("should alter original annotation index");
        let conn = context.graph().conn();
        let entry = load_annotation_file_entries(conn, None)
            .into_iter()
            .find(|entry| entry.name.as_deref() == Some("genes"))
            .expect("should find committed annotation entry");
        let block_group = Sample::get_block_groups(conn, "test", Sample::DEFAULT_NAME, None)
            .into_iter()
            .find(|block_group| block_group.name == "m123")
            .expect("should find imported block group");
        let graph = BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None)
            .expect("should load block group graph");
        let node_filter = graph
            .nodes()
            .map(|node| node.node_id)
            .collect::<HashSet<_>>();
        let result = load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "test",
            sample_name: Sample::DEFAULT_NAME,
            block_group_name: Some("m123"),
            query: Some(AnnotationQuery::Window(0, 34)),
            node_filter: &node_filter,
            entry: &entry,
        })
        .expect("should load annotation from the retained asset");
        assert!(
            result.index_available,
            "retained tabix index should be detected"
        );
        assert!(
            result
                .track
                .annotations
                .iter()
                .any(|annotation| annotation.name == "gene-a0001"),
            "retained annotation should contain gene-a0001"
        );
    }

    /// The features a file draws on a graph of one 240 bp sequence, as `(name, segments)`.
    fn load_file_features(file_name: &str, records: &str) -> Vec<(String, Vec<(i64, i64)>)> {
        let context = setup_gen_on_disk();
        let directory = tempdir().expect("should create the input directory");
        let fasta_path = directory.path().join("chr1.fa");
        fs::write(&fasta_path, format!(">chr1\n{}\n", "ACGT".repeat(60)))
            .expect("should write the FASTA");
        import_fasta(
            &context,
            &fasta_path
                .to_str()
                .expect("should encode the path")
                .to_string(),
            "test",
            Sample::DEFAULT_NAME,
            None,
            None,
        )
        .expect("should import the FASTA");
        let annotation_path = directory.path().join(file_name);
        fs::write(&annotation_path, records).expect("should write the annotations");
        add_annotation_file(
            &context,
            annotation_path.to_str().expect("should encode the path"),
            None,
            None,
            Some(file_name),
            None,
            AnnotationFileChecksumOverrides::default(),
        )
        .expect("should record the annotation file");
        let conn = context.graph().conn();
        let block_group = Sample::get_block_groups(conn, "test", Sample::DEFAULT_NAME, None)
            .into_iter()
            .next()
            .expect("should import one block group");
        let node_filter = BlockGroup::get_graph(conn, context.workspace(), &block_group.id, None)
            .expect("should load the graph")
            .nodes()
            .map(|node| node.node_id)
            .collect::<HashSet<_>>();
        let entry = load_annotation_file_entries(conn, None)
            .into_iter()
            .next()
            .expect("should list the file");
        let loaded = load_annotation_file_track(&AnnotationFileTrackRequest {
            conn,
            history_ref: None,
            workspace: context.workspace(),
            collection_name: "test",
            sample_name: Sample::DEFAULT_NAME,
            block_group_name: Some(&block_group.name),
            query: Some(AnnotationQuery::Window(0, 240)),
            node_filter: &node_filter,
            entry: &entry,
        })
        .expect("should load the file");
        let mut features = loaded
            .track
            .annotations
            .into_iter()
            .map(|span| {
                let segments = span
                    .segments
                    .iter()
                    .map(|segment| (segment.range.start, segment.range.end))
                    .collect();
                (span.name, segments)
            })
            .collect::<Vec<_>>();
        features.sort();
        features
    }

    fn feature(name: &str, start: i64, end: i64) -> (String, Vec<(i64, i64)>) {
        (name.to_string(), vec![(start, end)])
    }

    #[test]
    fn test_gff_records_sharing_a_name_stay_separate_features() {
        let features = load_file_features(
            "genes.gff3",
            concat!(
                "##gff-version 3\n",
                "chr1\tt\tgene\t20\t90\t.\t+\t.\tgene=outer\n",
                "chr1\tt\tgene\t30\t60\t.\t+\t.\tgene=outer\n",
                "chr1\tt\texon\t100\t120\t.\t+\t.\tName=spliced;ID=one\n",
                "chr1\tt\texon\t140\t160\t.\t+\t.\tName=spliced;ID=one\n",
                "chr1\tt\texon\t180\t200\t.\t+\t.\tName=spliced;ID=two\n",
            ),
        );

        assert_eq!(
            features,
            vec![
                feature("outer", 19, 90),
                feature("outer", 29, 60),
                ("spliced".to_string(), vec![(99, 120), (139, 160)]),
                feature("spliced", 179, 200),
            ]
        );
    }

    #[test]
    fn test_bed_records_sharing_a_name_stay_separate_features() {
        let features = load_file_features(
            "genes.bed",
            "chr1\t19\t90\touter\t0\t+\nchr1\t29\t60\touter\t0\t+\n",
        );

        assert_eq!(
            features,
            vec![feature("outer", 19, 90), feature("outer", 29, 60)]
        );
    }

    #[test]
    fn test_a_gene_and_its_coding_sequence_draw_one_bar() {
        let features = load_file_features(
            "genes.gff3",
            concat!(
                "##gff-version 3\n",
                "chr1\tt\tsource\t1\t240\t.\t+\t.\torganism=test\n",
                "chr1\tt\tgene\t20\t90\t.\t+\t.\tgene=thrL\n",
                "chr1\tt\tCDS\t20\t90\t.\t+\t0\tgene=thrL;product=leader\n",
                "chr1\tt\tgene\t100\t200\t.\t+\t.\tgene=thrA\n",
                "chr1\tt\tCDS\t100\t150\t.\t+\t0\tgene=thrA\n",
                "chr1\tt\tgene\t210\t230\t.\t+\t.\tgene=both\n",
                "chr1\tt\tgene\t210\t230\t.\t-\t.\tgene=both\n",
            ),
        );

        assert_eq!(
            features,
            vec![
                feature("both", 209, 230),
                feature("both", 209, 230),
                feature("thrA", 99, 150),
                feature("thrA", 99, 200),
                feature("thrL", 19, 90),
            ]
        );
    }

    #[test]
    fn test_features_that_differ_on_an_unloaded_node_both_draw() {
        let loaded_node = HashId::convert_str("loaded");
        let unloaded_node = HashId::convert_str("unloaded");
        let records = format!(
            "{loaded_node}\tt\tgene\t1\t10\t.\t+\t.\tName=gene;ID=long\n\
             {unloaded_node}\tt\tgene\t1\t5\t.\t+\t.\tName=gene;ID=long\n\
             {loaded_node}\tt\tgene\t1\t10\t.\t+\t.\tName=gene;ID=short\n"
        );

        let spans = parse_translated_gff(
            Cursor::new(records),
            &HashSet::from([loaded_node]),
            "genes",
            HashMap::new(),
        );

        assert_eq!(spans.len(), 2);
        assert!(spans.iter().all(|span| span.segments.len() == 1));
    }

    #[test]
    fn test_depth_seven_csi_reads_first_and_u32_boundary_bins() {
        const DEPTH: u8 = 7;
        const MIN_SHIFT: u8 = 14;
        const FIRST_LEAF_BIN: usize = 299_593;
        const LAST_U32_LEAF_BIN: usize = 561_736;
        let boundary = i64::from(u32::MAX);
        let maximum = maximum_coordinate_inclusive(MIN_SHIFT, DEPTH, u32::MAX as usize);
        assert_eq!(maximum, boundary);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(maximum_coordinate_inclusive(63, 0, usize::MAX), i64::MAX);
        assert_eq!(
            coordinate_window_bounds((boundary - 1, boundary + 10), maximum),
            Some((boundary, boundary))
        );
        assert_eq!(
            coordinate_window_bounds((boundary, boundary + 10), maximum),
            None
        );

        let first_record = b"m123\tsource\tgene\t1\t34\t.\t+\t.\tName=first\n";
        let boundary_record = format!(
            "m123\tsource\tgene\t{}\t{}\t.\t+\t.\tName=boundary\n",
            u32::MAX,
            u32::MAX
        );
        let mut writer = bgzf::io::Writer::new(Vec::new());

        let first_start = writer.virtual_position();
        writer
            .write_all(first_record)
            .expect("should write the first GFF record");
        let first_chunk = csi::binning_index::index::reference_sequence::bin::Chunk::new(
            first_start,
            writer.virtual_position(),
        );

        let boundary_start = writer.virtual_position();
        writer
            .write_all(boundary_record.as_bytes())
            .expect("should write the boundary GFF record");
        let boundary_chunk = csi::binning_index::index::reference_sequence::bin::Chunk::new(
            boundary_start,
            writer.virtual_position(),
        );
        let bytes = writer.finish().expect("should finish the BGZF data");

        let bins = [
            (
                FIRST_LEAF_BIN,
                csi::binning_index::index::reference_sequence::bin::Bin::new(vec![first_chunk]),
            ),
            (
                LAST_U32_LEAF_BIN,
                csi::binning_index::index::reference_sequence::bin::Bin::new(vec![boundary_chunk]),
            ),
        ]
        .into_iter()
        .collect();
        let offsets = [
            (FIRST_LEAF_BIN, first_chunk.start()),
            (LAST_U32_LEAF_BIN, boundary_chunk.start()),
        ]
        .into_iter()
        .collect();
        let reference_sequence =
            csi::binning_index::index::ReferenceSequence::new(bins, offsets, None);
        let mut header = csi::binning_index::index::header::Builder::gff().build();
        header.reference_sequence_names_mut().insert("m123".into());
        let index = csi::Index::builder()
            .set_min_shift(MIN_SHIFT)
            .set_depth(DEPTH)
            .set_header(header)
            .set_reference_sequences(vec![reference_sequence])
            .build();
        let first_region = "m123:1-34"
            .parse::<Region>()
            .expect("should parse the first depth-seven query region");
        let first_chunks = query_wide_csi_index(&index, 0, first_region.interval())
            .expect("should select the first depth-seven leaf bin");
        assert_eq!(first_chunks, vec![first_chunk]);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            first_chunks,
            csi::BinningIndex::query(&index, 0, first_region.interval())
                .expect("should select the same first leaf through noodles")
        );

        let boundary_region = format!("m123:{boundary}-{boundary}")
            .parse::<Region>()
            .expect("should parse the upper wasm32 query region");
        let boundary_chunks = query_wide_csi_index(&index, 0, boundary_region.interval())
            .expect("should select the upper wasm32 leaf bin");
        assert_eq!(boundary_chunks, vec![boundary_chunk]);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            boundary_chunks,
            csi::BinningIndex::query(&index, 0, boundary_region.interval())
                .expect("should select the same upper leaf through noodles")
        );

        let read = |query| IndexedRead {
            reference_name: "m123",
            file_type: FileTypes::Gff3,
            checksum: None,
            query,
        };

        let first = load_coordinate_region_bytes(
            Cursor::new(bytes.as_slice()),
            PortableCsiIndex(index.clone()),
            &read(AnnotationQuery::Window(0, 34)),
        )
        .expect("should query and read the first depth-seven leaf bin");
        assert_eq!(first.bytes, first_record);

        let last = load_coordinate_region_bytes(
            Cursor::new(bytes.as_slice()),
            PortableCsiIndex(index),
            &read(AnnotationQuery::Window(boundary - 1, boundary)),
        )
        .expect("should query and read the upper wasm32 coordinate bin");
        assert_eq!(last.bytes, boundary_record.as_bytes());
    }
}
