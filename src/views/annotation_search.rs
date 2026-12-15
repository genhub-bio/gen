//! Region search over a sample's graph and its annotation files: the terminal viewer, the
//! browser viewer and the Python region parser all find names through here.
//!
//! Annotation files can be large and, in a browser, remote. A name is looked up in the file's
//! attribute index, which is read whole, and only the blocks holding the matching records are
//! then read from the file itself.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::Cursor,
    str,
    sync::Arc,
};

use gai::{MatchMode, NameIndexReader};
use gen_annotations::{
    AnnotationTranslationContext, translate_bed_annotation, translate_gff_annotation,
};
use gen_core::{HashId, NodeIntervalBlock, Sha256Hash, Strand, Workspace, region::Region};
use gen_models::{
    annotations::{Annotation, AnnotationExtra, GffAttribute},
    block_group::BlockGroup,
    db::GraphConnection,
    file_types::FileTypes,
    interval_tree::IntervalTreeSource as _,
    reference_alias::ReferenceAlias,
    region::{ResolvedGenRegion, resolve_block_group},
};
use intervaltree::IntervalTree;
use noodles::gff;

use crate::views::{
    annotation_files::{AnnotationAssetEntry, AnnotationFileEntry, load_annotation_file_entries},
    annotation_groups::AnnotationGroupEntry,
    annotations::{
        AnnotationCoordinateIndex, materialize_annotation_asset, read_annotation_window,
        read_coordinate_index,
    },
    region_match::{ModelRegionMatch, resolve_model_matches, translate_user_region},
};

/// A region a search found, with the text to list it by. A match from an annotation file is
/// translated onto the graph only once it is chosen, since a query can match many records.
#[derive(Clone, Debug)]
pub struct RegionSearchMatch {
    pub label: String,
    pub(super) target: RegionSearchTarget,
}

#[derive(Clone, Debug)]
pub(super) enum RegionSearchTarget {
    Resolved(Box<ResolvedGenRegion>),
    FileAnnotation {
        region: Region,
        records: Box<FileAnnotationRecords>,
    },
}

impl RegionSearchMatch {
    /// The block group the match is on, when it is not the one that was searched from.
    /// Annotation files are only searched on that one.
    pub fn block_group(&self) -> Option<&BlockGroup> {
        match &self.target {
            RegionSearchTarget::Resolved(region) => Some(&region.block_group),
            RegionSearchTarget::FileAnnotation { .. } => None,
        }
    }

    #[cfg(all(feature = "cli", not(target_os = "emscripten")))]
    pub(super) fn needs_selection_resolution(&self) -> bool {
        matches!(&self.target, RegionSearchTarget::FileAnnotation { .. })
    }

    pub(super) fn resolved_region(&self) -> Result<&ResolvedGenRegion, String> {
        match &self.target {
            RegionSearchTarget::Resolved(region) => Ok(region.as_ref()),
            RegionSearchTarget::FileAnnotation { .. } => {
                Err("file annotation must be resolved before activation".to_string())
            }
        }
    }
}

pub(super) struct RegionSearchRequest<'a> {
    pub(super) conn: &'a GraphConnection,
    pub(super) workspace: &'a Workspace,
    pub(super) collection_name: &'a str,
    pub(super) sample_name: &'a str,
    pub(super) block_group: &'a BlockGroup,
    pub(super) history_ref: Option<&'a str>,
    pub(super) annotation_files: &'a [AnnotationFileEntry],
    pub(super) active_annotation_files: &'a HashSet<HashId>,
    /// Annotation group tracks the reader has switched off, whose annotations aren't searched.
    pub(super) hidden_annotation_groups: &'a [AnnotationGroupEntry],
    pub(super) index_cache: &'a RefCell<RegionSearchIndexCache>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct IndexedAssetIdentity {
    id: HashId,
    checksum: Option<Sha256Hash>,
    asset_uri: String,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct RegionSearchIndexIdentity {
    source: IndexedAssetIdentity,
    coordinate_index: IndexedAssetIdentity,
    attribute_index: IndexedAssetIdentity,
}

/// The two indexes of one annotation file, loaded.
pub(super) struct FileIndexes {
    names: NameIndexReader,
    coordinates: AnnotationCoordinateIndex,
}

#[derive(Clone)]
pub(super) enum CachedFileIndexes {
    Loaded(Arc<FileIndexes>),
    Failed(String),
}

pub(super) type RegionSearchIndexCache = HashMap<RegionSearchIndexIdentity, CachedFileIndexes>;

#[derive(Clone, Debug)]
pub(super) struct FileAnnotationRecords {
    entry: AnnotationFileEntry,
    pub(super) annotation_name: String,
    pub(super) raw_records: Vec<String>,
}

/// How a query is compared with the names in an annotation file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum NameMatch {
    /// Names containing the query, ignoring case, for a reader choosing from a list.
    Contains,
    /// The name equal to the query, for code that must land on one region.
    Exact,
}

impl NameMatch {
    fn matches(self, name: &str, query: &str) -> bool {
        match self {
            Self::Contains => name.to_lowercase().contains(&query.to_lowercase()),
            Self::Exact => name == query,
        }
    }
}

fn coordinate_match(request: &RegionSearchRequest<'_>, query: &str) -> Option<RegionSearchMatch> {
    if !query.starts_with(|character: char| character.is_ascii_digit()) {
        return None;
    }
    let qualified = format!("{}:{query}", request.block_group.name);
    let region = Region::parse(&qualified).ok()?;
    let (start, end) = region.require_coordinates().ok()?;
    if end < start {
        return None;
    }
    let resolved = resolve_block_group(
        &translate_user_region(&region),
        request.conn,
        request.collection_name,
        request.sample_name,
    )
    .ok()?;
    Some(RegionSearchMatch {
        label: format!("{qualified} (block group)"),
        target: RegionSearchTarget::Resolved(Box::new(resolved)),
    })
}

pub(super) fn resolve_region_search_matches(
    request: &RegionSearchRequest<'_>,
    query: &str,
) -> Result<Vec<RegionSearchMatch>, String> {
    let reference_names = searchable_reference_names(request)?;
    let mut index_cache = request.index_cache.borrow_mut();
    let mut file_search_errors = Vec::new();
    let literal_file_records = query_active_annotation_files(
        request,
        query,
        &reference_names,
        &mut index_cache,
        &mut file_search_errors,
    );

    // GFF aliases such as `GeneID:123` are literal attribute values for file lookup. Keep the
    // parsed model/path region separate so the query can also return coordinate matches.
    let literal_colon_alias = query.contains(':')
        && literal_file_records
            .iter()
            .any(|records| records.annotation_name.contains(':'));
    let user_region = match Region::parse(query) {
        Ok(region) => region,
        Err(_error) if literal_colon_alias => Region {
            name: query.to_string(),
            start: None,
            end: None,
        },
        Err(error) => {
            return Err(file_search_errors.first().map_or_else(
                || error.to_string(),
                |file_error| format!("{error}; {file_error}"),
            ));
        }
    };
    let region = translate_user_region(&user_region);
    let file_region = if literal_colon_alias {
        Region {
            name: query.to_string(),
            start: None,
            end: None,
        }
    } else {
        region.clone()
    };

    let file_records = if file_region.start.is_some() || file_region.end.is_some() {
        query_active_annotation_files(
            request,
            &file_region.name,
            &reference_names,
            &mut index_cache,
            &mut file_search_errors,
        )
    } else {
        literal_file_records
    };
    let model_matches = resolve_model_matches(
        request.conn,
        request.collection_name,
        request.sample_name,
        &region,
        query,
        &mut file_search_errors,
    );
    let mut matches = without_hidden_groups(request, model_matches)?
        .into_iter()
        .map(|model_match| RegionSearchMatch {
            label: model_match.label,
            target: RegionSearchTarget::Resolved(Box::new(model_match.region)),
        })
        .collect::<Vec<_>>();

    // Prefer a coordinate on this page without hiding annotations named like coordinates.
    if let Some(coordinate) = coordinate_match(request, query) {
        matches.insert(0, coordinate);
    }

    for file_records in file_records {
        matches.push(RegionSearchMatch {
            label: format!(
                "{} (file annotation: {})",
                file_records.annotation_name, file_records.entry.display_name
            ),
            target: RegionSearchTarget::FileAnnotation {
                region: file_region.clone(),
                records: Box::new(file_records),
            },
        });
    }

    if matches.is_empty() {
        if let Some(error) = file_search_errors.first() {
            return Err(error.clone());
        }
        return Err(format!("no region matched {query}"));
    }

    Ok(matches)
}

/// Drop the annotations a hidden group track would have drawn, and the accessions they name, so
/// search offers only what the plot can show.
fn without_hidden_groups(
    request: &RegionSearchRequest<'_>,
    matches: Vec<ModelRegionMatch>,
) -> Result<Vec<ModelRegionMatch>, String> {
    let mut hidden_annotations = HashSet::new();
    let mut hidden_accessions = HashSet::new();
    for group in request.hidden_annotation_groups {
        let annotations = Annotation::query_by_group_and_block_group(
            request.conn,
            &group.name,
            &group.source_block_group_id,
            request.history_ref,
        )
        .map_err(|error| error.to_string())?;
        for annotation in annotations {
            hidden_annotations.insert(annotation.id);
            hidden_accessions.insert(annotation.accession_id);
        }
    }
    Ok(matches
        .into_iter()
        .filter(
            |found| match (&found.region.annotation, &found.region.accession) {
                (Some(annotation), _) => !hidden_annotations.contains(&annotation.id),
                (None, Some(accession)) => !hidden_accessions.contains(&accession.id),
                (None, None) => true,
            },
        )
        .collect())
}

fn searchable_reference_names(
    request: &RegionSearchRequest<'_>,
) -> Result<HashSet<String>, String> {
    let block_group_name = request.block_group.name.clone();
    let references_by_alias = ReferenceAlias::get_references_by_alias(
        request.conn,
        vec![block_group_name.clone()],
        request.history_ref,
    )
    .map_err(|error| error.to_string())?;
    let mut reference_names = HashSet::from([block_group_name.clone()]);
    reference_names.extend(
        references_by_alias
            .into_iter()
            .filter_map(|(alias, reference)| (reference == block_group_name).then_some(alias)),
    );
    Ok(reference_names)
}

fn indexed_asset_identity(asset: &AnnotationAssetEntry) -> IndexedAssetIdentity {
    IndexedAssetIdentity {
        id: asset.id,
        checksum: asset.checksum,
        asset_uri: asset.asset_uri.clone(),
    }
}

pub(super) fn indexed_source_identity(
    entry: &AnnotationFileEntry,
) -> Option<RegionSearchIndexIdentity> {
    Some(RegionSearchIndexIdentity {
        source: indexed_asset_identity(&entry.file_addition),
        coordinate_index: indexed_asset_identity(entry.index_file_addition.as_ref()?),
        attribute_index: indexed_asset_identity(entry.attribute_index_file_addition.as_ref()?),
    })
}

fn is_searchable(entry: &AnnotationFileEntry) -> bool {
    indexed_source_identity(entry).is_some()
        && matches!(
            entry.file_addition.file_type,
            FileTypes::Gff3 | FileTypes::Bed
        )
}

fn load_file_indexes(
    workspace: &Workspace,
    entry: &AnnotationFileEntry,
) -> Result<FileIndexes, String> {
    let (Some(coordinate_index), Some(attribute_index)) = (
        entry.index_file_addition.as_ref(),
        entry.attribute_index_file_addition.as_ref(),
    ) else {
        return Err("it has no recorded coordinate and attribute indexes".to_string());
    };
    let coordinate_path =
        materialize_annotation_asset(workspace, coordinate_index, "annotation-indexes")
            .map_err(|error| error.to_string())?;
    let attribute_path =
        materialize_annotation_asset(workspace, attribute_index, "annotation-search-attributes")
            .map_err(|error| error.to_string())?;
    let bytes = fs::read(attribute_path).map_err(|error| error.to_string())?;
    Ok(FileIndexes {
        names: NameIndexReader::from_bytes(bytes).map_err(|error| error.to_string())?,
        coordinates: read_coordinate_index(&coordinate_path).map_err(|error| error.to_string())?,
    })
}

fn cached_file_indexes<'a>(
    workspace: &Workspace,
    entry: &AnnotationFileEntry,
    cache: &'a mut RegionSearchIndexCache,
) -> Result<&'a FileIndexes, String> {
    let identity = indexed_source_identity(entry).ok_or_else(|| {
        format!(
            "{} has no recorded coordinate and attribute indexes",
            entry.display_name
        )
    })?;
    let cached =
        cache
            .entry(identity)
            .or_insert_with(|| match load_file_indexes(workspace, entry) {
                Ok(indexes) => CachedFileIndexes::Loaded(Arc::new(indexes)),
                Err(error) => CachedFileIndexes::Failed(error),
            });
    match cached {
        CachedFileIndexes::Loaded(indexes) => Ok(indexes),
        CachedFileIndexes::Failed(error) => Err(format!("{}: {error}", entry.display_name)),
    }
}

fn query_active_annotation_files(
    request: &RegionSearchRequest<'_>,
    query: &str,
    reference_names: &HashSet<String>,
    cache: &mut RegionSearchIndexCache,
    errors: &mut Vec<String>,
) -> Vec<FileAnnotationRecords> {
    let mut candidates = Vec::new();
    for entry in request.annotation_files {
        if !request
            .active_annotation_files
            .contains(&entry.file_addition.id)
            || !is_searchable(entry)
        {
            continue;
        }
        match query_annotation_file(
            request.workspace,
            entry,
            (query, NameMatch::Contains),
            reference_names,
            cache,
        ) {
            Ok(file_candidates) => candidates.extend(file_candidates),
            Err(error) => errors.push(error),
        }
    }
    candidates
}

/// The stretches of one file to read for the spans a name matched, as reference name, start
/// and end. Spans closer together than an index chunk share a read.
fn windows_to_read(
    indexes: &FileIndexes,
    query: &str,
    name_match: NameMatch,
    reference_names: &HashSet<String>,
) -> Result<Vec<(String, i64, i64)>, String> {
    let mode = match name_match {
        NameMatch::Contains => MatchMode::Contains,
        NameMatch::Exact => MatchMode::Exact,
    };
    let indexed_names = indexes.coordinates.reference_names();
    let mut spans = indexes
        .names
        .lookup_spans_with_mode(query, mode)
        .map_err(|error| error.to_string())?;
    spans.sort_by_key(|span| (span.reference_id, span.start));
    let width = indexes.coordinates.chunk_width();

    let mut windows: Vec<(String, i64, i64)> = Vec::new();
    for span in spans {
        let Some(reference_name) = indexed_names.get(span.reference_id as usize) else {
            return Err("the attribute index names a reference the file does not have".to_string());
        };
        if !reference_names
            .iter()
            .any(|name| name.eq_ignore_ascii_case(reference_name))
        {
            continue;
        }
        let start = i64::try_from(span.start).map_err(|error| error.to_string())?;
        let end = start.saturating_add(i64::try_from(span.length).unwrap_or(i64::MAX));
        match windows.last_mut() {
            Some((previous, _, previous_end))
                if previous == reference_name && start <= previous_end.saturating_add(width) =>
            {
                *previous_end = end.max(*previous_end);
            }
            _ => windows.push((reference_name.clone(), start, end)),
        }
    }
    Ok(windows)
}

/// The values of one record a search can match: the BED name column, or the GFF values of the
/// indexed attributes. `ID` is left out because it is a file-internal key.
fn record_names(file_type: FileTypes, line: &str, indexed_attributes: &[String]) -> Vec<String> {
    if file_type == FileTypes::Bed {
        return line
            .split('\t')
            .nth(3)
            .map(str::to_string)
            .into_iter()
            .collect();
    }
    let Some(Ok(record)) = gff::io::Reader::new(line.as_bytes()).record_bufs().next() else {
        return Vec::new();
    };
    record
        .attributes()
        .as_ref()
        .iter()
        .filter(|(tag, _)| {
            let tag = String::from_utf8_lossy(tag.as_ref());
            !tag.eq_ignore_ascii_case("id")
                && indexed_attributes
                    .iter()
                    .any(|attribute| attribute.eq_ignore_ascii_case(&tag))
        })
        .flat_map(|(_, values)| values.iter())
        .map(|value| String::from_utf8_lossy(value.as_ref()).into_owned())
        .collect()
}

pub(super) fn query_annotation_file(
    workspace: &Workspace,
    entry: &AnnotationFileEntry,
    (query, name_match): (&str, NameMatch),
    reference_names: &HashSet<String>,
    cache: &mut RegionSearchIndexCache,
) -> Result<Vec<FileAnnotationRecords>, String> {
    let file_error = |error: String| format!("{}: {error}", entry.display_name);
    let indexes = cached_file_indexes(workspace, entry, cache)?;
    let file_type = entry.file_addition.file_type;
    let indexed_attributes = &indexes.names.metadata().attributes;
    let mut grouped_records = BTreeMap::<String, (String, Vec<String>, HashSet<String>)>::new();
    for (reference_name, start, end) in
        windows_to_read(indexes, query, name_match, reference_names).map_err(file_error)?
    {
        let bytes = read_annotation_window(
            workspace,
            &entry.file_addition,
            indexes.coordinates.clone(),
            &reference_name,
            (start, end),
        )
        .map_err(|error| file_error(error.to_string()))?;
        let text = str::from_utf8(&bytes).map_err(|error| file_error(error.to_string()))?;
        // A window also returns neighbors of the matched records, which the name test drops.
        for line in text.lines() {
            let annotation_names = record_names(file_type, line, indexed_attributes)
                .into_iter()
                .filter(|name| !name.trim().is_empty() && name_match.matches(name, query))
                .collect::<HashSet<_>>();
            if annotation_names.is_empty() {
                continue;
            }

            let raw_record = if file_type == FileTypes::Bed {
                pad_bed_record(line)
            } else {
                line.to_string()
            };
            for annotation_name in annotation_names {
                let key = annotation_name.to_lowercase();
                let (_, raw_records, distinct_records) = grouped_records
                    .entry(key)
                    .or_insert_with(|| (annotation_name.clone(), Vec::new(), HashSet::new()));
                if distinct_records.insert(raw_record.clone()) {
                    raw_records.push(raw_record.clone());
                }
            }
        }
    }

    Ok(grouped_records
        .into_values()
        .map(|(annotation_name, raw_records, _)| FileAnnotationRecords {
            entry: entry.clone(),
            annotation_name,
            raw_records,
        })
        .collect())
}

fn pad_bed_record(raw_record: &str) -> String {
    let mut fields = raw_record.split('\t').collect::<Vec<_>>();
    while fields.len() < 6 {
        fields.push(match fields.len() {
            4 => "0",
            5 => ".",
            _ => "",
        });
    }
    fields.join("\t")
}

fn selected_annotation_records(raw_records: &[String]) -> Vec<u8> {
    let mut input = Vec::new();
    for raw_record in raw_records {
        input.extend_from_slice(raw_record.as_bytes());
        input.push(b'\n');
    }
    input
}

fn combine_file_annotation_records(
    name: &str,
    file_type: FileTypes,
    mut records: Vec<Annotation>,
) -> Result<Annotation, String> {
    if records.len() == 1 {
        let mut annotation = records
            .pop()
            .ok_or_else(|| "annotation has no translated records".to_string())?;
        annotation.name = name.to_string();
        return Ok(annotation);
    }

    let mut annotation = records
        .first()
        .cloned()
        .ok_or_else(|| "annotation has no translated records".to_string())?;
    let accession = annotation
        .cached_accession
        .snapshot()
        .ok_or_else(|| "translated annotation has no cached accession".to_string())?;
    let feature_strand = annotation
        .cached_interval_tree
        .as_ref()
        .and_then(|tree| tree.iter_sorted().next())
        .map(|element| element.value.strand)
        .unwrap_or(Strand::Unknown);

    if file_type == FileTypes::Gff3 {
        let attributes = records
            .iter()
            .filter_map(|record| record.extra.as_ref())
            .filter_map(|extra| extra.gff.as_ref())
            .flat_map(|extra| extra.attributes.iter().cloned())
            .collect::<Vec<GffAttribute>>();
        let gff_extra = annotation
            .extra
            .get_or_insert_with(AnnotationExtra::default)
            .gff
            .get_or_insert_with(Default::default);
        gff_extra.attributes = attributes;
    }

    if feature_strand == Strand::Reverse {
        records.reverse();
    }

    let mut position = 0_i64;
    let mut intervals = Vec::new();
    for record in &records {
        let interval_tree = record
            .cached_interval_tree
            .as_ref()
            .ok_or_else(|| "translated annotation has no cached intervals".to_string())?;
        let record_length = interval_tree
            .iter_sorted()
            .map(|element| element.range.end)
            .max()
            .unwrap_or_default();
        for element in interval_tree.iter_sorted() {
            let start = position.saturating_add(element.range.start);
            let end = position.saturating_add(element.range.end);
            let mut block = element.value;
            block.start = start;
            block.end = end;
            intervals.push((start..end, block));
        }
        position = position.saturating_add(record_length);
    }

    if intervals.is_empty() {
        return Err("annotation has no translated intervals".to_string());
    }

    let interval_tree = Arc::new(
        intervals
            .into_iter()
            .collect::<IntervalTree<i64, NodeIntervalBlock>>(),
    );
    let identifier = HashId::convert_str(name);
    annotation.id = identifier;
    annotation.name = name.to_string();
    annotation.accession_id = identifier;
    annotation.set_cached_interval_tree(Some(Arc::clone(&interval_tree)));

    let mut accession = accession.as_ref().clone();
    accession.id = identifier;
    accession.name = name.to_string();
    accession.set_cached_interval_tree(Some(interval_tree));
    annotation.set_accession(Arc::new(accession));
    Ok(annotation)
}

fn resolve_file_annotation_match(
    request: &RegionSearchRequest<'_>,
    region: &Region,
    file_records: FileAnnotationRecords,
) -> Result<RegionSearchMatch, String> {
    let mut translation_context = AnnotationTranslationContext::new(
        request.conn,
        request.workspace,
        request.collection_name,
        request.sample_name,
        request.history_ref,
    )
    .map_err(|error| error.to_string())?;
    let input = selected_annotation_records(&file_records.raw_records);
    let translated_records = match file_records.entry.file_addition.file_type {
        FileTypes::Gff3 => translate_gff_annotation(&mut translation_context, Cursor::new(input))
            .collect::<Result<Vec<_>, _>>(),
        FileTypes::Bed => translate_bed_annotation(&mut translation_context, Cursor::new(input))
            .collect::<Result<Vec<_>, _>>(),
        file_type => return Err(format!("unsupported annotation file type: {file_type:?}")),
    }
    .map_err(|error| error.to_string())?;
    let annotation = combine_file_annotation_records(
        &file_records.annotation_name,
        file_records.entry.file_addition.file_type,
        translated_records,
    )?;
    let annotation_length = annotation
        .length(request.conn)
        .map_err(|error| error.to_string())?;
    let (start, end) = match (region.start, region.end) {
        (None, None) => (0, annotation_length),
        (Some(start), None) => (start, annotation_length),
        (Some(start), Some(end)) => (start, end),
        (None, Some(_)) => return Err("invalid relative annotation range".to_string()),
    };
    let mut resolved_region =
        ResolvedGenRegion::from_annotation(request.conn, &annotation, start, end)
            .map_err(|error| error.to_string())?;
    resolved_region.block_group = request.block_group.clone();
    Ok(RegionSearchMatch {
        label: format!(
            "{} (file annotation: {})",
            file_records.annotation_name, file_records.entry.display_name
        ),
        target: RegionSearchTarget::Resolved(Box::new(resolved_region)),
    })
}

pub(super) fn resolve_selected_search_match(
    request: &RegionSearchRequest<'_>,
    search_match: RegionSearchMatch,
) -> Result<RegionSearchMatch, String> {
    let RegionSearchMatch { label, target } = search_match;
    match target {
        RegionSearchTarget::Resolved(region) => Ok(RegionSearchMatch {
            label,
            target: RegionSearchTarget::Resolved(region),
        }),
        RegionSearchTarget::FileAnnotation { region, records } => {
            resolve_file_annotation_match(request, &region, *records)
        }
    }
}

/// Keeps one record per distinct location, so a gene and its coding sequence listed on the
/// same bases count once. Records that overlap without coinciding describe different regions,
/// and joining them would spell bases twice.
fn distinct_locations(records: &mut FileAnnotationRecords) -> Result<(), String> {
    let bed = records.entry.file_addition.file_type == FileTypes::Bed;
    // The reference, start, end and strand columns of each format.
    let columns = if bed { [0, 1, 2, 5] } else { [0, 3, 4, 6] };
    let location = |record: &str| {
        let fields = record.split('\t').collect::<Vec<_>>();
        let field = |index: usize| fields.get(index).copied().unwrap_or_default();
        (
            field(columns[0]).to_string(),
            field(columns[1]).parse::<i64>().unwrap_or_default(),
            field(columns[2]).parse::<i64>().unwrap_or_default(),
            field(columns[3]).to_string(),
        )
    };
    let mut seen = HashSet::new();
    records
        .raw_records
        .retain(|record| seen.insert(location(record)));

    let mut locations = seen.into_iter().collect::<Vec<_>>();
    locations.sort();
    let overlapping = locations.windows(2).any(|pair| {
        let (previous, next) = (&pair[0], &pair[1]);
        // GFF ends are inclusive, BED ends are not.
        previous.0 == next.0 && (next.1 < previous.2 || (!bed && next.1 == previous.2))
    });
    if overlapping {
        return Err(format!(
            "'{}' names overlapping records in {}",
            records.annotation_name, records.entry.display_name
        ));
    }
    Ok(())
}

/// The region of `block_group` that one of `file_names` calls `region.name`, with the region's
/// coordinates counted from the annotation's start. `None` when none of them has that name.
///
/// The caller names the files because a file only says which reference its coordinates are on,
/// not which sample's, so Gen can't tell whether it fits this block group.
pub fn resolve_file_annotation_region(
    conn: &GraphConnection,
    workspace: &Workspace,
    block_group: &BlockGroup,
    region: &Region,
    file_names: &[String],
) -> Result<Option<ResolvedGenRegion>, String> {
    let mut annotation_files = load_annotation_file_entries(conn, None);
    for file_name in file_names {
        let mut named = annotation_files
            .iter()
            .filter(|entry| &entry.display_name == file_name)
            .peekable();
        if named.peek().is_none() {
            return Err(format!("there is no annotation file named '{file_name}'"));
        }
        if !named.any(is_searchable) {
            return Err(format!(
                "annotation file '{file_name}' has no name index to search"
            ));
        }
    }
    annotation_files.retain(|entry| file_names.contains(&entry.display_name));
    let index_cache = RefCell::new(RegionSearchIndexCache::default());
    let request = RegionSearchRequest {
        conn,
        workspace,
        collection_name: &block_group.collection_name,
        sample_name: &block_group.sample_name,
        block_group,
        history_ref: None,
        annotation_files: &annotation_files,
        active_annotation_files: &HashSet::new(),
        hidden_annotation_groups: &[],
        index_cache: &index_cache,
    };
    let reference_names = searchable_reference_names(&request)?;
    let mut matches = Vec::new();
    for entry in annotation_files.iter().filter(|entry| is_searchable(entry)) {
        matches.extend(query_annotation_file(
            workspace,
            entry,
            (&region.name, NameMatch::Exact),
            &reference_names,
            &mut index_cache.borrow_mut(),
        )?);
    }
    if matches.len() > 1 {
        let files = matches
            .iter()
            .map(|records| records.entry.display_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "'{}' is in more than one annotation file: {files}",
            region.name
        ));
    }
    let Some(mut records) = matches.pop() else {
        return Ok(None);
    };
    distinct_locations(&mut records)?;
    let search_match = resolve_file_annotation_match(&request, region, records)?;
    Ok(Some(search_match.resolved_region()?.clone()))
}
