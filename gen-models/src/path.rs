use core::ops::Range as RustRange;
use std::{
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::Arc,
};

use gen_core::{
    HASH_ID_SIZE, HashId, NodeIntervalBlock, PATH_END_NODE_ID, PATH_START_NODE_ID, PathBlock,
    Strand, Workspace, calculate_hash, is_end_node, is_start_node, is_terminal,
    range::{Range, RangeMapping},
    region::{Region, RegionResolutionError, RegionResolver},
    traits::Capnp,
};
use intervaltree::IntervalTree;
use itertools::Itertools;
use rusqlite::{ToSql, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use thiserror::Error;

use crate::{
    Direction, ModelSelect, ModelSelectError,
    block_group::{BlockGroup, BlockGroupSelect},
    block_group_edge::BlockGroupEdge,
    db::GraphConnection,
    edge::{Edge, EdgeData},
    errors::QueryError,
    foreign_key_cache::ForeignKeyCache,
    gen_models_capnp::path as PathCapnp,
    interval_tree::IntervalTreeSource,
    node::Node,
    sequence::SequenceError,
};

#[derive(Clone, Debug, Deserialize, Serialize, ModelSelect)]
#[model_select(table = "paths")]
pub struct Path {
    pub id: HashId,
    #[model_select(foreign_key(BlockGroup, cache = cached_block_group))]
    pub block_group_id: HashId,
    pub name: String,
    pub created_on: i64,
    /// Whether this path defines the coordinate reference for its block-group lineage.
    pub is_reference: bool,
    /// History ref this runtime model was selected from.
    #[serde(skip)]
    #[model_select(history_ref)]
    pub history_ref: Option<String>,
    /// Runtime-only block-group cache loaded from this path's selected model view.
    #[serde(skip)]
    #[model_select(skip)]
    pub cached_block_group: ForeignKeyCache<BlockGroup>,
    /// Runtime path-coordinate tree, excluded from persisted model identity.
    #[serde(skip)]
    #[model_select(skip)]
    pub cached_interval_tree: Option<Arc<IntervalTree<i64, NodeIntervalBlock>>>,
}

impl PartialEq for Path {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.block_group_id == other.block_group_id
            && self.name == other.name
            && self.created_on == other.created_on
            && self.is_reference == other.is_reference
    }
}

impl Eq for Path {}

impl Hash for Path {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.block_group_id.hash(state);
        self.name.hash(state);
        self.created_on.hash(state);
        self.is_reference.hash(state);
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum PathError {
    #[error("Database error: {0}")]
    DatabaseError(#[from] rusqlite::Error),
    #[error("Selector error: {0}")]
    ModelSelect(#[from] ModelSelectError),
    #[error("Missing path data: {0}")]
    Missing(String),
    #[error("Duplicate entry with uuid: {0}")]
    Duplicate(String),
    #[error("Invalid path: {0}")]
    Invalid(String),
    #[error("Problem querying for path: {0}")]
    Query(#[from] QueryError),
    #[error("Problem loading sequence for path: {0}")]
    Sequence(#[from] SequenceError),
}

impl<'a> Capnp<'a> for Path {
    type Builder = PathCapnp::Builder<'a>;
    type Reader = PathCapnp::Reader<'a>;

    fn write_capnp(&self, builder: &mut Self::Builder) {
        builder.set_id(&self.id.0).unwrap();
        builder.set_block_group_id(&self.block_group_id.0).unwrap();
        builder.set_name(&self.name);
        builder.set_created_on(self.created_on);
        builder.set_is_reference(self.is_reference);
    }

    fn read_capnp(reader: Self::Reader) -> Self {
        let id = reader
            .get_id()
            .unwrap()
            .as_slice()
            .unwrap()
            .try_into()
            .unwrap();
        let block_group_id = reader
            .get_block_group_id()
            .unwrap()
            .as_slice()
            .unwrap()
            .try_into()
            .unwrap();
        let name = reader.get_name().unwrap().to_string().unwrap();
        let created_on = reader.get_created_on();

        Path {
            id,
            block_group_id,
            name,
            created_on,
            is_reference: reader.get_is_reference(),
            history_ref: None,
            cached_block_group: ForeignKeyCache::default(),
            cached_interval_tree: None,
        }
    }
}

impl PathSelect<'_> {
    pub fn collection_name(self, collection_name: impl Into<String>) -> Self {
        let conn = self.conn;
        self.join_filtered_on(
            PathSelect::BlockGroupId,
            BlockGroupSelect::Id,
            BlockGroup::select(conn).collection_name(collection_name),
        )
    }

    pub fn sample_name(self, sample_name: impl Into<String>) -> Self {
        let conn = self.conn;
        self.join_filtered_on(
            PathSelect::BlockGroupId,
            BlockGroupSelect::Id,
            BlockGroup::select(conn).sample_name(sample_name),
        )
    }
}

// interesting gist here: https://gist.github.com/mbhall88/cd900add6335c96127efea0e0f6a9f48, see if we
// can expand this to ambiguous bases/keep case
pub fn revcomp(seq: &str) -> String {
    String::from_utf8(
        seq.chars()
            .rev()
            .map(|c| -> u8 {
                let is_upper = c.is_ascii_uppercase();
                let rc = c as u8;
                let v = if rc == 78 {
                    // N
                    rc
                } else if rc == 110 {
                    // n
                    rc
                } else if rc & 2 != 0 {
                    // CG
                    rc ^ 4
                } else {
                    // AT
                    rc ^ 21
                };
                if is_upper { v } else { v.to_ascii_lowercase() }
            })
            .collect(),
    )
    .unwrap()
}

#[derive(Clone, Debug)]
pub struct Annotation {
    pub name: String,
    pub start: i64,
    pub end: i64,
}

impl Path {
    pub(crate) fn resolve_candidates(
        region: &Region,
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
    ) -> Result<Vec<(Self, BlockGroup)>, PathError> {
        Path::select(conn)
            .name_case_insensitive(&region.name)
            .join_filtered_on(
                PathSelect::BlockGroupId,
                BlockGroupSelect::Id,
                BlockGroup::select(conn)
                    .collection_name(collection_name)
                    .sample_name(sample_name),
            )
            .models::<(Path, BlockGroup)>()
            .load()
            .map_err(PathError::from)
    }

    fn encode_edge_ids(edge_ids: &[HashId]) -> Vec<u8> {
        let mut encoded = Vec::with_capacity(edge_ids.len() * HASH_ID_SIZE);
        for edge_id in edge_ids {
            encoded.extend_from_slice(&edge_id.0);
        }
        encoded
    }

    /// Generates a deterministic path name from its parent and ordered edges.
    ///
    /// The parent name distinguishes identical routes reached from differently named parent
    /// paths. Repeating the same parent and route reuses the name, without copying the recursively
    /// generated parent name into the new row.
    pub fn generate_path_name(parent_path_name: &str, edge_ids: &[HashId]) -> String {
        let mut path_name_digest = Sha256::new();
        path_name_digest.update(parent_path_name.as_bytes());
        for edge_id in edge_ids {
            path_name_digest.update(edge_id.0);
        }
        format!("{:x}", path_name_digest.finalize())
    }

    fn decode_edge_ids(encoded: &[u8]) -> Vec<HashId> {
        let (edge_ids, remainder) = encoded.as_chunks::<HASH_ID_SIZE>();
        assert!(
            remainder.is_empty(),
            "Path edge ID blob should contain fixed-width identifiers"
        );
        edge_ids.iter().copied().map(HashId).collect()
    }

    /// Returns the ordered edge identifiers stored by a path at an optional history reference.
    pub fn edge_ids_for_path(
        conn: &GraphConnection,
        path_id: &HashId,
        history_ref: Option<&str>,
    ) -> Vec<HashId> {
        let query = format!(
            "SELECT edge_ids FROM {} WHERE id = :path_id",
            Self::table_name_with_history_ref(history_ref)
        );
        let mut query_params: Vec<(&str, &dyn ToSql)> = vec![(":path_id", path_id)];
        if let Some(history_ref) = history_ref.as_ref() {
            query_params.push((":history_ref", history_ref));
        }
        let encoded = conn
            .query_row(&query, &query_params[..], |row| row.get::<_, Vec<u8>>(0))
            .expect("should find path edge IDs");
        Self::decode_edge_ids(&encoded)
    }

    /// Returns one edge identifier without loading the path's complete edge blob.
    pub fn edge_id_at(
        conn: &GraphConnection,
        path_id: &HashId,
        index: usize,
        history_ref: Option<&str>,
    ) -> Option<HashId> {
        let start = index.checked_mul(HASH_ID_SIZE)?.checked_add(1)?;
        let start = i64::try_from(start).ok()?;
        let identifier_width = i64::try_from(HASH_ID_SIZE).expect("edge ID width should fit i64");
        let query = format!(
            "SELECT substr(edge_ids, :start, :identifier_width) FROM {} WHERE id = :path_id",
            Self::table_name_with_history_ref(history_ref)
        );
        let mut query_params: Vec<(&str, &dyn ToSql)> = vec![
            (":path_id", path_id),
            (":start", &start),
            (":identifier_width", &identifier_width),
        ];
        if let Some(history_ref) = history_ref.as_ref() {
            query_params.push((":history_ref", history_ref));
        }
        let encoded = conn
            .query_row(&query, &query_params[..], |row| row.get::<_, Vec<u8>>(0))
            .expect("should find path edge IDs");
        if encoded.is_empty() {
            None
        } else {
            Self::decode_edge_ids(&encoded).into_iter().next()
        }
    }

    /// Resolves the ordered edge identifiers stored by a path into edge records.
    pub fn edges_for_path(
        conn: &GraphConnection,
        path_id: &HashId,
        history_ref: Option<&str>,
    ) -> Vec<Edge> {
        let edge_ids = Self::edge_ids_for_path(conn, path_id, history_ref);
        let select = Edge::select(conn).with_ref(history_ref);
        let edges_by_id = select
            .query_by_ids(edge_ids.iter().copied())
            .expect("should load path edges by id")
            .into_iter()
            .map(|edge| (edge.id, edge))
            .collect::<HashMap<_, _>>();

        edge_ids
            .into_iter()
            .map(|edge_id| {
                edges_by_id
                    .get(&edge_id)
                    .cloned()
                    .expect("should load every path edge by id")
            })
            .collect()
    }

    fn validate_ordered_edges(edge_data: &[EdgeData]) -> Result<(), PathError> {
        let Some(mut first_edge) = edge_data.first() else {
            return Ok(());
        };
        for second_edge in &edge_data[1..] {
            if first_edge.target_node_id != second_edge.source_node_id {
                return Err(PathError::Invalid(format!(
                    "edges {} and {} do not share the same node ({} vs. {})",
                    first_edge.id_hash(),
                    second_edge.id_hash(),
                    first_edge.target_node_id,
                    second_edge.source_node_id
                )));
            }
            // Equal coordinates traverse a zero-length junction without consuming
            // sequence. Graphs use these to connect adjacent edits; stored paths
            // must preserve the same traversal. Only backward movement is invalid.
            if first_edge.target_coordinate > second_edge.source_coordinate {
                return Err(PathError::Invalid(format!(
                    "source coordinate {} for edge {} is before target coordinate {} for edge {}",
                    second_edge.source_coordinate,
                    second_edge.id_hash(),
                    first_edge.target_coordinate,
                    first_edge.id_hash()
                )));
            }
            if first_edge.target_strand != second_edge.source_strand {
                return Err(PathError::Invalid(format!(
                    "strand mismatch between consecutive edges {} and {}",
                    first_edge.id_hash(),
                    second_edge.id_hash()
                )));
            }
            first_edge = second_edge;
        }
        Ok(())
    }

    /// Validates an ordered path against its corresponding edge data.
    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(edge_ids, edge_data))
    )]
    pub fn validate_edges_in_memory(
        edge_ids: &[HashId],
        edge_data: &[EdgeData],
    ) -> Result<(), PathError> {
        if edge_ids.len() != edge_data.len() {
            return Err(PathError::Invalid(
                "path edge IDs and edge data must have the same length".to_string(),
            ));
        }
        for (edge_id, edge_data) in edge_ids.iter().zip(edge_data) {
            if *edge_id != edge_data.id_hash() {
                return Err(PathError::Invalid(format!(
                    "path edge ID {edge_id} does not match its edge data"
                )));
            }
        }

        Self::validate_ordered_edges(edge_data)
    }

    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(conn, edge_ids, block_group_id))
    )]
    pub fn validate_edges(
        conn: &GraphConnection,
        edge_ids: &[HashId],
        block_group_id: &HashId,
    ) -> Result<(), PathError> {
        // Validate against only the requested edges. A block group can be much larger than any
        // one path, and loading all of it here makes each additional path rescan the whole graph.
        let augmented_edges =
            BlockGroupEdge::specific_edges_for_block_group(conn, block_group_id, edge_ids, None);
        let bg_edge_ids = augmented_edges
            .iter()
            .map(|augmented_edge| augmented_edge.edge.id)
            .collect::<HashSet<_>>();

        if !edge_ids.iter().all(|edge_id| bg_edge_ids.contains(edge_id)) {
            return Err(PathError::Invalid(format!(
                "not all edges are in the block group ({block_group_id})"
            )));
        }

        let edges_by_id = augmented_edges
            .iter()
            .map(|augmented_edge| (&augmented_edge.edge.id, augmented_edge.edge.clone()))
            .collect::<HashMap<_, _>>();

        let ordered_edge_data = edge_ids
            .iter()
            .map(|edge_id| {
                edges_by_id.get(edge_id).cloned().ok_or_else(|| {
                    PathError::Invalid(format!(
                        "edge {edge_id} is not in the block group ({block_group_id})"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ordered_edge_data = ordered_edge_data
            .iter()
            .map(EdgeData::from)
            .collect::<Vec<_>>();
        Self::validate_ordered_edges(&ordered_edge_data)
    }

    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(conn, name, block_group_id, edge_ids))
    )]
    /// Creates a path with an explicit, immutable reference status.
    pub fn create(
        conn: &GraphConnection,
        name: &str,
        block_group_id: &HashId,
        edge_ids: &[HashId],
        is_reference: bool,
    ) -> Result<Path, PathError> {
        Path::validate_edges(conn, edge_ids, block_group_id)?;
        Self::create_from_edge_ids(conn, name, block_group_id, edge_ids, is_reference)
    }

    /// Creates a path from edges validated in memory with an explicit reference status.
    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(conn, name, block_group_id, edge_ids))
    )]
    pub fn create_with_validated_edges(
        conn: &GraphConnection,
        name: &str,
        block_group_id: &HashId,
        edge_ids: &[HashId],
        is_reference: bool,
    ) -> Result<Path, PathError> {
        Self::create_from_edge_ids(conn, name, block_group_id, edge_ids, is_reference)
    }

    fn create_from_edge_ids(
        conn: &GraphConnection,
        name: &str,
        block_group_id: &HashId,
        edge_ids: &[HashId],
        is_reference: bool,
    ) -> Result<Path, PathError> {
        let hash = HashId(calculate_hash(&format!("{block_group_id}:{name}")));
        if let Some(existing) = Self::select(conn).get_by_id(hash)? {
            if is_reference && !existing.is_reference {
                return Err(PathError::Invalid(
                    "an existing path cannot be promoted to reference".to_string(),
                ));
            }
            return Ok(existing);
        }
        let timestamp = chrono::Utc::now()
            .timestamp_nanos_opt()
            .expect("should fit timestamp");
        conn.execute(
            "INSERT INTO paths (id, name, block_group_id, created_on, edge_ids, is_reference)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                hash,
                name,
                block_group_id,
                timestamp,
                Self::encode_edge_ids(edge_ids),
                is_reference
            ],
        )?;
        Ok(Path {
            id: hash,
            name: name.to_string(),
            block_group_id: *block_group_id,
            created_on: timestamp,
            is_reference,
            history_ref: None,
            cached_block_group: ForeignKeyCache::default(),
            cached_interval_tree: None,
        })
    }

    /// Replaces a path's ordered edges after validation, preserving its identity and metadata.
    pub fn update_edges(
        &self,
        conn: &GraphConnection,
        edge_ids: &[HashId],
    ) -> Result<(), PathError> {
        Self::validate_edges(conn, edge_ids, &self.block_group_id)?;
        let updated = conn.execute(
            "UPDATE paths SET edge_ids = ?1 WHERE id = ?2 AND block_group_id = ?3",
            params![
                Self::encode_edge_ids(edge_ids),
                self.id,
                self.block_group_id
            ],
        )?;
        if updated == 0 {
            return Err(PathError::Missing(format!("path {}", self.id)));
        }
        Ok(())
    }

    pub fn delete(conn: &GraphConnection, name: &str, block_group_id: &HashId) {
        let query = "DELETE FROM paths where name = ?1 AND block_group_id = ?2;";
        conn.execute(query, params![name.to_string(), block_group_id])
            .unwrap();
    }

    pub fn get_by_id(conn: &GraphConnection, path_id: &HashId) -> Path {
        Path::select(conn)
            .id(*path_id)
            .load()
            .expect("should load path by id")
            .into_iter()
            .next()
            .expect("should find path by id")
    }

    pub fn query_for_collection(conn: &GraphConnection, collection_name: &str) -> Vec<Path> {
        Path::select(conn)
            .collection_name(collection_name)
            .order_by(PathSelect::CreatedOn, Direction::Desc)
            .load()
            .expect("should load collection paths")
    }

    pub fn query_for_collection_and_sample(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
    ) -> Vec<Path> {
        Path::select(conn)
            .join_filtered_on(
                PathSelect::BlockGroupId,
                BlockGroupSelect::Id,
                BlockGroup::select(conn)
                    .collection_name(collection_name)
                    .sample_name(sample_name),
            )
            .order_by(PathSelect::CreatedOn, Direction::Desc)
            .load()
            .expect("should load collection and sample paths")
    }

    pub fn sequence(
        &self,
        conn: &GraphConnection,
        workspace: &Workspace,
        history_ref: Option<&str>,
    ) -> Result<String, PathError> {
        let blocks = self.blocks(conn, workspace, history_ref)?;
        Ok(blocks
            .into_iter()
            .map(|block| block.block_sequence)
            .collect::<Vec<_>>()
            .join(""))
    }

    pub fn length(
        &self,
        conn: &GraphConnection,
        history_ref: Option<&str>,
    ) -> Result<i64, PathError> {
        if history_ref.is_none()
            && let Some(interval_tree) = &self.cached_interval_tree
        {
            return Ok(interval_tree
                .iter()
                .map(|entry| entry.value)
                .filter(|block| !is_terminal(block.node_id))
                .map(|block| block.end)
                .max()
                .unwrap_or(0));
        }

        let history_ref = history_ref.or(self.history_ref());
        let edges = Path::edges_for_path(conn, &self.id, history_ref);
        Ok(edges
            .into_iter()
            .tuple_windows()
            .map(|(into, out_of)| out_of.source_coordinate - into.target_coordinate)
            .sum())
    }

    /// Returns path blocks without loading their sequence content.
    ///
    /// Coordinate-only consumers do not need repository access and therefore should not require a
    /// workspace merely to calculate node ranges or path length.
    pub fn coordinate_blocks(
        &self,
        conn: &GraphConnection,
        history_ref: Option<&str>,
    ) -> Vec<PathBlock> {
        let edges = Path::edges_for_path(conn, &self.id, history_ref);
        let mut blocks = vec![];
        let mut path_length = 0;

        // NOTE: Adding a "start block" for the dedicated start sequence with a range from i64::MIN
        // to 0 makes interval tree lookups work better.  If the point being looked up is -1 (or
        // below), it will return this block.
        blocks.push(PathBlock {
            node_id: PATH_START_NODE_ID,
            block_sequence: "".to_string(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: i64::MIN + 1,
            path_end: 0,
            strand: Strand::Forward,
        });

        for (into, out_of) in edges.into_iter().tuple_windows() {
            let sequence_start = into.target_coordinate;
            let sequence_end = out_of.source_coordinate;
            let block_length = sequence_end - sequence_start;
            blocks.push(PathBlock {
                node_id: into.target_node_id,
                block_sequence: String::new(),
                sequence_start,
                sequence_end,
                path_start: path_length,
                path_end: path_length + block_length,
                strand: into.target_strand,
            });
            path_length += block_length;
        }

        // NOTE: Adding an "end block" for the dedicated end sequence with a range from the path
        // length to i64::MAX makes interval tree lookups work better.  If the point being looked up
        // is the path length (or higher), it will return this block.
        blocks.push(PathBlock {
            node_id: PATH_END_NODE_ID,
            block_sequence: "".to_string(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: path_length,
            path_end: i64::MAX - 1,
            strand: Strand::Forward,
        });

        blocks
    }

    pub fn blocks(
        &self,
        conn: &GraphConnection,
        workspace: &Workspace,
        history_ref: Option<&str>,
    ) -> Result<Vec<PathBlock>, PathError> {
        let mut blocks = self.coordinate_blocks(conn, history_ref);
        let sequence_node_ids = blocks
            .iter()
            .filter(|block| !is_start_node(block.node_id) && !is_end_node(block.node_id))
            .map(|block| block.node_id)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let sequences_by_node_id =
            Node::get_sequences_by_node_ids(conn, workspace, &sequence_node_ids, history_ref);

        for block in &mut blocks {
            if is_start_node(block.node_id) || is_end_node(block.node_id) {
                continue;
            }
            let sequence = sequences_by_node_id.get(&block.node_id).ok_or_else(|| {
                PathError::Missing(format!(
                    "Missing sequence for node {} while building path {}",
                    block.node_id, self.id
                ))
            })?;
            block.block_sequence = if block.strand == Strand::Reverse {
                revcomp(&sequence.get_sequence(block.sequence_start, block.sequence_end)?)
            } else {
                sequence.get_sequence(block.sequence_start, block.sequence_end)?
            };
        }

        Ok(blocks)
    }

    pub fn intervaltree(
        &self,
        conn: &GraphConnection,
    ) -> Result<Arc<IntervalTree<i64, NodeIntervalBlock>>, PathError> {
        IntervalTreeSource::intervaltree(self, conn)
    }

    pub fn find_block_mappings(
        &self,
        conn: &GraphConnection,
        other_path: &Path,
    ) -> Result<Vec<RangeMapping>, PathError> {
        // Given two paths, find the overlapping parts of common nodes/blocks and return a list af
        // mappings from subranges of one path to corresponding shared subranges of the other path
        let our_blocks = self.coordinate_blocks(conn, None);
        let their_blocks = other_path.coordinate_blocks(conn, None);

        let our_node_ids = our_blocks
            .iter()
            .map(|block| block.node_id)
            .collect::<HashSet<_>>();
        let their_node_ids = their_blocks
            .iter()
            .map(|block| block.node_id)
            .collect::<HashSet<_>>();
        let common_node_ids = our_node_ids
            .intersection(&their_node_ids)
            .copied()
            .collect::<HashSet<_>>();

        let mut our_blocks_by_node_id = HashMap::new();
        for block in our_blocks
            .iter()
            .filter(|block| common_node_ids.contains(&block.node_id))
        {
            our_blocks_by_node_id
                .entry(block.node_id)
                .or_insert(vec![])
                .push(block);
        }

        let mut their_blocks_by_node_id = HashMap::new();
        for block in their_blocks
            .iter()
            .filter(|block| common_node_ids.contains(&block.node_id))
        {
            their_blocks_by_node_id
                .entry(block.node_id)
                .or_insert(vec![])
                .push(block);
        }

        let mut mappings = vec![];
        for node_id in common_node_ids {
            let our_blocks = our_blocks_by_node_id.get(&node_id).unwrap();
            let our_sorted_blocks = our_blocks
                .clone()
                .into_iter()
                .sorted_by(|a, b| a.sequence_start.cmp(&b.sequence_start))
                .collect::<Vec<&PathBlock>>();
            let their_blocks = their_blocks_by_node_id.get(&node_id).unwrap();
            let their_sorted_blocks = their_blocks
                .clone()
                .into_iter()
                .sorted_by(|a, b| a.sequence_start.cmp(&b.sequence_start))
                .collect::<Vec<&PathBlock>>();

            for our_block in our_sorted_blocks {
                let mut their_block_index = 0;

                while their_block_index < their_sorted_blocks.len() {
                    let their_block = their_sorted_blocks[their_block_index];
                    if their_block.sequence_end <= our_block.sequence_start {
                        // If their block is before ours, move along to the next one
                        their_block_index += 1;
                    } else {
                        let our_range = Range {
                            start: our_block.sequence_start,
                            end: our_block.sequence_end,
                        };
                        let their_range = Range {
                            start: their_block.sequence_start,
                            end: their_block.sequence_end,
                        };

                        let common_ranges = our_range.overlap(&their_range);
                        if !common_ranges.is_empty() {
                            if common_ranges.len() > 1 {
                                panic!(
                                    "Found more than one common range for blocks with node {node_id}"
                                );
                            }

                            let common_range = &common_ranges[0];
                            let our_start = our_block.path_start
                                + (common_range.start - our_block.sequence_start);
                            let our_end = our_block.path_start
                                + (common_range.end - our_block.sequence_start);
                            let their_start = their_block.path_start
                                + (common_range.start - their_block.sequence_start);
                            let their_end = their_block.path_start
                                + (common_range.end - their_block.sequence_start);

                            let mapping = RangeMapping {
                                source_range: Range {
                                    start: our_start,
                                    end: our_end,
                                },
                                target_range: Range {
                                    start: their_start,
                                    end: their_end,
                                },
                            };
                            mappings.push(mapping);
                        }

                        if their_block.sequence_end < our_block.sequence_end {
                            // If their block ends before ours, move along to the next one
                            their_block_index += 1;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        Ok(mappings
            .into_iter()
            .sorted_by(|a, b| a.source_range.start.cmp(&b.source_range.start))
            .collect::<Vec<RangeMapping>>())
    }

    pub fn propagate_annotation(
        annotation: Annotation,
        mapping_tree: &IntervalTree<i64, RangeMapping>,
        sequence_length: i64,
    ) -> Option<Annotation> {
        /*
        This method contains the core logic for propagating an annotation from one path to another.
        The core rules are:

        1. If the annotation can be fully propagated to a matching subregion of the other path,
            we propagate it

        2. If only part of the annotation can be propagated to a partial subregion of the other
            path, we propagate just that part and truncate the rest

        3. If the first and last parts of the annotation can be propagated to subregions of the
            other path (but not one or more parts of the middle of the annotation), we propagate the
            entire annotation, including across the parts that don't match those of this path
         */

        // TODO: Add support for different propagation strategies
        // TODO: Handle circular contigs
        let start = annotation.start;
        let end = annotation.end;
        let mappings: Vec<RangeMapping> = mapping_tree
            .query(RustRange { start, end })
            .map(|x| x.value.clone())
            .collect();
        if mappings.is_empty() {
            return None;
        }

        let sorted_mappings: Vec<RangeMapping> = mappings
            .into_iter()
            .sorted_by(|a, b| a.source_range.start.cmp(&b.source_range.start))
            .collect();
        let first_mapping = sorted_mappings.first().unwrap();
        let last_mapping = sorted_mappings.last().unwrap();
        let translated_start = if first_mapping.source_range.contains(start) {
            first_mapping.source_range.translate_index(
                start,
                &first_mapping.target_range,
                sequence_length,
                false,
            )
        } else {
            Ok(first_mapping.target_range.start)
        };

        let translated_end = if last_mapping.source_range.contains(end) {
            last_mapping.source_range.translate_index(
                end,
                &last_mapping.target_range,
                sequence_length,
                false,
            )
        } else {
            Ok(last_mapping.target_range.end)
        };

        if translated_start.is_err() || translated_end.is_err() {
            return None;
        }

        Some(Annotation {
            name: annotation.name,
            start: translated_start.expect("Failed to translate start"),
            end: translated_end.expect("Failed to translate end"),
        })
    }

    pub fn get_mapping_tree(
        &self,
        conn: &GraphConnection,
        path: &Path,
    ) -> Result<IntervalTree<i64, RangeMapping>, PathError> {
        let mappings = self.find_block_mappings(conn, path)?;
        Ok(mappings
            .into_iter()
            .map(|mapping| {
                (
                    mapping.source_range.start..mapping.source_range.end,
                    mapping,
                )
            })
            .collect())
    }

    pub fn propagate_annotations(
        &self,
        conn: &GraphConnection,
        path: &Path,
        annotations: Vec<Annotation>,
    ) -> Result<Vec<Annotation>, PathError> {
        let mapping_tree = self.get_mapping_tree(conn, path)?;
        let sequence_length = path.length(conn, None)?;
        Ok(annotations
            .into_iter()
            .filter_map(|annotation| {
                Path::propagate_annotation(annotation, &mapping_tree, sequence_length)
            })
            .clone()
            .collect())
    }

    pub fn new_path_with(
        &self,
        conn: &GraphConnection,
        path_start: i64,
        path_end: i64,
        edge_to_new_node: &Edge,
        edge_from_new_node: &Edge,
    ) -> Result<Path, PathError> {
        // Creates a new path from the current one by replacing all edges between path_start and
        // path_end with the input edges that are to and from a new node
        let tree = self.intervaltree(conn)?;
        // A junction insertion uses the preceding block for the incoming splice.
        let start_block = tree.query_point(path_start).next().unwrap().value;
        let block_with_start = if path_start == path_end && start_block.start == path_start {
            tree.query_point(path_start - 1).next().unwrap().value
        } else {
            start_block
        };
        let block_with_end = tree.query_point(path_end).next().unwrap().value;

        let edges = Path::edges_for_path(conn, &self.id, None);
        let edges_by_source = edges
            .iter()
            .map(|edge| ((edge.source_node_id, edge.source_coordinate), edge))
            .collect::<HashMap<(_, i64), &Edge>>();
        let edges_by_target = edges
            .iter()
            .map(|edge| ((edge.target_node_id, edge.target_coordinate), edge))
            .collect::<HashMap<(_, i64), &Edge>>();

        let edge_before_new_node = if edge_to_new_node.source_node_id == PATH_START_NODE_ID {
            None
        } else {
            let edge = edges_by_target
                .get(&(block_with_start.node_id, block_with_start.sequence_start))
                .unwrap();
            Some(edge)
        };
        let edge_after_new_node = if edge_from_new_node.target_node_id == PATH_END_NODE_ID {
            None
        } else {
            let edge = edges_by_source
                .get(&(block_with_end.node_id, block_with_end.sequence_end))
                .unwrap();
            Some(edge)
        };

        let mut new_edge_ids = vec![];
        if let Some(edge_before_new_node) = edge_before_new_node {
            for edge in &edges {
                new_edge_ids.push(edge.id);
                if edge.id == edge_before_new_node.id {
                    break;
                }
            }
        }

        new_edge_ids.push(edge_to_new_node.id);
        new_edge_ids.push(edge_from_new_node.id);

        if let Some(edge_after_new_node) = edge_after_new_node {
            let mut after_new_node = false;
            for edge in &edges {
                if edge.id == edge_after_new_node.id {
                    after_new_node = true;
                }
                if after_new_node {
                    new_edge_ids.push(edge.id);
                }
            }
        }

        let new_name = Self::generate_path_name(&self.name, &new_edge_ids);
        Path::create(conn, &new_name, &self.block_group_id, &new_edge_ids, false)
    }

    pub fn new_path_with_deletion(
        &self,
        conn: &GraphConnection,
        deletion_start: i64,
        deletion_end: i64,
    ) -> Result<Path, PathError> {
        // Creates a new path from the current one by replacing all edges between deletion_start and
        // deletion_end with a single edge spanning the deletion.
        let tree = self.intervaltree(conn)?;
        let block_with_start = tree
            .query_point(if deletion_start == 0 {
                -1
            } else {
                deletion_start
            })
            .next()
            .unwrap()
            .value;
        let block_with_end = tree.query_point(deletion_end).next().unwrap().value;
        let node_deletion_start = if is_terminal(block_with_start.node_id) {
            0
        } else if block_with_start.strand == Strand::Forward {
            block_with_start.sequence_start + deletion_start - block_with_start.start
        } else {
            block_with_start.sequence_end - deletion_start + block_with_start.start
        };
        let node_deletion_end = if is_terminal(block_with_end.node_id) {
            0
        } else if block_with_end.strand == Strand::Forward {
            block_with_end.sequence_start + deletion_end - block_with_end.start
        } else {
            block_with_end.sequence_end - deletion_end + block_with_end.start
        };

        let deletion_edge_result = Edge::select(conn)
            .source_node_id(block_with_start.node_id)
            .source_coordinate(node_deletion_start)
            .target_node_id(block_with_end.node_id)
            .target_coordinate(node_deletion_end)
            .load()?;

        if deletion_edge_result.is_empty() {
            let error_string = format!(
                "No edge found from node {}:{node_deletion_start} to node {}:{node_deletion_end}",
                block_with_start.node_id, block_with_end.node_id
            );
            return Err(PathError::Query(QueryError::ResultsNotFound(error_string)));
        }

        let deletion_edge = deletion_edge_result[0].clone();

        let edges = Path::edges_for_path(conn, &self.id, None);
        let edges_by_source = edges
            .iter()
            .map(|edge| ((edge.source_node_id, edge.source_coordinate), edge))
            .collect::<HashMap<(_, i64), &Edge>>();
        let edges_by_target = edges
            .iter()
            .map(|edge| ((edge.target_node_id, edge.target_coordinate), edge))
            .collect::<HashMap<(_, i64), &Edge>>();
        let edge_before_deletion = if is_start_node(block_with_start.node_id) {
            None
        } else {
            Some(
                edges_by_target
                    .get(&(block_with_start.node_id, block_with_start.sequence_start))
                    .unwrap(),
            )
        };
        let edge_after_deletion = if is_end_node(block_with_end.node_id) {
            None
        } else {
            Some(
                edges_by_source
                    .get(&(block_with_end.node_id, block_with_end.sequence_end))
                    .unwrap(),
            )
        };

        let mut new_edge_ids = vec![];
        if let Some(edge_before_deletion) = edge_before_deletion {
            for edge in &edges {
                new_edge_ids.push(edge.id);
                if edge.id == edge_before_deletion.id {
                    break;
                }
            }
        }
        new_edge_ids.push(deletion_edge.id);
        if let Some(edge_after_deletion) = edge_after_deletion {
            let mut after_deletion = false;
            for edge in &edges {
                if edge.id == edge_after_deletion.id {
                    after_deletion = true;
                }
                if after_deletion {
                    new_edge_ids.push(edge.id);
                }
            }
        }

        let new_name = Self::generate_path_name(&self.name, &new_edge_ids);

        Path::create(conn, &new_name, &self.block_group_id, &new_edge_ids, false)
    }

    fn node_blocks_for_range(
        &self,
        intervaltree: &IntervalTree<i64, NodeIntervalBlock>,
        start: i64,
        end: i64,
    ) -> Vec<NodeIntervalBlock> {
        // TODO: Handle start/end values that are in the middle of blocks
        let node_blocks: Vec<NodeIntervalBlock> = intervaltree
            .query(RustRange { start, end })
            .map(|x| x.value)
            .sorted_by(|a, b| a.start.cmp(&b.start))
            .collect();

        if node_blocks.is_empty() {
            return vec![];
        }

        let mut result_node_blocks = vec![];
        let start_offset = if node_blocks[0].start < start {
            start - node_blocks[0].start
        } else {
            0
        };

        let mut consolidated_block = NodeIntervalBlock {
            node_id: node_blocks[0].node_id,
            start: node_blocks[0].start + start_offset,
            end: node_blocks[0].end,
            sequence_start: node_blocks[0].sequence_start + start_offset,
            sequence_end: node_blocks[0].sequence_end,
            strand: node_blocks[0].strand,
        };

        for block in &node_blocks[1..] {
            if consolidated_block.node_id == block.node_id && consolidated_block.end == block.start
            {
                // If the current block is immediately adjacent to the previous one (as recorded
                // in the consolidated block), extend the consolidated block
                consolidated_block = NodeIntervalBlock {
                    node_id: consolidated_block.node_id,
                    start: consolidated_block.start,
                    end: block.end,
                    sequence_start: consolidated_block.sequence_start,
                    sequence_end: block.sequence_end,
                    strand: consolidated_block.strand,
                };
            } else {
                result_node_blocks.push(consolidated_block);
                consolidated_block = *block;
            }
        }

        let end_offset = if consolidated_block.end > end {
            consolidated_block.end - end
        } else {
            0
        };

        result_node_blocks.push(NodeIntervalBlock {
            node_id: consolidated_block.node_id,
            start: consolidated_block.start,
            end: consolidated_block.end - end_offset,
            sequence_start: consolidated_block.sequence_start,
            sequence_end: consolidated_block.sequence_end - end_offset,
            strand: consolidated_block.strand,
        });

        result_node_blocks
    }

    pub fn node_block_partition(
        &self,
        conn: &GraphConnection,
        ranges: Vec<Range>,
    ) -> Result<Vec<NodeIntervalBlock>, PathError> {
        let intervaltree = self.intervaltree(conn)?;
        let mut partitioned_nodes = vec![];
        for range in ranges {
            let node_blocks = self.node_blocks_for_range(&intervaltree, range.start, range.end);
            for node_block in &node_blocks {
                partitioned_nodes.push(*node_block);
            }
        }
        Ok(partitioned_nodes)
    }
}

impl IntervalTreeSource for Path {
    type Error = PathError;

    fn cached_interval_tree(&self) -> Option<&Arc<IntervalTree<i64, NodeIntervalBlock>>> {
        self.cached_interval_tree.as_ref()
    }

    fn set_cached_interval_tree(
        &mut self,
        interval_tree: Option<Arc<IntervalTree<i64, NodeIntervalBlock>>>,
    ) {
        self.cached_interval_tree = interval_tree;
    }

    fn load_interval_tree(
        &self,
        conn: &GraphConnection,
    ) -> Result<Arc<IntervalTree<i64, NodeIntervalBlock>>, Self::Error> {
        let blocks = self.coordinate_blocks(conn, self.history_ref());
        let tree: IntervalTree<i64, NodeIntervalBlock> = blocks
            .into_iter()
            .map(|block| {
                (
                    block.path_start..block.path_end,
                    NodeIntervalBlock {
                        node_id: block.node_id,
                        start: block.path_start,
                        end: block.path_end,
                        sequence_start: block.sequence_start,
                        sequence_end: block.sequence_end,
                        strand: block.strand,
                    },
                )
            })
            .collect();
        Ok(Arc::new(tree))
    }
}

impl RegionResolver for Path {
    type Connection = GraphConnection;
    type Error = PathError;

    fn resolve(
        region: &Region,
        conn: &Self::Connection,
        collection_name: &str,
        sample_name: &str,
    ) -> Result<Self, RegionResolutionError<Self::Error>> {
        let matches = Self::resolve_candidates(region, conn, collection_name, sample_name)?;

        match matches.len() {
            0 => Err(RegionResolutionError::NotFound(region.name.clone())),
            1 => Ok(matches.into_iter().next().unwrap().0),
            _ => {
                let default_matches = matches
                    .into_iter()
                    .filter(|(_, block_group)| block_group.is_default)
                    .collect::<Vec<_>>();
                match default_matches.len() {
                    1 => Ok(default_matches.into_iter().next().unwrap().0),
                    _ => Err(RegionResolutionError::Ambiguous(format!(
                        "multiple paths named {}",
                        region.name
                    ))),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // Note this useful idiom: importing names from outer (for mod tests) scope.
    use capnp::message::TypedBuilder;
    use chrono::Utc;
    use gen_core::region::RegionResolutionError;

    use super::*;
    use crate::{
        block_group::{BlockGroup, NewBlockGroup},
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        edge::{Edge, EdgeData},
        history::dolt::commit_all,
        sample::{NewSample, Sample},
        sequence::Sequence,
        test_helpers::{create_bg, get_connection, setup_block_group, test_workspace},
    };

    #[test]
    fn test_update_edges_preserves_metadata_and_rejects_invalid_updates() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let original_edge_ids = Path::edge_ids_for_path(conn, &path.id, None);
        let edge = Edge::create(
            conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .expect("should create empty traversal");
        BlockGroupEdge::bulk_create(
            conn,
            &[BlockGroupEdgeData {
                block_group_id,
                edge_id: edge.id,
                chromosome_index: 0,
                phased: 0,
            }],
        );
        path.update_edges(conn, &[edge.id])
            .expect("should replace path edges");
        assert_eq!(Path::get_by_id(conn, &path.id), path);
        assert_eq!(Path::edge_ids_for_path(conn, &path.id, None), vec![edge.id]);
        assert!(matches!(
            path.update_edges(conn, &[original_edge_ids[1], original_edge_ids[0]]),
            Err(PathError::Invalid(_))
        ));
        assert_eq!(Path::edge_ids_for_path(conn, &path.id, None), vec![edge.id]);
        assert_eq!(Path::get_by_id(conn, &path.id), path);

        Path::delete(conn, &path.name, &path.block_group_id);
        assert!(matches!(
            path.update_edges(conn, &original_edge_ids),
            Err(PathError::Missing(_))
        ));
        assert!(Path::select(conn).id(path.id).load().unwrap().is_empty());
    }

    fn create_test_block_group(conn: &GraphConnection) -> BlockGroup {
        Sample::get_or_create(
            conn,
            NewSample {
                name: "test-sample",
                ..Default::default()
            },
        )
        .unwrap();
        BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "test collection",
                sample_name: "test-sample",
                name: "test block group",
                ..Default::default()
            },
        )
        .unwrap()
    }

    mod region_resolver {
        use super::*;

        #[test]
        fn resolves_path_by_name_case_insensitively() {
            let conn = &get_connection(None).unwrap();
            Collection::create(conn, "test collection").unwrap();
            let block_group = create_test_block_group(conn);
            let edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: block_group.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let path = Path::create(conn, "chr1", &block_group.id, &[edge.id], false).unwrap();

            let region = Region::parse("CHR1").unwrap();
            let resolved = Path::resolve(&region, conn, "test collection", "test-sample").unwrap();
            assert_eq!(resolved.id, path.id);
        }

        #[test]
        fn returns_not_found_for_missing_path() {
            let conn = &get_connection(None).unwrap();
            Collection::create(conn, "test collection").unwrap();
            let _ = create_test_block_group(conn);

            let region = Region::parse("missing").unwrap();
            let err = Path::resolve(&region, conn, "test collection", "test-sample").unwrap_err();
            assert!(matches!(
                err,
                RegionResolutionError::NotFound(name) if name == "missing"
            ));
        }

        #[test]
        fn returns_ambiguous_for_multiple_matching_paths() {
            let conn = &get_connection(None).unwrap();
            Collection::create(conn, "test collection").unwrap();
            let block_group = create_test_block_group(conn);
            let edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: block_group.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let _ = Path::create(conn, "chr1", &block_group.id, &[edge.id], false).unwrap();

            let other_block_group =
                create_bg(conn, "test collection", "test-sample", "other block group");
            let other_edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: other_block_group.id,
                    edge_id: other_edge.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let _ =
                Path::create(conn, "CHR1", &other_block_group.id, &[other_edge.id], false).unwrap();

            let region = Region::parse("chr1").unwrap();
            let err = Path::resolve(&region, conn, "test collection", "test-sample").unwrap_err();
            assert!(matches!(
                err,
                RegionResolutionError::Ambiguous(name) if name == "multiple paths named chr1"
            ));
        }

        #[test]
        fn resolves_default_block_group_when_multiple_paths_match() {
            let conn = &get_connection(None).unwrap();
            Collection::create(conn, "test collection").unwrap();
            let non_default_block_group = create_test_block_group(conn);
            let default_block_group = BlockGroup::create(
                conn,
                NewBlockGroup {
                    collection_name: "test collection",
                    sample_name: "test-sample",
                    name: "default block group",
                    is_default: true,
                    ..Default::default()
                },
            )
            .unwrap();
            conn.execute(
                "UPDATE block_groups SET is_default = 0 WHERE id = ?1",
                params![non_default_block_group.id],
            )
            .unwrap();

            let non_default_edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: non_default_block_group.id,
                    edge_id: non_default_edge.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let non_default_path = Path::create(
                conn,
                "chr1",
                &non_default_block_group.id,
                &[non_default_edge.id],
                false,
            )
            .unwrap();

            let default_edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: default_block_group.id,
                    edge_id: default_edge.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let default_path = Path::create(
                conn,
                "chr1",
                &default_block_group.id,
                &[default_edge.id],
                false,
            )
            .unwrap();

            let region = Region::parse("chr1").unwrap();
            let resolved = Path::resolve(&region, conn, "test collection", "test-sample").unwrap();
            assert_eq!(resolved.id, default_path.id);
            assert_ne!(resolved.id, non_default_path.id);
        }

        #[test]
        fn returns_ambiguous_for_multiple_default_block_groups() {
            let conn = &get_connection(None).unwrap();
            Collection::create(conn, "test collection").unwrap();
            let default_block_group_a = create_bg(
                conn,
                "test collection",
                "test-sample",
                "default block group a",
            );
            let default_block_group_b = create_bg(
                conn,
                "test collection",
                "test-sample",
                "default block group b",
            );
            conn.execute(
                "UPDATE block_groups SET is_default = 1 WHERE id = ?1",
                params![default_block_group_a.id],
            )
            .unwrap();
            conn.execute(
                "UPDATE block_groups SET is_default = 1 WHERE id = ?1",
                params![default_block_group_b.id],
            )
            .unwrap();

            let edge_a = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: default_block_group_a.id,
                    edge_id: edge_a.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let _ =
                Path::create(conn, "chr1", &default_block_group_a.id, &[edge_a.id], false).unwrap();

            let edge_b = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[BlockGroupEdgeData {
                    block_group_id: default_block_group_b.id,
                    edge_id: edge_b.id,
                    chromosome_index: 0,
                    phased: 0,
                }],
            );
            let _ =
                Path::create(conn, "chr1", &default_block_group_b.id, &[edge_b.id], false).unwrap();

            let region = Region::parse("chr1").unwrap();
            let err = Path::resolve(&region, conn, "test collection", "test-sample").unwrap_err();
            assert!(matches!(
                err,
                RegionResolutionError::Ambiguous(name) if name == "multiple paths named chr1"
            ));
        }
    }

    #[test]
    fn test_path_capnp_serialization() {
        let interval_tree = Arc::new(
            [(
                0..4,
                NodeIntervalBlock {
                    node_id: HashId::pad_str(20),
                    start: 0,
                    end: 4,
                    sequence_start: 0,
                    sequence_end: 4,
                    strand: Strand::Forward,
                },
            )]
            .into_iter()
            .collect(),
        );
        let path = Path {
            id: HashId::pad_str(100),
            block_group_id: HashId::pad_str(50),
            name: "test_path".to_string(),
            is_reference: true,
            created_on: Utc::now().timestamp_nanos_opt().unwrap(),
            history_ref: Some("saved-ref".to_string()),
            cached_block_group: ForeignKeyCache::default(),
            cached_interval_tree: Some(Arc::clone(&interval_tree)),
        };

        let serialized = serde_json::to_value(&path).expect("should serialize path");
        assert!(serialized.get("history_ref").is_none());
        assert!(serialized.get("cached_block_group").is_none());
        assert!(serialized.get("cached_interval_tree").is_none());
        let deserialized_path: Path =
            serde_json::from_value(serialized).expect("should deserialize path");
        assert_eq!(deserialized_path.history_ref(), None);
        assert!(deserialized_path.cached_interval_tree.is_none());

        let conn = get_connection(None).expect("should create a test connection");
        let loaded_interval_tree = path
            .intervaltree(&conn)
            .expect("should return the attached path interval tree");
        assert!(Arc::ptr_eq(&loaded_interval_tree, &interval_tree));
        assert_eq!(path.length(&conn, None).unwrap(), 4);

        let mut message = TypedBuilder::<PathCapnp::Owned>::new_default();
        let mut root = message.init_root();
        path.write_capnp(&mut root);

        let deserialized = Path::read_capnp(root.into_reader());
        assert_eq!(path, deserialized);
        assert_eq!(deserialized.history_ref(), None);
        assert!(
            std::collections::HashMap::from([(path.clone(), ())]).contains_key(&deserialized),
            "runtime caches should not change path hash identity"
        );
    }

    #[test]
    fn test_edge_id_blob_preserves_order_and_duplicates() {
        let edge_ids = vec![HashId::pad_str(1), HashId::pad_str(2), HashId::pad_str(1)];

        let encoded = Path::encode_edge_ids(&edge_ids);

        assert_eq!(encoded.len(), edge_ids.len() * HASH_ID_SIZE);
        assert_eq!(Path::decode_edge_ids(&encoded), edge_ids);
    }

    #[test]
    fn test_edges_for_path_preserves_repeated_edges_in_walk_order() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, existing_path) = setup_block_group(conn);
        let existing_edge_ids = Path::edge_ids_for_path(conn, &existing_path.id, None);
        let existing_edges = Edge::select(conn)
            .query_by_ids(existing_edge_ids.iter().copied())
            .expect("should load fixture edges");
        let forward_edge = &existing_edges[1];
        let reverse_edge = Edge::create(
            conn,
            forward_edge.target_node_id,
            10,
            Strand::Forward,
            forward_edge.source_node_id,
            0,
            Strand::Forward,
        )
        .expect("should create cycle edge");
        BlockGroupEdge::bulk_create(
            conn,
            &[BlockGroupEdgeData {
                block_group_id,
                edge_id: reverse_edge.id,
                chromosome_index: 0,
                phased: 0,
            }],
        );

        let edge_ids = vec![
            existing_edge_ids[0],
            forward_edge.id,
            reverse_edge.id,
            forward_edge.id,
            existing_edge_ids[2],
            existing_edge_ids[3],
            existing_edge_ids[4],
        ];
        let path = Path::create(conn, "cycle", &block_group_id, &edge_ids, false)
            .expect("should create path with repeated edge");

        let resolved_edge_ids = Path::edges_for_path(conn, &path.id, None)
            .into_iter()
            .map(|edge| edge.id)
            .collect::<Vec<_>>();

        assert_eq!(resolved_edge_ids, edge_ids);
        assert_eq!(
            path.length(conn, None).expect("should measure cyclic path"),
            60
        );
        let coordinates = path
            .coordinate_blocks(conn, None)
            .into_iter()
            .filter(|block| block.path_start >= 0 && block.path_end <= 60)
            .map(|block| (block.path_start, block.path_end))
            .collect::<Vec<_>>();
        assert_eq!(
            coordinates,
            vec![(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60)]
        );

        let history_ref = commit_all(conn, "cyclic path")
            .expect("should commit cyclic path")
            .to_string();
        assert_eq!(
            Path::edges_for_path(conn, &path.id, Some(&history_ref))
                .into_iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
            edge_ids,
        );
    }

    #[test]
    fn test_edge_id_blob_is_available_at_history_ref() {
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, path) = setup_block_group(conn);
        let expected_edge_ids = Path::edge_ids_for_path(conn, &path.id, None);
        let commit_hash = commit_all(conn, "path blob").expect("should commit path blob");
        let history_ref = commit_hash.to_string();

        assert_eq!(
            Path::edge_ids_for_path(conn, &path.id, Some(&history_ref)),
            expected_edge_ids
        );
    }

    #[test]
    fn test_validate_edges_allows_junctions_but_rejects_backward_traversal() {
        let into_junction = EdgeData {
            source_node_id: HashId::convert_str("first variant"),
            source_coordinate: 1,
            source_strand: Strand::Forward,
            target_node_id: HashId::convert_str("parent"),
            target_coordinate: 4,
            target_strand: Strand::Forward,
        };
        let out_of_junction = EdgeData {
            source_node_id: into_junction.target_node_id,
            source_coordinate: 4,
            source_strand: Strand::Forward,
            target_node_id: HashId::convert_str("second variant"),
            target_coordinate: 0,
            target_strand: Strand::Forward,
        };
        let edges = [into_junction, out_of_junction];
        let edge_ids = edges.map(|edge| edge.id_hash());
        Path::validate_edges_in_memory(&edge_ids, &edges)
            .expect("should allow a zero-length junction between variants");

        for invalid_edge in [
            EdgeData {
                source_coordinate: 3,
                ..out_of_junction
            },
            EdgeData {
                source_node_id: HashId::convert_str("other node"),
                ..out_of_junction
            },
            EdgeData {
                source_strand: Strand::Reverse,
                ..out_of_junction
            },
        ] {
            let edges = [into_junction, invalid_edge];
            let edge_ids = edges.map(|edge| edge.id_hash());
            assert!(matches!(
                Path::validate_edges_in_memory(&edge_ids, &edges),
                Err(PathError::Invalid(_))
            ));
        }
    }

    #[test]
    fn test_create_with_in_memory_validated_edges() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, existing_path) = setup_block_group(conn);
        let edge_ids = Path::edge_ids_for_path(conn, &existing_path.id, None);
        let edge_data = Edge::select(conn)
            .query_by_ids(edge_ids.iter().copied())
            .expect("should load path edges by id")
            .iter()
            .map(EdgeData::from)
            .collect::<Vec<_>>();

        Path::validate_edges_in_memory(&edge_ids, &edge_data)
            .expect("should validate path edge data");
        let copied_path = Path::create_with_validated_edges(
            conn,
            "validated-copy",
            &block_group_id,
            &edge_ids,
            false,
        )
        .expect("should create path from validated edge IDs");

        assert_eq!(
            Path::edge_ids_for_path(conn, &copied_path.id, None),
            edge_ids
        );
    }

    #[test]
    fn test_edge_id_at_reads_one_fixed_width_identifier() {
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, path) = setup_block_group(conn);
        let edge_ids = Path::edge_ids_for_path(conn, &path.id, None);

        assert_eq!(Path::edge_id_at(conn, &path.id, 0, None), Some(edge_ids[0]));
        assert_eq!(
            Path::edge_id_at(conn, &path.id, edge_ids.len() - 1, None),
            edge_ids.last().copied()
        );
        assert_eq!(Path::edge_id_at(conn, &path.id, edge_ids.len(), None), None);
    }

    #[test]
    fn test_search_supports_sort_and_pagination() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, seed_path) = setup_block_group(conn);
        let edge_ids = Path::edge_ids_for_path(conn, &seed_path.id, None);

        let alpha = Path::create(conn, "alpha", &block_group_id, &edge_ids, false).unwrap();
        let beta = Path::create(conn, "beta", &block_group_id, &edge_ids, false).unwrap();
        let gamma = Path::create(conn, "gamma", &block_group_id, &edge_ids, false).unwrap();

        let matches = Path::select(conn)
            .collection_name("test")
            .order_by(PathSelect::CreatedOn, Direction::Asc)
            .limit(2)
            .offset(1)
            .load()
            .expect("should load paginated paths");

        assert_eq!(matches, vec![alpha, beta]);
        assert_eq!(gamma.name, "gamma");
    }

    #[test]
    fn test_select_with_ref_applies_to_joined_tables() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, historical_path) = setup_block_group(conn);
        let edge_ids = Path::edge_ids_for_path(conn, &historical_path.id, None);
        let historical_commit =
            commit_all(conn, "historical path selector").expect("should commit path");
        let current_path = Path::create(conn, "current", &block_group_id, &edge_ids, false)
            .expect("should create current path");

        let historical_matches = Path::select(conn)
            .with_ref(historical_commit.to_string())
            .collection_name("test")
            .order_by(PathSelect::CreatedOn, Direction::Asc)
            .load()
            .expect("should load historical paths");

        assert_eq!(historical_matches, vec![historical_path]);
        assert!(!historical_matches.contains(&current_path));
    }

    #[test]
    fn test_path_delete() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);

        // Create first path
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids1 = vec![edge1.id, edge2.id];
        let block_group_edges1 = edge_ids1
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: (*edge_id),
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges1);

        let _ = Path::create(conn, "chr1", &block_group.id, &edge_ids1, false).unwrap();

        // Create second path
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge3 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids2 = vec![edge3.id, edge4.id];
        let block_group_edges2 = edge_ids2
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: (*edge_id),
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges2);

        let path2 = Path::create(conn, "chr2", &block_group.id, &edge_ids2, false).unwrap();

        let paths_before = Path::query_for_collection(conn, "test collection");
        assert_eq!(paths_before.len(), 2);

        Path::delete(conn, "chr1", &block_group.id);

        let paths_after = Path::query_for_collection(conn, "test collection");
        assert_eq!(paths_after.len(), 1);
        assert_eq!(paths_after[0], path2);
    }

    #[test]
    fn test_gets_sequence() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCCCCCC")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node3_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let sequence4 = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGGGGGGG")
            .save(conn)
            .unwrap();
        let node4_id = Node::create(conn, &sequence4.hash, &HashId::convert_str("4")).unwrap();
        let edge4 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node4_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node4_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id, edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        assert_eq!(
            path.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGATCGAAAAAAACCCCCCCGGGGGGG"
        );
    }

    #[test]
    fn test_gets_sequence_with_rc() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge5 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Reverse,
            PATH_END_NODE_ID,
            0,
            Strand::Reverse,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge4 = Edge::create(
            conn,
            node2_id,
            7,
            Strand::Reverse,
            node1_id,
            0,
            Strand::Reverse,
        )
        .unwrap();
        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCCCCCC")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge3 = Edge::create(
            conn,
            node3_id,
            7,
            Strand::Reverse,
            node2_id,
            0,
            Strand::Reverse,
        )
        .unwrap();
        let sequence4 = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGGGGGGG")
            .save(conn)
            .unwrap();
        let node4_id = Node::create(conn, &sequence4.hash, &HashId::convert_str("4")).unwrap();
        let edge2 = Edge::create(
            conn,
            node4_id,
            7,
            Strand::Reverse,
            node3_id,
            0,
            Strand::Reverse,
        )
        .unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Reverse,
            node4_id,
            0,
            Strand::Reverse,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id, edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        assert_eq!(
            path.sequence(conn, test_workspace(), None).unwrap(),
            "CCCCCCCGGGGGGGTTTTTTTCGATCGAT"
        );
    }

    #[test]
    fn test_reverse_complement() {
        assert_eq!(revcomp("ATCCGG"), "CCGGAT");
        assert_eq!(revcomp("CNNNNA"), "TNNNNG");
        assert_eq!(revcomp("cNNgnAt"), "aTncNNg");
    }

    #[test]
    fn test_intervaltree() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCCCCCC")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node3_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let sequence4 = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGGGGGGG")
            .save(conn)
            .unwrap();
        let node4_id = Node::create(conn, &sequence4.hash, &HashId::convert_str("4")).unwrap();
        let edge4 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node4_id,
            1,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node4_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id, edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        let tree = path.intervaltree(conn).unwrap();
        let blocks1: Vec<NodeIntervalBlock> = tree.query_point(2).map(|x| x.value).collect();
        assert_eq!(blocks1.len(), 1);
        let block1 = &blocks1[0];
        assert_eq!(block1.node_id, node1_id);
        assert_eq!(block1.sequence_start, 0);
        assert_eq!(block1.sequence_end, 8);
        assert_eq!(block1.start, 0);
        assert_eq!(block1.end, 8);
        assert_eq!(block1.strand, Strand::Forward);

        let blocks2: Vec<NodeIntervalBlock> = tree.query_point(12).map(|x| x.value).collect();
        assert_eq!(blocks2.len(), 1);
        let block2 = &blocks2[0];
        assert_eq!(block2.node_id, node2_id);
        assert_eq!(block2.sequence_start, 1);
        assert_eq!(block2.sequence_end, 8);
        assert_eq!(block2.start, 8);
        assert_eq!(block2.end, 15);
        assert_eq!(block2.strand, Strand::Forward);

        let blocks4: Vec<NodeIntervalBlock> = tree.query_point(25).map(|x| x.value).collect();
        assert_eq!(blocks4.len(), 1);
        let block4 = &blocks4[0];
        assert_eq!(block4.node_id, node4_id);
        assert_eq!(block4.sequence_start, 1);
        assert_eq!(block4.sequence_end, 8);
        assert_eq!(block4.start, 22);
        assert_eq!(block4.end, 29);
        assert_eq!(block4.strand, Strand::Forward);
    }

    #[test]
    fn test_gets_sequence_with_edges_into_node_middles() {
        // Tests that if the edge from the virtual start node goes into the middle of the first
        // node, and the edge to the virtual end node comes from the middle of the last node, the
        // sequence is correctly generated
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            4,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCCCCCC")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence4 = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGGGGGGG")
            .save(conn)
            .unwrap();
        let node4_id = Node::create(conn, &sequence4.hash, &HashId::convert_str("4")).unwrap();
        let edge4 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node4_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node4_id,
            4,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id, edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        let tree = path.intervaltree(conn).unwrap();
        let blocks1: Vec<NodeIntervalBlock> = tree.query_point(2).map(|x| x.value).collect();
        assert_eq!(blocks1.len(), 1);
        let block1 = &blocks1[0];
        assert_eq!(block1.node_id, node1_id);
        assert_eq!(block1.sequence_start, 4);
        assert_eq!(block1.sequence_end, 8);
        assert_eq!(block1.start, 0);
        assert_eq!(block1.end, 4);
        assert_eq!(block1.strand, Strand::Forward);

        let blocks2: Vec<NodeIntervalBlock> = tree.query_point(10).map(|x| x.value).collect();
        assert_eq!(blocks2.len(), 1);
        let block2 = &blocks2[0];
        assert_eq!(block2.node_id, node2_id);
        assert_eq!(block2.sequence_start, 0);
        assert_eq!(block2.sequence_end, 8);
        assert_eq!(block2.start, 4);
        assert_eq!(block2.end, 12);
        assert_eq!(block2.strand, Strand::Forward);

        let blocks4: Vec<NodeIntervalBlock> = tree.query_point(22).map(|x| x.value).collect();
        assert_eq!(blocks4.len(), 1);
        let block4 = &blocks4[0];
        assert_eq!(block4.node_id, node4_id);
        assert_eq!(block4.sequence_start, 0);
        assert_eq!(block4.sequence_end, 4);
        assert_eq!(block4.start, 20);
        assert_eq!(block4.end, 24);
        assert_eq!(block4.strand, Strand::Forward);

        assert_eq!(
            path.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGAAAAAAAACCCCCCCCGGGG"
        );
    }

    #[test]
    fn test_full_block_mapping() {
        /*
            |--------| path: 1 sequence, (0, 8)
            |ATCGATCG|
            |--------| Same path: 1 sequence, (0, 8)

            Mapping: (0, 8) -> (0, 8)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let mappings = path.find_block_mappings(conn, &path).unwrap();
        assert_eq!(mappings.len(), 1);
        let mapping = &mappings[0];
        assert_eq!(mapping.source_range, mapping.target_range);
        assert_eq!(mapping.source_range.start, 0);
        assert_eq!(mapping.source_range.end, 8);
        assert_eq!(mapping.target_range.start, 0);
        assert_eq!(mapping.target_range.end, 8);
    }

    #[test]
    fn test_no_block_mapping_overlap() {
        /*
            |--------| -> path 1 (one node)
            |ATCGATCG| -> sequence

            |--------| -> path 2 (one node, totally different sequence)
            |TTTTTTTT| -> other sequence

            Mappings: empty
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);
        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge3 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge3.id, edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(conn, "chr2", &block_group.id, &edge_ids, false).unwrap();

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 0);
    }

    #[test]
    fn test_partial_overlap_block_mapping() {
        /*
            path 1 (one node/sequence):
            |--------|
            |ATCGATCG| -> sequence (0, 8)

            path 2:
            |----| -> (0, 4)
                |--------| -> (4, 12)
            |ATCG| -> shared with path 1
                |TTTTTTTT| -> unrelated sequence

            Mapping: (0, 4) -> (0, 4)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge3 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(conn, "chr2", &block_group.id, &edge_ids, false).unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTTTTTT"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 1);
        let mapping = &mappings[0];
        assert_eq!(mapping.source_range, mapping.target_range);
        assert_eq!(mapping.source_range.start, 0);
        assert_eq!(mapping.source_range.end, 4);
        assert_eq!(mapping.target_range.start, 0);
        assert_eq!(mapping.target_range.end, 4);
    }

    #[test]
    fn test_insertion_block_mapping() {
        /*
            path 1 (one node/sequence):
            |ATCGATCG| -> sequence (0, 8)

            path 2:	Mimics a pure insertion
            |ATCG| -> (0, 4) shared with first half of path 1
                |TTTTTTTT| -> (4, 12) unrelated sequence
                        |ATCG| -> (12, 16) shared with second half of path 1

            Mappings:
            (0, 4) -> (0, 4)
            (4, 8) -> (12, 16)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node1_id,
            4,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge2.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTTTTTTATCG"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 4);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 4);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 4);
        assert_eq!(mapping2.source_range.end, 8);
        assert_eq!(mapping2.target_range.start, 12);
        assert_eq!(mapping2.target_range.end, 16);
    }

    #[test]
    fn test_replacement_block_mapping() {
        /*
            path 1 (one node/sequence):
            |ATCGATCG| -> sequence (0, 8)

            path 2:	Mimics a replacement
            |AT| -> (0, 2) shared with first two bp of path 1
              |TTTTTTTT| -> (2, 10) unrelated sequence
                      |CG| -> (10, 12) shared with last 2 bp of path 1

            Mappings:
            (0, 2) -> (0, 2)
            (6, 8) -> (10, 12)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            2,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node1_id,
            6,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge2.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATTTTTTTTTCG"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 2);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 2);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 6);
        assert_eq!(mapping2.source_range.end, 8);
        assert_eq!(mapping2.target_range.start, 10);
        assert_eq!(mapping2.target_range.end, 12);
    }

    #[test]
    fn test_deletion_block_mapping() {
        /*
            path 1 (one node/sequence):
            |ATCGATCG| -> sequence (0, 8)

            path 2: Mimics a pure deletion
            |AT| -> (0, 2) shared with first two bp of path 1
              |CG| -> (2, 4) shared with last 2 bp of path 1

            Mappings:
            (0, 2) -> (0, 2)
            (6, 8) -> (2, 4)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let edge4 = Edge::create(
            conn,
            node1_id,
            2,
            Strand::Forward,
            node1_id,
            6,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge2.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCG"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 2);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 2);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 6);
        assert_eq!(mapping2.source_range.end, 8);
        assert_eq!(mapping2.target_range.start, 2);
        assert_eq!(mapping2.target_range.end, 4);
    }

    #[test]
    fn test_two_block_insertion_mapping() {
        /*
            path 1 (two nodes/sequences):
            |ATCGATCG| -> sequence (0, 8)
                    |TTTTTTTT| -> sequence (8, 16)

            path 2: Mimics a pure insertion in the middle of the two blocks
            |ATCGATCG| -> sequence (0, 8)
                    |AAAAAAAA| -> sequence (8, 16)
                            |TTTTTTTT| -> sequence (16, 24)

            Mappings:
            (0, 8) -> (0, 8)
            (8, 16) -> (16, 24)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge3.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGATCGAAAAAAAATTTTTTTT"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 8);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 8);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 8);
        assert_eq!(mapping2.source_range.end, 16);
        assert_eq!(mapping2.target_range.start, 16);
        assert_eq!(mapping2.target_range.end, 24);
    }

    #[test]
    fn test_two_block_replacement_mapping() {
        /*
            path 1 (two nodes/sequences):
            |ATCGATCG| -> sequence (0, 8)
                    |TTTTTTTT| -> sequence (8, 16)

            path 2: Mimics a replacement across the two blocks
            |ATCG| -> sequence (0, 4)
                |AAAAAAAA| -> sequence (4, 12)
                        |TTTT| -> sequence (12, 16)

            Mappings:
            (0, 4) -> (0, 4)
            (12, 16) -> (12, 16)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node2_id,
            4,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge3.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGAAAAAAAATTTT"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 4);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 4);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 12);
        assert_eq!(mapping2.source_range.end, 16);
        assert_eq!(mapping2.target_range.start, 12);
        assert_eq!(mapping2.target_range.end, 16);
    }

    #[test]
    fn test_two_block_deletion_mapping() {
        /*
            path 1 (two nodes/sequences):
            |ATCGATCG| -> sequence (0, 8)
                    |TTTTTTTT| -> sequence (8, 16)

            path 2: Mimics a deletion across the two blocks
            |ATCG| -> sequence (0, 4)
                |TTTT| -> sequence (4, 8)

            Mappings:
            (0, 4) -> (0, 4)
            (12, 16) -> (4, 8)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            4,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge3.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTT"
        );

        let mappings = path1.find_block_mappings(conn, &path2).unwrap();
        assert_eq!(mappings.len(), 2);
        let mapping1 = &mappings[0];
        assert_eq!(mapping1.source_range, mapping1.target_range);
        assert_eq!(mapping1.source_range.start, 0);
        assert_eq!(mapping1.source_range.end, 4);
        assert_eq!(mapping1.target_range.start, 0);
        assert_eq!(mapping1.target_range.end, 4);

        let mapping2 = &mappings[1];
        assert_eq!(mapping2.source_range.start, 12);
        assert_eq!(mapping2.source_range.end, 16);
        assert_eq!(mapping2.target_range.start, 4);
        assert_eq!(mapping2.target_range.end, 8);
    }

    #[test]
    fn test_annotation_propagation_full_overlap() {
        /*
            |--------| path: 1 sequence, (0, 8)
            |ATCGATCG|
            |--------| Same path: 1 sequence, (0, 8)

            Mapping: (0, 8) -> (0, 8)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 8,
        };
        let annotations = path
            .propagate_annotations(conn, &path, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 8);
    }

    #[test]
    fn test_propagate_annotations_no_overlap() {
        /*
            |--------| -> path 1 (one node)
            |ATCGATCG| -> sequence

            |--------| -> path 2 (one node, totally different sequence)
            |TTTTTTTT| -> other sequence

            Mappings: empty
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge3 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge3.id, edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(conn, "chr2", &block_group.id, &edge_ids, false).unwrap();

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 8,
        };
        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 0);
    }

    #[test]
    fn test_propagate_annotations_partial_overlap() {
        /*
            path 1 (one node/sequence):
            |--------|
            |ATCGATCG| -> sequence (0, 8)

            path 2:
            |----| -> (0, 4)
                |--------| -> (4, 12)
            |ATCG| -> shared with path 1
                |TTTTTTTT| -> unrelated sequence

            Mapping: (0, 4) -> (0, 4)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge3 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge3.id, edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(conn, "chr2", &block_group.id, &edge_ids, false).unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTTTTTT"
        );

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 8,
        };
        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 4);
    }

    #[test]
    fn test_propagate_annotations_with_insertion() {
        /*
            path 1 (one node/sequence):
            |ATCGATCG| -> sequence (0, 8)

            path 2:	Mimics a pure insertion
            |ATCG| -> (0, 4) shared with first half of path 1
                |TTTTTTTT| -> (4, 12) unrelated sequence
                        |ATCG| -> (12, 16) shared with second half of path 1

            Mappings:
            (0, 4) -> (0, 4)
            (4, 8) -> (12, 16)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node1_id,
            4,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge2.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTTTTTTATCG"
        );

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 8,
        };

        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);

        // Under the default propagation strategy, the annotation is expanded to cover anything in
        // between parts it covers
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 16);
    }

    #[test]
    fn test_propagate_annotations_with_replacement() {
        /*
            path 1 (one node/sequence):
            |ATCGATCG| -> sequence (0, 8)

            path 2:	Mimics a replacement
            |AT| -> (0, 2) shared with first two bp of path 1
              |TTTTTTTT| -> (2, 10) unrelated sequence
                      |CG| -> (10, 12) shared with last 2 bp of path 1

            Mappings:
            (0, 2) -> (0, 2)
            (6, 8) -> (10, 12)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            2,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node1_id,
            6,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge2.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATTTTTTTTTCG"
        );

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 4,
        };

        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);

        // Under the default propagation strategy, the annotation is truncated
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 2);
    }

    #[test]
    fn test_propagate_annotations_with_insertion_across_two_blocks() {
        /*
            path 1 (two nodes/sequences):
            |ATCGATCG| -> sequence (0, 8)
                    |TTTTTTTT| -> sequence (8, 16)

            path 2: Mimics a pure insertion in the middle of the two blocks
            |ATCGATCG| -> sequence (0, 8)
                    |AAAAAAAA| -> sequence (8, 16)
                            |TTTTTTTT| -> sequence (16, 24)

            Mappings:
            (0, 8) -> (0, 8)
            (8, 16) -> (16, 24)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge5.id, edge3.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGATCGAAAAAAAATTTTTTTT"
        );

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 16,
        };

        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);

        // Under the default propagation strategy, the annotation is extended across the inserted
        // region
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 24);
    }

    #[test]
    fn test_propagate_annotations_with_deletion_across_two_blocks() {
        /*
            path 1 (two nodes/sequences):
            |ATCGATCG| -> sequence (0, 8)
                    |TTTTTTTT| -> sequence (8, 16)

            path 2: Mimics a deletion across the two blocks
            |ATCG| -> sequence (0, 4)
                |TTTT| -> sequence (4, 8)

            Mappings:
            (0, 4) -> (0, 4)
            (12, 16) -> (4, 8)
        */
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -1,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            4,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = Path::create(
            conn,
            "chr2",
            &block_group.id,
            &[edge1.id, edge4.id, edge3.id],
            false,
        )
        .unwrap();

        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGTTTT"
        );

        let annotation = Annotation {
            name: "foo".to_string(),
            start: 0,
            end: 12,
        };

        let annotations = path1
            .propagate_annotations(conn, &path2, vec![annotation])
            .unwrap();
        assert_eq!(annotations.len(), 1);

        // Under the default propagation strategy, the annotation is truncated
        let result_annotation = &annotations[0];
        assert_eq!(result_annotation.name, "foo");
        assert_eq!(result_annotation.start, 0);
        assert_eq!(result_annotation.end, 4);
    }

    #[test]
    fn test_new_path_with() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        assert_eq!(
            path1.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGATCGAAAAAAAA"
        );
        let base_commit_hash = commit_all(conn, "base path").unwrap().to_string();

        let sequence3 = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCCCCCC")
            .save(conn)
            .unwrap();
        let node3_id = Node::create(conn, &sequence3.hash, &HashId::convert_str("3")).unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge5 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node2_id,
            3,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge4.id, edge5.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path2 = path1.new_path_with(conn, 4, 11, &edge4, &edge5).unwrap();
        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGCCCCCCCCAAAAA"
        );
        assert_ne!(path2.id, path1.id);
        assert_ne!(path2.name, path1.name);
        let path2_commit_hash = commit_all(conn, "first replacement path")
            .unwrap()
            .to_string();
        let stored_path2_created_on = Path::get_by_id(conn, &path2.id).created_on;
        let repeated_path2 = path1.new_path_with(conn, 4, 11, &edge4, &edge5).unwrap();
        assert_eq!(path2.id, repeated_path2.id);
        assert_eq!(path2.name, repeated_path2.name);
        assert_eq!(
            Path::get_by_id(conn, &path2.id).created_on,
            stored_path2_created_on
        );

        // A different edit should become current, while both earlier commits retain their paths.
        let edge6 = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node3_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge7 = Edge::create(
            conn,
            node3_id,
            8,
            Strand::Forward,
            node1_id,
            7,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge6.id, edge7.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path3 = path1.new_path_with(conn, 4, 7, &edge6, &edge7).unwrap();
        assert_eq!(
            path3.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGCCCCCCCCGAAAAAAAA"
        );
        assert_ne!(path3.id, path2.id);
        commit_all(conn, "second replacement path").unwrap();
        assert_eq!(
            BlockGroup::get_current_path(conn, &block_group.id, None)
                .unwrap()
                .id,
            path3.id
        );
        let historical_base =
            BlockGroup::get_current_path(conn, &block_group.id, Some(&base_commit_hash)).unwrap();
        assert_eq!(historical_base.id, path1.id);
        assert_eq!(
            historical_base
                .sequence(conn, test_workspace(), Some(&base_commit_hash))
                .unwrap(),
            "ATCGATCGAAAAAAAA"
        );
        let historical_path2 =
            BlockGroup::get_current_path(conn, &block_group.id, Some(&path2_commit_hash)).unwrap();
        assert_eq!(historical_path2.id, path2.id);
        assert_eq!(
            historical_path2
                .sequence(conn, test_workspace(), Some(&path2_commit_hash))
                .unwrap(),
            "ATCGCCCCCCCCAAAAA"
        );
    }

    fn attach_test_edit_edges(conn: &GraphConnection, block_group_id: HashId, edge_ids: &[HashId]) {
        let edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<_>>();
        BlockGroupEdge::bulk_create(conn, &edges);
    }

    // Original           START -> [AAAAAAAAAA] -> [TTTTTTTTTT] -> [CCCCCCCCCC] -> [GGGGGGGGGG] -> END
    // Insert at 10       START -> [AAAAAAAAAA] -> [CG] -> [TTTTTTTTTT] -> [CCCCCCCCCC] -> [GGGGGGGGGG] -> END
    // Insert at 40       START -> [AAAAAAAAAA] -> [TTTTTTTTTT] -> [CCCCCCCCCC] -> [GGGGGGGGGG] -> [CG] -> END
    #[test]
    fn test_new_path_with_insertion_at_junction() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let edges = Path::edges_for_path(conn, &path.id, None);
        let sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("CG")
            .save(conn)
            .unwrap();
        let node_id = Node::create(conn, &sequence.hash, &HashId::convert_str("insert")).unwrap();

        for (position, original_junction, expected) in [
            (10, &edges[1], "AAAAAAAAAACGTTTTTTTTTTCCCCCCCCCCGGGGGGGGGG"),
            (40, &edges[4], "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGGCG"),
        ] {
            let incoming = Edge::create(
                conn,
                original_junction.source_node_id,
                original_junction.source_coordinate,
                original_junction.source_strand,
                node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let outgoing = Edge::create(
                conn,
                node_id,
                sequence.length,
                Strand::Forward,
                original_junction.target_node_id,
                original_junction.target_coordinate,
                original_junction.target_strand,
            )
            .unwrap();
            attach_test_edit_edges(conn, block_group_id, &[incoming.id, outgoing.id]);
            let edited = path
                .new_path_with(conn, position, position, &incoming, &outgoing)
                .unwrap();
            assert_eq!(
                edited.sequence(conn, test_workspace(), None).unwrap(),
                expected,
                "insertion at path coordinate {position}"
            );
        }
    }

    // The new first edge skips the first two bases.
    // Before  [START:0] --> [AAAAAAAAAA] --> [TTTTTTTTTT] --> [CCCCCCCCCC] --> [GGGGGGGGGG] --> [END]
    // After   [START:0] ----> [AAAAAAAA] --> [TTTTTTTTTT] --> [CCCCCCCCCC] --> [GGGGGGGGGG] --> [END]
    #[test]
    fn test_new_path_with_prefix_deletion() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let edges = Path::edges_for_path(conn, &path.id, None);
        let deletion = Edge::create(
            conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            edges[0].target_node_id,
            2,
            Strand::Forward,
        )
        .unwrap();

        attach_test_edit_edges(conn, block_group_id, &[deletion.id]);
        let edited = path.new_path_with_deletion(conn, 0, 2).unwrap();
        let edited_edges = Path::edges_for_path(conn, &edited.id, None);
        assert_eq!(edited_edges.first().unwrap().id, deletion.id);
        assert_eq!(
            edited.sequence(conn, test_workspace(), None).unwrap(),
            "AAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG"
        );
    }

    // The new last edge skips the final two bases.
    // Before  [START] --> [AAAAAAAAAA] --> [TTTTTTTTTT] --> [CCCCCCCCCC] --> [GGGGGGGGGG] --> [END]
    // After   [START] --> [AAAAAAAAAA] --> [TTTTTTTTTT] --> [CCCCCCCCCC] --> [GGGGGGGG]   --> [END:0]
    #[test]
    fn test_new_path_with_suffix_deletion() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let edges = Path::edges_for_path(conn, &path.id, None);
        let deletion = Edge::create(
            conn,
            edges[4].source_node_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .unwrap();

        attach_test_edit_edges(conn, block_group_id, &[deletion.id]);
        let edited = path.new_path_with_deletion(conn, 38, 40).unwrap();
        let edited_edges = Path::edges_for_path(conn, &edited.id, None);
        assert_eq!(edited_edges.last().unwrap().id, deletion.id);
        assert_eq!(
            edited.sequence(conn, test_workspace(), None).unwrap(),
            "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGG"
        );
    }

    // Deleting every block leaves only the edge between the markers.
    // Before  [START] --> [AAAAAAAAAA] --> [TTTTTTTTTT] --> [CCCCCCCCCC] --> [GGGGGGGGGG] --> [END]
    // After   [START:0] --> [END:0]
    #[test]
    fn test_new_path_with_full_deletion() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let deletion = Edge::create(
            conn,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
        )
        .unwrap();

        attach_test_edit_edges(conn, block_group_id, &[deletion.id]);
        let edited = path.new_path_with_deletion(conn, 0, 40).unwrap();
        assert_eq!(Path::edges_for_path(conn, &edited.id, None), vec![deletion]);
        assert_eq!(edited.sequence(conn, test_workspace(), None).unwrap(), "");
    }

    #[test]
    fn test_new_path_with_deletion() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
        assert_eq!(
            path1.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGATCGAAAAAAAA"
        );
        let base_commit_hash = commit_all(conn, "base path before deletion")
            .unwrap()
            .to_string();

        let deletion_edge = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            3,
            Strand::Forward,
        )
        .unwrap();

        let block_group_edge = BlockGroupEdgeData {
            block_group_id: block_group.id,
            edge_id: deletion_edge.id,
            chromosome_index: 0,
            phased: 0,
        };

        BlockGroupEdge::bulk_create(conn, &[block_group_edge]);

        let path2 = path1.new_path_with_deletion(conn, 4, 11).unwrap();
        assert_eq!(
            path2.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGAAAAA"
        );
        assert_ne!(path2.id, path1.id);
        assert_ne!(path2.name, path1.name);
        let path2_commit_hash = commit_all(conn, "first deleted path").unwrap().to_string();
        let stored_path2_created_on = Path::get_by_id(conn, &path2.id).created_on;
        let repeated_path2 = path1.new_path_with_deletion(conn, 4, 11).unwrap();
        assert_eq!(path2.id, repeated_path2.id);
        assert_eq!(path2.name, repeated_path2.name);
        assert_eq!(
            Path::get_by_id(conn, &path2.id).created_on,
            stored_path2_created_on
        );

        // A different deletion should become current, while both earlier commits retain their paths.
        let second_deletion_edge = Edge::create(
            conn,
            node1_id,
            4,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let second_block_group_edge = BlockGroupEdgeData {
            block_group_id: block_group.id,
            edge_id: second_deletion_edge.id,
            chromosome_index: 0,
            phased: 0,
        };
        BlockGroupEdge::bulk_create(conn, &[second_block_group_edge]);

        let path3 = path1.new_path_with_deletion(conn, 4, 8).unwrap();
        assert_eq!(
            path3.sequence(conn, test_workspace(), None).unwrap(),
            "ATCGAAAAAAAA"
        );
        assert_ne!(path3.id, path2.id);
        commit_all(conn, "second deleted path").unwrap();
        assert_eq!(
            BlockGroup::get_current_path(conn, &block_group.id, None)
                .unwrap()
                .id,
            path3.id
        );
        let historical_base =
            BlockGroup::get_current_path(conn, &block_group.id, Some(&base_commit_hash)).unwrap();
        assert_eq!(historical_base.id, path1.id);
        assert_eq!(
            historical_base
                .sequence(conn, test_workspace(), Some(&base_commit_hash))
                .unwrap(),
            "ATCGATCGAAAAAAAA"
        );
        let historical_path2 =
            BlockGroup::get_current_path(conn, &block_group.id, Some(&path2_commit_hash)).unwrap();
        assert_eq!(historical_path2.id, path2.id);
        assert_eq!(
            historical_path2
                .sequence(conn, test_workspace(), Some(&path2_commit_hash))
                .unwrap(),
            "ATCGAAAAA"
        );
    }

    #[test]
    fn test_duplicate_edge_warning() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let _path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
    }

    #[test]
    fn test_edges_must_be_in_path_block_group() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = [edge1.id, edge2.id];
        let error = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap_err();
        assert!(
            matches!(error, PathError::Invalid(message) if message.contains("not all edges are in the block group"))
        );
    }

    #[test]
    #[should_panic]
    // Panic message is something like "Edges 1 and 2 don't share the same node (3 vs. 4)"
    fn test_consecutive_edges_must_share_a_node() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let block_group_edges = vec![
            BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: edge1.id,
                chromosome_index: 0,
                phased: 0,
            },
            BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: edge2.id,
                chromosome_index: 0,
                phased: 0,
            },
        ];
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let edge_ids = vec![edge1.id, edge2.id];

        let _path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
    }

    #[test]
    #[should_panic]
    // Panic message is something like "Strand mismatch between consecutive edges 1 and 2"
    fn test_consecutive_edges_must_share_the_same_strand() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Reverse,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();

        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let _path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
    }

    #[test]
    #[should_panic]
    // Panic message is something like "Source coordinate 2 for edge 2 is before target coordinate 4 for edge 1"
    fn test_consecutive_edges_must_not_traverse_backward_on_a_node() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            4,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        // Source coordinate on node 1 is before target coordinate on node1 for edge1
        let edge2 = Edge::create(
            conn,
            node1_id,
            2,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let _path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();
    }

    #[test]
    fn test_node_blocks_for_range() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATCGATCG")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = vec![edge1.id, edge2.id, edge3.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path = Path::create(conn, "chr1", &block_group.id, &edge_ids, false).unwrap();

        let intervaltree = path.intervaltree(conn).unwrap();

        let node_blocks1 = path.node_blocks_for_range(&intervaltree, 0, 8);
        let expected_node_blocks1 = vec![NodeIntervalBlock {
            node_id: node1_id,
            start: 0,
            end: 8,
            sequence_start: 0,
            sequence_end: 8,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks1, expected_node_blocks1);

        let node_blocks2 = path.node_blocks_for_range(&intervaltree, 0, 4);
        let expected_node_blocks2 = vec![NodeIntervalBlock {
            node_id: node1_id,
            start: 0,
            end: 4,
            sequence_start: 0,
            sequence_end: 4,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks2, expected_node_blocks2);

        let node_blocks3 = path.node_blocks_for_range(&intervaltree, 2, 6);
        let expected_node_blocks3 = vec![NodeIntervalBlock {
            node_id: node1_id,
            start: 2,
            end: 6,
            sequence_start: 2,
            sequence_end: 6,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks3, expected_node_blocks3);

        let node_blocks4 = path.node_blocks_for_range(&intervaltree, 3, 8);
        let expected_node_blocks4 = vec![NodeIntervalBlock {
            node_id: node1_id,
            start: 3,
            end: 8,
            sequence_start: 3,
            sequence_end: 8,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks4, expected_node_blocks4);

        let node_blocks5 = path.node_blocks_for_range(&intervaltree, 6, 10);
        let expected_node_blocks5 = vec![
            NodeIntervalBlock {
                node_id: node1_id,
                start: 6,
                end: 8,
                sequence_start: 6,
                sequence_end: 8,
                strand: Strand::Forward,
            },
            NodeIntervalBlock {
                node_id: node2_id,
                start: 8,
                end: 10,
                sequence_start: 0,
                sequence_end: 2,
                strand: Strand::Forward,
            },
        ];
        assert_eq!(node_blocks5, expected_node_blocks5);

        let node_blocks6 = path.node_blocks_for_range(&intervaltree, 12, 16);
        let expected_node_blocks6 = vec![NodeIntervalBlock {
            node_id: node2_id,
            start: 12,
            end: 16,
            sequence_start: 4,
            sequence_end: 8,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks6, expected_node_blocks6);
    }

    #[test]
    fn test_node_blocks_for_range_with_node_parts() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test collection").unwrap();
        let block_group = create_test_block_group(conn);
        let sequence1 = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAAAAAA")
            .save(conn)
            .unwrap();
        let node1_id = Node::create(conn, &sequence1.hash, &HashId::convert_str("1")).unwrap();
        let edge1 = Edge::create(
            conn,
            PATH_START_NODE_ID,
            -123,
            Strand::Forward,
            node1_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let sequence2 = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTTTTTTT")
            .save(conn)
            .unwrap();
        let node2_id = Node::create(conn, &sequence2.hash, &HashId::convert_str("2")).unwrap();
        let edge2 = Edge::create(
            conn,
            node1_id,
            5,
            Strand::Forward,
            node2_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let edge3 = Edge::create(
            conn,
            node2_id,
            8,
            Strand::Forward,
            node1_id,
            6,
            Strand::Forward,
        )
        .unwrap();
        let edge4 = Edge::create(
            conn,
            node1_id,
            8,
            Strand::Forward,
            PATH_END_NODE_ID,
            -1,
            Strand::Forward,
        )
        .unwrap();

        let edge_ids = &[edge1.id, edge2.id, edge3.id, edge4.id];
        let block_group_edges = edge_ids
            .iter()
            .map(|edge_id| BlockGroupEdgeData {
                block_group_id: block_group.id,
                edge_id: *edge_id,
                chromosome_index: 0,
                phased: 0,
            })
            .collect::<Vec<BlockGroupEdgeData>>();
        BlockGroupEdge::bulk_create(conn, &block_group_edges);

        let path1 = Path::create(
            conn,
            "chr1.1",
            &block_group.id,
            &[edge1.id, edge4.id],
            false,
        )
        .unwrap();
        let path2 = Path::create(conn, "chr1.2", &block_group.id, edge_ids, false).unwrap();

        let intervaltree1 = path1.intervaltree(conn).unwrap();

        let node_blocks1 = path1.node_blocks_for_range(&intervaltree1, 0, 8);
        let expected_node_blocks1 = vec![NodeIntervalBlock {
            node_id: node1_id,
            start: 0,
            end: 8,
            sequence_start: 0,
            sequence_end: 8,
            strand: Strand::Forward,
        }];
        assert_eq!(node_blocks1, expected_node_blocks1);

        let intervaltree2 = path2.intervaltree(conn).unwrap();

        let node_blocks2 = path2.node_blocks_for_range(&intervaltree2, 0, 8);
        let expected_node_blocks2 = vec![
            NodeIntervalBlock {
                node_id: node1_id,
                start: 0,
                end: 5,
                sequence_start: 0,
                sequence_end: 5,
                strand: Strand::Forward,
            },
            NodeIntervalBlock {
                node_id: node2_id,
                start: 5,
                end: 8,
                sequence_start: 0,
                sequence_end: 3,
                strand: Strand::Forward,
            },
        ];
        assert_eq!(node_blocks2, expected_node_blocks2);

        let node_blocks3 = path2.node_blocks_for_range(&intervaltree2, 4, 14);
        let expected_node_blocks3 = vec![
            NodeIntervalBlock {
                node_id: node1_id,
                start: 4,
                end: 5,
                sequence_start: 4,
                sequence_end: 5,
                strand: Strand::Forward,
            },
            NodeIntervalBlock {
                node_id: node2_id,
                start: 5,
                end: 13,
                sequence_start: 0,
                sequence_end: 8,
                strand: Strand::Forward,
            },
            NodeIntervalBlock {
                node_id: node1_id,
                start: 13,
                end: 14,
                sequence_start: 6,
                sequence_end: 7,
                strand: Strand::Forward,
            },
        ];
        assert_eq!(node_blocks3, expected_node_blocks3);
    }

    #[test]
    fn test_generated_path_names_are_deterministic_for_parent_and_edges() {
        let edge_ids = [
            HashId::convert_str("first edge"),
            HashId::convert_str("second edge"),
        ];
        let name = Path::generate_path_name("parent-path", &edge_ids);

        assert_eq!(name, Path::generate_path_name("parent-path", &edge_ids));
        assert_ne!(
            name,
            Path::generate_path_name("different-parent", &edge_ids)
        );
        assert_ne!(
            name,
            Path::generate_path_name("parent-path", &[edge_ids[1], edge_ids[0]])
        );
        assert_ne!(
            name,
            Path::generate_path_name("parent-path", &[edge_ids[0]])
        );
    }
}
