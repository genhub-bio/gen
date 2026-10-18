use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    hash::Hash,
    sync::Arc,
};

use chrono::Utc;
use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, NO_CHROMOSOME_INDEX, NodeIntervalBlock,
    PATH_END_NODE_ID, PATH_START_NODE_ID, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, PathBlock, Strand,
    Workspace, calculate_hash, is_end_node, is_start_node, is_terminal,
    range::Range,
    region::{Region, RegionResolutionError, RegionResolver},
    traits::Capnp,
};
use gen_graph::{
    GenGraph, GraphNode, all_intermediate_edges, all_reachable_nodes, all_simple_paths,
    flatten_to_interval_tree,
};
use indexmap::IndexSet;
use intervaltree::IntervalTree;
use petgraph::visit::NodeIndexable as _;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::interval_tree::IntervalTreeSource;
use crate::{
    Direction, ModelSelect, ModelSelectError,
    accession::{Accession, AccessionSpan, NewAccession},
    annotations::AnnotationError,
    block_group_edge::{AugmentedEdge, AugmentedEdgeData, BlockGroupEdge, BlockGroupEdgeData},
    db::GraphConnection,
    edge::{Edge, EdgeData, GroupBlock},
    errors::{
        AccessionError, AccessionNodeError, EdgeError, NodeError, PathError, QueryError,
        SequenceError,
    },
    gen_models_capnp::block_group,
    path::{Path, PathSelect},
    region::{ResolvedGenRegion, ResolvedRegionKind},
    sample::{Sample, SampleSelect},
};

#[derive(Clone, Debug, Deserialize, Eq, Hash, Serialize, PartialEq, ModelSelect)]
#[model_select(table = "block_groups")]
pub struct BlockGroup {
    pub id: HashId,
    pub collection_name: String,
    pub sample_name: String,
    pub name: String,
    pub created_on: i64,
    pub parent_block_group_id: Option<HashId>,
    pub is_default: bool,
}

/// A graph interval block and the coordinate within its backing sequence that bounds a subgraph.
#[derive(Clone, Copy, Debug)]
pub struct SubgraphBoundary<'a> {
    /// The graph interval block containing the boundary.
    pub block: &'a NodeIntervalBlock,
    /// The zero-based coordinate within the block's backing sequence.
    pub sequence_coordinate: i64,
}

#[derive(Debug, Error, PartialEq)]
pub enum BlockGroupError {
    #[error("Database error: {0}")]
    DatabaseError(#[from] rusqlite::Error),
    #[error("Selector error: {0}")]
    ModelSelect(#[from] ModelSelectError),
    #[error("Path creation error: {0}")]
    PathError(#[from] PathError),
    #[error("Edge creation error: {0}")]
    EdgeError(#[from] EdgeError),
    #[error("Node creation error: {0}")]
    NodeError(#[from] NodeError),
    #[error("Accession creation error: {0}")]
    AccessionError(#[from] AccessionError),
    #[error("Accession node creation error: {0}")]
    AccessionNodeError(#[from] AccessionNodeError),
    #[error("Annotation error: {0}")]
    AnnotationError(#[from] AnnotationError),
    #[error("Query error: {0}")]
    QueryError(#[from] QueryError),
    #[error("Change error: {0}")]
    ChangeOutOfBounds(String),
    #[error("Sequence error: {0}")]
    SequenceError(#[from] SequenceError),
}

impl<'a> Capnp<'a> for BlockGroup {
    type Builder = block_group::Builder<'a>;
    type Reader = block_group::Reader<'a>;

    fn write_capnp(&self, builder: &mut Self::Builder) {
        builder.set_id(&self.id.0).unwrap();
        builder.set_collection_name(&self.collection_name);
        builder.set_sample_name(&self.sample_name);
        builder.set_name(&self.name);
        builder.set_created_on(self.created_on);
        match &self.parent_block_group_id {
            None => {
                builder.reborrow().get_parent_block_group_id().set_none(());
            }
            Some(parent_block_group_id) => {
                builder
                    .reborrow()
                    .get_parent_block_group_id()
                    .set_some(&parent_block_group_id.0)
                    .unwrap();
            }
        }
        builder.set_is_default(self.is_default);
    }

    fn read_capnp(reader: Self::Reader) -> Self {
        let id = reader
            .get_id()
            .unwrap()
            .as_slice()
            .unwrap()
            .try_into()
            .unwrap();
        let collection_name = reader.get_collection_name().unwrap().to_string().unwrap();
        let sample_name = reader.get_sample_name().unwrap().to_string().unwrap();
        let name = reader.get_name().unwrap().to_string().unwrap();
        let created_on = reader.get_created_on();
        let parent_block_group_id =
            reader
                .get_parent_block_group_id()
                .which()
                .ok()
                .and_then(|parent_block_group_id| match parent_block_group_id {
                    block_group::parent_block_group_id::None(()) => None,
                    block_group::parent_block_group_id::Some(parent_block_group_id) => {
                        if let Ok(parent_block_group_id) = parent_block_group_id {
                            if let Some(parent_block_group_id) = parent_block_group_id.as_slice() {
                                parent_block_group_id.try_into().ok()
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                });
        let is_default = reader.get_is_default();

        BlockGroup {
            id,
            collection_name,
            sample_name,
            name,
            created_on,
            parent_block_group_id,
            is_default,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct BlockGroupData<'a> {
    pub collection_name: &'a str,
    pub sample_name: &'a str,
    pub name: String,
}

#[derive(Clone, Debug, Default)]
pub struct NewBlockGroup<'a> {
    pub collection_name: &'a str,
    pub sample_name: &'a str,
    pub name: &'a str,
    pub parent_block_group_id: Option<&'a HashId>,
    pub is_default: bool,
}

/// Where an edge leads from the block it leaves. Pruning orders edges tied for the newest
/// `created_on` by this, because the edges of one import, such as an insertion and a substitution of
/// the base after it, apply together:
///
/// ```text
/// [upstream] --> [insertion] --> junction --> [substitution] --> ...
/// ```
///
/// Both edits leave the coordinate between the two reference blocks, so the graph offers each of
/// them from the upstream block and from the zero-width junction the insertion returns to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Departure {
    /// Into other sequence that returns to the coordinate it left.
    Insertion,
    /// Into sequence that replaces or skips what follows.
    Variant,
    /// On along the same coordinate of the backing sequence.
    Reference,
}

impl Departure {
    /// Orders the records of one chromosome copy at one block; every record with the greatest value
    /// survives. The newest `created_on` always wins, since a later edit may replace an earlier one.
    /// Among tied records a sequence block takes the insertion, which comes before any change to the
    /// following bases. The junction after that block is where the insertion returns, so there a
    /// variant wins, while the insertion stays beside the reference for routes that skip into it.
    pub(crate) fn precedence(self, created_on: i64, from_junction: bool) -> (i64, Reverse<u8>) {
        let rank = match (self, from_junction) {
            (Departure::Insertion, false) | (Departure::Variant, true) => 0,
            (Departure::Variant, false) | (Departure::Insertion | Departure::Reference, true) => 1,
            (Departure::Reference, false) => 2,
        };
        (created_on, Reverse(rank))
    }
}

#[derive(Clone, Debug)]
pub struct BlockGroupChange {
    pub region: ResolvedGenRegion,
    pub path_accession: Option<String>,
    pub block: PathBlock,
    pub chromosome_index: i64,
    pub phased: i64,
    /// Chromosome index that keeps the reference allele across the edit site. `None` marks the
    /// site with `PRESERVE_EDIT_SITE_CHROMOSOME_INDEX` so no copy claims the reference.
    pub preserve_chromosome_index: Option<i64>,
}

pub type IntervalTreeCache =
    HashMap<(HashId, ResolvedRegionKind), Arc<IntervalTree<i64, NodeIntervalBlock>>>;

impl BlockGroup {
    pub(crate) fn resolve_candidates(
        region: &Region,
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
    ) -> Result<Vec<Self>, BlockGroupError> {
        Ok(BlockGroup::select(conn)
            .collection_name(collection_name)
            .sample_name(sample_name)
            .name_case_insensitive(&region.name)
            .load()?)
    }

    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(conn, new_block_group))
    )]
    pub fn create(
        conn: &GraphConnection,
        new_block_group: NewBlockGroup<'_>,
    ) -> Result<BlockGroup, BlockGroupError> {
        let hash = BlockGroup::get_id(
            new_block_group.collection_name,
            new_block_group.sample_name,
            new_block_group.name,
            new_block_group.parent_block_group_id,
        );
        let timestamp = chrono::Utc::now().timestamp_nanos_opt().unwrap();
        let is_default = if new_block_group.is_default {
            true
        } else {
            let existing_default = BlockGroup::select(conn)
                .collection_name(new_block_group.collection_name)
                .sample_name(new_block_group.sample_name)
                .name(new_block_group.name)
                .is_default(true)
                .load()?;
            existing_default.is_empty()
        };
        let query = "INSERT INTO block_groups (
                id,
                collection_name,
                sample_name,
                name,
                created_on,
                parent_block_group_id,
                is_default
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7);";
        let mut stmt = match conn.prepare(query) {
            Ok(stmt) => stmt,
            Err(e) => return Err(BlockGroupError::DatabaseError(e)),
        };
        let bg = BlockGroup {
            id: hash,
            collection_name: new_block_group.collection_name.to_string(),
            sample_name: new_block_group.sample_name.to_string(),
            name: new_block_group.name.to_string(),
            created_on: timestamp,
            parent_block_group_id: new_block_group.parent_block_group_id.copied(),
            is_default,
        };
        match stmt.execute(params![
            hash,
            new_block_group.collection_name,
            new_block_group.sample_name,
            new_block_group.name,
            timestamp,
            new_block_group.parent_block_group_id,
            is_default,
        ]) {
            Ok(_) => Ok(bg),
            Err(rusqlite::Error::SqliteFailure(err, _details))
                if err.code == rusqlite::ErrorCode::ConstraintViolation =>
            {
                Ok(bg)
            }
            Err(e) => Err(BlockGroupError::DatabaseError(e)),
        }
    }

    pub fn delete(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
        name: &str,
    ) -> Result<(), BlockGroupError> {
        let query = "delete from block_groups where collection_name = ?1 and sample_name = ?2 and name = ?3;";
        conn.execute(
            query,
            params![
                collection_name.to_string(),
                sample_name.to_string(),
                name.to_string()
            ],
        )?;
        Ok(())
    }

    pub fn get_by_id(
        conn: &GraphConnection,
        id: &HashId,
        history_ref: Option<&str>,
    ) -> Result<BlockGroup, BlockGroupError> {
        let select = Self::select(conn).id(*id).with_ref(history_ref);
        select.load()?.into_iter().next().ok_or_else(|| {
            BlockGroupError::QueryError(QueryError::ResultsNotFound(format!(
                "BlockGroup with id {id} not found"
            )))
        })
    }

    pub fn get_by_name(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
        name: &str,
        history_ref: Option<&str>,
    ) -> Result<BlockGroup, BlockGroupError> {
        let select = BlockGroup::select(conn)
            .collection_name(collection_name)
            .sample_name(sample_name)
            .name(name)
            .with_ref(history_ref);
        select.load()?.into_iter().next().ok_or_else(|| {
                BlockGroupError::QueryError(QueryError::ResultsNotFound(format!(
                    "BlockGroup named {name} for sample {sample_name} in collection {collection_name} not found"
                )))
            })
    }

    pub fn get_reference_block_groups(
        conn: &GraphConnection,
        collection_name: &str,
    ) -> Result<Vec<BlockGroup>, BlockGroupError> {
        Ok(BlockGroup::select(conn)
            .collection_name(collection_name)
            .join_filtered_on(
                BlockGroupSelect::SampleName,
                SampleSelect::Name,
                Sample::select(conn).is_reference(true),
            )
            .order_by(BlockGroupSelect::Name, Direction::Asc)
            .order_by(BlockGroupSelect::SampleName, Direction::Asc)
            .order_by(BlockGroupSelect::CreatedOn, Direction::Asc)
            .order_by(BlockGroupSelect::Id, Direction::Asc)
            .load()?)
    }

    fn copy_paths_and_accessions_into(
        &self,
        conn: &GraphConnection,
        target_block_group_id: &HashId,
    ) -> Result<(), BlockGroupError> {
        // Copies receive fresh timestamps, so preserve source order to retain the current path.
        let existing_paths = Path::select(conn)
            .block_group_id(self.id)
            .order_by(PathSelect::CreatedOn, Direction::Asc)
            .order_by(PathSelect::Id, Direction::Asc)
            .load()?;

        for path in &existing_paths {
            let edge_ids = Path::edges_for_path(conn, &path.id, None)
                .into_iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>();
            Path::create(conn, &path.name, target_block_group_id, &edge_ids)?;
        }

        Ok(())
    }

    #[cfg_attr(
        all(debug_assertions, feature = "profiling"),
        tracing::instrument(skip(conn, collection_name, sample_name, group_name, parent_samples))
    )]
    pub fn get_or_create_sample_block_groups(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
        group_name: &str,
        parent_samples: Vec<String>,
    ) -> Result<Vec<BlockGroup>, BlockGroupError> {
        let existing_block_groups = BlockGroup::select(conn)
            .collection_name(collection_name)
            .sample_name(sample_name)
            .name(group_name)
            .order_by(BlockGroupSelect::CreatedOn, Direction::Asc)
            .order_by(BlockGroupSelect::Id, Direction::Asc)
            .load()?;

        if !existing_block_groups.is_empty() {
            return Ok(existing_block_groups);
        }

        let parent_block_groups = BlockGroup::find_parent_block_groups(
            conn,
            collection_name,
            sample_name,
            group_name,
            &parent_samples,
            None,
        )?;

        if parent_block_groups.is_empty() {
            return Ok(vec![BlockGroup::create(
                conn,
                NewBlockGroup {
                    collection_name,
                    sample_name,
                    name: group_name,
                    ..Default::default()
                },
            )?]);
        }

        let mut new_block_groups = vec![];
        for parent_block_group in &parent_block_groups {
            let new_block_group = BlockGroup::create(
                conn,
                NewBlockGroup {
                    collection_name,
                    sample_name,
                    name: group_name,
                    parent_block_group_id: Some(&parent_block_group.id),
                    ..Default::default()
                },
            )?;
            new_block_group.copy_contents_from(conn, parent_block_group)?;
            new_block_groups.push(new_block_group);
        }

        Ok(new_block_groups)
    }

    pub fn find_parent_block_groups(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
        group_name: &str,
        parent_samples: &[String],
        history_ref: Option<&str>,
    ) -> Result<Vec<BlockGroup>, BlockGroupError> {
        let parent_samples = if parent_samples.is_empty() {
            Sample::get_parent_names(conn, sample_name, history_ref)
        } else {
            parent_samples.to_vec()
        };
        if parent_samples.is_empty() {
            return Ok(vec![]);
        }

        let select = BlockGroup::select(conn)
            .collection_name(collection_name)
            .sample_name_in(parent_samples)
            .name(group_name)
            .order_by(BlockGroupSelect::SampleName, Direction::Asc)
            .order_by(BlockGroupSelect::CreatedOn, Direction::Asc)
            .order_by(BlockGroupSelect::Id, Direction::Asc)
            .with_ref(history_ref);
        select.load().map_err(BlockGroupError::from)
    }

    fn copy_contents_from(
        &self,
        conn: &GraphConnection,
        source_block_group: &BlockGroup,
    ) -> Result<(), BlockGroupError> {
        // Pruning orders edges by `created_on`, so each copy keeps its source's value. A fresh
        // one would tie edits with the later edits that replaced them.
        let mut new_block_group_edges = BTreeMap::<i64, Vec<BlockGroupEdgeData>>::new();
        for edge in BlockGroupEdge::edges_for_block_group(conn, &source_block_group.id, None) {
            new_block_group_edges
                .entry(edge.created_on)
                .or_default()
                .push(BlockGroupEdgeData {
                    block_group_id: self.id,
                    edge_id: edge.edge.id,
                    chromosome_index: edge.chromosome_index,
                    phased: edge.phased,
                });
        }
        for (created_on, block_group_edges) in new_block_group_edges {
            BlockGroupEdge::bulk_create_at(conn, &block_group_edges, created_on);
        }
        source_block_group.copy_paths_and_accessions_into(conn, &self.id)?;
        Ok(())
    }

    pub fn get_id(
        collection_name: &str,
        sample_name: &str,
        group_name: &str,
        parent_block_group_id: Option<&HashId>,
    ) -> HashId {
        let lineage_key = parent_block_group_id
            .map(ToString::to_string)
            .unwrap_or_default();
        HashId(calculate_hash(&format!(
            "{collection_name}:{sample_name}:{group_name}:{lineage_key}"
        )))
    }

    pub fn get_graph(
        conn: &GraphConnection,
        workspace: &Workspace,
        block_group_id: &HashId,
        history_ref: Option<&str>,
    ) -> Result<GenGraph, BlockGroupError> {
        let edges = Edge::with_overlap_unions(BlockGroupEdge::edges_for_block_group(
            conn,
            block_group_id,
            history_ref,
        ));
        let blocks = Edge::blocks_from_edges(conn, workspace, block_group_id, &edges, history_ref)?;
        let (graph, _) = Edge::build_graph(&edges, &blocks);
        Ok(graph)
    }

    /// Build a graph from a set of known edges. If a source or target node is unknown, the graph
    /// will expand out automatically to cover it.
    pub fn get_graph_from_edges(
        conn: &GraphConnection,
        workspace: &Workspace,
        block_group_id: &HashId,
        edges: &[AugmentedEdge],
    ) -> Result<GenGraph, BlockGroupError> {
        let edges_vec = Edge::with_overlap_unions(edges.to_vec());
        let blocks = Edge::blocks_from_edges(conn, workspace, block_group_id, &edges_vec, None)?;
        let (graph, _) = Edge::build_graph(&edges_vec, &blocks);
        Ok(graph)
    }

    /// Open a circular graph at its path boundary for linear traversal or slicing.
    ///
    /// The end-to-start marker identifies a circle. Its last-to-first sequence
    /// link can be a self-loop or span distinct blocks after a variant splits
    /// the sequence. Remove both links before computing reachability so a cut
    /// cannot pull in the rest of the circle. Return the removed sequence
    /// links so a splice can retain those fully enclosed by the donor span.
    /// Stored edges are unchanged.
    pub fn open_circular_graph(graph: &mut GenGraph) -> Vec<(GraphNode, GraphNode, HashId)> {
        let terminal = |node_id| GraphNode {
            node_id,
            sequence_start: 0,
            sequence_end: 0,
        };
        let start = terminal(PATH_START_NODE_ID);
        let end = terminal(PATH_END_NODE_ID);
        if graph.remove_edge(end, start).is_none() {
            return Vec::new();
        }

        // An origin edit leaves the old closure and terminal links in storage
        // for earlier paths. Only live links define the new first and last bases.
        if graph.all_edges().any(|(_, _, edges)| {
            edges
                .iter()
                .any(|edge| edge.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
        }) {
            Self::prune_graph(graph);
        }

        // A variant can also connect two blocks with terminal links. Only
        // unassigned links between the two frontiers close the circle.
        let closures = graph
            .all_edges()
            .filter(|(source, target, _)| {
                !is_terminal(source.node_id)
                    && !is_terminal(target.node_id)
                    && graph.contains_edge(*source, end)
                    && graph.contains_edge(start, *target)
            })
            .flat_map(|(source, target, edges)| {
                edges
                    .iter()
                    .filter(|edge| edge.chromosome_index == NO_CHROMOSOME_INDEX)
                    .map(move |edge| (source, target, edge.edge_id))
            })
            .collect::<Vec<_>>();
        for &(source, target, _) in &closures {
            graph.remove_edge(source, target);
        }
        closures
    }

    pub fn prune_graph(graph: &mut GenGraph) {
        // Prunes a graph by removing edges on the same chromosome_index. This means if 2 edges are
        // both "chromosome index 0", we keep the newer one.
        // For ordinary variants, `chromosome_index` identifies the chromatid that carries them;
        // variants on the same index occur together.
        // Inserting `GG` between `[ATA]` and `[CG]` in `ATACG` gives the stored return edge from
        // `[GG]` to `(3,3)` a following-base projection to `[CG]` as well:
        //
        // [GG] --+--> (3,3)
        //        |
        //        +--> [CG]
        //
        // Both projections share the same stored edge ID and `created_on`. At each source,
        // `created_on` selects the newest stored edge origin per chromatid; its `edge_id` keeps
        // every projection of that origin.
        // Adjacent variants from one update leave the same source with the same `created_on`,
        // such as an insertion and an SNP right after it. `Departure::precedence` decides which of
        // them each block takes, and every edge left tied by it is kept.
        // Walk node indices directly and defer graph-link removal; reuse `outgoing_targets` so
        // the chromatid records on each connection can be filtered after outgoing-edge iteration
        // without snapshotting all nodes.
        // A junction after sequence is a zero-width block at the end of a block that has bases.
        let sequence_ends = graph
            .nodes()
            .filter(|node| node.sequence_start < node.sequence_end)
            .map(|node| (node.node_id, node.sequence_end))
            .collect::<HashSet<_>>();
        // The coordinates each node leads to on other nodes, which identify returning insertions.
        let returns = graph
            .all_edges()
            .filter(|(source, target, _)| source.node_id != target.node_id)
            .map(|(source, target, _)| (source.node_id, target.node_id, target.sequence_start))
            .collect::<HashSet<_>>();
        let mut root_nodes = HashSet::new();
        let mut edges_to_remove = Vec::new();
        let mut outgoing_targets = Vec::new();
        for node_index in 0..graph.node_count() {
            let source_node = graph.from_index(node_index);
            if source_node.node_id == PATH_START_NODE_ID {
                root_nodes.insert(source_node);
            }
            outgoing_targets.clear();
            let from_junction = source_node.sequence_start == source_node.sequence_end
                && sequence_ends.contains(&(source_node.node_id, source_node.sequence_end));
            let mut surviving_edges_by_chromosome_index =
                HashMap::<i64, ((i64, Reverse<u8>), Vec<HashId>)>::new();
            for (_, target_node, edge_weights) in graph.edges(source_node) {
                outgoing_targets.push(target_node);
                let departure = if target_node.node_id == source_node.node_id
                    && target_node.sequence_start == source_node.sequence_end
                {
                    Departure::Reference
                } else if target_node.node_id != source_node.node_id
                    && returns.contains(&(
                        target_node.node_id,
                        source_node.node_id,
                        source_node.sequence_end,
                    ))
                {
                    Departure::Insertion
                } else {
                    Departure::Variant
                };
                // Reserved `chromosome_index` annotations do not compete for the newest ordinary
                // edge per chromatid.
                for edge_weight in edge_weights {
                    if edge_weight.chromosome_index == NO_CHROMOSOME_INDEX {
                        continue;
                    }
                    if edge_weight.chromosome_index == INDETERMINATE_CHROMOSOME_INDEX {
                        continue;
                    }
                    if edge_weight.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX {
                        continue;
                    }
                    let precedence = departure.precedence(edge_weight.created_on, from_junction);
                    let (best, edge_ids) = surviving_edges_by_chromosome_index
                        .entry(edge_weight.chromosome_index)
                        .or_insert_with(|| (precedence, Vec::new()));
                    if precedence > *best {
                        *best = precedence;
                        edge_ids.clear();
                    }
                    if precedence == *best && !edge_ids.contains(&edge_weight.edge_id) {
                        edge_ids.push(edge_weight.edge_id);
                    }
                }
            }
            // A graph connection can carry `GraphEdge` annotations for multiple chromatids.
            // Filter each chromatid's records independently; for reference `AC`, chromatid 0
            // changes `C` to `T` while chromatid 1 keeps `C` (`@` is `created_on`):
            //
            // Before:
            // [A] --+-- chromatid0@1, chromatid1@1 --> [C]
            //       |
            //       +-- chromatid0@2 ----------------> [T]
            // After:
            // [A] --+-- chromatid1@1 ----------------> [C]
            //       |
            //       +-- chromatid0@2 ----------------> [T]
            //
            // `NO_CHROMOSOME_INDEX` and `INDETERMINATE_CHROMOSOME_INDEX` annotations remain;
            // these reserved indices are not ordinary chromatid IDs.
            // `PRESERVE_EDIT_SITE_CHROMOSOME_INDEX` annotations do not compete for an ordinary
            // edge origin and are removed.
            // Keep a connection whose `Vec<GraphEdge>` is already empty; remove a connection with
            // records only after all its stored edge records have been filtered out.
            for target_node in outgoing_targets.iter().copied() {
                let should_remove = {
                    let edge_weights = graph
                        .edge_weight_mut(source_node, target_node)
                        .expect("should retain outgoing edge weights");
                    if edge_weights.is_empty() {
                        false
                    } else {
                        edge_weights.retain(|edge_weight| {
                            let chromosome_index = edge_weight.chromosome_index;
                            if chromosome_index == NO_CHROMOSOME_INDEX
                                || chromosome_index == INDETERMINATE_CHROMOSOME_INDEX
                            {
                                true
                            } else if chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX {
                                false
                            } else {
                                surviving_edges_by_chromosome_index
                                    .get(&chromosome_index)
                                    .is_some_and(|(_, edge_ids)| {
                                        edge_ids.contains(&edge_weight.edge_id)
                                    })
                            }
                        });
                        edge_weights.is_empty()
                    }
                };
                if should_remove {
                    edges_to_remove.push((source_node, target_node));
                }
            }
        }
        for (source_node, target_node) in edges_to_remove {
            graph.remove_edge(source_node, target_node);
        }

        // Remove nodes made unreachable by the deleted connections after all edge pruning is done.
        let reachable_nodes = all_reachable_nodes(&*graph, &Vec::from_iter(root_nodes));
        let mut to_remove = vec![];
        for node in graph.nodes() {
            if !reachable_nodes.contains(&node) {
                to_remove.push(node);
            }
        }
        for node in to_remove {
            graph.remove_node(node);
        }
    }

    pub fn get_all_sequences(
        conn: &GraphConnection,
        workspace: &Workspace,
        block_group_id: &HashId,
        _prune: bool,
    ) -> Result<HashSet<String>, BlockGroupError> {
        let edges = Edge::with_overlap_unions(
            BlockGroupEdge::edges_for_block_group(conn, block_group_id, None)
                .into_iter()
                .filter(|edge| edge.chromosome_index != PRESERVE_EDIT_SITE_CHROMOSOME_INDEX)
                .collect::<Vec<_>>(),
        );
        let blocks = Edge::blocks_from_edges(conn, workspace, block_group_id, &edges, None)?;

        let (mut graph, _) = Edge::build_graph(&edges, &blocks);
        BlockGroup::prune_graph(&mut graph);
        // With several starts and ends, a simple path can cross the origin
        // and read another branch without ever revisiting a block.
        Self::open_circular_graph(&mut graph);

        let mut start_nodes = vec![];
        let mut end_nodes = vec![];
        for node in graph.nodes() {
            if is_start_node(node.node_id) {
                start_nodes.push(node);
            } else if is_end_node(node.node_id) {
                end_nodes.push(node);
            }
        }
        let blocks_by_node = blocks
            .iter()
            .map(|block| {
                (
                    GraphNode {
                        node_id: block.node_id,
                        sequence_start: block.start,
                        sequence_end: block.end,
                    },
                    block,
                )
            })
            .collect::<HashMap<GraphNode, &GroupBlock>>();
        let mut sequences = HashSet::<String>::new();

        for start_node in start_nodes {
            for end_node in &end_nodes {
                // TODO: maybe make all_simple_paths return a single path id where start == end
                if start_node == *end_node {
                    let block = blocks_by_node.get(&start_node).unwrap();
                    if block.node_id != PATH_START_NODE_ID && block.node_id != PATH_END_NODE_ID {
                        sequences.insert(block.sequence());
                    }
                } else {
                    for path in all_simple_paths(&graph, start_node, *end_node) {
                        let mut current_sequence = "".to_string();
                        for node in path {
                            let block = blocks_by_node.get(&node).unwrap();
                            let block_sequence = block.sequence();
                            current_sequence.push_str(&block_sequence);
                        }
                        sequences.insert(current_sequence);
                    }
                }
            }
        }

        Ok(sequences)
    }

    pub fn add_accession(
        conn: &GraphConnection,
        path: &Path,
        name: &str,
        start: i64,
        end: i64,
    ) -> Result<Accession, BlockGroupError> {
        let tree = path.intervaltree(conn)?;
        let start_blocks: Vec<&NodeIntervalBlock> =
            tree.query_point(start).map(|x| &x.value).collect();
        assert_eq!(start_blocks.len(), 1);
        let end_blocks: Vec<&NodeIntervalBlock> =
            tree.query_point(end - 1).map(|x| &x.value).collect();
        assert_eq!(end_blocks.len(), 1);
        let spans = tree
            .iter_sorted()
            .map(|entry| &entry.value)
            .filter(|block| !is_terminal(block.node_id) && block.start < end && block.end > start)
            .map(|block| {
                let clipped_start = start.max(block.start);
                let clipped_end = end.min(block.end);
                AccessionSpan {
                    node_id: block.node_id,
                    range: Range {
                        start: clipped_start - block.start + block.sequence_start,
                        end: clipped_end - block.start + block.sequence_start,
                    },
                    strand: block.strand,
                }
            })
            .collect::<Vec<_>>();
        let accession = Accession::get_or_create(
            conn,
            &NewAccession {
                name: name.to_string(),
                block_group_id: path.block_group_id,
                parent_accession_id: None,
                spans,
            },
        )?;
        Ok(accession)
    }

    /// Persists changes and returns the planned edges for each change in input order.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip(conn, changes, tree_map))
    )]
    pub fn insert_changes(
        conn: &GraphConnection,
        workspace: &Workspace,
        changes: &[BlockGroupChange],
        tree_map: Option<&mut IntervalTreeCache>,
        created_on: i64,
    ) -> Result<Vec<Vec<AugmentedEdgeData>>, BlockGroupError> {
        let mut new_augmented_edges_by_block_group =
            HashMap::<HashId, Vec<AugmentedEdgeData>>::new();
        let mut new_accession_edges = HashMap::<(HashId, String), Vec<AugmentedEdgeData>>::new();
        let mut planned_edges = Vec::with_capacity(changes.len());
        let mut local_tree_map = HashMap::new();
        let mut tree_map = tree_map.or_else(|| (changes.len() > 1).then_some(&mut local_tree_map));
        for change in changes {
            let tree = if let Some(tree_map) = tree_map.as_deref_mut() {
                let cache_key = change.region.intervaltree_cache_key();
                #[expect(
                    clippy::map_entry,
                    reason = "entry API doesn't work with ? error propagation"
                )]
                if !tree_map.contains_key(&cache_key) {
                    tree_map.insert(
                        cache_key,
                        change
                            .region
                            .intervaltree(conn, workspace)
                            .map_err(|error| {
                                BlockGroupError::ChangeOutOfBounds(error.to_string())
                            })?,
                    );
                }
                tree_map.get(&cache_key).map(Arc::as_ref)
            } else {
                None
            };
            let new_augmented_edges = change.region.plan_edges(conn, workspace, change, tree)?;
            new_augmented_edges_by_block_group
                .entry(change.region.block_group.id)
                .or_default()
                .extend(new_augmented_edges.iter().cloned());
            if let Some(accession) = &change.path_accession {
                new_accession_edges
                    .entry((change.region.block_group.id, accession.clone()))
                    .or_default()
                    .extend(new_augmented_edges.iter().cloned());
            }
            planned_edges.push(new_augmented_edges);
        }
        Self::persist_insert_changes(
            conn,
            new_augmented_edges_by_block_group,
            new_accession_edges,
            created_on,
        )?;
        Ok(planned_edges)
    }

    /// Persists a change and returns its planned edges.
    pub fn insert_change(
        conn: &GraphConnection,
        workspace: &Workspace,
        change: &BlockGroupChange,
    ) -> Result<Vec<AugmentedEdgeData>, BlockGroupError> {
        let created_on = Utc::now()
            .timestamp_nanos_opt()
            .expect("should represent the current time in nanoseconds");
        let mut planned_edges = Self::insert_changes(
            conn,
            workspace,
            core::slice::from_ref(change),
            None,
            created_on,
        )?;
        Ok(planned_edges
            .pop()
            .expect("should have edges for the one input change"))
    }

    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip(conn, new_augmented_edges_by_block_group, new_accession_edges))
    )]
    fn persist_insert_changes(
        conn: &GraphConnection,
        new_augmented_edges_by_block_group: HashMap<HashId, Vec<AugmentedEdgeData>>,
        new_accession_edges: HashMap<(HashId, String), Vec<AugmentedEdgeData>>,
        created_on: i64,
    ) -> Result<(), BlockGroupError> {
        for (block_group_id, new_augmented_edges) in new_augmented_edges_by_block_group {
            let mut unique_new_edges = new_augmented_edges
                .iter()
                .map(|augmented_edge| augmented_edge.edge_data)
                .collect::<IndexSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            unique_new_edges.sort_unstable();
            let edge_ids = Edge::bulk_create(conn, &unique_new_edges);
            let edge_id_by_data = unique_new_edges
                .into_iter()
                .zip(edge_ids)
                .collect::<HashMap<_, _>>();
            let mut new_block_group_edges = new_augmented_edges
                .iter()
                .map(|augmented_edge| BlockGroupEdgeData {
                    block_group_id,
                    edge_id: *edge_id_by_data
                        .get(&augmented_edge.edge_data)
                        .expect("should find inserted edge id for augmented edge"),
                    chromosome_index: augmented_edge.chromosome_index,
                    phased: augmented_edge.phased,
                })
                .collect::<IndexSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            new_block_group_edges.sort_unstable();
            BlockGroupEdge::bulk_create_at(conn, &new_block_group_edges, created_on);
        }

        for ((block_group_id, accession_name), path_edges) in new_accession_edges {
            let existing_accessions = Accession::select(conn)
                .name(&accession_name)
                .block_group_id(block_group_id)
                .load()?;
            if existing_accessions.is_empty() {
                Accession::create_from_edges(
                    conn,
                    &accession_name,
                    &block_group_id,
                    None,
                    &path_edges,
                )?;
            } else {
                println!(
                    "accession already exists, consider a better matching algorithm to determine if this is an error."
                );
            }
        }

        Ok(())
    }

    #[cfg_attr(feature = "profiling", tracing::instrument(skip(change, tree)))]
    pub fn set_up_new_edges(
        change: &BlockGroupChange,
        tree: &IntervalTree<i64, NodeIntervalBlock>,
    ) -> Result<Vec<AugmentedEdgeData>, BlockGroupError> {
        let start_blocks: Vec<&NodeIntervalBlock> = tree
            .query_point(change.region.start)
            .map(|x| &x.value)
            .collect();
        assert_eq!(start_blocks.len(), 1);
        // NOTE: This may not be used but needs to be initialized here instead of inside the if
        // statement that uses it, so that the borrow checker is happy
        let previous_start_blocks: Vec<&NodeIntervalBlock> = tree
            .query_point(change.region.start - 1)
            .map(|x| &x.value)
            .collect();
        assert_eq!(previous_start_blocks.len(), 1);
        // For an optional deletion (`preserve_chromosome_index = Some(0)`) of the first `T` at path range `2..3`
        // in `[AC] -> [TAAT]`, with the alternative incoming route `[AC] -> [GG] -> [TAAT]`,
        // `start_blocks[0] = [TAAT]` (path start `2`, local start `0`) and
        // `previous_start_blocks[0] = [AC]`. Using `[TAAT]` makes a same-node deletion `0 -> 1`;
        // downstream block and graph construction lets both incoming routes use `(0,0)` in
        // `[TAAT]` to reach `[AAT]`, while retaining the `[T]` reference route for this optional
        // deletion:
        //
        // [AC] --+----------------------+
        //        |                      |
        //        +--> [GG] -------------+--> (0,0) --+--> [T] --+
        //                                            |          |
        //                                            +----------+--> [AAT]
        //
        // Anchoring at `[AC]` would leave the `[GG]` arrival out of the deletion. At a block start,
        // only an insertion or path-origin edit uses the previous block; an insertion inside a
        // sequence slice stays anchored in that slice.
        let start_block = if start_blocks[0].start == change.region.start
            && (change.region.start == 0 || change.region.start == change.region.end)
        {
            previous_start_blocks[0]
        } else {
            start_blocks[0]
        };

        // Ensure the change is within the path bounds. The logic here is a bit backwards, where
        // we check if the start is before the start block's end and the end is before the end
        // block's start. This is because the terminal blocks start and end at the bounds of the
        // interval tree. So while it's ok to have a start/end block be the start/end block (for
        // changes at the extremes, it's not ok for the change to start beyond the current
        // boundaries.
        if is_start_node(start_block.node_id) && change.region.start < start_block.end {
            return Err(BlockGroupError::ChangeOutOfBounds(format!(
                "Invalid change specified. Coordinate {pos} is before start of path range ({path_pos}).",
                pos = change.region.start,
                path_pos = start_block.end
            )));
        }
        let end_blocks: Vec<&NodeIntervalBlock> = tree
            .query_point(change.region.end)
            .map(|x| &x.value)
            .collect();
        assert_eq!(end_blocks.len(), 1);
        let end_block = end_blocks[0];

        if is_end_node(end_block.node_id) && change.region.end > end_block.start {
            return Err(BlockGroupError::ChangeOutOfBounds(format!(
                "Invalid change specified. Coordinate {pos} is before start of path range ({path_pos}).",
                pos = change.region.end,
                path_pos = end_block.start
            )));
        }

        let mut new_edges = vec![];
        let marker_chromosome_index = change
            .preserve_chromosome_index
            .unwrap_or(PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);

        if change.block.sequence_start == change.block.sequence_end {
            // Deletion
            let source_coordinate = if is_terminal(start_block.node_id) {
                0
            } else {
                change.region.start - start_block.start + start_block.sequence_start
            };
            let target_coordinate = change.region.end - end_block.start + end_block.sequence_start;
            let mut aug_edges = vec![];
            let new_edge = EdgeData {
                source_node_id: start_block.node_id,
                source_coordinate,
                source_strand: Strand::Forward,
                target_node_id: end_block.node_id,
                target_coordinate,
                target_strand: Strand::Forward,
            };
            aug_edges.push(AugmentedEdgeData {
                edge_data: new_edge,
                chromosome_index: change.chromosome_index,
                phased: change.phased,
            });

            // If we have:
            // start -> A -> B -> C -> end
            // And we're deleting node C, we need to add an edge from B to the end node
            if is_end_node(end_block.node_id)
                && start_block.start == change.region.start
                && !is_terminal(previous_start_blocks[0].node_id)
            {
                let previous_block = previous_start_blocks[0];
                aug_edges.push(AugmentedEdgeData {
                    edge_data: EdgeData {
                        source_node_id: previous_block.node_id,
                        source_coordinate: previous_block.sequence_end,
                        source_strand: previous_block.strand,
                        target_node_id: PATH_END_NODE_ID,
                        target_coordinate: 0,
                        target_strand: Strand::Forward,
                    },
                    chromosome_index: change.chromosome_index,
                    phased: change.phased,
                });
            }

            // NOTE: If the deletion is happening at the very beginning of a path, we need to add
            // an edge from the dedicated start node to the end of the deletion, to indicate it's
            // another start point in the block group DAG.
            if change.region.start == 0 {
                let target_coordinate =
                    change.region.end - end_block.start + end_block.sequence_start;
                let new_beginning_edge = EdgeData {
                    source_node_id: PATH_START_NODE_ID,
                    source_coordinate: 0,
                    source_strand: Strand::Forward,
                    target_node_id: end_block.node_id,
                    target_coordinate,
                    target_strand: Strand::Forward,
                };
                aug_edges.push(AugmentedEdgeData {
                    edge_data: new_beginning_edge,
                    chromosome_index: change.chromosome_index,
                    phased: change.phased,
                });
                if !is_terminal(end_block.node_id) {
                    new_edges.push(AugmentedEdgeData {
                        edge_data: EdgeData {
                            source_node_id: end_block.node_id,
                            source_coordinate: target_coordinate,
                            source_strand: Strand::Forward,
                            target_node_id: end_block.node_id,
                            target_coordinate,
                            target_strand: Strand::Forward,
                        },
                        chromosome_index: marker_chromosome_index,
                        phased: 0,
                    });
                }
            } else {
                if !is_terminal(start_block.node_id) {
                    new_edges.push(AugmentedEdgeData {
                        edge_data: EdgeData {
                            source_node_id: start_block.node_id,
                            source_coordinate,
                            source_strand: Strand::Forward,
                            target_node_id: start_block.node_id,
                            target_coordinate: source_coordinate,
                            target_strand: Strand::Forward,
                        },
                        chromosome_index: marker_chromosome_index,
                        phased: 0,
                    });
                };
                if !is_terminal(end_block.node_id) {
                    new_edges.push(AugmentedEdgeData {
                        edge_data: EdgeData {
                            source_node_id: end_block.node_id,
                            source_coordinate: target_coordinate,
                            source_strand: Strand::Forward,
                            target_node_id: end_block.node_id,
                            target_coordinate,
                            target_strand: Strand::Forward,
                        },
                        chromosome_index: marker_chromosome_index,
                        phased: 0,
                    });
                }
            }
            new_edges.extend(aug_edges);
            // NOTE: If the deletion is happening at the very end of a path, we might add an edge
            // from the beginning of the deletion to the dedicated end node, but in practice it
            // doesn't affect sequence readouts, so it may not be worth it.
        } else {
            // Insertion/replacement
            let insertion_start_coordinate = if is_terminal(start_block.node_id) {
                0
            } else {
                change.region.start - start_block.start + start_block.sequence_start
            };
            let new_start_edge = EdgeData {
                source_node_id: start_block.node_id,
                source_coordinate: insertion_start_coordinate,
                source_strand: Strand::Forward,
                target_node_id: change.block.node_id,
                target_coordinate: change.block.sequence_start,
                target_strand: Strand::Forward,
            };
            let new_augmented_start_edge = AugmentedEdgeData {
                edge_data: new_start_edge,
                chromosome_index: change.chromosome_index,
                phased: change.phased,
            };
            let insertion_end_coordinate =
                change.region.end - end_block.start + end_block.sequence_start;
            let new_end_edge = EdgeData {
                source_node_id: change.block.node_id,
                source_coordinate: change.block.sequence_end,
                source_strand: Strand::Forward,
                target_node_id: end_block.node_id,
                target_coordinate: insertion_end_coordinate,
                target_strand: Strand::Forward,
            };
            let new_augmented_end_edge = AugmentedEdgeData {
                edge_data: new_end_edge,
                chromosome_index: change.chromosome_index,
                phased: change.phased,
            };

            if change.region.start == 0 {
                new_edges.push(AugmentedEdgeData {
                    edge_data: EdgeData {
                        source_node_id: PATH_START_NODE_ID,
                        source_coordinate: 0,
                        source_strand: Strand::Forward,
                        target_node_id: change.block.node_id,
                        target_coordinate: change.block.sequence_start,
                        target_strand: Strand::Forward,
                    },
                    chromosome_index: change.chromosome_index,
                    phased: 0,
                });
            }

            if !is_terminal(start_block.node_id) {
                new_edges.push(AugmentedEdgeData {
                    edge_data: EdgeData {
                        source_node_id: start_block.node_id,
                        source_coordinate: insertion_start_coordinate,
                        source_strand: Strand::Forward,
                        target_node_id: start_block.node_id,
                        target_coordinate: insertion_start_coordinate,
                        target_strand: Strand::Forward,
                    },
                    chromosome_index: marker_chromosome_index,
                    phased: 0,
                });
            }
            if !is_terminal(end_block.node_id) {
                new_edges.push(AugmentedEdgeData {
                    edge_data: EdgeData {
                        source_node_id: end_block.node_id,
                        source_coordinate: insertion_end_coordinate,
                        source_strand: Strand::Forward,
                        target_node_id: end_block.node_id,
                        target_coordinate: insertion_end_coordinate,
                        target_strand: Strand::Forward,
                    },
                    chromosome_index: marker_chromosome_index,
                    phased: 0,
                });
            }

            new_edges.push(new_augmented_start_edge);
            new_edges.push(new_augmented_end_edge);
        }

        Ok(new_edges)
    }

    pub fn intervaltree_for(
        conn: &GraphConnection,
        workspace: &Workspace,
        block_group_id: &HashId,
        remove_ambiguous_positions: bool,
    ) -> Result<IntervalTree<i64, NodeIntervalBlock>, BlockGroupError> {
        // make a tree where every node has a span in the graph.
        let mut graph = BlockGroup::get_graph(conn, workspace, block_group_id, None)?;
        BlockGroup::prune_graph(&mut graph);
        Ok(flatten_to_interval_tree(&graph, remove_ambiguous_positions))
    }

    /// Loads the most recently created path from the selected graph view.
    pub fn get_current_path(
        conn: &GraphConnection,
        block_group_id: &HashId,
        history_ref: Option<&str>,
    ) -> Result<Path, BlockGroupError> {
        let select = Path::select(conn)
            .block_group_id(*block_group_id)
            .order_by(PathSelect::CreatedOn, Direction::Desc)
            .order_by(PathSelect::Id, Direction::Desc)
            .limit(1)
            .with_ref(history_ref);
        let paths = select.load()?;
        paths.into_iter().next().ok_or_else(|| {
            BlockGroupError::QueryError(QueryError::ResultsNotFound(format!(
                "No current path found for block group {block_group_id}"
            )))
        })
    }

    pub fn get_path_by_name(
        conn: &GraphConnection,
        block_group_id: &HashId,
        path_name: &str,
    ) -> Result<Option<Path>, BlockGroupError> {
        let paths = Path::select(conn)
            .block_group_id(*block_group_id)
            .name(path_name)
            .order_by(PathSelect::CreatedOn, Direction::Desc)
            .order_by(PathSelect::Id, Direction::Desc)
            .limit(1)
            .load()?;

        Ok(paths.into_iter().next())
    }

    pub fn derive_subgraph(
        conn: &GraphConnection,
        workspace: &Workspace,
        source_block_group_id: &HashId,
        start: SubgraphBoundary<'_>,
        end: SubgraphBoundary<'_>,
        target_block_group_id: &HashId,
        create_terminal_edges: bool,
    ) -> Result<(), BlockGroupError> {
        let mut current_graph =
            BlockGroup::get_graph(conn, workspace, source_block_group_id, None)?;
        Self::open_circular_graph(&mut current_graph);
        let start_node = current_graph
            .nodes()
            .find(|node| {
                node.node_id == start.block.node_id
                    && node.sequence_start <= start.sequence_coordinate
                    && node.sequence_end >= start.sequence_coordinate
            })
            .unwrap();
        let end_node = current_graph
            .nodes()
            .find(|node| {
                node.node_id == end.block.node_id
                    && node.sequence_start <= end.sequence_coordinate
                    && node.sequence_end >= end.sequence_coordinate
            })
            .unwrap();
        let subgraph_edges = all_intermediate_edges(&current_graph, start_node, end_node);

        // Filter out internal edges (boundary edges) that don't exist in the database
        let subgraph_edge_ids = subgraph_edges
            .iter()
            .map(|(_to, _from, edge_info)| edge_info[0].edge_id)
            .collect::<Vec<_>>();
        let source_edges = Edge::select(conn)
            .query_by_ids(subgraph_edge_ids.iter().copied())
            .expect("should load source edges by id");

        let source_block_group_edges = BlockGroupEdge::specific_edges_for_block_group(
            conn,
            source_block_group_id,
            &subgraph_edge_ids,
            None,
        );
        let source_edge_ids = source_edges
            .iter()
            .map(|edge| &edge.id)
            .collect::<HashSet<_>>();
        let source_block_group_edges = source_block_group_edges
            .iter()
            .filter(|block_group_edge| source_edge_ids.contains(&block_group_edge.edge.id))
            .collect::<Vec<_>>();
        let source_block_group_edges_by_edge_id = source_block_group_edges
            .iter()
            .map(|block_group_edge| (&block_group_edge.edge.id, block_group_edge))
            .collect::<HashMap<_, _>>();

        let subgraph_edge_inputs = source_block_group_edges
            .iter()
            .map(|edge| {
                let block_group_edge = source_block_group_edges_by_edge_id
                    .get(&edge.edge.id)
                    .unwrap();
                BlockGroupEdgeData {
                    block_group_id: *target_block_group_id,
                    edge_id: edge.edge.id,
                    chromosome_index: block_group_edge.chromosome_index,
                    phased: block_group_edge.phased,
                }
            })
            .collect::<Vec<_>>();

        let mut all_edges = subgraph_edge_inputs.clone();

        if create_terminal_edges && !is_start_node(start.block.node_id) {
            let new_start_edge = Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                start.block.node_id,
                start.sequence_coordinate,
                start.block.strand,
            )?;
            let new_start_edge_data = BlockGroupEdgeData {
                block_group_id: *target_block_group_id,
                edge_id: new_start_edge.id,
                chromosome_index: 0,
                phased: 0,
            };
            all_edges.push(new_start_edge_data);
        }
        if create_terminal_edges && !is_end_node(end.block.node_id) {
            let new_end_edge = Edge::create(
                conn,
                end.block.node_id,
                end.sequence_coordinate,
                end.block.strand,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )?;
            let new_end_edge_data = BlockGroupEdgeData {
                block_group_id: *target_block_group_id,
                edge_id: new_end_edge.id,
                chromosome_index: 0,
                phased: 0,
            };

            all_edges.push(new_end_edge_data);
        }

        BlockGroupEdge::bulk_create(conn, &all_edges);

        Ok(())
    }
}

impl RegionResolver for BlockGroup {
    type Connection = GraphConnection;
    type Error = BlockGroupError;

    fn resolve(
        region: &Region,
        conn: &Self::Connection,
        collection_name: &str,
        sample_name: &str,
    ) -> Result<Self, RegionResolutionError<Self::Error>> {
        let matches = Self::resolve_candidates(region, conn, collection_name, sample_name)?;

        match matches.len() {
            0 => Err(RegionResolutionError::NotFound(region.name.clone())),
            1 => Ok(matches.into_iter().next().unwrap()),
            _ => Err(RegionResolutionError::Ambiguous(format!(
                "multiple block groups named {}",
                region.name
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use core::ops::Range;
    use std::collections::HashSet;

    use capnp::message::TypedBuilder;
    use chrono::Utc;
    use gen_core::{NO_CHROMOSOME_INDEX, region::RegionResolutionError};
    use gen_graph::GraphEdge;

    use super::*;
    use crate::{
        annotations::Annotation as ModelAnnotation,
        collection::Collection,
        node::Node,
        region::{ResolvedGenRegion, ResolvedRegionKind},
        sample::{NewSample, Sample},
        sequence::Sequence,
        test_helpers::{
            create_bg, get_connection, interval_tree_verify, setup_block_group, test_workspace,
        },
    };

    #[test]
    fn test_touching_deletions_add_each_deletion_and_their_combination() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        for (start, end, bases) in [(8, 12, ""), (12, 16, "")] {
            let (node_id, length) = if bases.is_empty() {
                (HashId::convert_str(""), 0)
            } else {
                let sequence = Sequence::new()
                    .sequence_type("DNA")
                    .sequence(bases)
                    .save(conn)
                    .unwrap();
                let node_id = Node::create(
                    conn,
                    &sequence.hash,
                    &HashId::convert_str(&format!("edit-{bases}-{start}")),
                )
                .unwrap();
                (node_id, sequence.length)
            };
            let block = PathBlock {
                node_id,
                block_sequence: bases.to_string(),
                sequence_start: 0,
                sequence_end: length,
                path_start: start,
                path_end: end,
                strand: Strand::Forward,
            };
            let region = ResolvedGenRegion::from_path(conn, &path, start, end).unwrap();
            let change = BlockGroupChange {
                region,
                path_accession: None,
                block,
                chromosome_index: NO_CHROMOSOME_INDEX,
                phased: 0,
                preserve_chromosome_index: Some(0),
            };
            BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        }
        let sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true).unwrap();
        assert_eq!(sequences.len(), 4);
    }

    mod region_resolver {
        use super::*;

        #[test]
        fn resolves_block_group_by_name_case_insensitively() {
            let conn = &get_connection(None).unwrap();
            let (block_group_id, _path) = setup_block_group(conn);

            let region = Region::parse("CHR1").unwrap();
            let resolved = BlockGroup::resolve(&region, conn, "test", "test").unwrap();
            assert_eq!(resolved.id, block_group_id);
        }

        #[test]
        fn returns_not_found_for_missing_block_group() {
            let conn = &get_connection(None).unwrap();
            let (_block_group_id, _path) = setup_block_group(conn);

            let region = Region::parse("missing").unwrap();
            let err = BlockGroup::resolve(&region, conn, "test", "test").unwrap_err();
            assert!(matches!(
                err,
                RegionResolutionError::NotFound(name) if name == "missing"
            ));
        }

        #[test]
        fn returns_ambiguous_for_multiple_matching_block_groups() {
            let conn = &get_connection(None).unwrap();
            let (_block_group_id, _path) = setup_block_group(conn);
            let _ = create_bg(conn, "test", "test", "CHR1");

            let region = Region::parse("chr1").unwrap();
            let err = BlockGroup::resolve(&region, conn, "test", "test").unwrap_err();
            assert!(matches!(
                err,
                RegionResolutionError::Ambiguous(name)
                    if name == "multiple block groups named chr1"
            ));
        }
    }

    fn get_single_bg_id(
        conn: &GraphConnection,
        collection_name: &str,
        sample_name: &str,
        group_name: &str,
        parent_samples: Vec<String>,
    ) -> HashId {
        BlockGroup::get_or_create_sample_block_groups(
            conn,
            collection_name,
            sample_name,
            group_name,
            parent_samples,
        )
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
        .id
    }

    #[test]
    fn test_capnp_serialization() {
        let block_group = BlockGroup {
            id: HashId::pad_str(42),
            collection_name: "test_collection".to_string(),
            sample_name: "test_sample".to_string(),
            name: "test_block_group".to_string(),
            created_on: Utc::now().timestamp_nanos_opt().unwrap(),
            parent_block_group_id: None,
            is_default: false,
        };

        let mut message = TypedBuilder::<block_group::Owned>::new_default();
        let mut root = message.init_root();
        block_group.write_capnp(&mut root);

        let deserialized = BlockGroup::read_capnp(root.into_reader());
        assert_eq!(block_group, deserialized);
    }

    #[test]
    fn test_search_supports_sort_and_pagination() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();

        let alpha = create_bg(conn, "test", "sample-a", "alpha");
        let beta = create_bg(conn, "test", "sample-a", "beta");
        let gamma = create_bg(conn, "test", "sample-b", "gamma");

        let matches = BlockGroup::select(conn)
            .collection_name("test")
            .order_by(BlockGroupSelect::CreatedOn, Direction::Asc)
            .limit(2)
            .offset(1)
            .load()
            .expect("should load paginated block groups");
        let parent_ids: Vec<Option<HashId>> = BlockGroup::select(conn)
            .collection_name("test")
            .order_by(BlockGroupSelect::CreatedOn, Direction::Asc)
            .only(BlockGroupSelect::ParentBlockGroupId)
            .load()
            .expect("should load optional parent block group ids");

        assert_eq!(matches, vec![beta, gamma]);
        assert_eq!(parent_ids, vec![None, None, None]);
        assert_eq!(alpha.name, "alpha");
    }

    #[test]
    fn test_capnp_deserialization_defaults_missing_parent_to_none() {
        let created_on = Utc::now().timestamp_nanos_opt().unwrap();

        let mut message = TypedBuilder::<block_group::Owned>::new_default();
        let mut root = message.init_root();
        root.set_id(&HashId::pad_str(42).0).unwrap();
        root.set_collection_name("test_collection");
        root.set_sample_name("test_sample");
        root.set_name("test_block_group");
        root.set_created_on(created_on);

        let deserialized = BlockGroup::read_capnp(root.into_reader());
        assert_eq!(deserialized.parent_block_group_id, None);
        assert!(!deserialized.is_default);
    }

    #[test]
    fn test_blockgroup_create() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: Sample::DEFAULT_NAME,
                ..Default::default()
            },
        )
        .unwrap();
        let bg1 = create_bg(conn, "test", Sample::DEFAULT_NAME, "hg19");
        assert_eq!(bg1.collection_name, "test");
        assert_eq!(bg1.name, "hg19");
        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample",
                ..Default::default()
            },
        )
        .unwrap();
        let bg2 = create_bg(conn, "test", "sample", "hg19");
        assert_eq!(bg2.collection_name, "test");
        assert_eq!(bg2.name, "hg19");
        assert_eq!(bg2.sample_name, "sample".to_string());
        assert_ne!(&bg1.id, &bg2.id);
    }

    #[test]
    fn test_blockgroup_delete() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample1",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample2",
                ..Default::default()
            },
        )
        .unwrap();
        let bg1 = create_bg(conn, "test", "sample1", "hg19");
        let bg2 = create_bg(conn, "test", "sample2", "hg19");

        BlockGroup::delete(conn, "test", &bg1.sample_name, &bg1.name).unwrap();

        let bgs = BlockGroup::all(conn).expect("should load block groups");
        assert_eq!(bgs.len(), 1);
        assert_eq!(bgs[0], bg2);
    }

    #[test]
    fn test_blockgroup_clone() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: Sample::DEFAULT_NAME,
                ..Default::default()
            },
        )
        .unwrap();
        let bg1 = create_bg(conn, "test", Sample::DEFAULT_NAME, "hg19");
        assert_eq!(bg1.collection_name, "test");
        assert_eq!(bg1.name, "hg19");
        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample",
                ..Default::default()
            },
        )
        .unwrap();
        let bg2 = get_single_bg_id(
            conn,
            "test",
            "sample",
            "hg19",
            vec![Sample::DEFAULT_NAME.to_string()],
        );
        assert_eq!(
            BlockGroupEdge::edges_for_block_group(conn, &bg1.id, None),
            BlockGroupEdge::edges_for_block_group(conn, &bg2, None)
        );
    }

    #[test]
    fn test_blockgroup_copies_immediate_parent_block_groups() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "parent_a",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "parent_b",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();

        let parent_a_bg = create_bg(conn, "test", "parent_a", "chr1");
        let parent_b_bg = create_bg(conn, "test", "parent_b", "chr1");

        let seq_a = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAA")
            .save(conn)
            .unwrap();
        let seq_b = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCC")
            .save(conn)
            .unwrap();
        let node_a =
            Node::create(conn, &seq_a.hash, &HashId::convert_str("merge-parent-a")).unwrap();
        let node_b =
            Node::create(conn, &seq_b.hash, &HashId::convert_str("merge-parent-b")).unwrap();

        let parent_a_edges = [
            Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                node_a,
                0,
                Strand::Forward,
            )
            .unwrap(),
            Edge::create(
                conn,
                node_a,
                4,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap(),
        ];
        let parent_b_edges = [
            Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                node_b,
                0,
                Strand::Forward,
            )
            .unwrap(),
            Edge::create(
                conn,
                node_b,
                4,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap(),
        ];

        BlockGroupEdge::bulk_create(
            conn,
            &parent_a_edges
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id: parent_a_bg.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );
        BlockGroupEdge::bulk_create(
            conn,
            &parent_b_edges
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id: parent_b_bg.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );

        let child_block_groups = BlockGroup::get_or_create_sample_block_groups(
            conn,
            "test",
            "child",
            "chr1",
            vec!["parent_a".to_string(), "parent_b".to_string()],
        )
        .unwrap();
        assert_eq!(child_block_groups.len(), 2);

        let child_by_parent = child_block_groups
            .iter()
            .map(|block_group| (block_group.parent_block_group_id.unwrap(), block_group))
            .collect::<HashMap<_, _>>();

        let child_a = child_by_parent.get(&parent_a_bg.id).unwrap();
        let child_b = child_by_parent.get(&parent_b_bg.id).unwrap();

        let child_a_edges = BlockGroupEdge::select(conn)
            .block_group_id(child_a.id)
            .load()
            .expect("should load the first child's edges");
        let child_b_edges = BlockGroupEdge::select(conn)
            .block_group_id(child_b.id)
            .load()
            .expect("should load the second child's edges");
        assert_eq!(
            child_a_edges
                .iter()
                .map(|edge| edge.edge_id)
                .collect::<HashSet<_>>(),
            parent_a_edges
                .iter()
                .map(|edge| edge.id)
                .collect::<HashSet<_>>()
        );
        assert_eq!(
            child_b_edges
                .iter()
                .map(|edge| edge.edge_id)
                .collect::<HashSet<_>>(),
            parent_b_edges
                .iter()
                .map(|edge| edge.id)
                .collect::<HashSet<_>>()
        );

        assert_eq!(
            BlockGroup::get_all_sequences(conn, test_workspace(), &child_a.id, false).unwrap(),
            HashSet::from_iter(vec!["AAAA".to_string()])
        );
        assert_eq!(
            BlockGroup::get_all_sequences(conn, test_workspace(), &child_b.id, false).unwrap(),
            HashSet::from_iter(vec!["CCCC".to_string()])
        );
        assert_eq!(
            Sample::get_all_sequences(conn, test_workspace(), "test", "child", false, None)
                .unwrap(),
            HashSet::from_iter(vec!["AAAA".to_string(), "CCCC".to_string()])
        );
    }

    #[test]
    fn test_get_or_create_sample_block_groups_creates_root_block_group_if_no_parents() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "root_sample",
                ..Default::default()
            },
        )
        .unwrap();

        let block_groups = BlockGroup::get_or_create_sample_block_groups(
            conn,
            "test",
            "root_sample",
            "chr1",
            vec![],
        )
        .unwrap();

        assert_eq!(block_groups.len(), 1);
        assert_eq!(block_groups[0].collection_name, "test");
        assert_eq!(block_groups[0].sample_name, "root_sample");
        assert_eq!(block_groups[0].name, "chr1");
        assert!(block_groups[0].parent_block_group_id.is_none());
    }

    #[test]
    fn test_get_or_create_sample_block_groups_seeds_from_parents_without_block_groups() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "parent_sample",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "child_sample",
                ..Default::default()
            },
        )
        .unwrap();

        let block_groups = BlockGroup::get_or_create_sample_block_groups(
            conn,
            "test",
            "child_sample",
            "chr1",
            vec!["parent_sample".to_string()],
        )
        .unwrap();

        assert_eq!(block_groups.len(), 1);
        assert_eq!(block_groups[0].collection_name, "test");
        assert_eq!(block_groups[0].sample_name, "child_sample");
        assert_eq!(block_groups[0].name, "chr1");
        assert!(block_groups[0].parent_block_group_id.is_none());
        assert!(BlockGroupEdge::edges_for_block_group(conn, &block_groups[0].id, None).is_empty());
    }

    #[test]
    fn test_get_graph_branched_graph() {
        // Branched graph: {AAA,GGG} → TTT → {CCC,ATC}
        // TTT has 2 incoming edges and 2 outgoing edges.
        // There are explicitly no start/end nodes to ensure we can build graphs purely from coordinates
        let conn = get_connection(None).unwrap();
        Collection::get_or_create(&conn, "test").unwrap();
        crate::sample::Sample::get_or_create(
            &conn,
            crate::sample::NewSample {
                name: "test",
                ..Default::default()
            },
        )
        .unwrap();
        let bg = BlockGroup::create(
            &conn,
            crate::block_group::NewBlockGroup {
                collection_name: "test",
                sample_name: "test",
                name: "branched",
                ..Default::default()
            },
        )
        .unwrap();

        let seq_aaa = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAA")
            .save(&conn)
            .unwrap();
        let seq_ggg = Sequence::new()
            .sequence_type("DNA")
            .sequence("GGG")
            .save(&conn)
            .unwrap();
        let seq_ttt = Sequence::new()
            .sequence_type("DNA")
            .sequence("TTT")
            .save(&conn)
            .unwrap();
        let seq_ccc = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCC")
            .save(&conn)
            .unwrap();
        let seq_atc = Sequence::new()
            .sequence_type("DNA")
            .sequence("ATC")
            .save(&conn)
            .unwrap();

        let n_aaa = Node::create(&conn, &seq_aaa.hash, &HashId::convert_str("node-aaa")).unwrap();
        let n_ggg = Node::create(&conn, &seq_ggg.hash, &HashId::convert_str("node-ggg")).unwrap();
        let n_ttt = Node::create(&conn, &seq_ttt.hash, &HashId::convert_str("node-ttt")).unwrap();
        let n_ccc = Node::create(&conn, &seq_ccc.hash, &HashId::convert_str("node-ccc")).unwrap();
        let n_atc = Node::create(&conn, &seq_atc.hash, &HashId::convert_str("node-atc")).unwrap();

        // Edges: AAA→TTT, GGG→TTT, TTT→CCC, TTT→ATC
        let e_aaa_ttt =
            Edge::create(&conn, n_aaa, 3, Strand::Forward, n_ttt, 0, Strand::Forward).unwrap();
        let e_ggg_ttt =
            Edge::create(&conn, n_ggg, 3, Strand::Forward, n_ttt, 0, Strand::Forward).unwrap();
        let e_ttt_ccc =
            Edge::create(&conn, n_ttt, 3, Strand::Forward, n_ccc, 0, Strand::Forward).unwrap();
        let e_ttt_atc =
            Edge::create(&conn, n_ttt, 3, Strand::Forward, n_atc, 0, Strand::Forward).unwrap();

        let expected_edges = [
            (
                GraphNode {
                    node_id: n_aaa,
                    sequence_start: 3,
                    sequence_end: 3,
                },
                GraphNode {
                    node_id: n_ttt,
                    sequence_start: 0,
                    sequence_end: 3,
                },
                e_aaa_ttt.id,
            ),
            (
                GraphNode {
                    node_id: n_ggg,
                    sequence_start: 3,
                    sequence_end: 3,
                },
                GraphNode {
                    node_id: n_ttt,
                    sequence_start: 0,
                    sequence_end: 3,
                },
                e_ggg_ttt.id,
            ),
            (
                GraphNode {
                    node_id: n_ttt,
                    sequence_start: 0,
                    sequence_end: 3,
                },
                GraphNode {
                    node_id: n_ccc,
                    sequence_start: 0,
                    sequence_end: 0,
                },
                e_ttt_ccc.id,
            ),
            (
                GraphNode {
                    node_id: n_ttt,
                    sequence_start: 0,
                    sequence_end: 3,
                },
                GraphNode {
                    node_id: n_atc,
                    sequence_start: 0,
                    sequence_end: 0,
                },
                e_ttt_atc.id,
            ),
        ];

        let block_group_edges = [
            e_aaa_ttt.clone(),
            e_ggg_ttt.clone(),
            e_ttt_ccc.clone(),
            e_ttt_atc.clone(),
        ]
        .iter()
        .map(|edge_id| BlockGroupEdgeData {
            block_group_id: bg.id,
            edge_id: edge_id.id,
            chromosome_index: 0,
            phased: 0,
        })
        .collect::<Vec<_>>();

        BlockGroupEdge::bulk_create(&conn, &block_group_edges);
        let graph = BlockGroup::get_graph(&conn, test_workspace(), &bg.id, None).unwrap();

        // 5 non-terminal nodes: AAA, GGG, TTT, CCC, ATC
        // 2 terminal blocks: START, END
        // Total: 7
        assert_eq!(
            graph.nodes().len(),
            7,
            "expected 7 blocks (5 nodes + 2 terminals), got {}",
            graph.nodes().len()
        );

        assert_eq!(
            graph.all_edges().count(),
            expected_edges.len(),
            "expected exactly the 4 branch edges"
        );
        for (source, target, edge_id) in expected_edges {
            let weights = graph
                .edge_weight(source, target)
                .unwrap_or_else(|| panic!("missing graph edge {source:?} -> {target:?}"));
            assert_eq!(
                weights.len(),
                1,
                "expected a single edge weight for {source:?} -> {target:?}"
            );
            assert_eq!(weights[0].edge_id, edge_id);
        }
    }

    #[test]
    fn test_blockgroup_merge_from_multiple_parents_preserves_paths_and_accessions() {
        let conn = &get_connection(None).unwrap();
        Collection::create(conn, "test").unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "parent_a",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "parent_b",
                ..Default::default()
            },
        )
        .unwrap();
        Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();

        let parent_a_bg = create_bg(conn, "test", "parent_a", "chr1");
        let parent_b_bg = create_bg(conn, "test", "parent_b", "chr1");

        let seq_a = Sequence::new()
            .sequence_type("DNA")
            .sequence("AAAA")
            .save(conn)
            .unwrap();
        let seq_b = Sequence::new()
            .sequence_type("DNA")
            .sequence("CCCC")
            .save(conn)
            .unwrap();
        let node_a =
            Node::create(conn, &seq_a.hash, &HashId::convert_str("metadata-parent-a")).unwrap();
        let node_b =
            Node::create(conn, &seq_b.hash, &HashId::convert_str("metadata-parent-b")).unwrap();

        let parent_a_edges = [
            Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                node_a,
                0,
                Strand::Forward,
            )
            .unwrap(),
            Edge::create(
                conn,
                node_a,
                4,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap(),
        ];
        let parent_b_edges = [
            Edge::create(
                conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                node_b,
                0,
                Strand::Forward,
            )
            .unwrap(),
            Edge::create(
                conn,
                node_b,
                4,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap(),
        ];

        BlockGroupEdge::bulk_create(
            conn,
            &parent_a_edges
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id: parent_a_bg.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );
        BlockGroupEdge::bulk_create(
            conn,
            &parent_b_edges
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id: parent_b_bg.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );

        let parent_a_path = Path::create(
            conn,
            "chr1",
            &parent_a_bg.id,
            &parent_a_edges
                .iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let parent_b_path = Path::create(
            conn,
            "chr1",
            &parent_b_bg.id,
            &parent_b_edges
                .iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let parent_b_alt_path = Path::create(
            conn,
            "chr1-alt",
            &parent_b_bg.id,
            &parent_b_edges
                .iter()
                .map(|edge| edge.id)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let parent_a_path_len = parent_a_path.length(conn, None).unwrap();
        let parent_b_path_len = parent_b_path.length(conn, None).unwrap();
        let parent_b_alt_path_len = parent_b_alt_path.length(conn, None).unwrap();
        BlockGroup::add_accession(conn, &parent_a_path, "parent-a-acc", 0, parent_a_path_len)
            .unwrap();
        BlockGroup::add_accession(conn, &parent_b_path, "parent-b-acc", 0, parent_b_path_len)
            .unwrap();
        BlockGroup::add_accession(
            conn,
            &parent_b_alt_path,
            "parent-b-alt-acc",
            0,
            parent_b_alt_path_len,
        )
        .unwrap();

        let child_block_groups = BlockGroup::get_or_create_sample_block_groups(
            conn,
            "test",
            "child",
            "chr1",
            vec!["parent_a".to_string(), "parent_b".to_string()],
        )
        .unwrap();
        let child_by_parent = child_block_groups
            .iter()
            .map(|block_group| (block_group.parent_block_group_id.unwrap(), block_group))
            .collect::<HashMap<_, _>>();
        let child_a = child_by_parent.get(&parent_a_bg.id).unwrap();
        let child_b = child_by_parent.get(&parent_b_bg.id).unwrap();

        let child_a_paths = Path::select(conn)
            .block_group_id(child_a.id)
            .order_by(crate::path::PathSelect::Name, Direction::Asc)
            .load()
            .expect("should load the first child's paths");
        assert_eq!(
            child_a_paths
                .iter()
                .map(|path| path.name.as_str())
                .collect::<Vec<_>>(),
            vec!["chr1"]
        );

        let child_b_paths = Path::select(conn)
            .block_group_id(child_b.id)
            .order_by(crate::path::PathSelect::Name, Direction::Asc)
            .load()
            .expect("should load the second child's paths");
        assert_eq!(
            child_b_paths
                .iter()
                .map(|path| path.name.as_str())
                .collect::<Vec<_>>(),
            vec!["chr1", "chr1-alt"]
        );

        let child_a_accessions = Accession::select(conn)
            .block_group_id(child_a.id)
            .order_by(crate::accession::AccessionSelect::Name, Direction::Asc)
            .load()
            .expect("should load the first child's accessions");
        assert_eq!(
            child_a_accessions
                .iter()
                .map(|accession| accession.name.as_str())
                .collect::<Vec<_>>(),
            Vec::<&str>::new()
        );

        let child_b_accessions = Accession::select(conn)
            .block_group_id(child_b.id)
            .order_by(crate::accession::AccessionSelect::Name, Direction::Asc)
            .load()
            .expect("should load the second child's accessions");
        assert_eq!(
            child_b_accessions
                .iter()
                .map(|accession| accession.name.as_str())
                .collect::<Vec<_>>(),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn test_blockgroup_clone_preserves_path_creation_order() {
        let conn = &get_connection(None).unwrap();
        let (source_block_group_id, original_path) = setup_block_group(conn);
        let edge_ids = Path::edge_ids_for_path(conn, &original_path.id, None);
        Path::create(conn, "z-added-first", &source_block_group_id, &edge_ids)
            .expect("should create the first additional source path");
        Path::create(conn, "a-added-last", &source_block_group_id, &edge_ids)
            .expect("should create the last additional source path");
        let source_path_names = Path::select(conn)
            .block_group_id(source_block_group_id)
            .order_by(crate::path::PathSelect::CreatedOn, Direction::Asc)
            .order_by(crate::path::PathSelect::Id, Direction::Asc)
            .load()
            .expect("should load source paths in creation order")
            .into_iter()
            .map(|path| path.name)
            .collect::<Vec<_>>();

        Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .expect("should create the child sample");
        let child_block_group_id =
            get_single_bg_id(conn, "test", "child", "chr1", vec!["test".to_string()]);

        let child_path_names = Path::select(conn)
            .block_group_id(child_block_group_id)
            .order_by(crate::path::PathSelect::CreatedOn, Direction::Asc)
            .order_by(crate::path::PathSelect::Id, Direction::Asc)
            .load()
            .expect("should load child paths in creation order")
            .into_iter()
            .map(|path| path.name)
            .collect::<Vec<_>>();

        assert_eq!(child_path_names, source_path_names);
    }

    #[test]
    fn test_blockgroup_clone_does_not_copy_accessions() {
        let conn = &get_connection(None).unwrap();
        let (_bg_1, path) = setup_block_group(conn);
        let acc_1 = BlockGroup::add_accession(conn, &path, "test", 3, 7).unwrap();
        assert_eq!(
            Accession::select(conn)
                .name("test")
                .load()
                .expect("should load the named accession"),
            vec![Accession {
                id: acc_1.id,
                name: "test".to_string(),
                block_group_id: path.block_group_id,
                parent_accession_id: None,
                cached_interval_tree: None,
                history_ref: None,
            }]
        );

        Sample::get_or_create(
            conn,
            NewSample {
                name: "sample2",
                ..Default::default()
            },
        )
        .unwrap();
        let _bg2 = get_single_bg_id(conn, "test", "sample2", "chr1", vec!["test".to_string()]);
        assert_eq!(
            Accession::select(conn)
                .name("test")
                .load()
                .expect("should load the named accession")
                .len(),
            1
        );
    }

    #[test]
    fn test_accession_end_coordinate_is_not_included() {
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, path) = setup_block_group(conn);

        let accession = BlockGroup::add_accession(conn, &path, "test", 3, 10).unwrap();
        let nodes = Accession::get_nodes_by_id(conn, &accession.id, None);

        assert_eq!(accession.length(conn).unwrap(), 7);
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].node_id, HashId::convert_str("test-a-node"));
        assert_eq!(nodes[0].sequence_start, 3);
        assert_eq!(nodes[0].sequence_end, 10);
    }

    #[test]
    fn insert_accession_change_get_all() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let accession = BlockGroup::add_accession(&conn, &path, "test-accession", 10, 30).unwrap();
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id = Node::create(
            &conn,
            &insert_sequence.hash,
            &HashId::convert_str("acc-insert-node"),
        )
        .unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 5,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_accession(&conn, &accession, 5, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };

        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTNNNNCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn insert_annotation_change_get_all() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let accession = BlockGroup::add_accession(&conn, &path, "test-accession", 10, 30).unwrap();
        let annotation =
            ModelAnnotation::get_or_create(&conn, "gene-1", "track-1", &accession.id, None)
                .unwrap();
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id = Node::create(
            &conn,
            &deletion_sequence.hash,
            &HashId::convert_str("annotation-delete-node"),
        )
        .unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 5,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_annotation(&conn, &annotation, 5, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };

        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn insert_and_deletion_get_all() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 7, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );

        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("2")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 19,
            path_end: 31,
            strand: Strand::Forward,
        };

        let region = ResolvedGenRegion::from_path(&conn, &path, 19, 31).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn simple_insert_get_all() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 7, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_on_block_boundary_middle() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 15,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 15, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTNNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_within_block() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 12,
            path_end: 17,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 12, 17).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTNNNNTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_on_block_boundary_start() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 10,
            path_end: 10,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 10, 10).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAANNNNTTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_on_block_boundary_end() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 9,
            path_end: 9,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 9, 9).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAANNNNATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_across_entire_block_boundary() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 10,
            path_end: 20,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 10, 20).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAANNNNCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_across_two_blocks() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 15,
            path_end: 25,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 15, 25).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTNNNNCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_spanning_blocks() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 5,
            path_end: 35,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 5, 35).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAANNNNGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn simple_deletion() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 19,
            path_end: 31,
            strand: Strand::Forward,
        };

        let region = ResolvedGenRegion::from_path(&conn, &path, 19, 31).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };

        // take out an entire block
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn doesnt_apply_same_insert_twice() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 7, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    fn insert_at_beginning_of_path() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 0,
            path_end: 0,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 0, 0).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "NNNNAAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn homozygous_insert_at_beginning_of_path() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 0,
            path_end: 0,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 0, 0).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 0,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "NNNNAAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn insert_at_end_of_path() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);

        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 40,
            path_end: 40,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 40, 40).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGGNNNN".to_string(),
            ])
        );
    }

    #[test]
    fn insert_at_one_bp_into_block() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 10,
            path_end: 11,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 10, 11).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAANNNNTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn insert_at_one_bp_from_end_of_block() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(&conn)
            .unwrap();
        let insert_node_id =
            Node::create(&conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 19,
            path_end: 20,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 19, 20).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTNNNNCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn delete_at_beginning_of_path() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 0,
            path_end: 1,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 0, 1).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn delete_at_end_of_path() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 35,
            path_end: 40,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 35, 40).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn error_on_out_of_bounds_change() {
        let conn = get_connection(None).unwrap();
        let (_block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 350,
            path_end: 400,
            strand: Strand::Forward,
        };
        let after_end_region = ResolvedGenRegion::from_path(&conn, &path, 350, 400).unwrap();
        let after_end_change = BlockGroupChange {
            region: after_end_region,
            path_accession: None,
            block: deletion.clone(),
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        let before_start_region = ResolvedGenRegion::from_path(&conn, &path, -300, 400).unwrap();
        let before_start_change = BlockGroupChange {
            region: before_start_region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        let res = BlockGroup::insert_change(&conn, test_workspace(), &after_end_change);
        assert!(matches!(res, Err(BlockGroupError::ChangeOutOfBounds(_))));
        let res = BlockGroup::insert_change(&conn, test_workspace(), &before_start_change);
        assert!(matches!(res, Err(BlockGroupError::ChangeOutOfBounds(_))));
    }

    #[test]
    fn deletion_starting_at_block_boundary() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 10,
            path_end: 12,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 10, 12).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn deletion_ending_at_block_boundary() {
        let conn = get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(&conn);
        let deletion_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("")
            .save(&conn)
            .unwrap();
        let deletion_node_id =
            Node::create(&conn, &deletion_sequence.hash, &HashId::convert_str("1")).unwrap();
        let deletion = PathBlock {
            node_id: deletion_node_id,
            block_sequence: deletion_sequence.get_sequence(None, None).unwrap(),
            sequence_start: 0,
            sequence_end: 0,
            path_start: 18,
            path_end: 20,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(&conn, &path, 18, 20).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: deletion,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(&conn, test_workspace(), &change).unwrap();

        let all_sequences =
            BlockGroup::get_all_sequences(&conn, test_workspace(), &block_group_id, false).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );
    }

    #[test]
    fn test_blockgroup_interval_tree() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, _path) = setup_block_group(conn);
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();
        let new_bg_id = get_single_bg_id(conn, "test", "child", "chr1", vec!["test".to_string()]);
        let _new_path = Path::select(conn)
            .block_group_id(new_bg_id)
            .load()
            .expect("should load the child path");
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id = Node::create(
            conn,
            &insert_sequence.hash,
            &HashId::convert_str("insert-node"),
        )
        .unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let bg = BlockGroup::get_by_id(conn, &new_bg_id, None).unwrap();
        let region = ResolvedGenRegion {
            block_group: bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 7,
            end: 15,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();

        let tree =
            BlockGroup::intervaltree_for(conn, test_workspace(), &block_group_id, false).unwrap();
        let tree2 =
            BlockGroup::intervaltree_for(conn, test_workspace(), &block_group_id, true).unwrap();
        interval_tree_verify(
            &tree,
            3,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-a-node"),
                start: 0,
                end: 10,
                sequence_start: 0,
                sequence_end: 10,
                strand: Strand::Forward,
            }],
        );
        interval_tree_verify(
            &tree2,
            3,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-a-node"),
                start: 0,
                end: 10,
                sequence_start: 0,
                sequence_end: 10,
                strand: Strand::Forward,
            }],
        );
        interval_tree_verify(
            &tree,
            35,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-g-node"),
                start: 30,
                end: 40,
                sequence_start: 0,
                sequence_end: 10,
                strand: Strand::Forward,
            }],
        );
        interval_tree_verify(
            &tree2,
            35,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-g-node"),
                start: 30,
                end: 40,
                sequence_start: 0,
                sequence_end: 10,
                strand: Strand::Forward,
            }],
        );

        // This blockgroup has a change from positions 7-15 of 4 base pairs -- so any changes after this will be ambiguous
        let tree = BlockGroup::intervaltree_for(conn, test_workspace(), &new_bg_id, false).unwrap();
        let tree2 = BlockGroup::intervaltree_for(conn, test_workspace(), &new_bg_id, true).unwrap();
        interval_tree_verify(
            &tree,
            3,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-a-node"),
                start: 0,
                end: 7,
                sequence_start: 0,
                sequence_end: 7,
                strand: Strand::Forward,
            }],
        );
        interval_tree_verify(
            &tree2,
            3,
            &[NodeIntervalBlock {
                node_id: HashId::convert_str("test-a-node"),
                start: 0,
                end: 7,
                sequence_start: 0,
                sequence_end: 7,
                strand: Strand::Forward,
            }],
        );
        interval_tree_verify(
            &tree,
            30,
            &[
                NodeIntervalBlock {
                    node_id: HashId::convert_str("test-g-node"),
                    start: 26,
                    end: 36,
                    sequence_start: 0,
                    sequence_end: 10,
                    strand: Strand::Forward,
                },
                NodeIntervalBlock {
                    node_id: HashId::convert_str("test-g-node"),
                    start: 30,
                    end: 40,
                    sequence_start: 0,
                    sequence_end: 10,
                    strand: Strand::Forward,
                },
            ],
        );
        interval_tree_verify(&tree2, 30, &[]);
        // TODO: This case should return [] because there are 2 distinct nodes at this position and thus it is ambiguous.
        // currently, the caller needs to filter these out.
        interval_tree_verify(
            &tree2,
            9,
            &[
                NodeIntervalBlock {
                    node_id: HashId::convert_str("insert-node"),
                    start: 7,
                    end: 11,
                    sequence_start: 0,
                    sequence_end: 4,
                    strand: Strand::Forward,
                },
                NodeIntervalBlock {
                    node_id: HashId::convert_str("test-a-node"),
                    start: 7,
                    end: 10,
                    sequence_start: 7,
                    sequence_end: 10,
                    strand: Strand::Forward,
                },
            ],
        );
    }

    #[test]
    fn test_changes_against_derivative_blockgroups() {
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, _path) = setup_block_group(conn);
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();
        let new_bg_id = get_single_bg_id(conn, "test", "child", "chr1", vec!["test".to_string()]);
        let new_path = Path::select(conn)
            .block_group_id(new_bg_id)
            .load()
            .expect("should load the child path");
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id =
            Node::create(conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(conn, &new_path[0], 7, 15).unwrap();
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: None,
        };

        // note we are making our change against the new blockgroup, and not the parent blockgroup
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &new_bg_id, true).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec!["AAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),])
        );

        // Now, we make a change against another descendant
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "grandchild",
                ..Default::default()
            },
        )
        .unwrap();
        let gc_bg_id = get_single_bg_id(
            conn,
            "test",
            "grandchild",
            "chr1",
            vec!["child".to_string()],
        );
        let _new_path = Path::select(conn)
            .block_group_id(gc_bg_id)
            .load()
            .expect("should load the grandchild path");

        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 15,
            strand: Strand::Forward,
        };
        let gc_bg = BlockGroup::get_by_id(conn, &gc_bg_id, None).unwrap();
        let gc_region = ResolvedGenRegion {
            block_group: gc_bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 7,
            end: 15,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region: gc_region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: None,
        };
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &gc_bg_id, true).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec!["AAAAAAANNNNTCCCCCCCCCCGGGGGGGGGG".to_string(),])
        );
    }

    #[test]
    fn test_changes_against_derivative_diploid_blockgroups() {
        // This test ensures that if we have heterozygous changes that do not introduce frameshifts,
        // we can modify regions downstream of them.
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, _path) = setup_block_group(conn);
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();
        let new_bg_id = get_single_bg_id(conn, "test", "child", "chr1", vec!["test".to_string()]);
        let _new_path = Path::select(conn)
            .block_group_id(new_bg_id)
            .load()
            .expect("should load the child path");
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id =
            Node::create(conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 11,
            strand: Strand::Forward,
        };
        let bg = BlockGroup::get_by_id(conn, &new_bg_id, None).unwrap();
        let region = ResolvedGenRegion {
            block_group: bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 7,
            end: 11,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &new_bg_id, true).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAANNNNTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );

        // Now, we make a change against another descendant
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "grandchild",
                ..Default::default()
            },
        )
        .unwrap();
        let gc_bg_id = get_single_bg_id(
            conn,
            "test",
            "grandchild",
            "chr1",
            vec!["child".to_string()],
        );
        let _new_path = Path::select(conn)
            .block_group_id(gc_bg_id)
            .load()
            .expect("should load the grandchild path");

        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id = Node::create(
            conn,
            &insert_sequence.hash,
            &HashId::convert_str("new-hash"),
        )
        .unwrap();

        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 20,
            path_end: 24,
            strand: Strand::Forward,
        };
        let gc_bg = BlockGroup::get_by_id(conn, &gc_bg_id, None).unwrap();
        let gc_region = ResolvedGenRegion {
            block_group: gc_bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 20,
            end: 24,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region: gc_region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &gc_bg_id, true).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAANNNNTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTNNNNCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAANNNNTTTTTTTTTNNNNCCCCCCGGGGGGGGGG".to_string()
            ])
        );
    }

    #[test]
    #[should_panic]
    fn test_prohibits_out_of_frame_changes_against_derivative_diploid_blockgroups() {
        // This test ensures that we do not allow ambiguous changes by coordinates
        let conn = &get_connection(None).unwrap();
        let (_block_group_id, _path) = setup_block_group(conn);
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "child",
                ..Default::default()
            },
        )
        .unwrap();
        let new_bg_id = get_single_bg_id(conn, "test", "child", "chr1", vec!["test".to_string()]);
        let _new_path = Path::select(conn)
            .block_group_id(new_bg_id)
            .load()
            .expect("should load the child path");
        // This is a heterozygous replacement of 5 bases with 4 bases, so positions
        // downstream of this are not addressable.
        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id =
            Node::create(conn, &insert_sequence.hash, &HashId::convert_str("1")).unwrap();
        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 7,
            path_end: 12,
            strand: Strand::Forward,
        };
        let bg = BlockGroup::get_by_id(conn, &new_bg_id, None).unwrap();
        let region = ResolvedGenRegion {
            block_group: bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 7,
            end: 12,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };

        // note we are making our change against the new blockgroup, and not the parent blockgroup
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let all_sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &new_bg_id, true).unwrap();
        assert_eq!(
            all_sequences,
            HashSet::from_iter(vec![
                "AAAAAAANNNNTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
            ])
        );

        // Now, we make a change against another descendant and get an error
        let _new_sample = Sample::get_or_create(
            conn,
            NewSample {
                name: "grandchild",
                ..Default::default()
            },
        )
        .unwrap();
        let gc_bg_id = get_single_bg_id(
            conn,
            "test",
            "grandchild",
            "chr1",
            vec!["child".to_string()],
        );
        let _new_path = Path::select(conn)
            .block_group_id(gc_bg_id)
            .load()
            .expect("should load the grandchild path");

        let insert_sequence = Sequence::new()
            .sequence_type("DNA")
            .sequence("NNNN")
            .save(conn)
            .unwrap();
        let insert_node_id =
            Node::create(conn, &insert_sequence.hash, &HashId::pad_str("new-hash")).unwrap();

        let insert = PathBlock {
            node_id: insert_node_id,
            block_sequence: insert_sequence.get_sequence(0, 4).unwrap(),
            sequence_start: 0,
            sequence_end: 4,
            path_start: 20,
            path_end: 24,
            strand: Strand::Forward,
        };
        let gc_bg = BlockGroup::get_by_id(conn, &gc_bg_id, None).unwrap();
        let gc_region = ResolvedGenRegion {
            block_group: gc_bg,
            path: None,
            accession: None,
            annotation: None,
            kind: ResolvedRegionKind::BlockGroup,
            anchor_start: 0,
            anchor_end: 0,
            feature_length: 0,
            start: 20,
            end: 24,
            start_anchors: None,
            end_anchors: None,
            remove_ambiguous_positions: true,
        };
        let change = BlockGroupChange {
            region: gc_region,
            path_accession: None,
            block: insert,
            chromosome_index: 1,
            phased: 0,
            preserve_chromosome_index: Some(0),
        };
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
    }

    mod test_derive_subgraph {

        use super::*;
        use crate::{
            node::Node,
            sequence::Sequence,
            test_helpers::{get_connection, setup_block_group},
        };

        #[test]
        fn test_derive_subgraph_prefix_and_suffix_skip_terminal_self_loops() {
            let conn = &get_connection(None).expect("should open test database");
            let (source_id, path) = setup_block_group(conn);
            let intervals = path.intervaltree(conn).expect("should index the path");
            // Cut halfway through the second node, at path coordinate 15.
            let cut = intervals
                .query_point(15)
                .next()
                .expect("should find the cut")
                .value;
            let terminal = |node_id| NodeIntervalBlock {
                node_id,
                start: 0,
                end: 0,
                sequence_start: 0,
                sequence_end: 0,
                strand: Strand::Forward,
            };
            let start = terminal(PATH_START_NODE_ID);
            let end = terminal(PATH_END_NODE_ID);

            for (name, left, right, expected) in [
                ("prefix", (&start, 0), (&cut, 5), "AAAAAAAAAATTTTT"),
                ("suffix", (&cut, 5), (&end, 0), "TTTTTCCCCCCCCCCGGGGGGGGGG"),
            ] {
                let child = create_bg(conn, "test", "test", name);
                BlockGroup::derive_subgraph(
                    conn,
                    test_workspace(),
                    &source_id,
                    SubgraphBoundary {
                        block: left.0,
                        sequence_coordinate: left.1,
                    },
                    SubgraphBoundary {
                        block: right.0,
                        sequence_coordinate: right.1,
                    },
                    &child.id,
                    true,
                )
                .expect("should derive a partial graph");

                let edges = BlockGroupEdge::edges_for_block_group(conn, &child.id, None);
                assert!(
                    edges
                        .iter()
                        .all(|edge| edge.edge.source_node_id != edge.edge.target_node_id),
                    "{name} should have no self-loops"
                );
                let sequences =
                    BlockGroup::get_all_sequences(conn, test_workspace(), &child.id, false)
                        .expect("should traverse the derived graph");
                assert_eq!(sequences, HashSet::from([expected.to_owned()]), "{name}");
            }
        }

        #[test]
        fn test_derive_subgraph_one_insertion() {
            /*
            AAAAAAAAAA -> TTTTTTTTTT -> CCCCCCCCCC -> GGGGGGGGGG
                              \-> AAAAAAAA ->/
            Subgraph range:  |-----------------|
            Sequences of the subgraph are TAAAAAAAAC, TTTTTCCCCC
             */
            let conn = &get_connection(None).unwrap();
            let (block_group1_id, original_path) = setup_block_group(conn);

            let intervaltree = original_path.intervaltree(conn).unwrap();
            let insert_start_node_id = intervaltree.query_point(16).next().unwrap().value.node_id;
            let insert_end_node_id = intervaltree.query_point(24).next().unwrap().value.node_id;

            let insert_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("AAAAAAAA")
                .save(conn)
                .unwrap();
            let insert_node_id = Node::create(
                conn,
                &insert_sequence.hash,
                &HashId(calculate_hash(&format!(
                    "test-insert-a-node.{}",
                    insert_sequence.hash
                ))),
            )
            .unwrap();
            let edge_into_insert = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let edge_out_of_insert = Edge::create(
                conn,
                insert_node_id,
                8,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_start_node_id,
                6,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                insert_end_node_id,
                4,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();

            let edge_ids = [
                &edge_into_insert.id,
                &edge_out_of_insert.id,
                &ref_heal_1.id,
                &ref_heal_2.id,
            ];
            let block_group_edges = edge_ids
                .iter()
                .enumerate()
                .map(|(i, edge_id)| BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: *(*edge_id),
                    chromosome_index: if i < 2 { 1 } else { 0 },
                    phased: 0,
                })
                .collect::<Vec<BlockGroupEdgeData>>();
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let insert_path = original_path
                .new_path_with(conn, 16, 24, &edge_into_insert, &edge_out_of_insert)
                .unwrap();
            assert_eq!(
                insert_path.sequence(conn, test_workspace(), None).unwrap(),
                "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG"
            );

            let all_sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group1_id, false)
                    .unwrap();
            assert_eq!(
                all_sequences,
                HashSet::from_iter(vec![
                    "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG".to_string(),
                ])
            );

            let mut blocks = intervaltree
                .query(Range { start: 15, end: 25 })
                .map(|x| x.value)
                .collect::<Vec<_>>();
            blocks.sort_by_key(|a| a.start);
            let start_block = blocks[0];
            let start_node_coordinate = 15 - start_block.start + start_block.sequence_start;
            let end_block = blocks[blocks.len() - 1];
            let end_node_coordinate = 25 - end_block.start + end_block.sequence_start;

            let block_group2 = create_bg(conn, "test", "test", "chr1.1");
            let node_count_before = Node::select(conn)
                .load()
                .expect("should load nodes before deriving the subgraph")
                .len();
            BlockGroup::derive_subgraph(
                conn,
                test_workspace(),
                &block_group1_id,
                SubgraphBoundary {
                    block: &start_block,
                    sequence_coordinate: start_node_coordinate,
                },
                SubgraphBoundary {
                    block: &end_block,
                    sequence_coordinate: end_node_coordinate,
                },
                &block_group2.id,
                true,
            )
            .unwrap();
            let node_count_after = Node::select(conn)
                .load()
                .expect("should load nodes after deriving the subgraph")
                .len();
            assert_eq!(node_count_after, node_count_before);
            let all_sequences2 =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group2.id, false)
                    .unwrap();
            assert_eq!(
                all_sequences2,
                HashSet::from_iter(vec!["TTTTTCCCCC".to_string(), "TAAAAAAAAC".to_string(),])
            );
        }

        #[test]
        fn test_derive_subgraph_two_independent_insertions() {
            /*
            AAAAAAAAAA -> TTTTTTTTTT -> CCCCCCCCCC -----> GGGGGGGGGG
                                  \-> AAAAAAAA ->/  \->TTTTTTTT -/
            Subgraph range:     |----------------------------------|
             */
            let conn = &get_connection(None).unwrap();
            let (block_group1_id, original_path) = setup_block_group(conn);

            let intervaltree = original_path.intervaltree(conn).unwrap();
            let insert_start_node_id = intervaltree.query_point(16).next().unwrap().value.node_id;
            let insert_end_node_id = intervaltree.query_point(24).next().unwrap().value.node_id;

            let insert_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("AAAAAAAA")
                .save(conn)
                .unwrap();
            let insert_node_id = Node::create(
                conn,
                &insert_sequence.hash,
                &HashId(calculate_hash(&format!(
                    "test-insert-a-node.{}",
                    insert_sequence.hash
                ))),
            )
            .unwrap();
            let edge_into_insert = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let edge_out_of_insert = Edge::create(
                conn,
                insert_node_id,
                8,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_start_node_id,
                6,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                insert_end_node_id,
                4,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();

            let edge_ids = [
                &edge_into_insert.id,
                &edge_out_of_insert.id,
                &ref_heal_1.id,
                &ref_heal_2.id,
            ];
            let block_group_edges = edge_ids
                .iter()
                .enumerate()
                .map(|(i, edge_id)| BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: *(*edge_id),
                    chromosome_index: if i < 2 { 1 } else { 0 },
                    phased: 0,
                })
                .collect::<Vec<BlockGroupEdgeData>>();
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let insert_path = original_path
                .new_path_with(conn, 16, 24, &edge_into_insert, &edge_out_of_insert)
                .unwrap();
            assert_eq!(
                insert_path.sequence(conn, test_workspace(), None).unwrap(),
                "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG"
            );

            let insert2_start_node_id = intervaltree.query_point(28).next().unwrap().value.node_id;
            let insert2_end_node_id = intervaltree.query_point(32).next().unwrap().value.node_id;

            let insert2_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("TTTTTTTT")
                .save(conn)
                .unwrap();
            let insert2_node_id = Node::create(
                conn,
                &insert2_sequence.hash,
                &HashId(calculate_hash(&format!(
                    "test-insert-t-node.{}",
                    insert2_sequence.hash
                ))),
            )
            .unwrap();
            let edge_into_insert2 = Edge::create(
                conn,
                insert2_start_node_id,
                6,
                Strand::Forward,
                insert2_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let edge_out_of_insert2 = Edge::create(
                conn,
                insert2_node_id,
                8,
                Strand::Forward,
                insert2_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert2_start_node_id,
                6,
                Strand::Forward,
                insert2_start_node_id,
                6,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                insert2_end_node_id,
                4,
                Strand::Forward,
                insert2_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();

            let edge_ids = [
                &edge_into_insert2.id,
                &edge_out_of_insert2.id,
                &ref_heal_1.id,
                &ref_heal_2.id,
            ];
            let block_group_edges = edge_ids
                .iter()
                .enumerate()
                .map(|(i, edge_id)| BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: *(*edge_id),
                    chromosome_index: if i < 2 { 1 } else { 0 },
                    phased: 0,
                })
                .collect::<Vec<BlockGroupEdgeData>>();
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let insert2_path = insert_path
                .new_path_with(conn, 28, 32, &edge_into_insert2, &edge_out_of_insert2)
                .unwrap();
            assert_eq!(
                insert2_path.sequence(conn, test_workspace(), None).unwrap(),
                "AAAAAAAAAATTTTTTAAAAAAAACCTTTTTTTTGGGGGG"
            );

            let all_sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group1_id, false)
                    .unwrap();
            assert_eq!(
                all_sequences,
                HashSet::from_iter(vec![
                    "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTTTTTCCCCCCTTTTTTTTGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAACCTTTTTTTTGGGGGG".to_string(),
                ])
            );

            let mut blocks = intervaltree
                .query(Range { start: 15, end: 36 })
                .map(|x| x.value)
                .collect::<Vec<_>>();
            blocks.sort_by_key(|a| a.start);
            let start_block = blocks[0];
            let start_node_coordinate = 15 - start_block.start + start_block.sequence_start;
            let end_block = blocks[blocks.len() - 1];
            let end_node_coordinate = 36 - end_block.start + end_block.sequence_start;

            let block_group2 = create_bg(conn, "test", "test", "chr1.1");
            BlockGroup::derive_subgraph(
                conn,
                test_workspace(),
                &block_group1_id,
                SubgraphBoundary {
                    block: &start_block,
                    sequence_coordinate: start_node_coordinate,
                },
                SubgraphBoundary {
                    block: &end_block,
                    sequence_coordinate: end_node_coordinate,
                },
                &block_group2.id,
                true,
            )
            .unwrap();
            let all_sequences2 =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group2.id, false)
                    .unwrap();
            assert_eq!(
                all_sequences2,
                HashSet::from_iter(vec![
                    "TTTTTCCCCCCCCCCGGGGGG".to_string(),
                    "TAAAAAAAACCCCCCGGGGGG".to_string(),
                    "TTTTTCCCCCCTTTTTTTTGG".to_string(),
                    "TAAAAAAAACCTTTTTTTTGG".to_string(),
                ])
            );
        }

        #[test]
        fn test_derive_subgraph_two_independent_insertions_and_one_deletion() {
            /*
                       /--------------------------------------------\  (<-- Deletion edge)
            AAAAAAAAAA -> TTTTTTTTTT -> CCCCCCCCCC -----> GGGGGGGGGG
                                  \-> AAAAAAAA ->/  \->TTTTTTTT -/
            Subgraph range: |----------------------------------|

            Confirms that deletion edge is ignored and not added to subgraph
             */
            let conn = &get_connection(None).unwrap();
            let (block_group1_id, original_path) = setup_block_group(conn);

            let intervaltree = original_path.intervaltree(conn).unwrap();
            let insert_start_node_id = intervaltree.query_point(16).next().unwrap().value.node_id;
            let insert_end_node_id = intervaltree.query_point(24).next().unwrap().value.node_id;

            let insert_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("AAAAAAAA")
                .save(conn)
                .unwrap();
            let insert_node_id = Node::create(
                conn,
                &insert_sequence.hash,
                &HashId(calculate_hash(&format!(
                    "test-insert-a-node.{}",
                    insert_sequence.hash
                ))),
            )
            .unwrap();
            let edge_into_insert = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let edge_out_of_insert = Edge::create(
                conn,
                insert_node_id,
                8,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert_start_node_id,
                6,
                Strand::Forward,
                insert_start_node_id,
                6,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                insert_end_node_id,
                4,
                Strand::Forward,
                insert_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();

            let edge_ids = [
                &edge_into_insert.id,
                &edge_out_of_insert.id,
                &ref_heal_1.id,
                &ref_heal_2.id,
            ];
            let block_group_edges = edge_ids
                .iter()
                .map(|edge_id| BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: *(*edge_id),
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                })
                .collect::<Vec<BlockGroupEdgeData>>();
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let insert_path = original_path
                .new_path_with(conn, 16, 24, &edge_into_insert, &edge_out_of_insert)
                .unwrap();
            assert_eq!(
                insert_path.sequence(conn, test_workspace(), None).unwrap(),
                "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG"
            );

            let insert2_start_node_id = intervaltree.query_point(28).next().unwrap().value.node_id;
            let insert2_end_node_id = intervaltree.query_point(32).next().unwrap().value.node_id;

            let insert2_sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("TTTTTTTT")
                .save(conn)
                .unwrap();
            let insert2_node_id = Node::create(
                conn,
                &insert2_sequence.hash,
                &HashId(calculate_hash(&format!(
                    "test-insert-t-node.{}",
                    insert2_sequence.hash
                ))),
            )
            .unwrap();
            let edge_into_insert2 = Edge::create(
                conn,
                insert2_start_node_id,
                6,
                Strand::Forward,
                insert2_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let edge_out_of_insert2 = Edge::create(
                conn,
                insert2_node_id,
                8,
                Strand::Forward,
                insert2_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert2_start_node_id,
                6,
                Strand::Forward,
                insert2_start_node_id,
                6,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                insert2_end_node_id,
                4,
                Strand::Forward,
                insert2_end_node_id,
                4,
                Strand::Forward,
            )
            .unwrap();

            let edge_ids = [
                &edge_into_insert2.id,
                &edge_out_of_insert2.id,
                &ref_heal_1.id,
                &ref_heal_2.id,
            ];
            let block_group_edges = edge_ids
                .iter()
                .map(|edge_id| BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: *(*edge_id),
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                })
                .collect::<Vec<BlockGroupEdgeData>>();
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let insert2_path = insert_path
                .new_path_with(conn, 28, 32, &edge_into_insert2, &edge_out_of_insert2)
                .unwrap();
            assert_eq!(
                insert2_path.sequence(conn, test_workspace(), None).unwrap(),
                "AAAAAAAAAATTTTTTAAAAAAAACCTTTTTTTTGGGGGG"
            );

            let deletion_end_node_id = intervaltree.query_point(38).next().unwrap().value.node_id;
            let deletion_edge = Edge::create(
                conn,
                insert_node_id,
                8,
                Strand::Forward,
                deletion_end_node_id,
                8,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_1 = Edge::create(
                conn,
                insert_node_id,
                8,
                Strand::Forward,
                insert_node_id,
                8,
                Strand::Forward,
            )
            .unwrap();
            let ref_heal_2 = Edge::create(
                conn,
                deletion_end_node_id,
                8,
                Strand::Forward,
                deletion_end_node_id,
                8,
                Strand::Forward,
            )
            .unwrap();
            let block_group_edges = [
                BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: deletion_edge.id,
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                },
                BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: ref_heal_1.id,
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                },
                BlockGroupEdgeData {
                    block_group_id: block_group1_id,
                    edge_id: ref_heal_2.id,
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                },
            ];
            BlockGroupEdge::bulk_create(conn, &block_group_edges);

            let all_sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group1_id, false)
                    .unwrap();
            assert_eq!(
                all_sequences,
                HashSet::from_iter(vec![
                    "AAAAAAAAAATTTTTTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAACCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTTTTTCCCCCCTTTTTTTTGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAACCTTTTTTTTGGGGGG".to_string(),
                    "AAAAAAAAAATTTTTTAAAAAAAAGG".to_string(), // Sequence including deletion
                ])
            );

            let mut blocks = intervaltree
                .query(Range { start: 15, end: 36 })
                .map(|x| x.value)
                .collect::<Vec<_>>();
            blocks.sort_by_key(|a| a.start);
            let start_block = blocks[0];
            let start_node_coordinate = 15 - start_block.start + start_block.sequence_start;
            let end_block = blocks[blocks.len() - 1];
            let end_node_coordinate = 36 - end_block.start + end_block.sequence_start;

            let block_group2 = create_bg(conn, "test", "test", "chr1.1");
            BlockGroup::derive_subgraph(
                conn,
                test_workspace(),
                &block_group1_id,
                SubgraphBoundary {
                    block: &start_block,
                    sequence_coordinate: start_node_coordinate,
                },
                SubgraphBoundary {
                    block: &end_block,
                    sequence_coordinate: end_node_coordinate,
                },
                &block_group2.id,
                true,
            )
            .unwrap();
            let all_sequences2 =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group2.id, false)
                    .unwrap();
            assert_eq!(
                all_sequences2,
                // The deletion is not included in the cloned subgraph since one end of it is
                // outside the specified range
                HashSet::from_iter(vec![
                    "TTTTTCCCCCCCCCCGGGGGG".to_string(),
                    "TAAAAAAAACCCCCCGGGGGG".to_string(),
                    "TTTTTCCCCCCTTTTTTTTGG".to_string(),
                    "TAAAAAAAACCTTTTTTTTGG".to_string(),
                ])
            );
        }
    }

    fn build_test_edit(
        conn: &GraphConnection,
        path: &Path,
        start: i64,
        end: i64,
        bases: &str,
        preserve_edge: bool,
    ) -> BlockGroupChange {
        let (node_id, length) = if bases.is_empty() {
            (HashId::convert_str(""), 0)
        } else {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence(bases)
                .save(conn)
                .unwrap();
            let node_id = Node::create(
                conn,
                &sequence.hash,
                &HashId::convert_str(&format!("test-edit-{start}-{end}-{bases}")),
            )
            .unwrap();
            (node_id, sequence.length)
        };
        let block = PathBlock {
            node_id,
            block_sequence: bases.to_string(),
            sequence_start: 0,
            sequence_end: length,
            path_start: start,
            path_end: end,
            strand: Strand::Forward,
        };
        let region = ResolvedGenRegion::from_path(conn, path, start, end).unwrap();
        BlockGroupChange {
            region,
            path_accession: None,
            block,
            chromosome_index: NO_CHROMOSOME_INDEX,
            phased: 0,
            preserve_chromosome_index: preserve_edge.then_some(0),
        }
    }

    fn insert_test_edit(
        conn: &GraphConnection,
        path: &Path,
        start: i64,
        end: i64,
        bases: &str,
        preserve_edge: bool,
    ) {
        let change = build_test_edit(conn, path, start, end, bases, preserve_edge);
        BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
    }

    /// A deletion touching an insertion or substitution has four spelled combinations.
    #[test]
    fn test_deletion_and_touching_edit_add_each_edit_and_their_combination() {
        let suffix = format!("{}{}", "C".repeat(10), "G".repeat(10));
        for (start, end, bases, combined) in [
            (
                12,
                12,
                "GG",
                format!("{}GG{}{}", "A".repeat(8), "T".repeat(8), suffix),
            ),
            (
                12,
                13,
                "A",
                format!("{}A{}{}", "A".repeat(8), "T".repeat(7), suffix),
            ),
        ] {
            let conn = &get_connection(None).unwrap();
            let (block_group_id, path) = setup_block_group(conn);
            insert_test_edit(conn, &path, 8, 12, "", true);
            insert_test_edit(conn, &path, start, end, bases, true);

            let sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true)
                    .unwrap();
            assert_eq!(sequences.len(), 4, "{bases}");
            assert!(sequences.contains(&combined), "{bases}");
        }
    }

    /// A deletion is applied to each existing route that arrives at the edited node.
    #[test]
    fn test_deletion_adds_an_edge_from_every_route_arriving_at_the_node() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let a_node_id = HashId::convert_str("test-a-node");
        let t_node_id = HashId::convert_str("test-t-node");
        let mut alternatives = Vec::new();
        for (label, bases) in [
            ("first-alternative", "GGGG"),
            ("second-alternative", "CCCC"),
        ] {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence(bases)
                .save(conn)
                .unwrap();
            let node_id = Node::create(conn, &sequence.hash, &HashId::convert_str(label)).unwrap();
            let into = Edge::create(
                conn,
                a_node_id,
                10,
                Strand::Forward,
                node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            let out = Edge::create(
                conn,
                node_id,
                4,
                Strand::Forward,
                t_node_id,
                0,
                Strand::Forward,
            )
            .unwrap();
            BlockGroupEdge::bulk_create(
                conn,
                &[into.id, out.id].map(|edge_id| BlockGroupEdgeData {
                    block_group_id,
                    edge_id,
                    chromosome_index: NO_CHROMOSOME_INDEX,
                    phased: 0,
                }),
            );
            alternatives.push(bases);
        }
        insert_test_edit(conn, &path, 10, 12, "", true);

        let sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true).unwrap();
        let a = "A".repeat(10);
        let t = "T".repeat(10);
        let t_after_deletion = "T".repeat(8);
        let c = "C".repeat(10);
        let g = "G".repeat(10);
        let expected = alternatives
            .into_iter()
            .flat_map(|alternative| {
                [
                    format!("{a}{alternative}{t}{c}{g}"),
                    format!("{a}{alternative}{t_after_deletion}{c}{g}"),
                ]
            })
            .chain([
                format!("{a}{t}{c}{g}"),
                format!("{a}{t_after_deletion}{c}{g}"),
            ])
            .collect::<HashSet<_>>();
        assert_eq!(sequences, expected);
    }

    /// A second insertion at one point goes in front of the first in the combined route.
    #[test]
    #[ignore = "Repeated insertion ordering is outside this fix"]
    fn test_second_insertion_at_one_point_goes_in_front_of_the_first() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        insert_test_edit(conn, &path, 10, 10, "GG", true);
        insert_test_edit(conn, &path, 10, 10, "CC", true);

        let sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true).unwrap();
        let a = "A".repeat(10);
        let t = "T".repeat(10);
        let c = "C".repeat(10);
        let g = "G".repeat(10);
        assert_eq!(
            sequences,
            HashSet::from([
                format!("{a}{t}{c}{g}"),
                format!("{a}GG{t}{c}{g}"),
                format!("{a}CC{t}{c}{g}"),
                format!("{a}CCGG{t}{c}{g}"),
            ])
        );
    }

    /// An optional deletion must not restore sequence retired by a touching homozygous edit.
    #[test]
    fn test_homozygous_edit_touching_optional_deletion_does_not_restore_reference() {
        let suffix = format!("{}{}{}", "T".repeat(5), "C".repeat(10), "G".repeat(10));
        for new_bases in ["NNNN", ""] {
            let edits = [(8, 12, "", true), (12, 15, new_bases, false)];
            for edits in [edits, [edits[1], edits[0]]] {
                let conn = &get_connection(None).unwrap();
                let (block_group_id, path) = setup_block_group(conn);
                for (start, end, bases, preserve_edge) in edits {
                    insert_test_edit(conn, &path, start, end, bases, preserve_edge);
                }

                let sequences =
                    BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true)
                        .unwrap();
                let expected = HashSet::from([
                    format!("{}{}{}", "A".repeat(10), "T".repeat(2), new_bases) + &suffix,
                    format!("{}{}", "A".repeat(8), new_bases) + &suffix,
                ]);
                assert_eq!(sequences, expected, "{new_bases:?} {edits:?}");
            }
        }
    }

    /// A homozygous edit replaces the original allele and leaves one spelled sequence.
    #[test]
    fn test_homozygous_edit_retires_the_replaced_edge() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        insert_test_edit(conn, &path, 10, 12, "NNNN", false);

        let sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true).unwrap();
        assert_eq!(
            sequences,
            HashSet::from([format!(
                "{}NNNN{}{}{}",
                "A".repeat(10),
                "T".repeat(8),
                "C".repeat(10),
                "G".repeat(10)
            )])
        );
    }

    /// A heterozygous edit beside a homozygous edit keeps the homozygous allele in either order.
    #[test]
    fn test_heterozygous_edit_next_to_homozygous_edit_does_not_fan_out_the_parent_allele() {
        let homozygous = (10, 15, "NNNN", false);
        let heterozygous = (15, 17, "GG", true);
        for edits in [[homozygous, heterozygous], [heterozygous, homozygous]] {
            let conn = &get_connection(None).unwrap();
            let (block_group_id, path) = setup_block_group(conn);
            for (start, end, bases, preserve_edge) in edits {
                insert_test_edit(conn, &path, start, end, bases, preserve_edge);
            }

            let sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true)
                    .unwrap();
            assert_eq!(sequences.len(), 2, "{edits:?}");
            assert_eq!(
                sequences,
                HashSet::from([
                    "AAAAAAAAAANNNNTTTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                    "AAAAAAAAAANNNNGGTTTCCCCCCCCCCGGGGGGGGGG".to_string(),
                ]),
                "{edits:?}"
            );
        }
    }

    /// Deletions at the contig ends leave paths connected to the marker nodes.
    #[test]
    fn test_deletion_at_a_contig_end_attaches_to_the_marker_node() {
        let reference = format!(
            "{}{}{}{}",
            "A".repeat(10),
            "T".repeat(10),
            "C".repeat(10),
            "G".repeat(10)
        );
        let expected_deleted = [
            format!(
                "{}{}{}{}",
                "A".repeat(8),
                "T".repeat(10),
                "C".repeat(10),
                "G".repeat(10)
            ),
            format!(
                "{}{}{}{}",
                "A".repeat(10),
                "T".repeat(10),
                "C".repeat(10),
                "G".repeat(8)
            ),
        ];
        for ((start, end), deleted) in [(0, 2), (38, 40)].into_iter().zip(expected_deleted) {
            let conn = &get_connection(None).unwrap();
            let (block_group_id, path) = setup_block_group(conn);
            insert_test_edit(conn, &path, start, end, "", true);

            let sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true)
                    .unwrap();
            assert_eq!(
                sequences,
                HashSet::from([reference.clone(), deleted]),
                "{start}-{end}"
            );
        }
    }

    /// Insertions at either contig end sit beside the corresponding marker node.
    #[test]
    fn test_insertion_at_a_contig_end_sits_next_to_the_marker_node() {
        let reference = format!(
            "{}{}{}{}",
            "A".repeat(10),
            "T".repeat(10),
            "C".repeat(10),
            "G".repeat(10)
        );
        for (position, inserted) in [
            (0, format!("GG{reference}")),
            (40, format!("{reference}GG")),
        ] {
            let conn = &get_connection(None).unwrap();
            let (block_group_id, path) = setup_block_group(conn);
            insert_test_edit(conn, &path, position, position, "GG", true);

            let sequences =
                BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true)
                    .unwrap();
            assert_eq!(
                sequences,
                HashSet::from([reference.clone(), inserted]),
                "{position}"
            );
        }
    }

    // Deleting the first two bases adds a route from START at coordinate 0.
    // [START] --+--> [AA] --+--> [AAAAAAAA] --> ...
    //           +----------+
    #[test]
    fn test_prefix_deletion_uses_zero_coordinate_for_start_marker() {
        let conn = &get_connection(None).unwrap();
        let (_, path) = setup_block_group(conn);
        let change = build_test_edit(conn, &path, 0, 2, "", true);
        let edges = BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let marker_edges: Vec<_> = edges
            .iter()
            .map(|edge| &edge.edge_data)
            .filter(|edge| edge.source_node_id == PATH_START_NODE_ID)
            .collect();

        assert!(!marker_edges.is_empty());
        assert!(marker_edges.iter().all(|edge| edge.source_coordinate == 0));
    }

    // Both edits use the same [GGG] node. The returned edges should be for the prefix splice.
    // Earlier edit  ... --> [TT] --> [GGG] --> [TTTTTT] --> ...
    // Prefix splice [START:0] -----> [GGG] --> [AAAAAAAA] --> ...
    #[test]
    fn test_prefix_replacement_returns_only_valid_persisted_splice_edges() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let earlier_change = build_test_edit(conn, &path, 12, 14, "GGG", true);
        BlockGroup::insert_change(conn, test_workspace(), &earlier_change).unwrap();
        let mut change = build_test_edit(conn, &path, 0, 2, "GGG", false);
        change.block.node_id = earlier_change.block.node_id;
        let edges = BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let path_edges = Path::edges_for_path(conn, &path.id, None);
        let incoming = EdgeData {
            source_node_id: PATH_START_NODE_ID,
            source_coordinate: 0,
            source_strand: Strand::Forward,
            target_node_id: change.block.node_id,
            target_coordinate: 0,
            target_strand: Strand::Forward,
        };
        let outgoing = EdgeData {
            source_node_id: change.block.node_id,
            source_coordinate: 3,
            source_strand: Strand::Forward,
            target_node_id: path_edges[0].target_node_id,
            target_coordinate: 2,
            target_strand: Strand::Forward,
        };
        let splice_edges: HashSet<_> = edges
            .iter()
            .map(|edge| edge.edge_data)
            .filter(|edge| {
                edge.target_node_id == change.block.node_id
                    || edge.source_node_id == change.block.node_id
            })
            .collect();
        assert_eq!(splice_edges, HashSet::from([incoming, outgoing]));

        let persisted = BlockGroupEdge::edges_for_block_group(conn, &block_group_id, None);
        assert!(splice_edges.iter().all(|splice| {
            persisted
                .iter()
                .any(|edge| edge.edge.id == splice.id_hash())
        }));
    }

    // Deleting 20..40 adds a direct edge from the last retained block to END.
    // ... --> [TTTTTTTTTT] --+--> [CCCCCCCCCC] --> [GGGGGGGGGG] --+--> [END]
    //                       +-----------------------------------+
    #[test]
    fn test_suffix_deletion_at_junction_connects_upstream_block_to_end() {
        let conn = &get_connection(None).unwrap();
        let (block_group_id, path) = setup_block_group(conn);
        let change = build_test_edit(conn, &path, 20, 40, "", true);
        let edges = BlockGroup::insert_change(conn, test_workspace(), &change).unwrap();
        let path_edges = Path::edges_for_path(conn, &path.id, None);
        let junction = &path_edges[2];
        let upstream_to_end = EdgeData {
            source_node_id: junction.source_node_id,
            source_coordinate: junction.source_coordinate,
            source_strand: junction.source_strand,
            target_node_id: PATH_END_NODE_ID,
            target_coordinate: 0,
            target_strand: Strand::Forward,
        };
        let downstream_to_end = EdgeData {
            source_node_id: junction.target_node_id,
            source_coordinate: junction.target_coordinate,
            source_strand: junction.target_strand,
            ..upstream_to_end
        };
        let terminal_edges = edges
            .iter()
            .map(|edge| edge.edge_data)
            .filter(|edge| edge.target_node_id == PATH_END_NODE_ID)
            .collect::<HashSet<_>>();
        assert_eq!(
            terminal_edges,
            HashSet::from([downstream_to_end, upstream_to_end])
        );
        let sequences =
            BlockGroup::get_all_sequences(conn, test_workspace(), &block_group_id, true).unwrap();
        assert!(sequences.contains("AAAAAAAAAATTTTTTTTTT"));
    }

    #[test]
    fn test_prune_graph_keeps_all_projections_for_latest_edge_origin() {
        let graph_node = |node_id, sequence_start, sequence_end| GraphNode {
            node_id,
            sequence_start,
            sequence_end,
        };
        let start = graph_node(PATH_START_NODE_ID, 0, 0);
        let position = graph_node(HashId::convert_str("prune-projection-position"), 2, 2);
        let sequence = graph_node(HashId::convert_str("prune-projection-sequence"), 2, 5);
        let newer_target = graph_node(HashId::convert_str("prune-projection-newer"), 0, 1);
        let unweighted_target =
            graph_node(HashId::convert_str("prune-projection-unweighted"), 0, 1);
        let old_edge_id = HashId::convert_str("prune-projection-old-edge");
        let new_edge_id = HashId::convert_str("prune-projection-new-edge");
        let graph_edge = |edge_id, chromosome_index, created_on| GraphEdge {
            edge_id,
            source_strand: Strand::Forward,
            target_strand: Strand::Forward,
            chromosome_index,
            phased: 0,
            created_on,
        };
        let mut graph = GenGraph::new();
        graph.add_edge(
            start,
            position,
            vec![
                graph_edge(old_edge_id, 0, 1),
                graph_edge(HashId::convert_str("other-chromosome"), 1, 1),
            ],
        );
        graph.add_edge(start, sequence, vec![graph_edge(old_edge_id, 0, 1)]);
        graph.add_edge(start, unweighted_target, Vec::new());

        // Before / after first prune:
        // start --[old:c0@1, other:c1@1]--> position
        // start --[old:c0@1]-------------> sequence
        // start --[]---------------------> unweighted_target
        BlockGroup::prune_graph(&mut graph);
        assert!(graph.edge_weight(start, position).is_some());
        assert!(graph.edge_weight(start, sequence).is_some());

        graph.add_edge(start, newer_target, vec![graph_edge(new_edge_id, 0, 2)]);
        // Before second prune:
        // start --[old:c0@1, other:c1@1]--> position
        // start --[old:c0@1]-------------> sequence
        // start --[new:c0@2]-------------> newer_target
        // start --[]---------------------> unweighted_target
        BlockGroup::prune_graph(&mut graph);

        // After second prune, chr1 keeps the position connection; the obsolete sequence
        // route is removed. The empty connection has no chromosome weight to compete.
        // start --[other:c1@1]--> position
        // start --[new:c0@2]----> newer_target
        // start --[]------------> unweighted_target
        let position_edges = graph.edge_weight(start, position).unwrap();
        assert_eq!(position_edges.len(), 1);
        assert_eq!(position_edges[0].chromosome_index, 1);
        assert!(graph.edge_weight(start, sequence).is_none());
        assert_eq!(
            graph.edge_weight(start, newer_target).unwrap()[0].edge_id,
            new_edge_id
        );
        assert!(
            graph
                .edge_weight(start, unweighted_target)
                .unwrap()
                .is_empty()
        );
    }

    /// An insertion at a coordinate next to a substitution of the following base, as the eager
    /// builder draws it: both edges leave the sequence block and the junction after it.
    fn insertion_beside_substitution(
        insertion_created_on: i64,
        substitution_created_on: i64,
    ) -> (GenGraph, [GraphNode; 4]) {
        let graph_node = |name, sequence_start, sequence_end| GraphNode {
            node_id: HashId::convert_str(name),
            sequence_start,
            sequence_end,
        };
        let upstream = graph_node("prune-order-reference", 0, 4);
        let junction = graph_node("prune-order-reference", 4, 4);
        let insertion = graph_node("prune-order-insertion", 0, 1);
        let substitution = graph_node("prune-order-substitution", 0, 1);
        let graph_edge = |name, created_on| {
            vec![GraphEdge {
                edge_id: HashId::convert_str(name),
                source_strand: Strand::Forward,
                target_strand: Strand::Forward,
                chromosome_index: 0,
                phased: 0,
                created_on,
            }]
        };
        let mut graph = GenGraph::new();
        for source in [upstream, junction] {
            graph.add_edge(
                source,
                insertion,
                graph_edge("prune-order-entry", insertion_created_on),
            );
            graph.add_edge(
                source,
                substitution,
                graph_edge("prune-order-variant", substitution_created_on),
            );
        }
        graph.add_edge(
            insertion,
            junction,
            graph_edge("prune-order-return", insertion_created_on),
        );
        (graph, [upstream, junction, insertion, substitution])
    }

    #[test]
    fn test_prune_graph_orders_a_tied_insertion_before_the_substitution_after_it() {
        let (mut graph, [upstream, junction, insertion, substitution]) =
            insertion_beside_substitution(5, 5);
        // Make the upstream block the only root, so pruning can drop what it no longer reaches.
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        graph.add_edge(start, upstream, vec![]);

        BlockGroup::prune_graph(&mut graph);

        assert!(graph.contains_edge(upstream, insertion));
        assert!(!graph.contains_edge(upstream, substitution));
        assert!(graph.contains_edge(junction, substitution));
        assert!(!graph.contains_edge(junction, insertion));
    }

    #[test]
    fn test_prune_graph_prefers_the_newer_edge_over_the_order_of_tied_edges() {
        // A later edit at the same coordinate may replace the insertion, so age decides first.
        let (mut graph, [upstream, junction, insertion, substitution]) =
            insertion_beside_substitution(5, 6);
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        graph.add_edge(start, upstream, vec![]);

        BlockGroup::prune_graph(&mut graph);

        assert!(graph.contains_edge(upstream, substitution));
        assert!(!graph.contains_node(insertion));
        assert!(!graph.contains_node(junction));
    }

    #[test]
    fn test_prune_graph_keeps_variants_tied_for_newest_at_one_block() {
        let graph_node = |node_id, sequence_start, sequence_end| GraphNode {
            node_id,
            sequence_start,
            sequence_end,
        };
        let start = graph_node(PATH_START_NODE_ID, 0, 0);
        let first = graph_node(HashId::convert_str("prune-tie-first"), 0, 1);
        let second = graph_node(HashId::convert_str("prune-tie-second"), 0, 1);
        let graph_edge = |name| GraphEdge {
            edge_id: HashId::convert_str(name),
            source_strand: Strand::Forward,
            target_strand: Strand::Forward,
            chromosome_index: 0,
            phased: 0,
            created_on: 5,
        };
        let mut graph = GenGraph::new();
        graph.add_edge(start, first, vec![graph_edge("prune-tie-first-edge")]);
        graph.add_edge(start, second, vec![graph_edge("prune-tie-second-edge")]);

        BlockGroup::prune_graph(&mut graph);

        assert!(graph.contains_edge(start, first));
        assert!(graph.contains_edge(start, second));
    }

    #[test]
    fn test_prune_graph_keeps_all_projections_of_the_latest_edge() {
        let graph_node = |node_id, sequence_start, sequence_end| GraphNode {
            node_id,
            sequence_start,
            sequence_end,
        };
        let start = graph_node(PATH_START_NODE_ID, 0, 0);
        let sequence_node_id = HashId::convert_str("prune-latest-sequence");
        let position = graph_node(sequence_node_id, 2, 2);
        let sequence = graph_node(sequence_node_id, 2, 5);
        let obsolete = graph_node(HashId::convert_str("prune-latest-obsolete"), 0, 1);
        let latest_edge_id = HashId::convert_str("prune-latest-edge");
        let obsolete_edge_id = HashId::convert_str("prune-obsolete-edge");
        let graph_edge = |edge_id, created_on| GraphEdge {
            edge_id,
            source_strand: Strand::Forward,
            target_strand: Strand::Forward,
            chromosome_index: 0,
            phased: 0,
            created_on,
        };
        let mut graph = GenGraph::new();
        // A returning insertion at an ambiguous boundary can project one stored edge to
        // both the zero-width position and following sequence; both projections share its
        // edge id and timestamp while an older origin competes.
        graph.add_edge(start, position, vec![graph_edge(latest_edge_id, 2)]);
        graph.add_edge(start, sequence, vec![graph_edge(latest_edge_id, 2)]);
        graph.add_edge(start, obsolete, vec![graph_edge(obsolete_edge_id, 1)]);

        // Before prune:
        // start --[latest:c0@2]--> position(2,2)
        // start --[latest:c0@2]--> sequence(2,5)
        // start --[old:c0@1]-----> obsolete
        BlockGroup::prune_graph(&mut graph);

        // After prune, both latest projections survive and the older origin is removed:
        // start --[latest:c0@2]--> position(2,2)
        // start --[latest:c0@2]--> sequence(2,5)
        for projection in [position, sequence] {
            assert_eq!(
                graph.edge_weight(start, projection).unwrap()[0].edge_id,
                latest_edge_id
            );
        }
        assert!(graph.edge_weight(start, obsolete).is_none());
    }

    #[test]
    fn test_prune_graph_retains_other_chromosomes_on_a_superseded_connection() {
        let graph_node = |node_id, sequence_start, sequence_end| GraphNode {
            node_id,
            sequence_start,
            sequence_end,
        };
        let start = graph_node(PATH_START_NODE_ID, 0, 0);
        let mixed_target = graph_node(HashId::convert_str("prune-mixed-target"), 2, 2);
        let newer_target = graph_node(HashId::convert_str("prune-newer-target"), 3, 4);
        let old_edge_id = HashId::convert_str("prune-mixed-old-edge");
        let other_chromosome_edge_id = HashId::convert_str("prune-mixed-other-chromosome");
        let newer_edge_id = HashId::convert_str("prune-mixed-newer-edge");
        let graph_edge = |edge_id, chromosome_index, created_on| GraphEdge {
            edge_id,
            source_strand: Strand::Forward,
            target_strand: Strand::Forward,
            chromosome_index,
            phased: 0,
            created_on,
        };
        let mut graph = GenGraph::new();
        graph.add_edge(
            start,
            mixed_target,
            vec![
                graph_edge(old_edge_id, 0, 1),
                graph_edge(other_chromosome_edge_id, 1, 1),
            ],
        );
        graph.add_edge(start, newer_target, vec![graph_edge(newer_edge_id, 0, 2)]);

        BlockGroup::prune_graph(&mut graph);

        // Both chromosomes initially follow the same branch. The later chr0 edit reroutes
        // only that chromosome, so pruning removes its weight while chr1 still needs the branch.
        // Before: start --[old:c0@1, other:c1@1]--> mixed_target
        //         start --[new:c0@2]--------------> newer_target
        // After:  start --[other:c1@1]------------> mixed_target
        //         start --[new:c0@2]--------------> newer_target
        let mixed_weights = graph.edge_weight(start, mixed_target).unwrap();
        assert_eq!(mixed_weights.len(), 1);
        assert_eq!(mixed_weights[0].edge_id, other_chromosome_edge_id);
        assert_eq!(mixed_weights[0].chromosome_index, 1);
        assert_eq!(
            graph.edge_weight(start, newer_target).unwrap()[0].edge_id,
            newer_edge_id
        );
    }
}
