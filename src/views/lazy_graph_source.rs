//! A [`GraphSource`] that grows a [`GenGraph`] from SQLite on demand, so a
//! [`LayoutEngine`](gen_tui::layout_engine::LayoutEngine) can crawl a block group's stored graph
//! without first materializing all of it. Lives here (rather than in gen-python or gen-r)
//! because it is the shared `GenGraph`-viewer glue every binding sits on top of - see
//! `gen_graph_widget`.

use std::path::PathBuf;

use gen_core::{HashId, PATH_END_NODE_ID, PATH_START_NODE_ID};
use gen_graph::{GenGraph, GraphNode};
use gen_models::{
    db::GraphConnection,
    edge::Edge,
    port_crawl::{LocateError, PortCrawler},
};
use gen_tui::crawl::{
    EagerSource, GraphCursor, GraphSource, StructuralSubgraph, crawl_batch, subgraph_for,
};
use petgraph::Direction;

use crate::views::{
    graph_database::ViewerConnection,
    junction_projection::{ProjectedGraph, project_junctions},
    mirror_edges::collapse_mirror_edges,
    port_graph_source::PortGraphSource,
};

/// Prepare the complete projected window before the layout engine claims any of its nodes.
/// The source resolves raw junctions while `crawl_batch` asks for adjacency; the returned
/// edges and doors therefore refer only to stable projected identities.
/// Complete a source's projected boundary after a batch's member selection has stopped.
pub trait ProjectedBatchSource: GraphSource<ProjectedGraph> {
    fn finish_projected_batch(
        &mut self,
        graph: &mut ProjectedGraph,
        members: &[GraphNode],
    ) -> Result<(), String>;
}

impl ProjectedBatchSource for EagerSource {
    fn finish_projected_batch(
        &mut self,
        _graph: &mut ProjectedGraph,
        _members: &[GraphNode],
    ) -> Result<(), String> {
        Ok(())
    }
}

pub fn prepare_projected_batch<S: ProjectedBatchSource>(
    anchor: GraphNode,
    node_budget: usize,
    graph: &mut ProjectedGraph,
    source: &mut S,
    is_claimed: &dyn Fn(GraphNode) -> bool,
) -> Result<StructuralSubgraph<GraphNode>, String> {
    let members = crawl_batch(
        anchor,
        node_budget,
        &mut GraphCursor::new(graph, source),
        is_claimed,
    )?;
    source.finish_projected_batch(graph, &members)?;
    Ok(subgraph_for(anchor, members, graph))
}

/// The fixed `(node_id, 0, 0)` value a `PATH_START`/`PATH_END` sentinel always carries (see
/// `GenGraphController::new` and how `Edge::create` records a `PATH_START`/`PATH_END` endpoint's own
/// coordinate) - the same two values regardless of which graph, or how much of it is loaded
/// so far, so naming them never needs a graph scan.
fn end_sentinel() -> GraphNode {
    GraphNode {
        node_id: PATH_END_NODE_ID,
        sequence_start: 0,
        sequence_end: 0,
    }
}

fn start_sentinel() -> GraphNode {
    GraphNode {
        node_id: PATH_START_NODE_ID,
        sequence_start: 0,
        sequence_end: 0,
    }
}

/// Whether `block_group_id` carries the GFA-import synthetic `PATH_END -> PATH_START`
/// circular marker. The marker always arrives at `PATH_START`'s one port, so a single port
/// lookup answers this for the whole block group, independent of which part of it a crawl has
/// loaded so far.
fn block_group_is_circular(conn: &GraphConnection, block_group_id: &HashId) -> bool {
    Edge::edges_at_port_direction(
        conn,
        block_group_id,
        PATH_START_NODE_ID,
        0,
        Direction::Incoming,
    )
    .is_ok_and(|arriving| {
        arriving
            .iter()
            .any(|augmented_edge| augmented_edge.edge.source_node_id == PATH_END_NODE_ID)
    })
}

/// Discard the `PATH_END -> PATH_START` circular marker together with the sentinels' own
/// attachment edges (`PATH_START -> first_node`, `last_node -> PATH_END`) from `graph`,
/// wherever they currently appear in it - not just the marker.
///
/// The marker alone is redundant with the real edge between the genome's actual last and
/// first nodes (the crawl loads that one too, like any other edge) - keeping both would make
/// the same cycle show up twice once `LayoutEngine`'s per-window cycle detection tries to
/// bypass it. But leaving the sentinels' attachment edges in place would still draw the
/// `╟`/`╢` glyphs, which visually claims "this graph can be read either linearly or
/// circularly" - not true for a graph that only carries a circular marker. So a circular block
/// group takes the sentinels out of the rendered graph entirely, not just the marker edge.
///
/// Callers must only invoke this once they already know (via [`block_group_is_circular`],
/// cached) that the block group is circular, and must call it after every load - a crawl can
/// reach either sentinel from anywhere along the genome, so this strips unconditionally rather
/// than looking for the marker in `graph` first.
///
/// This fires unconditionally on every circular block group, because there is currently no
/// signal to gate it on further: every GFA-imported edge, attachment and marker alike, carries
/// the same `NO_CHROMOSOME_INDEX` today, so nothing distinguishes a
/// genuinely-both-linear-and-circular graph (if such a thing existed) from an ordinary
/// circular one. If a future importer ever wants that distinction, it should mark it with its
/// own chromosome_index and this should check for it before discarding the attachment edges.
fn discard_circular_marker_and_sentinels<W>(
    graph: &mut petgraph::graphmap::DiGraphMap<GraphNode, W>,
) {
    let end = end_sentinel();
    let start = start_sentinel();
    graph.remove_edge(end, start);
    let start_successors: Vec<GraphNode> = graph
        .neighbors_directed(start, Direction::Outgoing)
        .collect();
    for successor in start_successors {
        graph.remove_edge(start, successor);
    }
    let end_predecessors: Vec<GraphNode> =
        graph.neighbors_directed(end, Direction::Incoming).collect();
    for predecessor in end_predecessors {
        graph.remove_edge(predecessor, end);
    }
}

/// Build the graph a viewer should seed its `LayoutEngine` with for `block_group_id`, and
/// implicitly its starting anchor (the graph's own lowest-index node - see
/// `LayoutEngine::default_anchor`).
///
/// An ordinary (non-circular) block group seeds with just the `PATH_START` sentinel, same as
/// [`GenGraphController::new`](crate::views::gen_graph_controller::GenGraphController::new) -
/// `set_preferred_initial_anchor` then opens the view there, and the crawl finds the rest from
/// its one real outgoing edge.
///
/// A circular block group cannot open on `PATH_START` the same way: once its attachment edges
/// are discarded (see `discard_circular_marker_and_sentinels`, which every
/// [`ProjectedGraphSource::expand_frontier`] call applies), `PATH_START` has no edges left to crawl
/// from at all. So this seeds with the genome's real first node instead, found by loading
/// `PATH_START`'s outgoing side up front rather than guessing at its identity (a `GraphNode`
/// is a slice whose bounds depend on the other edges on its node - see `AGENTS.md`'s
/// model-nuances note - so it must come from the crawl's own carving, never be hand-built from
/// a raw edge row).
pub fn seed_block_group_graph(conn: &GraphConnection, block_group_id: &HashId) -> GenGraph {
    let start = start_sentinel();
    if !block_group_is_circular(conn, block_group_id) {
        let mut seed = GenGraph::new();
        seed.add_node(start);
        return seed;
    }

    let mut probe = GenGraph::new();
    probe.add_node(start);
    let _ = PortCrawler::new(*block_group_id, false).expand(
        conn,
        &mut probe,
        &[start],
        Direction::Outgoing,
        0,
    );

    let mut seed = GenGraph::new();
    if let Some(real_first) = probe.neighbors_directed(start, Direction::Outgoing).next() {
        seed.add_node(real_first);
    } else {
        seed.add_node(start);
    }
    seed
}

/// Grows a block group's `GenGraph` from SQLite as a crawl pushes past its frontier, one port
/// at a time (see [`PortCrawler`]).
///
/// Keep the raw graph paired with the fallible port source. Only the projected graph is passed
/// to the layout engine; junctions and their pruning provenance stay here.
#[derive(Clone, Debug)]
pub struct ProjectedGraphSource {
    block_group_id: HashId,
    prune: bool,
    raw_graph: GenGraph,
    port_source: Option<PortGraphSource>,
    is_circular: Option<bool>,
    surviving_routes: GenGraph,
    viewer_connection: ViewerConnection,
}

impl ProjectedGraphSource {
    pub fn new(db_path: PathBuf, block_group_id: HashId) -> Self {
        Self::for_database(ViewerConnection::for_path(db_path), block_group_id, false)
    }

    pub(super) fn for_database(
        viewer_connection: ViewerConnection,
        block_group_id: HashId,
        prune: bool,
    ) -> Self {
        Self {
            block_group_id,
            prune,
            raw_graph: GenGraph::new(),
            port_source: None,
            is_circular: None,
            surviving_routes: GenGraph::new(),
            viewer_connection,
        }
    }

    pub fn new_pruned(db_path: PathBuf, block_group_id: HashId) -> Self {
        Self {
            prune: true,
            ..Self::new(db_path, block_group_id)
        }
    }

    /// Open this source's connection on `branch` rather than the default branch.
    pub fn with_branch(self, branch: Option<String>) -> Self {
        Self {
            viewer_connection: self.viewer_connection.with_branch(branch),
            ..self
        }
    }

    pub(crate) fn surviving_routes(&self) -> &GenGraph {
        &self.surviving_routes
    }

    fn ensure_source(&mut self, graph: &ProjectedGraph) -> Result<(), String> {
        if self.port_source.is_none() {
            let connection = self
                .viewer_connection
                .open()
                .map_err(|error| error.to_string())?;
            self.is_circular = Some(block_group_is_circular(
                &connection.lock(),
                &self.block_group_id,
            ));
            for node in graph.nodes() {
                self.raw_graph.add_node(node);
            }
            for (source, target, routes) in graph.all_edges() {
                self.raw_graph.add_edge(
                    source,
                    target,
                    routes
                        .iter()
                        .flat_map(|route| route.legs().iter().copied())
                        .collect(),
                );
            }
            self.port_source = Some(PortGraphSource::with_shared_connection(
                connection,
                self.block_group_id,
                self.prune,
            ));
        }
        Ok(())
    }

    fn refresh_projection(&mut self, graph: &mut ProjectedGraph) {
        let mut projection = project_junctions(&self.raw_graph);
        if self.is_circular == Some(true) {
            discard_circular_marker_and_sentinels(&mut projection.graph);
            discard_circular_marker_and_sentinels(&mut projection.surviving_routes);
        }
        self.surviving_routes = projection.surviving_routes;
        *graph = projection.graph;
        collapse_mirror_edges(graph, Some(&self.surviving_routes));
    }

    fn resolve_junction_frontier(&mut self) -> Result<(), String> {
        let source = self
            .port_source
            .as_mut()
            .expect("should have initialized port source");
        loop {
            let junctions: Vec<_> = self
                .raw_graph
                .nodes()
                .filter(|node| {
                    !gen_core::is_terminal(node.node_id)
                        && node.sequence_start == node.sequence_end
                        && (source.is_frontier(*node, Direction::Incoming)
                            || source.is_frontier(*node, Direction::Outgoing))
                })
                .collect();
            if junctions.is_empty() {
                return Ok(());
            }
            source
                .expand_frontier(&mut self.raw_graph, &junctions)
                .map_err(|error| error.to_string())?;
        }
    }

    /// Add a backing-node position to the paired raw graph, then expose its projected slice.
    pub fn locate(
        &mut self,
        graph: &mut ProjectedGraph,
        node_id: HashId,
        coordinate: i64,
    ) -> Result<GraphNode, LocateError> {
        self.ensure_source(graph)
            .map_err(LocateError::Unavailable)?;
        let located = self
            .port_source
            .as_mut()
            .expect("should have initialized port source")
            .locate(&mut self.raw_graph, node_id, coordinate)?;
        if located.sequence_start == located.sequence_end && !gen_core::is_terminal(located.node_id)
        {
            self.resolve_junction_frontier()
                .map_err(LocateError::Unavailable)?;
            let mut outgoing: Vec<_> = self
                .raw_graph
                .neighbors_directed(located, Direction::Outgoing)
                .filter(|node| node.sequence_start != node.sequence_end)
                .collect();
            let mut incoming: Vec<_> = self
                .raw_graph
                .neighbors_directed(located, Direction::Incoming)
                .filter(|node| node.sequence_start != node.sequence_end)
                .collect();
            outgoing.sort();
            incoming.sort();
            self.refresh_projection(graph);
            return outgoing
                .into_iter()
                .chain(incoming)
                .find(|node| graph.contains_node(*node))
                .ok_or(LocateError::NotFound);
        }
        self.refresh_projection(graph);
        Ok(located)
    }
}

impl GraphSource<ProjectedGraph> for ProjectedGraphSource {
    type Error = String;

    fn is_frontier(&self, node: GraphNode, direction: Direction) -> bool {
        self.port_source
            .as_ref()
            .is_none_or(|source| source.is_frontier(node, direction))
    }

    fn expand_frontier(
        &mut self,
        graph: &mut ProjectedGraph,
        frontier: &[GraphNode],
    ) -> Result<(), Self::Error> {
        self.ensure_source(graph)?;
        let source = self
            .port_source
            .as_mut()
            .expect("should have initialized port source");
        source
            .expand_frontier(&mut self.raw_graph, frontier)
            .map_err(|error| error.to_string())?;
        self.resolve_junction_frontier()?;
        self.refresh_projection(graph);
        Ok(())
    }
}

impl ProjectedBatchSource for ProjectedGraphSource {
    fn finish_projected_batch(
        &mut self,
        graph: &mut ProjectedGraph,
        members: &[GraphNode],
    ) -> Result<(), String> {
        self.ensure_source(graph)?;
        let source = self
            .port_source
            .as_mut()
            .expect("should have initialized port source");
        let unfinished = members
            .iter()
            .copied()
            .filter(|node| {
                source.is_frontier(*node, Direction::Incoming)
                    || source.is_frontier(*node, Direction::Outgoing)
            })
            .collect::<Vec<_>>();
        if !unfinished.is_empty() {
            source
                .expand_frontier(&mut self.raw_graph, &unfinished)
                .map_err(|error| error.to_string())?;
        }
        self.resolve_junction_frontier()?;
        self.refresh_projection(graph);
        if members.iter().any(|node| !graph.contains_node(*node)) {
            return Err(
                "a projected batch member disappeared while resolving its frontier".to_string(),
            );
        }
        Ok(())
    }
}

/// The one `GraphSource` a viewer's `LayoutEngine` is built with, whichever loading strategy
/// this particular graph needed - so the engine has a single, fixed concrete type across its
/// whole lifetime (including reassignment when the viewer switches to a different block group)
/// regardless of which strategy any one graph actually used. Historical views keep their eager
/// graph and its projected route-survival decisions here.
#[derive(Clone, Debug)]
pub enum EagerOrProjectedSource {
    Eager { surviving_routes: GenGraph },
    Projected(Box<ProjectedGraphSource>),
}

impl EagerOrProjectedSource {
    pub(crate) fn surviving_routes(&self) -> Option<&GenGraph> {
        match self {
            Self::Eager { surviving_routes } => Some(surviving_routes),
            Self::Projected(source) => Some(source.surviving_routes()),
        }
    }

    /// The loaded block of `node_id` holding `coordinate`, or, for a lazily crawled graph, the
    /// one the crawl would carve there, added as frontier. A position the block group lacks, or a
    /// pruned view finds cut off from its start, is an error the caller reports to the user.
    pub fn locate(
        &mut self,
        graph: &mut ProjectedGraph,
        node_id: HashId,
        coordinate: i64,
    ) -> Result<GraphNode, LocateError> {
        let loaded = graph.nodes().find(|node| {
            node.node_id == node_id
                && node.sequence_start <= coordinate
                && coordinate < node.sequence_end
        });
        match (self, loaded) {
            (_, Some(node)) => Ok(node),
            (Self::Eager { .. }, None) => Err(LocateError::NotFound),
            (Self::Projected(source), None) => source.locate(graph, node_id, coordinate),
        }
    }
}

impl GraphSource<ProjectedGraph> for EagerOrProjectedSource {
    type Error = String;

    fn is_frontier(&self, node: GraphNode, direction: Direction) -> bool {
        match self {
            Self::Eager { .. } => false,
            Self::Projected(source) => source.is_frontier(node, direction),
        }
    }

    fn expand_frontier(
        &mut self,
        graph: &mut ProjectedGraph,
        frontier: &[GraphNode],
    ) -> Result<(), Self::Error> {
        match self {
            Self::Eager { .. } => Ok(()),
            Self::Projected(source) => source.expand_frontier(graph, frontier),
        }
    }
}

impl ProjectedBatchSource for EagerOrProjectedSource {
    fn finish_projected_batch(
        &mut self,
        graph: &mut ProjectedGraph,
        members: &[GraphNode],
    ) -> Result<(), String> {
        match self {
            Self::Eager { .. } => Ok(()),
            Self::Projected(source) => source.finish_projected_batch(graph, members),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use gen_core::{PATH_END_NODE_ID, PATH_START_NODE_ID, Strand, Workspace};
    use gen_models::{
        block_group::{BlockGroup, NewBlockGroup},
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        collection::Collection,
        db::get_connection,
        edge::Edge,
        node::Node,
        sample::{NewSample, Sample},
        sequence::Sequence,
    };
    use gen_tui::layout_engine::LayoutEngine;

    use super::*;
    use crate::views::junction_projection::project_seed;

    /// Build a tiny on-disk `start -> x -> y -> z -> end` block group and return its id, so
    /// `ProjectedGraphSource` can be exercised against a real SQLite file (`ProjectedGraphSource` opens its
    /// own connection lazily via `get_connection`, which is why this needs a real file rather
    /// than an in-memory database).
    fn setup_chain_block_group(db_path: &std::path::Path) -> HashId {
        setup_labelled_chain_block_group(db_path, &["x", "y", "z"]).0
    }

    fn setup_junction_block_group(db_path: &std::path::Path) -> HashId {
        let (block_group_id, _) = setup_labelled_chain_block_group(db_path, &["x", "y"]);
        let connection = get_connection(db_path).unwrap();
        let node_id = HashId::convert_str("x");
        let edges = [(2, 4, 1), (2, 2, 0), (4, 4, 0)]
            .into_iter()
            .map(|(source_coordinate, target_coordinate, chromosome_index)| {
                let edge = Edge::create(
                    &connection,
                    node_id,
                    source_coordinate,
                    Strand::Forward,
                    node_id,
                    target_coordinate,
                    Strand::Forward,
                )
                .unwrap();
                BlockGroupEdgeData {
                    block_group_id,
                    edge_id: edge.id,
                    chromosome_index,
                    phased: 0,
                }
            })
            .collect::<Vec<_>>();
        BlockGroupEdge::bulk_create(&connection, &edges);
        block_group_id
    }

    /// Build an on-disk `start -> labels[0] -> ... -> end` chain of 5-base nodes, each node id
    /// derived from its label. Returns the block group id and the chain's edge ids in order,
    /// ready to store as a path.
    pub(crate) fn setup_labelled_chain_block_group(
        db_path: &std::path::Path,
        labels: &[&str],
    ) -> (HashId, Vec<HashId>) {
        let conn = get_connection(db_path).unwrap();
        Collection::get_or_create(&conn, "test").unwrap();
        Sample::get_or_create(
            &conn,
            NewSample {
                name: "test",
                ..Default::default()
            },
        )
        .unwrap();
        let block_group = BlockGroup::create(
            &conn,
            NewBlockGroup {
                collection_name: "test",
                sample_name: "test",
                name: "chr1",
                ..Default::default()
            },
        )
        .unwrap();

        let mut node_ids = Vec::new();
        for label in labels {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("AAAAA")
                .save(&conn)
                .unwrap();
            node_ids
                .push(Node::create(&conn, &sequence.hash, &HashId::convert_str(label)).unwrap());
        }

        let mut edges = vec![
            Edge::create(
                &conn,
                PATH_START_NODE_ID,
                0,
                Strand::Forward,
                node_ids[0],
                0,
                Strand::Forward,
            )
            .unwrap(),
        ];
        for window in node_ids.windows(2) {
            edges.push(
                Edge::create(
                    &conn,
                    window[0],
                    5,
                    Strand::Forward,
                    window[1],
                    0,
                    Strand::Forward,
                )
                .unwrap(),
            );
        }
        edges.push(
            Edge::create(
                &conn,
                *node_ids.last().unwrap(),
                5,
                Strand::Forward,
                PATH_END_NODE_ID,
                0,
                Strand::Forward,
            )
            .unwrap(),
        );

        BlockGroupEdge::bulk_create(
            &conn,
            &edges
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id: block_group.id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );

        (block_group.id, edges.iter().map(|edge| edge.id).collect())
    }

    fn graph_node(label: &str) -> GraphNode {
        GraphNode {
            node_id: HashId::convert_str(label),
            sequence_start: 0,
            sequence_end: 5,
        }
    }

    /// Expand every node that is still frontier on either side until none is left.
    fn crawl_everything(source: &mut ProjectedGraphSource, graph: &mut ProjectedGraph) {
        loop {
            let frontier: Vec<GraphNode> = graph
                .nodes()
                .filter(|node| {
                    source.is_frontier(*node, Direction::Outgoing)
                        || source.is_frontier(*node, Direction::Incoming)
                })
                .collect();
            if frontier.is_empty() {
                return;
            }
            source.expand_frontier(graph, &frontier).unwrap();
        }
    }

    /// `start -> upstream -> {old, new} -> ...`: `old` and `new` leave `upstream` on the same
    /// chromosome, `new` more recently, so the route through `old` is superseded. `old` still
    /// leads on to `claimed -> end`, which makes `claimed` reachable only through a route that
    /// pruning will later hide.
    fn setup_superseded_route_block_group(db_path: &std::path::Path) -> HashId {
        let (block_group_id, _) = setup_labelled_chain_block_group(db_path, &["unused"]);
        let connection = get_connection(db_path).unwrap();
        let mut node_ids = HashMap::new();
        for label in ["upstream", "old", "new", "claimed"] {
            let sequence = Sequence::new()
                .sequence_type("DNA")
                .sequence("AAAAA")
                .save(&connection)
                .unwrap();
            node_ids.insert(
                label,
                Node::create(&connection, &sequence.hash, &HashId::convert_str(label)).unwrap(),
            );
        }
        let routes = [
            ("start", 0, "upstream", 0, 0),
            ("old", 5, "claimed", 0, 0),
            ("claimed", 5, "end", 0, 0),
            ("upstream", 5, "old", 0, 1),
            ("upstream", 5, "new", 0, 1),
            ("new", 5, "end", 0, 0),
        ];
        for (source_label, source_coordinate, target_label, target_coordinate, chromosome_index) in
            routes
        {
            let node_for = |label: &str| match label {
                "start" => PATH_START_NODE_ID,
                "end" => PATH_END_NODE_ID,
                label => node_ids[label],
            };
            let source_node = node_for(source_label);
            let target_node = node_for(target_label);
            let edge = Edge::create(
                &connection,
                source_node,
                source_coordinate,
                Strand::Forward,
                target_node,
                target_coordinate,
                Strand::Forward,
            )
            .unwrap();
            // One call per edge keeps the creation times in the order listed.
            BlockGroupEdge::bulk_create(
                &connection,
                &[BlockGroupEdgeData {
                    block_group_id,
                    edge_id: edge.id,
                    chromosome_index,
                    phased: 0,
                }],
            );
        }
        block_group_id
    }

    #[test]
    fn test_locate_refuses_a_block_only_a_superseded_route_leads_to() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let block_group_id = setup_superseded_route_block_group(&db_path);
        let connection = get_connection(&db_path).unwrap();
        let mut graph = crate::views::junction_projection::project_seed(&seed_block_group_graph(
            &connection,
            &block_group_id,
        ));

        let mut pruned = ProjectedGraphSource::new_pruned(db_path.clone(), block_group_id);
        assert!(matches!(
            pruned.locate(&mut graph, HashId::convert_str("claimed"), 2),
            Err(LocateError::Unreachable)
        ));
        assert!(
            pruned
                .locate(&mut graph, HashId::convert_str("new"), 2)
                .is_ok(),
            "the superseding route's block should still be found"
        );

        let mut unpruned = ProjectedGraphSource::new(db_path, block_group_id);
        assert!(
            unpruned
                .locate(&mut graph, HashId::convert_str("claimed"), 2)
                .is_ok(),
            "an unpruned view keeps every stored block"
        );
    }

    #[test]
    fn test_pruned_source_never_loads_blocks_only_a_superseded_route_leads_to() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let block_group_id = setup_superseded_route_block_group(&db_path);
        let connection = get_connection(&db_path).unwrap();
        let claimed = HashId::convert_str("claimed");

        for (pruned, expect_claimed) in [(true, false), (false, true)] {
            let mut graph = crate::views::junction_projection::project_seed(
                &seed_block_group_graph(&connection, &block_group_id),
            );
            let mut source = if pruned {
                ProjectedGraphSource::new_pruned(db_path.clone(), block_group_id)
            } else {
                ProjectedGraphSource::new(db_path.clone(), block_group_id)
            };
            crawl_everything(&mut source, &mut graph);
            assert_eq!(
                graph.nodes().any(|node| node.node_id == claimed),
                expect_claimed,
                "pruned={pruned}: only an unpruned crawl should load the superseded route's block"
            );
        }
    }

    #[test]
    fn test_eager_and_lazy_projection_agree_on_the_route_across_junctions() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let block_group_id = setup_junction_block_group(&db_path);
        let connection = get_connection(&db_path).unwrap();
        let workspace = Workspace::new(temporary.path());
        let raw = BlockGroup::get_graph(&connection, &workspace, &block_group_id, None).unwrap();
        let eager = project_junctions(&raw).graph;
        let seed = seed_block_group_graph(&connection, &block_group_id);
        let mut lazy = project_seed(&seed);
        let mut source = ProjectedGraphSource::new(db_path, block_group_id);
        crawl_everything(&mut source, &mut lazy);

        let upstream = GraphNode {
            sequence_end: 2,
            ..graph_node("x")
        };
        let downstream = GraphNode {
            sequence_start: 4,
            ..graph_node("x")
        };
        let eager_routes = &eager[(upstream, downstream)];
        let lazy_routes = &lazy[(upstream, downstream)];
        assert!(!eager_routes.is_empty());
        assert_eq!(
            eager_routes
                .iter()
                .map(|edge| edge.strands())
                .collect::<std::collections::BTreeSet<_>>(),
            lazy_routes
                .iter()
                .map(|edge| edge.strands())
                .collect::<std::collections::BTreeSet<_>>(),
        );
    }

    #[test]
    fn test_adjacent_junction_is_resolved_before_projected_batch() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let block_group_id = setup_junction_block_group(&db_path);
        let connection = get_connection(&db_path).unwrap();
        let mut graph = crate::views::junction_projection::project_seed(&seed_block_group_graph(
            &connection,
            &block_group_id,
        ));
        let start = graph.nodes().next().unwrap();
        let mut source = ProjectedGraphSource::new(db_path, block_group_id);
        source.expand_frontier(&mut graph, &[start]).unwrap();
        let adjacent = graph
            .nodes()
            .find(|node| node.node_id == HashId::convert_str("x"))
            .unwrap();
        let batch =
            prepare_projected_batch(adjacent, 1, &mut graph, &mut source, &|_| false).unwrap();
        assert!(
            source
                .raw_graph
                .nodes()
                .any(|node| node.sequence_start == node.sequence_end
                    && !gen_core::is_terminal(node.node_id))
        );
        assert!(
            graph
                .nodes()
                .all(|node| node.sequence_start != node.sequence_end
                    || gen_core::is_terminal(node.node_id))
        );
        assert!(batch.nodes.iter().all(|node| graph.contains_node(*node)));
        let port_source = source.port_source.as_ref().unwrap();
        assert!(batch.nodes.iter().all(|node| {
            !port_source.is_frontier(*node, Direction::Incoming)
                && !port_source.is_frontier(*node, Direction::Outgoing)
        }));
        assert!(
            source
                .raw_graph
                .nodes()
                .filter(|node| {
                    node.sequence_start == node.sequence_end && !gen_core::is_terminal(node.node_id)
                })
                .all(|junction| {
                    !port_source.is_frontier(junction, Direction::Incoming)
                        && !port_source.is_frontier(junction, Direction::Outgoing)
                })
        );
        assert!(
            batch
                .wormhole_doors
                .iter()
                .all(|door| graph.contains_node(door.boundary) && graph.contains_node(door.target))
        );
    }

    #[test]
    fn test_frontier_on_junction_is_completed_before_projection() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let block_group_id = setup_junction_block_group(&db_path);
        let connection = get_connection(&db_path).unwrap();
        let mut graph = crate::views::junction_projection::project_seed(&seed_block_group_graph(
            &connection,
            &block_group_id,
        ));
        let start = graph.nodes().next().unwrap();
        let mut source = ProjectedGraphSource::new(db_path, block_group_id);
        source.ensure_source(&graph).unwrap();
        let port_source = source.port_source.as_mut().unwrap();
        port_source
            .expand_frontier(&mut source.raw_graph, &[start])
            .unwrap();
        let first = source
            .raw_graph
            .nodes()
            .find(|node| node.node_id == HashId::convert_str("x"))
            .unwrap();
        port_source
            .expand_frontier(&mut source.raw_graph, &[first])
            .unwrap();
        let junctions = source
            .raw_graph
            .nodes()
            .filter(|node| {
                node.sequence_start == node.sequence_end && !gen_core::is_terminal(node.node_id)
            })
            .collect::<Vec<_>>();
        assert!(!junctions.is_empty());
        source.resolve_junction_frontier().unwrap();
        for junction in junctions {
            assert!(
                !source
                    .port_source
                    .as_ref()
                    .unwrap()
                    .is_frontier(junction, Direction::Incoming)
            );
            assert!(
                !source
                    .port_source
                    .as_ref()
                    .unwrap()
                    .is_frontier(junction, Direction::Outgoing)
            );
        }
        source.refresh_projection(&mut graph);
        assert!(
            graph
                .nodes()
                .all(|node| node.sequence_start != node.sequence_end
                    || gen_core::is_terminal(node.node_id))
        );
    }

    #[test]
    fn test_expand_frontier_pulls_in_a_node_neighborhood_from_sql() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("graph.db");
        let block_group_id = setup_chain_block_group(&db_path);

        let mut source = ProjectedGraphSource::new(db_path, block_group_id);
        let mut graph = ProjectedGraph::default();
        let anchor = graph_node("y");
        graph.add_node(anchor);
        assert!(source.is_frontier(anchor, Direction::Outgoing));
        assert!(source.is_frontier(anchor, Direction::Incoming));

        source.expand_frontier(&mut graph, &[anchor]).unwrap();

        assert!(graph.contains_edge(graph_node("x"), anchor));
        assert!(graph.contains_edge(anchor, graph_node("z")));
        assert!(!source.is_frontier(anchor, Direction::Outgoing));
        assert!(!source.is_frontier(anchor, Direction::Incoming));
        assert!(
            source.is_frontier(graph_node("z"), Direction::Outgoing),
            "completing y should stop at its own neighbors"
        );
    }

    /// Build a tiny on-disk circular `start -> x -> y -> z -> end`, `z -> x` (real closure),
    /// `end -> start` (GFA-import synthetic marker) block group - the shape
    /// `discard_circular_marker_edge` is meant to see: two distinct closing edges, only one of
    /// which is the marker that should be dropped. Also returns the linear chain's edge ids in
    /// order, ready to store as a path.
    pub(crate) fn setup_circular_block_group(db_path: &std::path::Path) -> (HashId, Vec<HashId>) {
        setup_circular_labelled_chain_block_group(db_path, &["x", "y", "z"])
    }

    /// [`setup_labelled_chain_block_group`] closed into a circle: a real edge from the last
    /// node back to the first, plus the `PATH_END -> PATH_START` circular marker.
    fn setup_circular_labelled_chain_block_group(
        db_path: &std::path::Path,
        labels: &[&str],
    ) -> (HashId, Vec<HashId>) {
        let (block_group_id, chain_edge_ids) = setup_labelled_chain_block_group(db_path, labels);
        let conn = get_connection(db_path).unwrap();
        let real_closure = Edge::create(
            &conn,
            HashId::convert_str(labels.last().expect("should have at least one label")),
            5,
            Strand::Forward,
            HashId::convert_str(labels[0]),
            0,
            Strand::Forward,
        )
        .unwrap();
        let marker = Edge::create(
            &conn,
            PATH_END_NODE_ID,
            0,
            Strand::Forward,
            PATH_START_NODE_ID,
            0,
            Strand::Forward,
        )
        .unwrap();
        BlockGroupEdge::bulk_create(
            &conn,
            &[real_closure, marker]
                .iter()
                .map(|edge| BlockGroupEdgeData {
                    block_group_id,
                    edge_id: edge.id,
                    chromosome_index: 0,
                    phased: 0,
                })
                .collect::<Vec<_>>(),
        );
        (block_group_id, chain_edge_ids)
    }

    #[test]
    fn test_expand_frontier_discards_marker_and_sentinel_attachment_edges() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("graph.db");
        let (block_group_id, _) = setup_circular_block_group(&db_path);

        let mut source = ProjectedGraphSource::new(db_path, block_group_id);
        let mut graph = ProjectedGraph::default();
        graph.add_node(graph_node("y"));
        crawl_everything(&mut source, &mut graph);

        let end = GraphNode {
            node_id: PATH_END_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        let x = GraphNode {
            node_id: HashId::convert_str("x"),
            sequence_start: 0,
            sequence_end: 5,
        };
        let z = GraphNode {
            node_id: HashId::convert_str("z"),
            sequence_start: 0,
            sequence_end: 5,
        };
        assert!(
            !graph.contains_edge(end, start),
            "the synthetic PATH_END -> PATH_START marker should be discarded"
        );
        assert!(
            graph.contains_edge(z, x),
            "the real z -> x closure edge should be kept untouched, like any other edge"
        );
        assert!(
            !graph.contains_edge(start, x) && !graph.contains_edge(z, end),
            "the start/end sentinels' own attachment edges should be discarded too, so a \
             circular block group never draws the start/end glyphs at all"
        );
    }

    #[test]
    fn test_seed_block_group_graph_anchors_on_the_real_first_node_for_a_circular_block_group() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("graph.db");
        let (block_group_id, _) = setup_circular_block_group(&db_path);
        let conn = get_connection(&db_path).unwrap();

        let seed = seed_block_group_graph(&conn, &block_group_id);

        let x = GraphNode {
            node_id: HashId::convert_str("x"),
            sequence_start: 0,
            sequence_end: 5,
        };
        assert_eq!(
            seed.nodes().collect::<Vec<_>>(),
            vec![x],
            "a circular block group should seed on its real first node, not PATH_START, since \
             PATH_START has no edges left once the crawl discards its attachment edge"
        );
    }

    #[test]
    fn test_seed_block_group_graph_anchors_on_path_start_for_a_linear_block_group() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("graph.db");
        let block_group_id = setup_chain_block_group(&db_path);
        let conn = get_connection(&db_path).unwrap();

        let seed = seed_block_group_graph(&conn, &block_group_id);

        assert_eq!(
            seed.nodes().collect::<Vec<_>>(),
            vec![start_sentinel()],
            "an ordinary (non-circular) block group should seed on PATH_START as before"
        );
    }

    #[test]
    fn test_layout_engine_crawls_a_lazily_loaded_graph() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("graph.db");
        let block_group_id = setup_chain_block_group(&db_path);
        let source = ProjectedGraphSource::new(db_path, block_group_id);

        // Seed the graph with only the anchor - everything else must come from `source`.
        let mut graph = GenGraph::new();
        let anchor = GraphNode {
            node_id: HashId::convert_str("y"),
            sequence_start: 0,
            sequence_end: 5,
        };
        graph.add_node(anchor);

        let mut engine = LayoutEngine::new_with_source(
            crate::views::junction_projection::project_seed(&graph),
            source,
        );
        let window = engine
            .window_for(anchor, 10)
            .expect("should crawl the whole chain via SQL");
        let data_nodes = window
            .graph
            .node_weights()
            .filter(|node| matches!(node.role, gen_tui::layout::NodeRole::Data(_)))
            .count();
        assert_eq!(
            data_nodes, 5,
            "start, x, y, z, end should all be crawled in"
        );
    }
}
