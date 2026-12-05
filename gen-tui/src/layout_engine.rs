use core::sync::atomic::{AtomicU64, Ordering};
use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
    sync::Arc,
};

use petgraph::{
    Direction,
    graph::NodeIndex,
    visit::{
        GraphBase, IntoEdgeReferences, IntoEdges, IntoNeighborsDirected, IntoNodeIdentifiers,
        NodeCount, NodeIndexable, Visitable,
    },
};

use crate::{
    assembly::{AssembledLayout, assemble_window},
    crawl::{
        BuiltWindow, EagerSource, EdgePortsFn, GraphCursor, GraphSource, OrderHintFn,
        ReplicateNodesFn, StructuralSubgraph, WindowOptions, WormholeDoor, build_window_graph,
        crawl_batch, subgraph_for,
    },
    layout_mode::LayoutMode,
};

/// Identifies one batch: a chunk of the domain graph claimed by a single crawl. Batches never
/// overlap, and a node keeps its batch for the engine's whole lifetime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BatchId(usize);

/// The nodes one crawl claimed, in domain order, and the node it started from.
#[derive(Clone)]
struct Batch<NodeId> {
    anchor: NodeId,
    members: Vec<NodeId>,
    prepared: Option<StructuralSubgraph<NodeId>>,
}

/// Callback through which a domain source supplies a fully projected structural batch.
pub(crate) type BatchPreparer<G, S> =
    fn(
        <G as GraphBase>::NodeId,
        usize,
        &mut G,
        &mut S,
        &dyn Fn(<G as GraphBase>::NodeId) -> bool,
    ) -> Result<StructuralSubgraph<<G as GraphBase>::NodeId>, String>;

/// Source of [`LoadedWorld::revision`]. Process-wide rather than per engine, so a view state
/// that outlives its engine (a viewer switching block groups) never mistakes a new engine's
/// world for the one it last built geometry from.
static NEXT_WORLD_REVISION: AtomicU64 = AtomicU64::new(0);

/// One batch's immutable structural world. Geometry is deliberately absent: each view applies
/// its own renderer and gaps to `layout` and caches the result against `revision` (see
/// `GraphViewState`), then places it with its own area and camera every frame.
#[derive(Clone)]
pub struct LoadedWorld<NodeId> {
    batch: BatchId,
    /// Unique to this build of the world. A batch evicted from the cache and rebuilt later gets
    /// a new revision.
    revision: u64,
    anchor: NodeId,
    members: HashSet<NodeId>,
    layout: AssembledLayout,
}

impl<NodeId: Copy + Eq + Hash> LoadedWorld<NodeId> {
    /// The batch this world renders.
    pub fn batch(&self) -> BatchId {
        self.batch
    }

    /// Identifies this build of the world: equal revisions always mean an identical `layout`.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The node the batch's crawl started from.
    pub fn anchor(&self) -> NodeId {
        self.anchor
    }

    /// Return whether `node` is a structural member of this world.
    pub fn contains(&self, node: NodeId) -> bool {
        self.members.contains(&node)
    }

    /// Iterate over the exact domain-node membership.
    pub fn members(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.members.iter().copied()
    }

    /// Return the neutral assembled layout views build their geometry from.
    pub fn layout(&self) -> &AssembledLayout {
        &self.layout
    }
}

/// Nodes per viewport column in the budget for the breadth-first crawl that claims a new batch
/// (see `crawl::crawl_batch`). One node per column keeps a batch roughly a screen wide at the
/// most zoomed-out level, where a node takes a single cell. A smaller viewport claims smaller
/// batches.
const NEIGHBORHOOD_NODES_PER_COLUMN: usize = 1;
/// Floor under the derived budget, so a momentarily zero-width (uninitialized) viewport still
/// produces a usable window instead of degenerating to just the anchor node.
const MIN_NEIGHBORHOOD_NODE_BUDGET: usize = 10;

/// Maximum number of batch layouts kept in `LayoutEngine::world_cache`. A batch's Sugiyama
/// structure is cheap to rebuild from its stored members (bounded by the batch size, not by the
/// size of the whole graph), so this only needs to be big enough to make redrawing an unchanged
/// window free.
const WORLD_CACHE_CAPACITY: usize = 8;

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StructuralBuildCounts {
    pub crawl: usize,
    pub(crate) sugiyama: usize,
    pub assembly: usize,
}

/// Owns the domain graph, the batches it has been carved into so far, and a small LRU of their
/// built worlds. Multiple views consume the same active world without structural rebuilding.
///
/// The graph is rendered one batch at a time. Each crawl claims a fixed-size chunk of nodes no
/// other batch owns; wherever a batch borders another batch, or nodes nobody has claimed yet,
/// its window shows a wormhole door. Stepping through a door into claimed territory reopens that
/// batch; stepping into unclaimed territory claims a new one.
///
/// `S` is how the engine grows `graph` on demand when a crawl reaches a frontier node - see
/// [`crate::crawl::GraphSource`]. It defaults to [`EagerSource`], a no-op, for the common case
/// of an already-fully-loaded graph; a lazily-loaded graph plugs in its own source via
/// [`LayoutEngine::new_with_source`] instead.
#[derive(Clone)]
pub struct LayoutEngine<G, S = EagerSource>
where
    G: GraphBase,
{
    graph: G,
    source: S,
    batch_preparer: Option<BatchPreparer<G, S>>,
    /// Anchor `ensure_initial_world` should open on instead of [`Self::default_anchor`]'s
    /// structural "index 0" guess - set by [`Self::set_preferred_initial_anchor`]. gen-tui has
    /// no notion of a domain-meaningful "start" (that's caller-specific, e.g. a sequence
    /// graph's `PATH_START` sentinel), so a caller that knows one sets it explicitly instead of
    /// this crate reordering the graph to fake a structural index for it.
    preferred_initial_anchor: Option<G::NodeId>,
    /// How to read the sides an edge attaches to; edges attach east to west when unset. See
    /// [`Self::set_edge_ports`].
    edge_ports: Option<EdgePortsFn<G>>,
    /// The left to right order a caller wants for the nodes it knows one for; see
    /// [`Self::set_order_hint`].
    order_hint: Option<Arc<OrderHintFn<G>>>,
    /// The layout mode the worlds in `world_cache` were built for; see [`Self::set_layout_mode`].
    layout_mode: LayoutMode,
    /// Which nodes windows draw once per neighbor; see [`Self::set_replicate_nodes`].
    replicate_nodes: Option<Arc<ReplicateNodesFn<G>>>,
    /// Every batch claimed so far, indexed by `BatchId`.
    batches: Vec<Batch<G::NodeId>>,
    /// Which batch each claimed node belongs to.
    batch_of: HashMap<G::NodeId, BatchId>,
    /// Recently-built worlds, in recency order (front = least recently used).
    world_cache: Vec<LoadedWorld<G::NodeId>>,
    active_batch: Option<BatchId>,
    #[cfg(test)]
    build_counts: StructuralBuildCounts,
}

/// Constructors for the common case: `graph` is already fully loaded, so the engine never
/// needs to grow it and uses the no-op [`EagerSource`].
impl<G> LayoutEngine<G, EagerSource>
where
    G: GraphBase + NodeIndexable + NodeCount + Visitable,
    G::NodeId: Copy + Eq + Hash + Ord + 'static,
    G::EdgeId: Clone,
    for<'b> &'b G: GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNodeIdentifiers<NodeId = G::NodeId>
        + IntoEdgeReferences<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNeighborsDirected<NodeId = G::NodeId>
        + IntoEdges,
    for<'b> &'b G::NodeId: Hash + Ord,
    for<'b> &'b G::EdgeId: Clone,
{
    /// Create a new LayoutEngine starting from an already-loaded graph. Backward
    /// (cycle-closing) edges, if any, are auto-detected per window as it is built - see
    /// `crawl::build_window_graph`.
    pub fn new(graph: G) -> Self {
        Self::new_with_source(graph, EagerSource)
    }
}

impl<G, S> LayoutEngine<G, S>
where
    G: GraphBase + NodeIndexable + NodeCount + Visitable,
    G::NodeId: Copy + Eq + Hash + Ord + 'static,
    G::EdgeId: Clone,
    for<'b> &'b G: GraphBase<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNodeIdentifiers<NodeId = G::NodeId>
        + IntoEdgeReferences<NodeId = G::NodeId, EdgeId = G::EdgeId>
        + IntoNeighborsDirected<NodeId = G::NodeId>
        + IntoEdges,
    for<'b> &'b G::NodeId: Hash + Ord,
    for<'b> &'b G::EdgeId: Clone,
    S: GraphSource<G>,
{
    /// Create a new LayoutEngine that lazily grows `graph` via `source` whenever a crawl
    /// needs to go past a frontier node - see [`crate::crawl::GraphSource`]. Backward
    /// (cycle-closing) edges, if any, are auto-detected per window.
    pub fn new_with_source(graph: G, source: S) -> Self {
        Self {
            graph,
            source,
            batch_preparer: None,
            preferred_initial_anchor: None,
            edge_ports: None,
            order_hint: None,
            layout_mode: LayoutMode::default(),
            replicate_nodes: None,
            batches: Vec::new(),
            batch_of: HashMap::new(),
            world_cache: Vec::new(),
            active_batch: None,
            #[cfg(test)]
            build_counts: StructuralBuildCounts::default(),
        }
    }

    /// Read the sides each edge attaches to with `edge_ports`, so an edge that does not run east
    /// to west is carried around its nodes by lateral bend nodes. Set it before the first world
    /// is built: worlds already built keep the ports they were built with.
    pub fn set_edge_ports(&mut self, edge_ports: EdgePortsFn<G>) {
        self.edge_ports = Some(edge_ports);
    }

    /// Lay out the nodes `order_hint` answers for in the order it gives, left to right, instead
    /// of the order cycle removal picks. Set it before the first world is built.
    pub fn set_order_hint(&mut self, order_hint: Arc<OrderHintFn<G>>) {
        self.order_hint = Some(order_hint);
    }

    /// Build worlds for `layout_mode`. Only a curved layout lays an edge and its same-sided reverse
    /// out as one, so the window graphs differ and a change of layout mode drops the cached worlds
    /// and rebuilds the active one.
    pub(crate) fn set_layout_mode(&mut self, layout_mode: LayoutMode) {
        if layout_mode == self.layout_mode {
            return;
        }
        self.layout_mode = layout_mode;
        self.world_cache.clear();
        if let Some(batch) = self.active_batch
            && let Err(error) = self.activate_batch(batch)
        {
            log::error!("LayoutEngine: rebuilding the world for {layout_mode:?} failed: {error}");
        }
    }

    /// Show every node `replicate_nodes` picks, such as a sequence graph's start and end
    /// sentinels, as one copy per neighbor instead of a single node, so each path out of (or into)
    /// it reads as its own line. Only the layout changes: the domain graph, batch membership and
    /// node identity do not. A copy renders its original node's content and takes over the edges
    /// to its one neighbor. A node with fewer than two neighbors is drawn as usual, and a window
    /// without picked nodes is laid out exactly as before. Replication runs on the finished
    /// window graph, doors included, so a door is just another neighbor: a picked node cut off
    /// from some of its neighbors by the window edge gets a copy per door, and one with a single
    /// door and no other neighbor is left alone. The caller decides what to pick, so the layout
    /// knows nothing about sources, sinks or sentinels.
    ///
    /// Interaction policy: copies are excluded from navigation altogether. They are drawn, but
    /// never enter the frame index, so the cursor, hit testing and arrow-key navigation skip
    /// them. Camera placement, highlights and edge routes that look a node up by identity
    /// resolve to its left-most copy (lowest x, then lowest row). A door hanging off a replicated
    /// node is a cursor stop like any other door, reached from its neighbors in the layer.
    ///
    /// Every cached world is dropped and the active world rebuilt; batches are kept.
    pub fn set_replicate_nodes(
        &mut self,
        replicate_nodes: Option<Arc<ReplicateNodesFn<G>>>,
    ) -> Result<(), String> {
        self.replicate_nodes = replicate_nodes;
        self.world_cache.clear();
        match self.active_batch {
            Some(batch) => self.activate_batch(batch),
            None => Ok(()),
        }
    }

    /// Get a reference to the original domain graph.
    pub fn graph(&self) -> &G {
        &self.graph
    }

    /// The source that grows [`Self::graph`], for callers that need to know which of its nodes
    /// still have unloaded edges (see [`crate::crawl::GraphSource::is_frontier`]).
    pub fn source(&self) -> &S {
        &self.source
    }

    /// The source and the graph it grows, for a caller that adds a node the crawl hasn't
    /// reached yet (e.g. a position gone to directly) so a batch can then be claimed around it.
    pub fn source_and_graph_mut(&mut self) -> (&mut S, &mut G) {
        (&mut self.source, &mut self.graph)
    }

    /// Accept a source-specific projected batch preparation function. It supplies stable
    /// projected members, edges, and doors; this engine only claims and lays out that batch.
    pub fn set_batch_preparer(&mut self, preparer: BatchPreparer<G, S>) {
        self.batch_preparer = Some(preparer);
    }

    /// The node budget for a new batch claimed while the viewport is the given width
    /// (columns). See `NEIGHBORHOOD_NODES_PER_COLUMN`.
    pub fn neighborhood_node_budget(&self, viewport_width: usize) -> usize {
        (viewport_width * NEIGHBORHOOD_NODES_PER_COLUMN).max(MIN_NEIGHBORHOOD_NODE_BUDGET)
    }

    /// Pick a default anchor: the domain graph's own lowest-index node. Deliberately not a
    /// "true" topologically-first node - that would need a whole-graph rank pass, which this
    /// engine never runs. `O(1)`: no scan, not even an in-degree check.
    pub fn default_anchor(&self) -> Option<G::NodeId> {
        if <G as NodeCount>::node_count(&self.graph) == 0 {
            return None;
        }
        Some(<G as NodeIndexable>::from_index(&self.graph, 0))
    }

    /// Record the anchor `ensure_initial_world` should open on, overriding
    /// [`Self::default_anchor`]'s structural guess. Callers that know a domain-meaningful
    /// starting point (e.g. a sequence graph's start sentinel) set it once after construction
    /// instead of gen-tui reordering the graph to fake a matching structural index for it.
    pub fn set_preferred_initial_anchor(&mut self, anchor: G::NodeId) {
        self.preferred_initial_anchor = Some(anchor);
    }

    /// Ensure the graph has an active world, claiming the first batch with a budget fixed from
    /// `viewport_width` only when none is active yet. Prefers
    /// [`Self::set_preferred_initial_anchor`]'s choice, falling back to [`Self::default_anchor`].
    pub(crate) fn ensure_initial_world(
        &mut self,
        viewport_width: usize,
    ) -> Result<Option<BatchId>, String> {
        if let Some(batch) = self.active_batch {
            return Ok(Some(batch));
        }
        let Some(anchor) = self
            .preferred_initial_anchor
            .or_else(|| self.default_anchor())
        else {
            return Ok(None);
        };
        let budget = self.neighborhood_node_budget(viewport_width);
        self.activate_batch_containing(anchor, budget).map(Some)
    }

    /// Make the batch containing `node` active, claiming a new batch of up to `node_budget`
    /// nodes around it if no batch owns it yet. Failed construction leaves the previous active
    /// world unchanged.
    pub fn activate_batch_containing(
        &mut self,
        node: G::NodeId,
        node_budget: usize,
    ) -> Result<BatchId, String> {
        if let Some(&batch) = self.batch_of.get(&node) {
            self.activate_batch(batch)?;
            return Ok(batch);
        }

        let batch_of = &self.batch_of;
        let prepared = if let Some(prepare) = self.batch_preparer {
            Some(prepare(
                node,
                node_budget,
                &mut self.graph,
                &mut self.source,
                &|candidate| batch_of.contains_key(&candidate),
            )?)
        } else {
            None
        };
        let members = if let Some(batch) = &prepared {
            batch.nodes.clone()
        } else {
            crawl_batch(
                node,
                node_budget,
                &mut GraphCursor::new(&mut self.graph, &mut self.source),
                &|candidate| batch_of.contains_key(&candidate),
            )?
        };
        #[cfg(test)]
        {
            self.build_counts.crawl += 1;
        }
        let batch = BatchId(self.batches.len());
        for &member in &members {
            self.batch_of.insert(member, batch);
        }
        self.batches.push(Batch {
            anchor: node,
            members,
            prepared,
        });
        self.activate_batch(batch)?;
        Ok(batch)
    }

    /// Make `batch` active, rebuilding its world from its stored members if the LRU evicted
    /// it. Rebuilding never crawls: a member's edges were fully loaded when it was claimed, so
    /// the same members always yield the same window.
    pub(crate) fn activate_batch(&mut self, batch: BatchId) -> Result<(), String> {
        if let Some(position) = self
            .world_cache
            .iter()
            .position(|world| world.batch == batch)
        {
            let world = self.world_cache.remove(position);
            self.world_cache.push(world);
            self.active_batch = Some(batch);
            return Ok(());
        }

        let Batch {
            anchor,
            members,
            prepared,
        } = self
            .batches
            .get(batch.0)
            .cloned()
            .ok_or_else(|| format!("unknown batch {batch:?}"))?;
        let mut subgraph = prepared.unwrap_or_else(|| subgraph_for(anchor, members, &self.graph));
        if let Some(edge_ports) = self.edge_ports {
            subgraph.assign_edge_ports(&self.graph, edge_ports);
        }
        let BuiltWindow {
            window,
            domain_edges,
            mirrors,
        } = build_window_graph(
            &subgraph,
            &self.graph,
            &WindowOptions {
                order_hint: self.order_hint.as_deref(),
                replicate_nodes: self.replicate_nodes.as_deref(),
                layout_mode: self.layout_mode,
            },
        )?;
        #[cfg(test)]
        {
            self.build_counts.sugiyama += 1;
        }
        let mut layout = assemble_window(&window).ok_or_else(|| {
            "assemble_window produced no window for a loaded neighborhood".to_string()
        })?;
        #[cfg(test)]
        {
            self.build_counts.assembly += 1;
        }
        let to_node_index = |node_id: G::NodeId| {
            NodeIndex::new(<G as NodeIndexable>::to_index(&self.graph, node_id))
        };
        layout.wormhole_doors = subgraph
            .wormhole_doors
            .iter()
            .map(|edge| WormholeDoor {
                boundary: to_node_index(edge.boundary),
                target: to_node_index(edge.target),
                side: edge.side,
            })
            .collect();
        layout.domain_edges = domain_edges;
        layout.mirrors = mirrors;

        self.world_cache.push(LoadedWorld {
            batch,
            revision: NEXT_WORLD_REVISION.fetch_add(1, Ordering::Relaxed),
            anchor,
            members: subgraph.nodes.iter().copied().collect(),
            layout,
        });
        self.active_batch = Some(batch);
        while self.world_cache.len() > WORLD_CACHE_CAPACITY {
            let Some(position) = self
                .world_cache
                .iter()
                .position(|world| Some(world.batch) != self.active_batch)
            else {
                break;
            };
            self.world_cache.remove(position);
        }
        Ok(())
    }

    /// The batch whose world is active.
    pub fn active_batch(&self) -> Option<BatchId> {
        self.active_batch
    }

    /// Return the active immutable structural world.
    pub fn active_world(&self) -> Option<&LoadedWorld<G::NodeId>> {
        let batch = self.active_batch?;
        self.world_cache.iter().find(|world| world.batch == batch)
    }

    /// Return whether `node` belongs to the active structural world.
    pub fn active_contains(&self, node: G::NodeId) -> bool {
        self.active_world()
            .is_some_and(|world| world.contains(node))
    }

    #[cfg(test)]
    pub(crate) fn structural_build_counts(&self) -> StructuralBuildCounts {
        self.build_counts
    }

    /// Compatibility helper that activates the batch containing `anchor` and returns a layout
    /// clone. Persistent views should consume [`Self::active_world`] instead.
    pub fn window_for(
        &mut self,
        anchor: G::NodeId,
        node_budget: usize,
    ) -> Result<AssembledLayout, String> {
        self.activate_batch_containing(anchor, node_budget)?;
        self.active_world()
            .map(|world| world.layout.clone())
            .ok_or_else(|| "activated world is missing from the cache".to_string())
    }

    /// The batch that claimed `node`, if any has.
    pub fn batch_of(&self, node: G::NodeId) -> Option<BatchId> {
        self.batch_of.get(&node).copied()
    }

    /// Whether `to` is a direct successor of `from` in the domain graph (an outgoing edge
    /// `from -> to`), as opposed to a predecessor (`to -> from`). `from` and `to` are always
    /// directly adjacent when this matters in practice - click-to-teleport calls this on a
    /// boundary node and its off-screen wormhole target, which are adjacent by construction
    /// (that's what makes them an wormhole-door pair) - so this is an `O(degree)` local check,
    /// no whole-graph rank axis needed to answer "is the target ahead of or behind `from`."
    pub fn is_successor(&self, from: G::NodeId, to: G::NodeId) -> bool {
        self.graph
            .neighbors_directed(from, Direction::Outgoing)
            .any(|neighbor| neighbor == to)
    }
}

#[cfg(test)]
mod tests {
    use petgraph::graph::{EdgeIndex, NodeIndex};

    use crate::{
        edge_ports::{EdgePorts, NodeSide},
        layout::NodeRole,
        layout_engine::{LayoutEngine, StructuralBuildCounts, WORLD_CACHE_CAPACITY},
        layout_mode::LayoutMode,
        testing::mocks::{MockDomainGraph, TestGraphs, replicate_sources_and_sinks},
    };

    /// Wide, shallow graphs must remain bounded by the node budget.
    #[test]
    fn test_window_for_bounds_wide_shallow_graph() {
        let mut domain_graph = MockDomainGraph::default();
        const RANKS: usize = 4;
        const WIDTH: usize = 150;
        let mut layers: Vec<Vec<NodeIndex<u32>>> = Vec::new();
        for _ in 0..RANKS {
            let layer: Vec<NodeIndex<u32>> =
                (0..WIDTH).map(|_| domain_graph.add_node(())).collect();
            layers.push(layer);
        }
        // Wide fan-out/fan-in between ranks, not a clean one-to-one chain - closer to a real
        // assembly graph's branching than a linear stand-in would be.
        for rank in 0..RANKS - 1 {
            for (i, &source) in layers[rank].iter().enumerate() {
                for offset in 0..3 {
                    let target = layers[rank + 1][(i + offset) % WIDTH];
                    domain_graph.add_edge(source, target, ());
                }
            }
        }
        let total_nodes = RANKS * WIDTH;

        let mut engine = LayoutEngine::new(domain_graph);
        let anchor = layers[0][0];
        let node_budget = engine.neighborhood_node_budget(120);

        let window = engine
            .window_for(anchor, node_budget)
            .expect("should build a wide, shallow window");
        let data_node_count = window
            .graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .count();

        assert!(
            data_node_count <= node_budget,
            "assembled window ({data_node_count} nodes) must not exceed the requested budget ({node_budget})"
        );
        assert!(
            data_node_count < total_nodes / 2,
            "the crawl must not degenerate into pulling in most of a wide/shallow graph: \
             got {data_node_count} of {total_nodes} total nodes"
        );
    }

    #[test]
    fn test_active_world_retrieval_does_not_repeat_structural_work() {
        let domain_graph = TestGraphs::domain_complex_dag();
        let mut engine = LayoutEngine::new(domain_graph);
        let batch = engine
            .ensure_initial_world(80)
            .expect("should build an initial world")
            .expect("should have an initial world");

        let once = StructuralBuildCounts {
            crawl: 1,
            sugiyama: 1,
            assembly: 1,
        };
        assert_eq!(engine.structural_build_counts(), once);

        for _ in 0..5 {
            assert_eq!(engine.active_batch(), Some(batch));
            assert!(engine.active_world().is_some());
            engine
                .activate_batch(batch)
                .expect("should reactivate the cached world");
        }
        assert_eq!(engine.structural_build_counts(), once);
    }

    fn chain(length: usize) -> (MockDomainGraph, Vec<NodeIndex<u32>>) {
        let mut graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..length).map(|_| graph.add_node(())).collect();
        for pair in nodes.windows(2) {
            graph.add_edge(pair[0], pair[1], ());
        }
        (graph, nodes)
    }

    /// The chain position just past the last node `batch` claimed.
    fn index_after(
        engine: &LayoutEngine<MockDomainGraph>,
        nodes: &[NodeIndex<u32>],
        batch: super::BatchId,
    ) -> usize {
        nodes
            .iter()
            .rposition(|node| engine.batch_of(*node) == Some(batch))
            .expect("the batch should own at least its anchor")
            + 1
    }

    #[test]
    fn test_batches_never_overlap() {
        let (graph, nodes) = chain(12);
        let mut engine = LayoutEngine::new(graph);
        let first = engine
            .activate_batch_containing(nodes[0], 4)
            .expect("should claim the first batch");
        let next = index_after(&engine, &nodes, first);

        let second = engine
            .activate_batch_containing(nodes[next], 6)
            .expect("should claim a batch next to the first");

        assert_ne!(first, second);
        for &node in &nodes[..next] {
            assert_eq!(engine.batch_of(node), Some(first));
            assert!(
                !engine.active_contains(node),
                "a new batch should never take a node another batch already owns"
            );
        }
    }

    #[test]
    fn test_claimed_node_reopens_its_batch_without_crawling() {
        let (graph, nodes) = chain(12);
        let mut engine = LayoutEngine::new(graph);
        let first = engine
            .activate_batch_containing(nodes[0], 3)
            .expect("should claim the first batch");
        let next = index_after(&engine, &nodes, first);
        engine
            .activate_batch_containing(nodes[next], 3)
            .expect("should claim the second batch");

        assert_eq!(
            engine.active_world().and_then(|world| {
                world
                    .layout()
                    .wormhole_doors
                    .iter()
                    .find(|edge| edge.target == nodes[next - 1])
                    .map(|edge| edge.boundary)
            }),
            Some(nodes[next]),
            "the second batch should show a door back into the first"
        );
        let crawls = engine.structural_build_counts().crawl;
        assert_eq!(
            engine
                .activate_batch_containing(nodes[next - 1], 3)
                .expect("should return to the first batch"),
            first
        );
        assert!(engine.active_contains(nodes[0]));
        assert_eq!(engine.structural_build_counts().crawl, crawls);
    }

    #[test]
    fn test_evicted_batch_rebuilds_from_its_members_without_crawling() {
        let (graph, nodes) = chain(WORLD_CACHE_CAPACITY + 2);
        let mut engine = LayoutEngine::new(graph);
        let first = engine
            .activate_batch_containing(nodes[0], 1)
            .expect("should claim the first batch");
        for &anchor in &nodes[1..=WORLD_CACHE_CAPACITY] {
            engine
                .activate_batch_containing(anchor, 1)
                .expect("should claim a small batch");
        }
        assert_eq!(engine.world_cache.len(), WORLD_CACHE_CAPACITY);
        assert!(!engine.world_cache.iter().any(|world| world.batch == first));
        let counts_before = engine.structural_build_counts();

        engine
            .activate_batch(first)
            .expect("should rebuild the evicted batch");

        assert_eq!(engine.active_batch(), Some(first));
        assert!(engine.active_contains(nodes[0]));
        let counts_after = engine.structural_build_counts();
        assert_eq!(counts_after.crawl, counts_before.crawl);
        assert_eq!(counts_after.assembly, counts_before.assembly + 1);
    }

    /// Start 0 -> {1, 2} -> end 3.
    fn diamond() -> (MockDomainGraph, Vec<NodeIndex<u32>>) {
        let mut graph = MockDomainGraph::default();
        let nodes: Vec<_> = (0..4).map(|_| graph.add_node(())).collect();
        for (source, target) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
            graph.add_edge(nodes[source], nodes[target], ());
        }
        (graph, nodes)
    }

    fn copies_in_world(engine: &LayoutEngine<MockDomainGraph>, node: NodeIndex<u32>) -> usize {
        engine
            .active_world()
            .expect("should have an active world")
            .layout()
            .graph
            .node_weights()
            .filter(|layout_node| layout_node.role == NodeRole::Data(node))
            .count()
    }

    #[test]
    fn test_changing_the_replicated_nodes_rebuilds_the_active_world() {
        let (graph, nodes) = diamond();
        let mut engine = LayoutEngine::new(graph);
        engine
            .activate_batch_containing(nodes[0], 10)
            .expect("should claim the batch");
        let revision = engine
            .active_world()
            .expect("should have a world")
            .revision();
        assert_eq!(copies_in_world(&engine, nodes[0]), 1);

        let replicate = replicate_sources_and_sinks(engine.graph());
        engine
            .set_replicate_nodes(replicate)
            .expect("should rebuild with replication");

        let world = engine.active_world().expect("should have a world");
        assert_ne!(world.revision(), revision, "the world is rebuilt");
        assert_eq!(copies_in_world(&engine, nodes[0]), 2);
        assert_eq!(copies_in_world(&engine, nodes[3]), 2);
        assert_eq!(copies_in_world(&engine, nodes[1]), 1);
        let replicas = world
            .layout()
            .graph
            .node_weights()
            .filter(|layout_node| layout_node.is_replica)
            .count();
        assert_eq!(replicas, 4);
        assert!(
            world
                .layout()
                .graph
                .node_weights()
                .all(|layout_node| !matches!(layout_node.role, NodeRole::Source | NodeRole::Sink)),
            "virtual source and sink nodes must be gone before assembly"
        );

        engine
            .set_replicate_nodes(None)
            .expect("should rebuild without replication");
        assert_eq!(copies_in_world(&engine, nodes[0]), 1);
        assert_eq!(
            engine.graph().node_count(),
            4,
            "the domain graph is untouched"
        );
        assert_eq!(engine.graph().edge_count(), 4);
    }

    #[test]
    fn test_replicating_nodes_keeps_batches_and_leaves_other_nodes_alone() {
        let (mut graph, nodes) = diamond();
        graph.add_edge(nodes[1], nodes[1], ());
        let mut engine = LayoutEngine::new(graph);
        let batch = engine
            .activate_batch_containing(nodes[0], 10)
            .expect("should claim the batch");

        let replicate = replicate_sources_and_sinks(engine.graph());
        engine
            .set_replicate_nodes(replicate)
            .expect("a self edge on an inner node is no obstacle");

        assert_eq!(engine.batch_of(nodes[3]), Some(batch));
        assert_eq!(engine.active_batch(), Some(batch));
        assert_eq!(copies_in_world(&engine, nodes[1]), 1);
    }

    fn east_to_east(_graph: &MockDomainGraph, _edge: &EdgeIndex) -> EdgePorts {
        EdgePorts::new(NodeSide::East, NodeSide::East)
    }

    /// Whichever way the graph is loaded, a curved engine lays an edge and its same-sided reverse
    /// out as one route, and a rectilinear engine lays out both.
    #[test]
    fn test_mirrored_edges_are_deduplicated_only_in_curved_mode() {
        for (layout_mode, expected_mirrors) in
            [(LayoutMode::Curved, 1), (LayoutMode::Rectilinear, 0)]
        {
            let mut graph = MockDomainGraph::new();
            let first = graph.add_node(());
            let second = graph.add_node(());
            graph.add_edge(first, second, ());
            graph.add_edge(second, first, ());
            let mut engine = LayoutEngine::new(graph);
            engine.set_edge_ports(east_to_east);
            engine.set_layout_mode(layout_mode);
            let anchor = engine.default_anchor().expect("should have graph nodes");
            let window = engine
                .window_for(anchor, 10)
                .expect("should build a window");
            assert_eq!(window.domain_edges.len(), 2, "{layout_mode:?}");
            assert_eq!(window.mirrors.len(), expected_mirrors, "{layout_mode:?}");
            assert_eq!(
                window.laid_out_edges().len(),
                2 - expected_mirrors,
                "{layout_mode:?}"
            );
        }
    }
}
