use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    hash::Hash,
};

use petgraph::{
    Direction,
    graph::NodeIndex,
    stable_graph::StableDiGraph,
    visit::{
        EdgeRef, GraphBase, IntoEdges, IntoNeighborsDirected, IntoNodeIdentifiers, NodeIndexable,
    },
};

pub use crate::source::{EagerSource, GraphSource};
use crate::{
    edge_plan::{MirroredEdges, plan_window_edges},
    edge_ports::{EdgePorts, PortedEdge},
    layout::WindowStructureBuilder,
    layout_mode::LayoutMode,
    window_graph::{WindowEdge, WindowGraph, WindowNode},
};

/// Where a node belongs in the order a caller wants the layout to read left to right, if the
/// caller has one. See `WindowOptions::order_hint`.
pub(crate) type OrderHintFn<G> = dyn Fn(<G as GraphBase>::NodeId) -> Option<i64> + Send + Sync;

/// Which nodes a window draws once per neighbor instead of once. See
/// `WindowOptions::replicate_nodes`.
pub(crate) type ReplicateNodesFn<G> = dyn Fn(<G as GraphBase>::NodeId) -> bool + Send + Sync;

/// How to read the ports of an edge from the graph that holds it.
pub(crate) type EdgePortsFn<G> = fn(&G, &<G as GraphBase>::EdgeId) -> EdgePorts;

/// The domain direction in which a wormhole door leaves its in-window boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DoorDirection {
    /// The off-window target is an incoming neighbor of the boundary node.
    Predecessor,
    /// The off-window target is an outgoing neighbor of the boundary node.
    Successor,
}

/// One wormhole door: an edge from an in-window boundary node to a node outside the window,
/// which is also the door's navigation target. Every such neighbor gets a door of its own, so a
/// door always leads to one specific node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WormholeDoor<NodeId> {
    /// The domain node inside the loaded window.
    pub boundary: NodeId,
    /// The off-window node the door leads to.
    pub target: NodeId,
    /// The domain direction from `boundary` toward `target`.
    pub side: DoorDirection,
}

impl<NodeId> WormholeDoor<NodeId> {
    /// Construct a door to a missing incoming neighbor.
    pub fn predecessor(boundary: NodeId, target: NodeId) -> Self {
        Self {
            boundary,
            target,
            side: DoorDirection::Predecessor,
        }
    }

    /// Construct a door to a missing outgoing neighbor.
    pub fn successor(boundary: NodeId, target: NodeId) -> Self {
        Self {
            boundary,
            target,
            side: DoorDirection::Successor,
        }
    }
}

impl<NodeId: Copy> WormholeDoor<NodeId> {
    /// The domain edge the door's segments carry, running the way the domain graph does. A door
    /// stands for every edge between its two nodes in that direction, so it names no sides of its
    /// own and takes the default ones.
    pub(crate) fn domain_edge(&self) -> PortedEdge<NodeId> {
        let (source, target) = match self.side {
            DoorDirection::Predecessor => (self.target, self.boundary),
            DoorDirection::Successor => (self.boundary, self.target),
        };
        PortedEdge::new(source, target, EdgePorts::default())
    }
}

/// The domain graph paired with its lazy-loading source for the duration of a crawl - bundled
/// so the crawl functions below take one "the graph, however it gets loaded" parameter instead
/// of two.
pub struct GraphCursor<'a, G, S> {
    graph: &'a mut G,
    source: &'a mut S,
}

impl<'a, G, S> GraphCursor<'a, G, S>
where
    G: GraphBase,
    S: GraphSource<G>,
{
    pub fn new(graph: &'a mut G, source: &'a mut S) -> Self {
        Self { graph, source }
    }

    /// Borrow the underlying domain graph for reads that don't need to trigger loading.
    pub fn graph(&self) -> &G {
        self.graph
    }

    /// Make sure every node in `nodes` carries all its edges on both sides, in one request to
    /// the source for whichever of them are still frontier.
    fn complete(&mut self, nodes: &[G::NodeId]) -> Result<(), String>
    where
        G::NodeId: Copy,
    {
        let frontier: Vec<G::NodeId> = nodes
            .iter()
            .copied()
            .filter(|node| {
                self.source.is_frontier(*node, Direction::Outgoing)
                    || self.source.is_frontier(*node, Direction::Incoming)
            })
            .collect();
        if !frontier.is_empty() {
            self.source
                .expand_frontier(self.graph, &frontier)
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }
}

/// A size-independent window selected by [`neighborhood`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralSubgraph<NodeId> {
    /// The anchor the window is centered on.
    pub anchor: NodeId,
    /// The windowed nodes, sorted by domain index - purely for deterministic, repeatable
    /// window construction; `build_window_graph` only ever reads `node_id` from these in
    /// order, not the sort key itself.
    pub nodes: Vec<NodeId>,
    /// Domain edges `(source, target)` with both endpoints inside the window.
    pub edges: Vec<(NodeId, NodeId)>,
    /// The ports of every edge between a node pair, for pairs whose edges do not all attach
    /// east to west. A pair missing here has the default ports. See
    /// `StructuralSubgraph::assign_edge_ports`.
    pub edge_ports: BTreeMap<(NodeId, NodeId), Vec<EdgePorts>>,
    /// One wormhole door per edge from a window node to a node outside the window.
    pub wormhole_doors: Vec<WormholeDoor<NodeId>>,
}

/// Select up to `node_budget` nodes around `anchor`, including internal and boundary edges.
/// `cursor`'s source is asked to expand the frontier whenever the crawl needs to go past it;
/// pass an [`EagerSource`]-backed cursor for a graph that is already fully loaded. Nodes for
/// which `is_claimed` holds belong to another batch: the crawl stops at them and they become
/// doors instead.
pub fn neighborhood<G, S>(
    anchor: G::NodeId,
    node_budget: usize,
    cursor: &mut GraphCursor<G, S>,
    is_claimed: &dyn Fn(G::NodeId) -> bool,
) -> Result<StructuralSubgraph<G::NodeId>, String>
where
    G: GraphBase,
    G::NodeId: Copy + Eq + Hash + Ord,
    for<'b> &'b G:
        IntoNodeIdentifiers<NodeId = G::NodeId> + IntoNeighborsDirected<NodeId = G::NodeId>,
    S: GraphSource<G>,
{
    let members = crawl_batch(anchor, node_budget, cursor, is_claimed)?;
    Ok(subgraph_for(anchor, members, cursor.graph()))
}

/// Claim up to `node_budget` unclaimed nodes around `anchor` as one batch, returned sorted by
/// domain identity. Every member comes back with all its edges loaded on both sides, so the
/// batch's window can later be rebuilt from its members alone, however much the graph has grown
/// in the meantime.
pub fn crawl_batch<G, S>(
    anchor: G::NodeId,
    node_budget: usize,
    cursor: &mut GraphCursor<G, S>,
    is_claimed: &dyn Fn(G::NodeId) -> bool,
) -> Result<Vec<G::NodeId>, String>
where
    G: GraphBase,
    G::NodeId: Copy + Eq + Hash + Ord,
    for<'b> &'b G:
        IntoNodeIdentifiers<NodeId = G::NodeId> + IntoNeighborsDirected<NodeId = G::NodeId>,
    S: GraphSource<G>,
{
    if !cursor
        .graph()
        .node_identifiers()
        .any(|node_id| node_id == anchor)
    {
        return Err("Anchor node is not in the graph".to_string());
    }

    let selected = crawl_neighborhood(anchor, node_budget, cursor, is_claimed)?;
    // Sorted by the domain node's own identity, not by wherever it landed in the underlying
    // graph structure - so window order is reproducible regardless of insertion order, which
    // a lazily-loaded graph never guarantees.
    let mut members: Vec<G::NodeId> = selected.into_iter().collect();
    members.sort();
    // Every member's neighbors are read to find in-window edges and boundary doors, so none
    // of them may stay frontier, whichever ones the crawl itself went past (a zero-budget crawl
    // never looks past its own seed).
    cursor.complete(&members)?;
    Ok(members)
}

/// The window for a batch: its members, the edges among them, and one door per member and side
/// toward everything outside it. `members` must be sorted and fully loaded, as
/// [`crawl_batch`] returns them.
pub fn subgraph_for<G>(
    anchor: G::NodeId,
    members: Vec<G::NodeId>,
    graph: &G,
) -> StructuralSubgraph<G::NodeId>
where
    G: GraphBase,
    G::NodeId: Copy + Eq + Hash + Ord,
    for<'b> &'b G: IntoNeighborsDirected<NodeId = G::NodeId>,
{
    let selected: HashSet<G::NodeId> = members.iter().copied().collect();
    let nodes = members;

    // Domain edges with both endpoints inside the window. Walking the outgoing neighbors of
    // the selected nodes keeps this bounded by the window rather than the whole graph.
    // Backward edges ride along naturally: the domain graph still carries them, and both
    // endpoints being in the window is enough to include them.
    let mut edges: Vec<(G::NodeId, G::NodeId)> = Vec::new();
    for &node_id in &nodes {
        for successor in graph.neighbors_directed(node_id, Direction::Outgoing) {
            if selected.contains(&successor) {
                edges.push((node_id, successor));
            }
        }
    }
    edges.sort();
    edges.dedup();

    // One door per edge leaving the window, so each leads to one specific node. A neighbor on
    // both sides of a node gets a door on each; parallel edges to one neighbor share a door.
    let mut wormhole_doors: Vec<WormholeDoor<G::NodeId>> = Vec::new();
    for &node_id in &nodes {
        for (direction, side) in [
            (Direction::Outgoing, DoorDirection::Successor),
            (Direction::Incoming, DoorDirection::Predecessor),
        ] {
            let targets: BTreeSet<G::NodeId> = graph
                .neighbors_directed(node_id, direction)
                .filter(|neighbor| !selected.contains(neighbor))
                .collect();
            wormhole_doors.extend(targets.into_iter().map(|target| WormholeDoor {
                boundary: node_id,
                target,
                side,
            }));
        }
    }
    wormhole_doors.sort_by_key(|door| (door.boundary, door.target));

    StructuralSubgraph {
        anchor,
        nodes,
        edges,
        edge_ports: BTreeMap::new(),
        wormhole_doors,
    }
}

impl<NodeId: Copy + Eq + Hash + Ord> StructuralSubgraph<NodeId> {
    /// Read the ports of each edge inside the window from `graph`. Parallel edges between one
    /// node pair each keep their own ports, which is why `graph` must expose one petgraph edge
    /// per domain edge.
    pub(crate) fn assign_edge_ports<G>(&mut self, graph: &G, ports_of: EdgePortsFn<G>)
    where
        G: GraphBase<NodeId = NodeId>,
        for<'b> &'b G: GraphBase<NodeId = NodeId, EdgeId = G::EdgeId> + IntoEdges,
    {
        let members: HashSet<NodeId> = self.nodes.iter().copied().collect();
        let mut by_pair: BTreeMap<(NodeId, NodeId), Vec<EdgePorts>> = BTreeMap::new();
        for &node_id in &self.nodes {
            for edge in graph.edges(node_id) {
                if members.contains(&edge.target()) {
                    by_pair
                        .entry((edge.source(), edge.target()))
                        .or_default()
                        .push(ports_of(graph, &edge.id()));
                }
            }
        }
        for ports in by_pair.values_mut() {
            ports.sort();
            ports.dedup();
        }
        by_pair.retain(|_, ports| ports.as_slice() != [EdgePorts::default()]);
        self.edge_ports = by_pair;
    }

    /// The distinct ports of the edges from `source` to `target`.
    pub(crate) fn ports_of(&self, source: NodeId, target: NodeId) -> Vec<EdgePorts> {
        self.edge_ports
            .get(&(source, target))
            .cloned()
            .unwrap_or_else(|| vec![EdgePorts::default()])
    }
}

/// What a window graph is built with besides the structural window itself. The default is a
/// rectilinear layout that orders and draws nodes by the edges alone.
pub(crate) struct WindowOptions<'a, G: GraphBase> {
    /// The places of the nodes whose left to right order the caller knows, such as the nodes of an
    /// aligned reference path, whose position scale only reads correctly when they lie in path
    /// order. Hinted nodes are ordered by their hints whatever cycles the edges form, so an edge
    /// running against the hints is drawn as a backward edge instead of cycle removal choosing
    /// which edge of a cycle to flip.
    pub(crate) order_hint: Option<&'a OrderHintFn<G>>,
    /// Each node this picks, if it has several neighbors, is drawn once per neighbor (a door being
    /// a neighbor too) instead of once, once the doors are in place: every copy carries the node's
    /// domain index, so it renders the node's content, and takes over the edges to its one
    /// neighbor with their direction, ports and bundles. Only the window graph changes; the domain
    /// graph does not. The window is then layered with its pure sources and sinks tied together,
    /// since the copies split it apart.
    pub(crate) replicate_nodes: Option<&'a ReplicateNodesFn<G>>,
    /// How the window will be drawn, which decides whether mirrored edges share one route (see
    /// `plan_window_edges`).
    pub(crate) layout_mode: LayoutMode,
}

// Written out because deriving it would require the graph type itself to have a default.
impl<G: GraphBase> Default for WindowOptions<'_, G> {
    fn default() -> Self {
        Self {
            order_hint: None,
            replicate_nodes: None,
            layout_mode: LayoutMode::default(),
        }
    }
}

/// A window graph with what later stages need to know about the domain edges behind it.
pub(crate) struct BuiltWindow {
    pub(crate) window: WindowGraph,
    /// The source, target and ports of each domain edge inside the window, whether or not it has a
    /// leg of its own.
    pub(crate) domain_edges: Vec<PortedEdge<NodeIndex>>,
    /// The `(kept, dropped)` pairs among `domain_edges` that are drawn along one route.
    pub(crate) mirrors: MirroredEdges,
}

/// The copies that took the place of a replicated node, each with the neighbor it took over.
type Copies = Vec<(NodeIndex<u32>, NodeIndex<u32>)>;

/// Replace every data node of the finished window graph that `should_replicate` picks, and that
/// has several neighbors, by one copy per neighbor, each taking over the edges to its neighbor
/// with their direction and bundles. A door is a neighbor like any other, since the doors are
/// already nodes of the graph. A node with one neighbor would only be copied onto itself, and so
/// stays as it is. Returns the copies of each replaced node, keyed by the node they replaced.
fn replicate_nodes_in(
    graph: &mut StableDiGraph<WindowNode, WindowEdge, u32>,
    should_replicate: impl Fn(NodeIndex) -> bool,
) -> HashMap<NodeIndex<u32>, Copies> {
    let neighbors_of = |graph: &StableDiGraph<WindowNode, WindowEdge, u32>, node| {
        graph
            .neighbors_undirected(node)
            .collect::<BTreeSet<NodeIndex<u32>>>()
    };
    let picked: Vec<NodeIndex<u32>> = graph
        .node_indices()
        .filter(|&node| {
            matches!(graph[node], WindowNode::Data(domain) if should_replicate(domain))
                && neighbors_of(graph, node).len() >= 2
        })
        .collect();

    let mut replaced = HashMap::new();
    for node in picked {
        let weight = graph[node].clone();
        let incoming: Vec<(NodeIndex<u32>, WindowEdge)> = graph
            .edges_directed(node, Direction::Incoming)
            .map(|edge| (edge.source(), *edge.weight()))
            .collect();
        let outgoing: Vec<(NodeIndex<u32>, WindowEdge)> = graph
            .edges_directed(node, Direction::Outgoing)
            .map(|edge| (edge.target(), *edge.weight()))
            .collect();
        let copies: Copies = neighbors_of(graph, node)
            .into_iter()
            .map(|neighbor| (neighbor, graph.add_node(weight.clone())))
            .collect();
        let copy_for = |neighbor: NodeIndex<u32>| {
            copies
                .iter()
                .find(|(copied_neighbor, _)| *copied_neighbor == neighbor)
                .map(|&(_, copy)| copy)
                .expect("should have a copy for every neighbor")
        };
        for (source, edge_weight) in incoming {
            graph.add_edge(source, copy_for(source), edge_weight);
        }
        for (target, edge_weight) in outgoing {
            graph.add_edge(copy_for(target), target, edge_weight);
        }
        graph.remove_node(node);
        replaced.insert(node, copies);
    }
    replaced
}

/// Build a self-contained Sugiyama input from a structural window.
///
/// `plan_window_edges` decides which legs the edges inside the window add to the Sugiyama input
/// and which pairs of endpoints have to keep their order; a temporary edge between each such pair
/// holds their ranks, and the builder removes it once layers are known. Boundary edges become
/// layered wormhole nodes.
pub(crate) fn build_window_graph<G>(
    neighborhood: &StructuralSubgraph<G::NodeId>,
    graph: &G,
    options: &WindowOptions<G>,
) -> Result<BuiltWindow, String>
where
    G: GraphBase + NodeIndexable,
    G::NodeId: Copy + Eq + Hash + Ord + 'static,
{
    let order_hints: HashMap<G::NodeId, i64> = options
        .order_hint
        .map(|hint| {
            neighborhood
                .nodes
                .iter()
                .filter_map(|&node_id| Some((node_id, hint(node_id)?)))
                .collect()
        })
        .unwrap_or_default();
    let edge_plan = plan_window_edges(neighborhood, &order_hints, options.layout_mode);
    let to_domain =
        |node_id: G::NodeId| NodeIndex::new(<G as NodeIndexable>::to_index(graph, node_id));
    let to_domain_edge = |edge: &PortedEdge<G::NodeId>| {
        PortedEdge::new(to_domain(edge.source), to_domain(edge.target), edge.ports)
    };

    let mut window_graph: StableDiGraph<WindowNode, WindowEdge, u32> = StableDiGraph::new();
    let mut node_to_local: HashMap<G::NodeId, NodeIndex<u32>> = HashMap::new();
    for &node_id in &neighborhood.nodes {
        let local_index = window_graph.add_node(WindowNode::Data(to_domain(node_id)));
        node_to_local.insert(node_id, local_index);
    }
    for leg in &edge_plan.legs {
        window_graph.add_edge(
            node_to_local[&leg.from],
            node_to_local[&leg.to],
            Some(to_domain_edge(&leg.edge)),
        );
    }

    // Add each door as a node in the correct layer, on the correct side of its boundary.
    for door in &neighborhood.wormhole_doors {
        let target_domain = to_domain(door.target);
        let Some(&boundary_local) = node_to_local.get(&door.boundary) else {
            continue;
        };
        let wormhole_local = window_graph.add_node(WindowNode::Wormhole(target_domain));
        let door_edge = to_domain_edge(&door.domain_edge());
        match door.side {
            DoorDirection::Successor => {
                window_graph.add_edge(boundary_local, wormhole_local, Some(door_edge));
            }
            DoorDirection::Predecessor => {
                window_graph.add_edge(wormhole_local, boundary_local, Some(door_edge));
            }
        }
    }

    // Replication works on the finished graph, doors included. An endpoint of an ordering request
    // follows the copy its route leaves by, or the first copy when that cannot be told.
    let replaced = match options.replicate_nodes {
        Some(should_replicate) => replicate_nodes_in(&mut window_graph, |domain| {
            should_replicate(<G as NodeIndexable>::from_index(graph, domain.index()))
        }),
        None => HashMap::new(),
    };
    let follow =
        |endpoint: NodeIndex<u32>, via: Option<NodeIndex<u32>>| match replaced.get(&endpoint) {
            None => endpoint,
            Some(copies) => copies
                .iter()
                .find(|(neighbor, _)| Some(*neighbor) == via)
                .or_else(|| copies.first())
                .map(|&(_, copy)| copy)
                .expect("should have at least one copy of a replaced node"),
        };
    let follow_node = |node: G::NodeId, via: Option<G::NodeId>| {
        follow(
            node_to_local[&node],
            via.map(|neighbor| node_to_local[&neighbor]),
        )
    };
    let ordering_edges: Vec<(NodeIndex<u32>, NodeIndex<u32>)> = edge_plan
        .ordering_requests
        .iter()
        .map(|request| {
            (
                follow_node(request.earlier, request.earlier_via),
                follow_node(request.later, request.later_via),
            )
        })
        .collect();

    let mut window = WindowGraph {
        graph: window_graph,
        structure: None,
        tie_sources_and_sinks: !replaced.is_empty(),
        replica_nodes: replaced.values().flatten().map(|&(_, copy)| copy).collect(),
    };

    if window.graph.node_count() > 1 {
        let mut builder = WindowStructureBuilder::new(&window).with_ordering_edges(ordering_edges);
        builder.build_structure()?;
        window.structure = builder.structure();
    }

    let domain_edges = edge_plan.domain_edges.iter().map(to_domain_edge).collect();
    let mirrors = edge_plan
        .mirrors
        .iter()
        .map(|(kept, dropped)| (to_domain_edge(kept), to_domain_edge(dropped)))
        .collect();
    Ok(BuiltWindow {
        window,
        domain_edges,
        mirrors,
    })
}

/// How far past its node budget a batch may grow to take the whole of its last shell. Cutting a
/// shell leaves doors between nodes that are one hop apart, so this is only a safety limit for a
/// port with a very large number of edges: shells in ordinary graphs grow by a few nodes per
/// hop and never come near it.
pub(crate) const SHELL_CUTOFF_FACTOR: usize = 10;

/// Grow breadth-first shells around `anchor` until the batch holds at least `node_budget` nodes
/// or the graph is exhausted. Each shell is loaded on both sides in one request to the source
/// and expands into its neighbors in both directions, so the window grows evenly by distance
/// from `anchor`: forward-reached nodes find reconverging branches and backward-reached nodes
/// find sibling branches. A shell is taken whole unless that would pass
/// [`SHELL_CUTOFF_FACTOR`] times the budget; then predecessors and successors are taken in turn
/// up to that cutoff, each in domain order so repeat crawls of the same window are stable.
/// Claimed nodes remain boundaries.
fn crawl_neighborhood<G, S>(
    anchor: G::NodeId,
    node_budget: usize,
    cursor: &mut GraphCursor<G, S>,
    is_claimed: &dyn Fn(G::NodeId) -> bool,
) -> Result<HashSet<G::NodeId>, String>
where
    G: GraphBase,
    for<'b> &'b G: IntoNeighborsDirected<NodeId = G::NodeId>,
    G::NodeId: Copy + Eq + Hash + Ord,
    S: GraphSource<G>,
{
    let cutoff = node_budget.saturating_mul(SHELL_CUTOFF_FACTOR);
    let mut visited: HashSet<G::NodeId> = HashSet::from([anchor]);
    let mut shell = vec![anchor];
    while visited.len() < node_budget && !shell.is_empty() {
        cursor.complete(&shell)?;
        let graph = cursor.graph();
        let [predecessors, successors] =
            [Direction::Incoming, Direction::Outgoing].map(|direction| {
                let mut neighbors: Vec<G::NodeId> = shell
                    .iter()
                    .flat_map(|&node_id| graph.neighbors_directed(node_id, direction))
                    .filter(|neighbor| !visited.contains(neighbor) && !is_claimed(*neighbor))
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                neighbors.sort();
                neighbors
            });
        let whole_shell: HashSet<G::NodeId> =
            predecessors.iter().chain(&successors).copied().collect();
        let room = cutoff.saturating_sub(visited.len());
        let mut next_shell: Vec<G::NodeId> = vec![];
        if whole_shell.len() <= room {
            next_shell.extend(whole_shell);
            next_shell.sort();
        } else {
            // Take predecessors and successors in turn so a cut shell still grows both sides;
            // an odd leftover goes backward.
            let (mut predecessors, mut successors) =
                (predecessors.into_iter(), successors.into_iter());
            let mut taken: HashSet<G::NodeId> = HashSet::new();
            while next_shell.len() < room {
                let backward = predecessors.by_ref().find(|node_id| taken.insert(*node_id));
                let forward = if next_shell.len() + usize::from(backward.is_some()) < room {
                    successors.by_ref().find(|node_id| taken.insert(*node_id))
                } else {
                    None
                };
                if backward.is_none() && forward.is_none() {
                    break;
                }
                next_shell.extend(backward.into_iter().chain(forward));
            }
        }
        visited.extend(next_shell.iter().copied());
        shell = next_shell;
    }
    Ok(visited)
}

#[cfg(test)]
mod tests {
    use petgraph::graphmap::DiGraphMap;

    use super::*;
    use crate::{cycle_removal::remove_cycles, edge_ports::NodeSide};

    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
    struct TestNode(i64);

    fn make_test_graph(edges: Vec<(i32, i32)>) -> DiGraphMap<TestNode, ()> {
        DiGraphMap::from_edges(
            edges
                .iter()
                .map(|(source, target)| (TestNode(*source as i64), TestNode(*target as i64))),
        )
    }

    fn rank_mismatch_edges() -> Vec<(i32, i32)> {
        vec![
            (0, 6),
            (0, 7),
            (1, 0),
            (1, 3),
            (2, 1),
            (2, 6),
            (2, 7),
            (3, 2),
            (3, 5),
            (4, 6),
            (5, 2),
            (5, 7),
            (6, 7),
            (7, 6),
        ]
    }

    #[test]
    fn test_cycle_cut_keeps_endpoint_order_without_stale_constraint_edges() {
        // Every detour keeps the order chosen when the cycle was cut. The temporary
        // ordering edges must disappear before the structure is cached for assembly.
        let edges = rank_mismatch_edges();
        let mut graph = make_test_graph(edges.clone());
        let mut ordering_graph = DiGraphMap::new();
        for node in 0..8 {
            graph.add_node(TestNode(node));
            ordering_graph.add_node(TestNode(node));
        }
        let mut sorted_edges = edges.clone();
        sorted_edges.sort();
        for &(source, target) in &sorted_edges {
            ordering_graph.add_edge(TestNode(source.into()), TestNode(target.into()), ());
        }
        let positions: HashMap<_, _> = remove_cycles(&ordering_graph, None, None)
            .ordering
            .into_iter()
            .enumerate()
            .map(|(index, node)| (node, index))
            .collect();
        let subgraph = StructuralSubgraph {
            anchor: TestNode(0),
            nodes: (0..8).map(TestNode).collect(),
            edges: edges
                .iter()
                .map(|&(source, target)| (TestNode(source.into()), TestNode(target.into())))
                .collect(),
            edge_ports: BTreeMap::new(),
            wormhole_doors: Vec::new(),
        };
        let window = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build the window with the cycle cut")
            .window;
        assert_eq!(
            non_data_node_count(&window),
            0,
            "a detour needs no extra node"
        );
        let structure = window
            .structure
            .as_ref()
            .expect("should cache the structure");
        assert!(
            structure
                .vertex_graph
                .edge_weights()
                .all(|edge| edge.domain_edge.is_some()),
            "temporary ordering edges must not enter the cached structure"
        );
        for (source, target) in edges {
            let local = |node: i32| {
                let domain_index = <DiGraphMap<TestNode, ()> as NodeIndexable>::to_index(
                    &graph,
                    TestNode(node.into()),
                );
                window
                    .graph
                    .node_indices()
                    .find(|&index| {
                        matches!(window.graph.node_weight(index), Some(WindowNode::Data(domain)) if domain.index() == domain_index)
                    })
                    .expect("should retain the data node")
            };
            let source_rank = structure
                .locate(local(source))
                .expect("should rank source")
                .0;
            let target_rank = structure
                .locate(local(target))
                .expect("should rank target")
                .0;
            assert_eq!(
                source_rank < target_rank,
                positions[&TestNode(source.into())] < positions[&TestNode(target.into())],
                "Sugiyama should preserve the chosen order for {source} -> {target}"
            );
        }
    }

    #[test]
    fn test_west_east_detour_keeps_reverse_constraint() {
        // Reversing every domain edge and its ports preserves the same preliminary
        // constraints.
        let edges: Vec<_> = rank_mismatch_edges()
            .into_iter()
            .map(|(source, target)| (target, source))
            .collect();
        let mut graph = make_test_graph(edges.clone());
        for node in 0..8 {
            graph.add_node(TestNode(node));
        }
        let pairs: Vec<_> = edges
            .iter()
            .map(|&(source, target)| (TestNode(source.into()), TestNode(target.into())))
            .collect();
        let subgraph = StructuralSubgraph {
            anchor: TestNode(0),
            nodes: (0..8).map(TestNode).collect(),
            edges: pairs.clone(),
            edge_ports: pairs
                .into_iter()
                .map(|pair| (pair, vec![EdgePorts::new(NodeSide::West, NodeSide::East)]))
                .collect(),
            wormhole_doors: Vec::new(),
        };
        let window = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build the window")
            .window;
        assert_eq!(
            non_data_node_count(&window),
            0,
            "a detour needs no extra node"
        );
    }

    #[test]
    fn test_build_window_graph_with_backward_edge_partially_inside_skips_lateral_bends() {
        // The cycle 0 -> 1 -> 2 -> 3 -> 0 with a node budget of 1, which crawls only the anchor.
        // A loop edge is only bent when both its endpoints are in the window, so the anchor's
        // edges to both off-window neighbors, 3 -> 0 included, become doors.
        let edges = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        let mut graph = make_test_graph(edges);

        let subgraph = neighborhood(
            TestNode(0),
            1,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph");
        assert_eq!(
            subgraph.nodes.len(),
            1,
            "a node budget of 1 should crawl only the anchor"
        );

        let BuiltWindow {
            window,
            domain_edges,
            ..
        } = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build the anchor and wormhole window");

        assert!(
            domain_edges.is_empty(),
            "no edge has both of its endpoints in the window"
        );
        assert_eq!(
            window.graph.node_count(),
            3,
            "the window should hold the anchor and one wormhole node per off-window neighbor"
        );
        for neighbor in [TestNode(1), TestNode(3)] {
            let neighbor_domain = NodeIndex::new(
                <DiGraphMap<TestNode, ()> as NodeIndexable>::to_index(&graph, neighbor),
            );
            assert!(
                window.graph.node_weights().any(
                    |node| matches!(node, WindowNode::Wormhole(target) if *target == neighbor_domain)
                ),
                "the off-window neighbor {neighbor:?} should be represented as a wormhole node"
            );
            assert!(
                subgraph
                    .wormhole_doors
                    .iter()
                    .any(|edge| (edge.boundary, edge.target) == (TestNode(0), neighbor)),
                "the crawl's boundary edge to {neighbor:?} should surface in its output"
            );
        }
        assert!(
            window.structure.is_some(),
            "a three-node window has a real Sugiyama structure"
        );
    }

    #[test]
    fn test_build_window_graph_detects_local_cycle() {
        // The same cycle crawled whole: the loop must be found and bent purely from the window's
        // own crawled nodes and edges, with no whole-graph pass.
        let edges = vec![(0, 1), (1, 2), (2, 3), (3, 0)];
        let mut graph = make_test_graph(edges);

        let subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph");
        let window = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build after detecting the local cycle")
            .window;

        assert_eq!(
            non_data_node_count(&window),
            0,
            "the loop needs no node in the window"
        );
        assert!(
            window.structure.is_some(),
            "a multi-node window should have a built Sugiyama structure"
        );

        let local = |node: TestNode| {
            let domain = NodeIndex::new(<DiGraphMap<TestNode, ()> as NodeIndexable>::to_index(
                &graph, node,
            ));
            window
                .graph
                .node_indices()
                .find(|&node_index| {
                    matches!(
                        window.graph.node_weight(node_index),
                        Some(WindowNode::Data(found)) if *found == domain
                    )
                })
                .expect("should include the domain node in the window")
        };
        assert!(
            !window
                .graph
                .contains_edge(local(TestNode(3)), local(TestNode(0))),
            "the loop edge should run the way the layout reads, not stay a direct edge"
        );
    }

    const WEST_WEST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::West);
    const EAST_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);
    const WEST_EAST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);

    /// Window of the chain 0 -> 1 -> 2 whose edge 0 -> 2 attaches to the given ports.
    fn window_with_ports(
        ports: EdgePorts,
        edge: (i32, i32),
    ) -> (WindowGraph, Vec<PortedEdge<NodeIndex>>) {
        let mut graph = make_test_graph(vec![(0, 1), (1, 2), (edge.0, edge.1)]);
        let mut subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph");
        subgraph.edge_ports.insert(
            (TestNode(edge.0 as i64), TestNode(edge.1 as i64)),
            vec![ports],
        );
        let built = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build the window");
        (built.window, built.domain_edges)
    }

    fn non_data_node_count(window: &WindowGraph) -> usize {
        window
            .graph
            .node_weights()
            .filter(|node| !matches!(node, WindowNode::Data(_)))
            .count()
    }

    #[test]
    fn test_west_to_west_edge_adds_no_node() {
        let (window, _) = window_with_ports(WEST_WEST, (0, 2));
        assert_eq!(non_data_node_count(&window), 0);
    }

    #[test]
    fn test_east_to_east_edge_adds_no_node() {
        let (window, _) = window_with_ports(EAST_EAST, (0, 2));
        assert_eq!(non_data_node_count(&window), 0);
    }

    #[test]
    fn test_hairpin_adds_no_node_and_no_edge_to_the_window() {
        // The loop is seated after layering, so layering never sees it and ranks stay as they
        // are without it.
        for ports in [EAST_EAST, WEST_WEST] {
            let (with_hairpin, _) = window_with_ports(ports, (1, 1));
            assert_eq!(non_data_node_count(&with_hairpin), 0);
            assert!(
                with_hairpin
                    .graph
                    .node_weights()
                    .all(|node| matches!(node, WindowNode::Data(_))),
                "a hairpin should add no synthetic node"
            );
            assert!(
                with_hairpin
                    .graph
                    .edge_indices()
                    .all(|edge| matches!(with_hairpin.graph[edge], Some(edge) if edge.source != edge.target)),
                "a hairpin should add no layout edge"
            );
        }
    }

    #[test]
    fn test_west_to_east_edge_forward_in_order_adds_no_node() {
        let (window, _) = window_with_ports(WEST_EAST, (0, 2));
        assert_eq!(non_data_node_count(&window), 0);
    }

    #[test]
    fn test_west_to_east_edge_against_the_order_adds_no_node() {
        // 2 -> 0 attaching west to east reads as 0 -> 2 on the page.
        let (window, _) = window_with_ports(WEST_EAST, (2, 0));
        assert_eq!(non_data_node_count(&window), 0);
        assert_eq!(window.graph.edge_count(), 3);
    }

    #[test]
    fn test_default_edge_against_the_order_adds_no_node() {
        let (window, _) = window_with_ports(EdgePorts::default(), (2, 0));
        assert_eq!(non_data_node_count(&window), 0);
    }

    #[test]
    fn test_parallel_edges_with_different_ports_keep_separate_routes() {
        let mut graph = make_test_graph(vec![(0, 1)]);
        let mut subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph");
        subgraph.edge_ports.insert(
            (TestNode(0), TestNode(1)),
            vec![EdgePorts::default(), WEST_WEST, EAST_EAST],
        );
        let BuiltWindow {
            window,
            domain_edges: ported_edges,
            ..
        } = build_window_graph(&subgraph, &graph, &WindowOptions::default())
            .expect("should build the window");
        assert_eq!(non_data_node_count(&window), 0);
        assert_eq!(ported_edges.len(), 3);
    }

    #[test]
    fn test_assign_edge_ports_reads_each_parallel_edge() {
        let mut graph = make_test_graph(vec![(0, 1), (1, 2)]);
        let mut subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph");
        subgraph.assign_edge_ports(&graph, |_, edge| {
            if edge.0 == TestNode(1) {
                WEST_WEST
            } else {
                EdgePorts::default()
            }
        });
        assert_eq!(
            subgraph.ports_of(TestNode(0), TestNode(1)),
            vec![EdgePorts::default()]
        );
        assert_eq!(subgraph.ports_of(TestNode(1), TestNode(2)), vec![WEST_WEST]);
    }

    #[test]
    fn test_neighborhood_shells_crawl_a_chain() {
        // 0 -> 1 -> 2 -> 3 -> 4, anchor 2, budget 3: after the anchor's own slot, one backward
        // hop (finds 1) and one forward hop (finds 3).
        let mut graph = make_test_graph(vec![(0, 1), (1, 2), (2, 3), (3, 4)]);

        let subgraph = neighborhood(
            TestNode(2),
            3,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        assert_eq!(subgraph.anchor, TestNode(2));
        // Reached nodes remain real and receive doors for their missing sides.
        let windowed: HashSet<TestNode> = subgraph.nodes.iter().copied().collect();
        assert_eq!(
            windowed,
            HashSet::from([TestNode(1), TestNode(2), TestNode(3)])
        );
        assert_eq!(
            subgraph.edges.iter().copied().collect::<HashSet<_>>(),
            HashSet::from([(TestNode(1), TestNode(2)), (TestNode(2), TestNode(3))]),
        );
        assert_eq!(
            subgraph
                .wormhole_doors
                .iter()
                .map(|edge| (edge.boundary, edge.target))
                .collect::<HashSet<_>>(),
            HashSet::from([(TestNode(1), TestNode(0)), (TestNode(3), TestNode(4))]),
        );
    }

    #[test]
    fn test_neighborhood_shells_grow_both_sides_by_distance() {
        // Chain 0 -> ... -> 6 with anchor 3, plus 10 -> 5 rejoining two hops downstream. A
        // forward sweep followed by a backward sweep from its whole reach would spend the
        // backward budget on 10 (one incoming hop from 5). Shells growing both ways at once
        // reach two nodes on each side of the anchor before 10 is ever a candidate.
        let mut graph = make_test_graph(vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (10, 5),
        ]);

        let subgraph = neighborhood(
            TestNode(3),
            5,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        assert_eq!(
            subgraph.nodes,
            vec![
                TestNode(1),
                TestNode(2),
                TestNode(3),
                TestNode(4),
                TestNode(5)
            ],
            "the window should extend two hops on each side of the anchor"
        );
        assert_eq!(
            subgraph
                .wormhole_doors
                .iter()
                .map(|edge| (edge.boundary, edge.target))
                .collect::<HashSet<_>>(),
            HashSet::from([
                (TestNode(1), TestNode(0)),
                (TestNode(5), TestNode(10)),
                (TestNode(5), TestNode(6)),
            ]),
        );
    }

    #[test]
    fn test_neighborhood_takes_a_shell_whole_past_the_budget() {
        // Chain 0 -> 1 -> 2 -> 3 -> 4 with anchor 2 and budget 2: the first shell {1, 3} passes
        // the budget, but stays under the cutoff, so it is taken whole rather than trimmed to one
        // side, and the crawl stops there.
        let mut graph = make_test_graph(vec![(0, 1), (1, 2), (2, 3), (3, 4)]);

        let subgraph = neighborhood(
            TestNode(2),
            2,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        assert_eq!(subgraph.nodes, vec![TestNode(1), TestNode(2), TestNode(3)]);
    }

    #[test]
    fn test_neighborhood_cuts_only_a_shell_past_the_cutoff_keeping_both_sides() {
        // 0 -> 1 and 1 -> {2, 3, ...}: anchor 1's first shell holds more nodes than fit under the
        // cutoff. The cut takes the predecessor first and fills the rest with the lowest
        // successors, so both sides still grow.
        const BUDGET: usize = 3;
        let cutoff = BUDGET * SHELL_CUTOFF_FACTOR;
        let last_successor = cutoff as i32 + 5;
        let mut graph = make_test_graph(
            std::iter::once((0, 1))
                .chain((2..=last_successor).map(|successor| (1, successor)))
                .collect(),
        );

        let subgraph = neighborhood(
            TestNode(1),
            BUDGET,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        assert_eq!(
            subgraph.nodes,
            (0..cutoff as i64).map(TestNode).collect::<Vec<_>>(),
            "the cut shell should fill exactly up to the cutoff, predecessor included"
        );
        assert_eq!(
            subgraph
                .wormhole_doors
                .iter()
                .map(|edge| (edge.boundary, edge.target))
                .collect::<Vec<_>>(),
            (cutoff as i64..=last_successor as i64)
                .map(|target| (TestNode(1), TestNode(target)))
                .collect::<Vec<_>>(),
            "each successor left out gets a door of its own on the anchor"
        );
    }

    #[test]
    fn test_neighborhood_captures_whole_graph_when_budget_is_generous() {
        // Fork/join: 1 and 2 share a layer. Budget covers the entire (tiny) graph, so every
        // node's full neighborhood is captured and no boundary doors are needed at all.
        let mut graph = make_test_graph(vec![(0, 1), (0, 2), (1, 3), (2, 3)]);

        let subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        let windowed: HashSet<TestNode> = subgraph.nodes.iter().copied().collect();
        assert_eq!(
            windowed,
            HashSet::from([TestNode(0), TestNode(1), TestNode(2), TestNode(3)]),
            "the whole 4-node graph should fit the budget"
        );
        assert!(subgraph.wormhole_doors.is_empty());
        assert!(subgraph.nodes.contains(&TestNode(1)));
        assert!(subgraph.nodes.contains(&TestNode(2)));
    }

    #[test]
    fn test_neighborhood_unknown_anchor_errors() {
        let mut graph = make_test_graph(vec![(0, 1)]);
        assert!(
            neighborhood(
                TestNode(99),
                1,
                &mut GraphCursor::new(&mut graph, &mut EagerSource),
                &|_| false,
            )
            .is_err()
        );
    }

    #[test]
    fn test_neighborhood_shared_successor_stays_real_with_one_boundary_door() {
        // A1 and A2 converge on B, followed by C and then D. From A1 with a budget of three,
        // the second shell {A2, C} is taken whole and D falls outside.
        let mut graph = make_test_graph(vec![(0, 1), (2, 1), (1, 3), (3, 4)]);

        let subgraph = neighborhood(
            TestNode(0),
            3,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        let windowed: HashSet<TestNode> = subgraph.nodes.iter().copied().collect();
        assert_eq!(
            windowed,
            HashSet::from([TestNode(0), TestNode(1), TestNode(2), TestNode(3)]),
            "A1 (0), B (1), A2 (2), and C (3) should all stay real"
        );
        assert_eq!(
            subgraph.edges.iter().copied().collect::<HashSet<_>>(),
            HashSet::from([
                (TestNode(0), TestNode(1)),
                (TestNode(2), TestNode(1)),
                (TestNode(1), TestNode(3)),
            ]),
            "both A1's and A2's real edges into B should survive as ordinary window edges"
        );
        assert_eq!(
            subgraph.wormhole_doors,
            vec![WormholeDoor::successor(TestNode(3), TestNode(4))],
            "only C needs a door, for the one side (successor D) it's actually missing"
        );
    }

    #[test]
    fn test_neighborhood_stops_at_claimed_nodes_and_shows_them_as_doors() {
        // 0 -> 1 -> 2 -> 3 with 1 already claimed by another batch: a crawl from 2 must not take
        // 1 back, however generous its budget, and 1 becomes the door home.
        let mut graph = make_test_graph(vec![(0, 1), (1, 2), (2, 3)]);

        let subgraph = neighborhood(
            TestNode(2),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|node| node == TestNode(1),
        )
        .unwrap();

        assert_eq!(subgraph.nodes, vec![TestNode(2), TestNode(3)]);
        assert_eq!(
            subgraph.wormhole_doors,
            vec![WormholeDoor::predecessor(TestNode(2), TestNode(1))],
        );
    }

    #[test]
    fn test_neighborhood_hub_gets_one_door_per_missing_neighbor() {
        let mut graph = make_test_graph(vec![(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]);

        let subgraph = neighborhood(
            TestNode(0),
            1,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        let windowed: HashSet<TestNode> = subgraph.nodes.iter().copied().collect();
        assert_eq!(windowed, HashSet::from([TestNode(0)]));
        assert_eq!(
            subgraph.wormhole_doors,
            (1..=5)
                .map(|target| WormholeDoor::successor(TestNode(0), TestNode(target)))
                .collect::<Vec<_>>(),
            "each of the 5 missing outgoing neighbors should get a door of its own"
        );
    }

    #[test]
    fn test_neighborhood_neighbor_on_both_sides_gets_a_door_on_each() {
        // 1 is both a predecessor and a successor of 0.
        let mut graph = make_test_graph(vec![(0, 1), (1, 0)]);

        let subgraph = neighborhood(
            TestNode(0),
            1,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        assert_eq!(
            subgraph.wormhole_doors,
            vec![
                WormholeDoor::successor(TestNode(0), TestNode(1)),
                WormholeDoor::predecessor(TestNode(0), TestNode(1)),
            ],
        );
    }

    #[test]
    fn test_neighborhood_never_disconnects_a_downstream_branch() {
        // R -> M -> {1, 2, ...}; anchor M's first shell is wider than the cutoff, so it is cut to
        // R and the lowest successors, leaving the rest of the downstream branches outside.
        const BUDGET: usize = 2;
        let cutoff = BUDGET * SHELL_CUTOFF_FACTOR;
        let root = cutoff as i32 + 10;
        let mut graph = make_test_graph(
            std::iter::once((root, 0))
                .chain((1..root).map(|successor| (0, successor)))
                .collect(),
        );
        let subgraph = neighborhood(
            TestNode(0),
            BUDGET,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        let windowed: HashSet<TestNode> = subgraph.nodes.iter().copied().collect();
        assert_eq!(
            windowed,
            (0..cutoff as i64 - 1)
                .map(TestNode)
                .chain([TestNode(root as i64)])
                .collect::<HashSet<_>>(),
            "M, R, and the lowest successors should all stay in the window"
        );
        // Every windowed node must be reachable from every other, undirected - i.e. connected.
        let mut adjacency: HashMap<TestNode, Vec<TestNode>> = HashMap::new();
        for &(source, target) in &subgraph.edges {
            adjacency.entry(source).or_default().push(target);
            adjacency.entry(target).or_default().push(source);
        }
        let start = *windowed.iter().next().unwrap();
        let mut reached = HashSet::from([start]);
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            for &neighbor in adjacency.get(&node).unwrap_or(&Vec::new()) {
                if reached.insert(neighbor) {
                    stack.push(neighbor);
                }
            }
        }
        assert_eq!(
            reached, windowed,
            "the windowed set must be fully connected"
        );
    }

    #[test]
    fn test_neighborhood_visits_a_rejoining_branch_exactly_once() {
        // Diamond: 0 -> {1, 2} -> 3. Treated as undirected, 3 is reachable from both 1 and 2 in
        // the same shell - it must be selected once, not duplicated or re-queued (which would
        // either double-count it or, on a graph with an actual longer cycle, loop forever).
        let mut graph = make_test_graph(vec![(0, 1), (0, 2), (1, 3), (2, 3)]);

        let subgraph = neighborhood(
            TestNode(0),
            10,
            &mut GraphCursor::new(&mut graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();

        let windowed = &subgraph.nodes;
        assert_eq!(
            windowed.len(),
            4,
            "each of the 4 nodes must appear exactly once"
        );
        assert_eq!(
            windowed.iter().copied().collect::<HashSet<_>>(),
            HashSet::from([TestNode(0), TestNode(1), TestNode(2), TestNode(3)])
        );
    }

    /// Reveals a hidden graph one side of one node at a time, like a database-backed source
    /// would.
    struct RevealingSource {
        hidden: DiGraphMap<TestNode, ()>,
        loaded: HashSet<(TestNode, Direction)>,
    }

    impl GraphSource<DiGraphMap<TestNode, ()>> for RevealingSource {
        type Error = core::convert::Infallible;

        fn is_frontier(&self, node: TestNode, direction: Direction) -> bool {
            !self.loaded.contains(&(node, direction))
        }

        fn expand_frontier(
            &mut self,
            graph: &mut DiGraphMap<TestNode, ()>,
            frontier: &[TestNode],
        ) -> Result<(), Self::Error> {
            for &node in frontier {
                for direction in [Direction::Outgoing, Direction::Incoming] {
                    if !self.loaded.insert((node, direction)) {
                        continue;
                    }
                    for neighbor in self.hidden.neighbors_directed(node, direction) {
                        match direction {
                            Direction::Outgoing => graph.add_edge(node, neighbor, ()),
                            Direction::Incoming => graph.add_edge(neighbor, node, ()),
                        };
                    }
                }
            }
            Ok(())
        }
    }

    #[test]
    fn test_neighborhood_over_a_revealing_source_matches_the_eager_graph() {
        let shapes = vec![
            vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
            vec![(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
            vec![
                (0, 1),
                (0, 2),
                (1, 3),
                (2, 3),
                (3, 4),
                (4, 5),
                (4, 6),
                (6, 7),
                (5, 7),
            ],
            vec![(0, 2), (1, 2), (2, 3), (3, 4), (5, 4), (4, 6), (6, 0)],
        ];
        for edges in shapes {
            let eager_graph = make_test_graph(edges);
            let anchors: Vec<TestNode> = eager_graph.nodes().collect();
            for anchor in anchors {
                for budget in 0..=eager_graph.node_count() + 1 {
                    let expected = neighborhood(
                        anchor,
                        budget,
                        &mut GraphCursor::new(&mut eager_graph.clone(), &mut EagerSource),
                        &|_| false,
                    )
                    .unwrap();

                    let mut lazy_graph = DiGraphMap::new();
                    lazy_graph.add_node(anchor);
                    let mut source = RevealingSource {
                        hidden: eager_graph.clone(),
                        loaded: HashSet::new(),
                    };
                    let actual = neighborhood(
                        anchor,
                        budget,
                        &mut GraphCursor::new(&mut lazy_graph, &mut source),
                        &|_| false,
                    )
                    .unwrap();

                    assert_eq!(
                        actual, expected,
                        "anchor {anchor:?}, budget {budget}: a lazily revealed graph should \
                         produce the same window as the fully loaded one"
                    );
                }
            }
        }
    }

    /// Layers of nodes 0 to 4 in a window whose recombination edges run against the chain 0 to 4.
    fn chain_layers_with_hint(hint: Option<&OrderHintFn<DiGraphMap<TestNode, ()>>>) -> Vec<usize> {
        let edges = vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (3, 1),
            (3, 2),
            (4, 1),
            (4, 2),
            (4, 3),
            (2, 1),
            (1, 0),
            (0, 4),
        ];
        let graph = make_test_graph(edges.clone());
        let subgraph = StructuralSubgraph {
            anchor: TestNode(0),
            nodes: (0..5).map(TestNode).collect(),
            edges: edges
                .iter()
                .map(|&(source, target)| (TestNode(source.into()), TestNode(target.into())))
                .collect(),
            edge_ports: BTreeMap::new(),
            wormhole_doors: Vec::new(),
        };
        let options = WindowOptions {
            order_hint: hint,
            ..WindowOptions::default()
        };
        let window = build_window_graph(&subgraph, &graph, &options)
            .expect("should build the window")
            .window;
        let structure = window
            .structure
            .as_ref()
            .expect("should cache the structure");
        (0..5)
            .map(|node: i64| {
                let domain_index =
                    <DiGraphMap<TestNode, ()> as NodeIndexable>::to_index(&graph, TestNode(node));
                let local = window
                    .graph
                    .node_indices()
                    .find(|&index| {
                        matches!(window.graph.node_weight(index), Some(WindowNode::Data(domain)) if domain.index() == domain_index)
                    })
                    .expect("should retain the data node");
                structure.locate(local).expect("should rank the node").0
            })
            .collect()
    }

    #[test]
    fn test_order_hint_lays_a_cyclic_chain_out_in_hint_order() {
        let hint = |node: TestNode| Some(node.0 * 100);
        let layers = chain_layers_with_hint(Some(&hint));
        assert!(
            layers.windows(2).all(|pair| pair[0] < pair[1]),
            "hinted nodes should rank in hint order, got {layers:?}"
        );
    }

    type TestGraph = DiGraphMap<TestNode, ()>;

    fn domain_index(graph: &TestGraph, node: i64) -> NodeIndex {
        NodeIndex::new(<TestGraph as NodeIndexable>::to_index(
            graph,
            TestNode(node),
        ))
    }

    fn whole_graph_subgraph(graph: &mut TestGraph, anchor: i64) -> StructuralSubgraph<TestNode> {
        neighborhood(
            TestNode(anchor),
            100,
            &mut GraphCursor::new(graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should find the anchor in the graph")
    }

    /// The sources and sinks of `graph`, which is the choice a viewer makes for its sentinels.
    fn termini(graph: &TestGraph) -> HashSet<TestNode> {
        graph
            .nodes()
            .filter(|&node| {
                graph
                    .neighbors_directed(node, Direction::Incoming)
                    .next()
                    .is_none()
                    || graph
                        .neighbors_directed(node, Direction::Outgoing)
                        .next()
                        .is_none()
            })
            .collect()
    }

    fn replicated_window(
        graph: &TestGraph,
        subgraph: &StructuralSubgraph<TestNode>,
        replicate: bool,
    ) -> (WindowGraph, Vec<PortedEdge<NodeIndex>>) {
        let picked = termini(graph);
        let should_replicate = move |node: TestNode| picked.contains(&node);
        let replicate_nodes: Option<&ReplicateNodesFn<TestGraph>> =
            replicate.then_some(&should_replicate);
        let options = WindowOptions {
            replicate_nodes,
            ..WindowOptions::default()
        };
        let built = build_window_graph(subgraph, graph, &options).expect("should build the window");
        (built.window, built.domain_edges)
    }

    /// The window nodes that display `domain`, in window order.
    fn copies_of(window: &WindowGraph, domain: NodeIndex) -> Vec<NodeIndex<u32>> {
        window
            .graph
            .node_indices()
            .filter(|&index| {
                matches!(window.graph.node_weight(index), Some(WindowNode::Data(found)) if *found == domain)
            })
            .collect()
    }

    fn neighbors_of(
        window: &WindowGraph,
        node: NodeIndex<u32>,
        direction: Direction,
    ) -> Vec<NodeIndex<u32>> {
        let mut neighbors: Vec<_> = window.graph.neighbors_directed(node, direction).collect();
        neighbors.sort();
        neighbors
    }

    fn edge_set(graph: &TestGraph) -> BTreeSet<(TestNode, TestNode)> {
        graph
            .all_edges()
            .map(|(source, target, _)| (source, target))
            .collect()
    }

    #[test]
    fn test_source_with_several_neighbors_gets_one_copy_per_neighbor() {
        let mut graph = make_test_graph(vec![(0, 1), (0, 2), (0, 3)]);
        let unchanged = graph.clone();
        let subgraph = whole_graph_subgraph(&mut graph, 0);

        let (window, domain_edges) = replicated_window(&graph, &subgraph, true);

        let copies = copies_of(&window, domain_index(&graph, 0));
        assert_eq!(copies.len(), 3, "one copy per distinct neighbor");
        // Each copy keeps exactly one edge, to a distinct neighbor, and the neighbors stay single.
        let mut targets = Vec::new();
        for &copy in &copies {
            assert!(neighbors_of(&window, copy, Direction::Incoming).is_empty());
            let successors = neighbors_of(&window, copy, Direction::Outgoing);
            assert_eq!(successors.len(), 1);
            targets.push(successors[0]);
        }
        targets.sort();
        targets.dedup();
        assert_eq!(targets.len(), 3);
        for node in 1..=3 {
            assert_eq!(copies_of(&window, domain_index(&graph, node)).len(), 1);
        }
        assert_eq!(window.graph.node_count(), 3 + 3);
        assert_eq!(domain_edges.len(), 3, "every domain edge is still reported");
        assert_eq!(edge_set(&graph), edge_set(&unchanged));
        assert_eq!(graph.node_count(), unchanged.node_count());
        assert!(window.tie_sources_and_sinks);
        assert!(window.structure.is_some());
    }

    #[test]
    fn test_sink_copies_keep_incoming_direction_and_sources_outgoing() {
        // 0 -> {1, 2} -> 3: node 0 is the only source and node 3 the only sink.
        let mut graph = make_test_graph(vec![(0, 1), (0, 2), (1, 3), (2, 3)]);
        let subgraph = whole_graph_subgraph(&mut graph, 0);

        let (window, _) = replicated_window(&graph, &subgraph, true);

        let source_copies = copies_of(&window, domain_index(&graph, 0));
        let sink_copies = copies_of(&window, domain_index(&graph, 3));
        assert_eq!((source_copies.len(), sink_copies.len()), (2, 2));
        for &copy in &source_copies {
            assert!(neighbors_of(&window, copy, Direction::Incoming).is_empty());
            assert_eq!(neighbors_of(&window, copy, Direction::Outgoing).len(), 1);
        }
        for &copy in &sink_copies {
            assert!(neighbors_of(&window, copy, Direction::Outgoing).is_empty());
            assert_eq!(neighbors_of(&window, copy, Direction::Incoming).len(), 1);
        }
        for node in [1, 2] {
            assert_eq!(copies_of(&window, domain_index(&graph, node)).len(), 1);
        }
        assert_eq!(window.graph.node_count(), 2 + 2 + 2);
    }

    #[test]
    fn test_node_whose_edges_all_leave_it_is_a_source_even_when_one_bends() {
        let mut graph = make_test_graph(vec![(0, 1), (0, 2)]);
        let mut subgraph = whole_graph_subgraph(&mut graph, 0);
        subgraph.edge_ports.insert(
            (TestNode(0), TestNode(1)),
            vec![
                EdgePorts::default(),
                EdgePorts::new(NodeSide::West, NodeSide::East),
            ],
        );

        let (window, domain_edges) = replicated_window(&graph, &subgraph, true);

        // The bending edge adds no node to the window graph, so every edge there leaves node 0
        // and it is a source, with one copy for each of its two neighbors. Both parallel edges
        // keep their routes.
        assert_eq!(copies_of(&window, domain_index(&graph, 0)).len(), 2);
        assert!(window.structure.is_some());
        let from_zero_to_one = domain_edges
            .iter()
            .filter(|edge| {
                (edge.source, edge.target) == (domain_index(&graph, 0), domain_index(&graph, 1))
            })
            .count();
        assert_eq!(from_zero_to_one, 2, "both parallel edges should survive");
    }

    #[test]
    fn test_node_with_incoming_and_outgoing_edges_is_not_replicated() {
        // Node 1 has two neighbors but is neither a source nor a sink; the antiparallel pair and
        // the self edge each give a node both an incoming and an outgoing edge.
        let mut graph = make_test_graph(vec![(0, 1), (1, 2), (3, 4), (4, 3), (5, 5), (5, 6)]);
        graph.add_edge(TestNode(2), TestNode(3), ());
        graph.add_edge(TestNode(4), TestNode(5), ());
        let subgraph = whole_graph_subgraph(&mut graph, 0);

        let (window, _) = replicated_window(&graph, &subgraph, true);

        for node in [1, 2, 3, 4, 5] {
            assert_eq!(
                copies_of(&window, domain_index(&graph, node)).len(),
                1,
                "node {node} is not a terminus"
            );
        }
    }

    #[test]
    fn test_window_without_termini_or_without_the_option_is_unchanged() {
        // Chain 0 -> 1 -> 2 -> 3 cut to {1, 2}: both nodes keep a door, so neither is a terminus.
        let graph = make_test_graph(vec![(0, 1), (1, 2), (2, 3)]);
        let cut = subgraph_for(TestNode(1), vec![TestNode(1), TestNode(2)], &graph);
        let mut diamond = make_test_graph(vec![(0, 1), (0, 2), (1, 3), (2, 3)]);
        let whole = whole_graph_subgraph(&mut diamond, 0);

        let layers = |window: &WindowGraph| {
            window
                .structure
                .as_ref()
                .expect("should have a structure")
                .vertex_layers
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>()
        };
        let (cut_off, _) = replicated_window(&graph, &cut, false);
        let (cut_on, _) = replicated_window(&graph, &cut, true);
        let (whole_off, _) = replicated_window(&diamond, &whole, false);

        assert_eq!(cut_on.graph.node_count(), cut_off.graph.node_count());
        assert_eq!(layers(&cut_on), layers(&cut_off));
        assert!(!cut_on.tie_sources_and_sinks);
        assert_eq!(whole_off.graph.node_count(), 4);
        assert_eq!(whole_off.graph.edge_count(), 4);
        assert!(!whole_off.tie_sources_and_sinks);
        assert!(whole_off.replica_nodes.is_empty());
    }

    #[test]
    fn test_terminus_with_a_single_neighbor_or_none_is_kept() {
        let mut graph = make_test_graph(vec![(0, 1), (1, 2)]);
        graph.add_node(TestNode(9));
        let chain = whole_graph_subgraph(&mut graph, 0);
        let isolated = whole_graph_subgraph(&mut graph, 9);

        let (chain_window, _) = replicated_window(&graph, &chain, true);
        let (isolated_window, _) = replicated_window(&graph, &isolated, true);

        assert_eq!(chain_window.graph.node_count(), 3);
        assert!(!chain_window.tie_sources_and_sinks);
        assert_eq!(isolated_window.graph.node_count(), 1);
        assert!(isolated_window.replica_nodes.is_empty());
    }

    #[test]
    fn test_terminus_copies_its_wormhole_door() {
        // Window {0, 1} of 0 -> 1 -> 2 and 0 -> 4: source 0 has the neighbor 1 and a door toward
        // 4, so it shows two copies; node 1 is no terminus, and its door to 2 stays on node 1.
        let graph = make_test_graph(vec![(0, 1), (1, 2), (0, 4)]);
        let subgraph = subgraph_for(TestNode(0), vec![TestNode(0), TestNode(1)], &graph);

        let (window, _) = replicated_window(&graph, &subgraph, true);

        let copies = copies_of(&window, domain_index(&graph, 0));
        assert_eq!(copies.len(), 2);
        assert_eq!(copies_of(&window, domain_index(&graph, 1)).len(), 1);
        let door_of_zero = window
            .graph
            .node_indices()
            .find(|&index| {
                matches!(window.graph.node_weight(index), Some(WindowNode::Wormhole(target))
                    if *target == domain_index(&graph, 4))
            })
            .expect("should keep the door toward node 4");
        assert!(
            neighbors_of(&window, door_of_zero, Direction::Incoming)
                .iter()
                .all(|predecessor| copies.contains(predecessor)),
            "the door should hang off a copy of node 0"
        );
        assert_eq!(
            window
                .graph
                .node_weights()
                .filter(|node| matches!(node, WindowNode::Wormhole(_)))
                .count(),
            2
        );
    }
}
