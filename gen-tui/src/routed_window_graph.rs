//! The routed form of a window: every node and edge of its geometry, keyed by world position.
//!
//! This is the last stage of the window pipeline. `crawl::build_window_graph` crawls the domain
//! graph into a [`WindowGraph`](crate::window_graph::WindowGraph) (domain nodes and
//! wormholes, no coordinates), `assembly::assemble_window` turns that into an
//! [`AssembledLayout`](crate::assembly::AssembledLayout), and `layout::WindowGeometry::new`
//! gives it coordinates and routes its edges once node sizes are known.
//! [`RoutedWindowGraph::from_window_geometry`] then keys the whole routed window by
//! [`WorldPos`], the form the plotter and the navigator read. Clipping to the visible area
//! happens while plotting, so panning reuses one `RoutedWindowGraph`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque, hash_map::Entry};

use petgraph::{graphmap::UnGraphMap, prelude::NodeIndex};

use crate::{
    edge_offsets::EdgeRows,
    edge_plan::MirroredEdges,
    edge_ports::{NodeSide, PortedEdge},
    geometry::WorldPos,
    layout::{LayoutNode, NodeRole},
    layout_mode::LayoutMode,
};

/// The full routed graph of an assembled window, keyed by world coordinates for natural
/// deduplication. It holds every node and edge of the window geometry, not only what is on
/// screen; the plotter and painter clip to the visible viewport at plot time, so panning
/// within the window reuses one graph.
#[derive(Clone)]
pub struct RoutedWindowGraph {
    /// Graph keyed by world coordinates, edges store the domain edges that run along them
    pub graph: UnGraphMap<WorldPos, Vec<PortedEdge<NodeIndex>>>,

    /// Node data at each world position (because GraphMaps don't store node labels). Ordered,
    /// because nodes are drawn in this order.
    pub node_data_by_pos: BTreeMap<WorldPos, LayoutNode>,

    /// Map from domain NodeIndex to world position for quick lookups
    pub node_positions: HashMap<NodeIndex, WorldPos>,

    /// Where each invisible domain node (a junction) was drawn, as the routing node its edges
    /// meet at. Kept apart from `node_positions` so junctions stay out of node navigation.
    pub junction_positions: HashMap<NodeIndex, WorldPos>,

    /// The sides that the loops carried by a segment bulge toward, for each segment between a
    /// data node and the routing node beside it (the segment's two positions in ascending order).
    /// A segment carries two when a node's self edge leaves one side and returns on the other.
    /// Only curved layouts keep such segments, which they draw as loops.
    lateral_sides: HashMap<(WorldPos, WorldPos), Vec<NodeSide>>,

    /// Layers of the graph - each layer contains domain node indices in that layer
    pub layers: Vec<Vec<NodeIndex>>,

    /// Domain edges and their ports (see `crawl::build_window_graph`), copied through so the
    /// plotter can mark every curved route and the selected rectilinear routes.
    pub domain_edges: Vec<PortedEdge<NodeIndex>>,
    /// The `(kept, dropped)` pairs among `domain_edges` that are drawn along one route.
    pub mirrors: MirroredEdges,

    /// The route of each domain edge that has one, from a place its source is drawn to a place
    /// its target is (see [`Self::route`] for the one arrows and highlights follow).
    pub(crate) routes: HashMap<PortedEdge<NodeIndex>, Vec<WorldPos>>,
    /// The domain edges no route could be traced for between any places their ends are drawn,
    /// in the order of `domain_edges`. A hairpin drawn as an arc beside its node needs none.
    pub(crate) untraced_edges: Vec<PortedEdge<NodeIndex>>,
    /// The rows the edges keep, which a curved plot draws them on.
    pub(crate) edge_rows: EdgeRows,
}

impl RoutedWindowGraph {
    pub fn empty() -> Self {
        Self {
            graph: UnGraphMap::new(),
            node_data_by_pos: BTreeMap::new(),
            node_positions: HashMap::new(),
            junction_positions: HashMap::new(),
            lateral_sides: HashMap::new(),
            layers: Vec::new(),
            domain_edges: Vec::new(),
            mirrors: Vec::new(),
            routes: HashMap::new(),
            untraced_edges: Vec::new(),
            edge_rows: EdgeRows::default(),
        }
    }

    /// Build a `RoutedWindowGraph` from an already-assembled window geometry.
    ///
    /// The window is a single coordinate space produced by
    /// [`crate::assembly::assemble_window`] + [`crate::window_geometry::WindowGeometry::new`], so
    /// layout positions *are* world positions (identity mapping): there is no per-window
    /// origin to add and no spatial query to run. Every node and edge in the geometry is inside
    /// the window by construction, so this iterates the whole layout graph.
    pub fn from_window_geometry(
        geometry: &crate::window_geometry::WindowGeometry,
        domain_edges: &[PortedEdge<NodeIndex>],
        mirrors: &MirroredEdges,
    ) -> Self {
        let mut this = Self::empty();

        for node_idx in geometry.graph.node_indices() {
            if let Some(node_data) = geometry.graph.node_weight(node_idx) {
                let world_pos = WorldPos::new(node_data.pos.x, node_data.pos.y);
                this.merge_node(world_pos, node_data.clone()).unwrap();
            }
        }

        for edge_idx in geometry.graph.edge_indices() {
            let Some((source_idx, target_idx)) = geometry.graph.edge_endpoints(edge_idx) else {
                continue;
            };
            let (Some(source_data), Some(target_data)) = (
                geometry.graph.node_weight(source_idx),
                geometry.graph.node_weight(target_idx),
            ) else {
                continue;
            };

            let source_world = WorldPos::new(source_data.pos.x, source_data.pos.y);
            let target_world = WorldPos::new(target_data.pos.x, target_data.pos.y);

            if let Some(edge_data) = geometry.graph.edge_weight(edge_idx) {
                this.merge_edge(source_world, target_world, edge_data.bundle.clone());
                if let Some(side) = edge_data.in_layer_side {
                    this.add_lateral_side(source_world, target_world, side);
                }
            }
        }

        for (domain_index, node) in geometry.junctions() {
            this.junction_positions
                .insert(domain_index, WorldPos::new(node.pos.x, node.pos.y));
        }

        this.build_layers_from_coordinates();
        this.domain_edges = domain_edges.to_vec();
        this.mirrors = mirrors.clone();
        this.share_routes(mirrors);
        let twins = this.unrouted_twins();
        this.share_routes(&twins);
        this.trace_edges();
        this.report_untraced_edges(geometry.layout_mode);

        this
    }

    /// Traces every domain edge and works out the rows the edges keep. Plotting only reads the
    /// results, so this runs once, after the segments and domain edges are in place.
    pub(crate) fn trace_edges(&mut self) {
        // Nodes iterate west to east, so the places of a replicated node start with the copy that
        // stands for it, and an edge that reaches that copy takes its route there.
        let mut copies: HashMap<NodeIndex, Vec<WorldPos>> = HashMap::new();
        for (&position, node) in &self.node_data_by_pos {
            if let NodeRole::Data(domain_index) = node.role {
                copies.entry(domain_index).or_default().push(position);
            }
        }
        // Only a place beside a segment that carries the edge can start or end its route.
        let this: &Self = self;
        let places = |node: NodeIndex, edge: PortedEdge<NodeIndex>| {
            this.place(node)
                .into_iter()
                .chain(copies.get(&node).into_iter().flatten().copied())
                .filter(move |&position| {
                    this.graph
                        .edges(position)
                        .any(|(_, _, bundle)| bundle.contains(&edge))
                })
        };
        let mut routes = HashMap::new();
        let mut untraced_edges = Vec::new();
        for edge in &self.domain_edges {
            let route = places(edge.source, *edge)
                .flat_map(|source| places(edge.target, *edge).map(move |target| (source, target)))
                .filter(|(source, target)| edge.source != edge.target || source == target)
                .find_map(|(source, target)| self.trace_route(edge, source, target));
            if let Some(route) = route {
                routes.insert(*edge, route);
                continue;
            }
            let is_arc = edge.is_hairpin()
                && self
                    .node_positions
                    .get(&edge.source)
                    .is_some_and(|&position| self.graph.contains_edge(position, position));
            if !is_arc {
                untraced_edges.push(*edge);
            }
        }
        self.routes = routes;
        self.untraced_edges = untraced_edges;
        self.edge_rows = EdgeRows::new(self);
    }

    /// Reports the domain edges of a newly built window that have no route, which would otherwise
    /// go unnoticed: they get no arrow or highlight along a route. A curved layout is expected to
    /// route every edge, so a test build panics. A viewer keeps drawing, and so does a
    /// rectilinear test, because the edge router is known to leave some edges without a route.
    fn report_untraced_edges(&self, layout_mode: LayoutMode) {
        if self.untraced_edges.is_empty() {
            return;
        }
        let report = format!(
            "no route for these edges of a {layout_mode:?} window: {:?}",
            self.untraced_edges
        );
        if cfg!(test) && layout_mode.is_curved() {
            panic!("{report}");
        }
        log::warn!("{report}");
    }

    /// Where edges and highlights look `node` up: its data node, the left-most copy of a
    /// replicated one, or the junction an invisible node is drawn as.
    fn place(&self, node: NodeIndex) -> Option<WorldPos> {
        self.node_positions
            .get(&node)
            .or_else(|| self.junction_positions.get(&node))
            .copied()
    }

    /// The route of a domain edge between the places its ends are looked up at (see
    /// `Self::place`), in source-to-target order. An edge that only reaches another copy of a
    /// replicated node has none here.
    pub(crate) fn route(&self, edge: &PortedEdge<NodeIndex>) -> Option<&[WorldPos]> {
        let route = self.routes.get(edge)?;
        let is_between_places = route.first().copied() == self.place(edge.source)
            && route.last().copied() == self.place(edge.target);
        is_between_places.then_some(route.as_slice())
    }

    /// The domain edges that no segment carries but whose reverse is carried, each after that
    /// reverse. Layering gives two such edges one leg, and lateral bend seating only lays the
    /// second one out beside it when nothing else joins their ends in its direction.
    fn unrouted_twins(&self) -> MirroredEdges {
        let carried: HashSet<PortedEdge<NodeIndex>> = self
            .graph
            .all_edges()
            .flat_map(|(_, _, bundle)| bundle.iter().copied())
            .collect();
        self.domain_edges
            .iter()
            .filter(|edge| !carried.contains(edge) && carried.contains(&edge.reversed()))
            .map(|&edge| (edge.reversed(), edge))
            .collect()
    }

    /// Put the second edge of each pair on every segment of the first, since the two share one
    /// route.
    fn share_routes(&mut self, shared: &MirroredEdges) {
        for (_, _, bundle) in self.graph.all_edges_mut() {
            for (kept, dropped) in shared {
                if bundle.contains(kept) && !bundle.contains(dropped) {
                    bundle.push(*dropped);
                }
            }
        }
    }

    /// Build layers by grouping Data nodes by their Sugiyama rank.
    ///
    /// Nodes in the same layer belong to the same logical rank and should navigate together
    /// vertically — even when compaction has given them different visual x-coordinates.
    /// Groups are ordered left-to-right by their minimum world x, giving a globally
    /// consistent layer index.
    fn build_layers_from_coordinates(&mut self) {
        // sugiyama_layer -> Vec<(world_y, domain_idx)>
        let mut groups: BTreeMap<i32, Vec<(i64, NodeIndex)>> = BTreeMap::new();
        // Minimum world x seen for each group — used for left-to-right sort order.
        let mut group_rep_x: HashMap<i32, i64> = HashMap::new();

        for (world_pos, layout_node) in &self.node_data_by_pos {
            if let NodeRole::Data(domain_idx) = &layout_node.role
                && let Some(layer) = layout_node.layer
                && self.node_positions.get(domain_idx) == Some(world_pos)
            {
                let key = layer;
                groups
                    .entry(key)
                    .or_default()
                    .push((world_pos.y, *domain_idx));
                group_rep_x
                    .entry(key)
                    .and_modify(|x| *x = (*x).min(world_pos.x))
                    .or_insert(world_pos.x);
            }
        }

        // Sort groups left-to-right by representative x for a globally consistent ordering.
        let mut sorted_groups: Vec<_> = groups.into_iter().collect();
        sorted_groups.sort_by_key(|(key, _)| group_rep_x[key]);

        // Within each group sort by y (top-to-bottom), then collect domain indices.
        self.layers = sorted_groups
            .into_iter()
            .map(|(_, mut nodes)| {
                nodes.sort_by_key(|(y, _)| *y);
                nodes.into_iter().map(|(_, idx)| idx).collect()
            })
            .collect();
    }

    /// Add node to the routed window graph.
    /// BTreeMap and UnGraphMap handle duplicate insertions gracefully (replace/ignore).
    fn merge_node(&mut self, world_pos: WorldPos, layout_node: LayoutNode) -> Result<(), String> {
        // Update domain to world mapping for data nodes. A replicated node has several copies;
        // lookups resolve to its left-most one (lowest x, then lowest y), whatever order the
        // copies are merged in.
        if let NodeRole::Data(domain_idx) = layout_node.role {
            self.node_positions
                .entry(domain_idx)
                .and_modify(|existing| {
                    if (world_pos.x, world_pos.y) < (existing.x, existing.y) {
                        *existing = world_pos;
                    }
                })
                .or_insert(world_pos);
        }

        self.node_data_by_pos.insert(world_pos, layout_node);
        self.graph.add_node(world_pos);
        Ok(())
    }

    /// Merge edge into the routed window graph.
    /// Adds domain edges to an existing bundle with deduplication, or creates new edge.
    fn merge_edge(
        &mut self,
        source: WorldPos,
        target: WorldPos,
        bundle: Vec<PortedEdge<NodeIndex>>,
    ) {
        // Get existing bundle or create empty vec
        let mut combined_bundle = self
            .graph
            .edge_weight(source, target)
            .cloned()
            .unwrap_or_default();

        // Append new entries with deduplication
        for domain_edge in bundle {
            if !combined_bundle.contains(&domain_edge) {
                combined_bundle.push(domain_edge);
            }
        }

        // Update the edge (replaces if exists, creates if not)
        self.graph.add_edge(source, target, combined_bundle);
    }

    /// Get all nodes in the routed window graph
    pub fn nodes(&self) -> impl Iterator<Item = (&WorldPos, &LayoutNode)> {
        self.node_data_by_pos.iter()
    }

    /// The route `edge` takes through the routed graph, from its source at `source_pos` to its
    /// target at `target_pos`, found by following the layout edges whose bundles carry it.
    /// The bundles say which segments are the edge's and the ports which way to walk them: the
    /// route leaves the source on the side they name and reaches the target on the other named
    /// side. That picks the direction round a loop, and refuses a way to a copy of a replicated
    /// node, or along a shared rectilinear lane, that would arrive from the wrong side.
    fn trace_route(
        &self,
        edge: &PortedEdge<NodeIndex>,
        source_pos: WorldPos,
        target_pos: WorldPos,
    ) -> Option<Vec<WorldPos>> {
        let PortedEdge {
            source,
            target,
            ports,
            ..
        } = *edge;
        let follows_edge = |start, end| {
            self.graph
                .edge_weight(start, end)
                .is_some_and(|bundle| bundle.contains(edge))
        };
        // Legs reach a node from its west side through earlier layers and leave it on its east
        // side through later ones. A loop segment records the side its loop bulges toward.
        let is_on_side = |neighbor: WorldPos, node: WorldPos, side: NodeSide| {
            let loop_sides = self.lateral_sides(neighbor, node);
            if !loop_sides.is_empty() {
                return loop_sides.contains(&side);
            }
            match side {
                NodeSide::West => neighbor.x < node.x,
                NodeSide::East => neighbor.x > node.x,
            }
        };

        if source == target && ports.source == ports.target {
            // A hairpin leaves and returns by one side. Walking it without turning straight back along
            // the edge just used takes it out along its bus, around the turnaround and back, instead
            // of out and in by the same leg. Higher branches come first, so it leaves on the top row.
            let by_height = |position: WorldPos| {
                let mut neighbors: Vec<WorldPos> = self.neighbors(position).collect();
                neighbors.sort_by_key(|neighbor| std::cmp::Reverse(neighbor.y));
                neighbors
            };
            let mut parent: HashMap<(WorldPos, WorldPos), (WorldPos, WorldPos)> = HashMap::new();
            let mut pending: VecDeque<(WorldPos, WorldPos)> = VecDeque::new();
            for neighbor in by_height(source_pos) {
                if follows_edge(source_pos, neighbor)
                    && is_on_side(neighbor, source_pos, ports.source)
                {
                    parent.insert((neighbor, source_pos), (source_pos, source_pos));
                    pending.push_back((neighbor, source_pos));
                }
            }
            while let Some((position, came_from)) = pending.pop_front() {
                for neighbor in by_height(position) {
                    if neighbor == came_from || !follows_edge(position, neighbor) {
                        continue;
                    }
                    if neighbor == source_pos {
                        if !is_on_side(position, source_pos, ports.target) {
                            continue;
                        }
                        let mut route = vec![source_pos, position];
                        let mut state = (position, came_from);
                        while parent[&state].0 != source_pos || parent[&state].1 != source_pos {
                            state = parent[&state];
                            route.insert(1, state.0);
                        }
                        route.push(source_pos);
                        return Some(route);
                    }
                    let next = (neighbor, position);
                    if let Entry::Vacant(entry) = parent.entry(next) {
                        entry.insert((position, came_from));
                        pending.push_back(next);
                    }
                }
            }
            return None;
        }

        let mut previous = HashMap::from([(source_pos, source_pos)]);
        let mut pending = VecDeque::from([source_pos]);
        while let Some(position) = pending.pop_front() {
            for neighbor in self.neighbors(position) {
                if !follows_edge(position, neighbor)
                    || (position == source_pos && !is_on_side(neighbor, source_pos, ports.source))
                {
                    continue;
                }
                if neighbor == target_pos {
                    // A loop closes through its incoming leg, not by retracing its first segment.
                    if (position == source_pos && source == target)
                        || !is_on_side(position, target_pos, ports.target)
                    {
                        continue;
                    }
                    let mut route = vec![target_pos, position];
                    let mut current = position;
                    while current != source_pos {
                        current = previous[&current];
                        route.push(current);
                    }
                    route.reverse();
                    return Some(route);
                }
                if let Entry::Vacant(entry) = previous.entry(neighbor) {
                    entry.insert(position);
                    pending.push_back(neighbor);
                }
            }
        }
        None
    }

    /// Get all edges in the routed window graph
    pub fn edges(
        &self,
    ) -> impl Iterator<Item = (WorldPos, WorldPos, &Vec<PortedEdge<NodeIndex>>)> + '_ {
        self.graph.all_edges()
    }

    fn segment_key(first: WorldPos, second: WorldPos) -> (WorldPos, WorldPos) {
        if first <= second {
            (first, second)
        } else {
            (second, first)
        }
    }

    /// Record that the segment between `first` and `second` carries a loop that bulges toward
    /// `side`.
    pub(crate) fn add_lateral_side(&mut self, first: WorldPos, second: WorldPos, side: NodeSide) {
        self.lateral_sides
            .entry(Self::segment_key(first, second))
            .or_default()
            .push(side);
    }

    /// The sides that the loops on the segment between `first` and `second` bulge toward; empty
    /// for any segment that is not a loop's.
    pub(crate) fn lateral_sides(&self, first: WorldPos, second: WorldPos) -> &[NodeSide] {
        self.lateral_sides
            .get(&Self::segment_key(first, second))
            .map_or(&[], Vec::as_slice)
    }

    /// The ways the segment between `first` and `second` is drawn, each as its two ends in
    /// drawing order and the side its loop bulges toward: once for each loop it carries,
    /// otherwise once. An east loop is drawn from its anchor to the routing node it returns to
    /// and a west loop the other way, so the loops on a node's two sides mirror each other.
    pub(crate) fn drawings(
        &self,
        first: WorldPos,
        second: WorldPos,
    ) -> Vec<((WorldPos, WorldPos), Option<NodeSide>)> {
        let (first, second) = Self::segment_key(first, second);
        let sides = self.lateral_sides(first, second);
        if sides.is_empty() {
            return vec![((first, second), None)];
        }
        let first_is_anchor = self
            .node_data_by_pos
            .get(&first)
            .is_some_and(|node| matches!(node.role, NodeRole::Data(_)));
        let (anchor, returning) = if first_is_anchor {
            (first, second)
        } else {
            (second, first)
        };
        sides
            .iter()
            .map(|&side| {
                let ends = match side {
                    NodeSide::East => (anchor, returning),
                    NodeSide::West => (returning, anchor),
                };
                (ends, Some(side))
            })
            .collect()
    }

    /// Get neighbors of a node at a world position
    pub fn neighbors(&self, pos: WorldPos) -> impl Iterator<Item = WorldPos> + '_ {
        self.graph.neighbors(pos)
    }

    /// Get nodes at a specific layer
    #[cfg(test)]
    pub(crate) fn get_layer(&self, layer: usize) -> Option<&Vec<NodeIndex>> {
        self.layers.get(layer)
    }

    /// Get the number of layers in the graph
    #[cfg(test)]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Create a new RoutedWindowGraph from a list of visual (rectilinear) edges.
    /// This is useful for creating temporary graphs for highlighting.
    pub fn from_visual_edges(
        edges: &[((WorldPos, WorldPos), crate::highlight_style::PathStyle)],
    ) -> Self {
        let mut new_graph = Self::empty();
        for ((source, target), _) in edges {
            new_graph.graph.add_edge(*source, *target, Vec::new());
        }
        new_graph
    }
}

impl Default for RoutedWindowGraph {
    fn default() -> Self {
        Self::empty()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use petgraph::{graph::NodeIndex, stable_graph::StableDiGraph};

    use crate::{
        edge_ports::{EdgePorts, NodeSide, PortedEdge},
        geometry::WorldPos,
        layout::{NodeRole, VerticalAnchor},
        layout_compaction::GapPolicy,
        layout_engine::LayoutEngine,
        layout_mode::LayoutMode,
        routed_window_graph::RoutedWindowGraph,
        window_geometry::build_window_geometry_with_anchors,
    };

    type PortGraph = StableDiGraph<(), EdgePorts>;

    const FORWARD: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::West);
    const BACKWARD: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::East);
    const EAST_EAST: EdgePorts = EdgePorts::new(NodeSide::East, NodeSide::East);
    const WEST_WEST: EdgePorts = EdgePorts::new(NodeSide::West, NodeSide::West);

    fn edge(source: usize, target: usize, ports: EdgePorts) -> PortedEdge<NodeIndex> {
        PortedEdge::new(NodeIndex::new(source), NodeIndex::new(target), ports)
    }

    /// Lay out and route a graph of nodes of `sizes` joined by `edges`, drawing the nodes that
    /// `is_visible` accepts and one copy per neighbor of the `replicated` node.
    fn routed(
        sizes: &[(u64, u64)],
        edges: &[PortedEdge<NodeIndex>],
        layout_mode: LayoutMode,
        is_visible: impl Fn(NodeIndex) -> bool,
        replicated: Option<NodeIndex>,
    ) -> RoutedWindowGraph {
        let mut graph = PortGraph::new();
        for _ in sizes {
            graph.add_node(());
        }
        for edge in edges {
            graph.add_edge(edge.source, edge.target, edge.ports);
        }
        let mut engine = LayoutEngine::new(graph);
        engine.set_edge_ports(|graph, &edge| graph[edge]);
        engine.set_layout_mode(layout_mode);
        if let Some(replicated) = replicated {
            engine
                .set_replicate_nodes(Some(Arc::new(move |node| node == replicated)))
                .expect("should set replication");
        }
        let window = engine
            .window_for(NodeIndex::new(0), 100)
            .expect("should build a window of the whole graph");
        let (domain_edges, mirrors) = (window.domain_edges.clone(), window.mirrors.clone());
        let geometry = build_window_geometry_with_anchors(
            window,
            &GapPolicy::default(),
            layout_mode,
            |role| match role {
                NodeRole::Data(node) if is_visible(*node) => sizes[node.index()],
                _ => (1, 1),
            },
            &is_visible,
            |_| false,
            |_| VerticalAnchor::Center,
        );
        RoutedWindowGraph::from_window_geometry(&geometry, &domain_edges, &mirrors)
    }

    fn route(graph: &RoutedWindowGraph, edge: PortedEdge<NodeIndex>) -> Vec<WorldPos> {
        graph
            .route(&edge)
            .unwrap_or_else(|| panic!("should trace {edge:?}"))
            .to_vec()
    }

    #[test]
    fn test_two_loops_around_a_node_take_a_rectilinear_lane_each() {
        let loops = [edge(0, 0, FORWARD), edge(0, 0, BACKWARD)];

        let graph = routed(&[(6, 1)], &loops, LayoutMode::Rectilinear, |_| true, None);

        let mut reversed = route(&graph, loops[1]);
        reversed.reverse();
        assert_ne!(
            route(&graph, loops[0]),
            reversed,
            "each loop has routing nodes of its own"
        );
    }

    #[test]
    fn test_a_hairpin_lane_includes_the_stretch_it_shares_with_other_edges() {
        let edges = [
            edge(0, 0, EAST_EAST),
            edge(0, 0, FORWARD),
            edge(0, 1, FORWARD),
            edge(1, 0, EAST_EAST),
        ];

        let graph = routed(
            &[(6, 3), (7, 1)],
            &edges,
            LayoutMode::Rectilinear,
            |_| true,
            None,
        );

        for edge in edges {
            route(&graph, edge);
        }
    }

    #[test]
    fn test_a_twin_beside_another_edge_of_its_direction_shares_the_route_it_reverses() {
        // The edge from 1 back to 0 on the same sides as the forward edge gets no room of its
        // own, because the west to west edge already joins 1 to 0.
        let forward = edge(0, 1, FORWARD);
        let twin = edge(1, 0, BACKWARD);
        let edges = [forward, twin, edge(1, 0, WEST_WEST)];

        let graph = routed(
            &[(3, 1), (3, 1)],
            &edges,
            LayoutMode::Rectilinear,
            |_| true,
            None,
        );

        for (_, _, bundle) in graph.edges() {
            assert_eq!(bundle.contains(&forward), bundle.contains(&twin));
        }
        route(&graph, twin);
    }

    #[test]
    fn test_mirrored_edges_into_a_junction_share_its_segments() {
        let forward = edge(0, 1, BACKWARD);
        let mirror = edge(1, 0, FORWARD);

        let graph = routed(
            &[(3, 1), (3, 1)],
            &[forward, mirror],
            LayoutMode::Curved,
            |node| node.index() == 0,
            None,
        );

        assert!(graph.edges().count() > 0);
        for (_, _, bundle) in graph.edges() {
            assert_eq!(bundle.contains(&forward), bundle.contains(&mirror));
        }
        route(&graph, forward);
        route(&graph, mirror);
    }

    // Junction placement keeps one position for a replicated junction, so an edge that meets
    // another copy cannot be traced.
    #[test]
    #[should_panic(expected = "no route for these edges of a Curved window")]
    fn test_a_curved_window_with_an_untraced_edge_panics_where_it_is_built() {
        let edges = [edge(2, 0, FORWARD), edge(2, 1, FORWARD)];

        routed(
            &[(1, 1), (1, 1), (1, 1)],
            &edges,
            LayoutMode::Curved,
            |node| node.index() != 2,
            Some(NodeIndex::new(2)),
        );
    }

    // The arc of a curved hairpin is only drawn beside a visible node.
    #[test]
    #[should_panic(expected = "no route for these edges of a Curved window")]
    fn test_a_curved_hairpin_on_a_junction_is_untraced() {
        routed(
            &[(1, 1)],
            &[edge(0, 0, EAST_EAST)],
            LayoutMode::Curved,
            |_| false,
            None,
        );
    }

    #[test]
    fn test_every_edge_is_traced_beside_a_dogleg_whose_ends_are_one_row_apart() {
        // Routing these edges leaves a detour between two adjacent rows. There is no row to
        // center it on, and moving it onto either end would lose the wires beyond that end.
        let edges = [
            edge(2, 0, FORWARD),
            edge(0, 1, WEST_WEST),
            edge(0, 2, BACKWARD),
        ];

        let graph = routed(
            &[(1, 1), (1, 1), (1, 1)],
            &edges,
            LayoutMode::Rectilinear,
            |_| true,
            None,
        );

        assert_eq!(graph.untraced_edges, []);
        for edge in edges {
            route(&graph, edge);
        }
    }

    #[test]
    fn test_the_router_gives_a_hairpin_no_segment_beside_a_pair_joined_both_ways() {
        // A known gap in the rectilinear router: it labels a hairpin's lane with the segments
        // no other edge claimed, and here it finds none from the node.
        let hairpin = edge(0, 0, EAST_EAST);
        let edges = [edge(0, 1, FORWARD), edge(1, 0, BACKWARD), hairpin];

        let graph = routed(
            &[(1, 1), (1, 1)],
            &edges,
            LayoutMode::Rectilinear,
            |_| true,
            None,
        );

        assert_eq!(graph.untraced_edges, [hairpin]);
        assert!(
            graph
                .edges()
                .all(|(_, _, bundle)| !bundle.contains(&hairpin))
        );
    }
}
