use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

use petgraph::{
    Direction,
    graph::{EdgeIndex, NodeIndex},
    stable_graph::StableDiGraph,
    visit::EdgeRef,
};
use rust_sugiyama::{LayoutVertex, configure::Config, from_edges_with_dummies};
use serde::{Deserialize, Serialize};

use crate::{
    edge_ports::{NodeSide, PortedEdge},
    geometry::{LocalPos, WorldPos, WorldRect},
    layout_compaction::base_step,
    window_graph::{WindowEdge, WindowGraph, WindowNode},
};
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisualDetail {
    Minimal,
    Full,
    Truncated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct JunctionSymbol {
    pub index: u8,
}

impl JunctionSymbol {
    /// Dashed box-drawing characters for routing nodes
    /// Index: 4-bit value where bits represent [North, East, South, West]
    const DASHED_ROUTING_GLYPHS: [char; 16] = [
        '?', // 0000 ____
        '╴', // 0001 ___W
        '╷', // 0010 __S_
        '╮', // 0011 __SW
        '╶', // 0100 _E__
        '┄', // 0101 _E_W (light triple dash horizontal)
        '╭', // 0110 _ES_
        '┬', // 0111 _ESW
        '╵', // 1000 N___
        '╯', // 1001 N__W
        '┆', // 1010 N_S_ (light triple dash vertical)
        '┤', // 1011 N_SW
        '╰', // 1100 NE__
        '┴', // 1101 NE_W
        '├', // 1110 NES_
        '┼', // 1111 NESW
    ];
    /// Heavy box-drawing characters for highlighted routing nodes
    /// Index: 4-bit value where bits represent [North, East, South, West]
    const HEAVY_ROUTING_GLYPHS: [char; 16] = [
        '?', // 0000 ____
        '╸', // 0001 ___W
        '╻', // 0010 __S_
        '┓', // 0011 __SW
        '╺', // 0100 _E__
        '━', // 0105 _E_W
        '┏', // 0110 _ES_
        '┳', // 0111 _ESW
        '╹', // 1000 N___
        '┛', // 1001 N__W
        '┃', // 1010 N_S_
        '┫', // 1011 N_SW
        '┗', // 1100 NE__
        '┻', // 1101 NE_W
        '┣', // 1110 NES_
        '╋', // 1111 NESW
    ];
    /// Box-drawing characters for routing nodes based on connection directions
    /// Index: 4-bit value where bits represent [North, East, South, West]
    const ROUTING_GLYPHS: [char; 16] = [
        '?', // 0000 ____
        '╴', // 0001 ___W
        '╷', // 0010 __S_
        '╮', // 0011 __SW
        '╶', // 0100 _E__
        '─', // 0101 _E_W
        '╭', // 0110 _ES_
        '┬', // 0111 _ESW
        '╵', // 1000 N___
        '╯', // 1001 N__W
        '│', // 1010 N_S_
        '┤', // 1011 N_SW
        '╰', // 1100 NE__
        '┴', // 1101 NE_W
        '├', // 1110 NES_
        '┼', // 1111 NESW
    ];

    /// Get the routing glyph character for this index
    pub fn glyph(&self) -> char {
        Self::ROUTING_GLYPHS
            .get(self.index as usize)
            .copied()
            .unwrap_or('?')
    }

    /// Get the heavy routing glyph character for this index
    pub(crate) fn heavy_glyph(&self) -> char {
        Self::HEAVY_ROUTING_GLYPHS
            .get(self.index as usize)
            .copied()
            .unwrap_or('?')
    }

    /// Get the dashed routing glyph character for this index
    pub(crate) fn dashed_glyph(&self) -> char {
        Self::DASHED_ROUTING_GLYPHS
            .get(self.index as usize)
            .copied()
            .unwrap_or('?')
    }

    /// Create a new GlyphIndex from a u8 value
    pub fn new(value: u8) -> Self {
        Self { index: value }
    }
}

/// NodeRole represents the distinction between nodes that were in the input graph (Data)  
/// and dummy nodes that were added to route the edges during layout (Routing).
/// The Data variant stores the original domain graph NodeIndex.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NodeRole {
    Data(NodeIndex),
    Routing, // No stored data - glyph computed on-the-fly from connectivity
    /// Layered boundary door whose payload is its off-window navigation target.
    Wormhole(NodeIndex),
    /// Virtual node upstream of every pure source of a window, which gives the layering a single
    /// entry point. It and its edges are removed from the structure before assembly, so no
    /// assembled layout contains one.
    Source,
    /// The mirror of [`Self::Source`], downstream of every pure sink of a window.
    Sink,
}

/// The row used for vertical alignment and edge attachment. World Y increases upward.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerticalAnchor {
    /// Center the node around its connection row (the historical layout).
    #[default]
    Center,
    /// Place the top row on the connection row, with all remaining rows below it.
    Top,
}

impl VerticalAnchor {
    /// Offset from the connection row to the discrete rectangle center.
    pub(crate) fn center_offset(self, height: u64) -> i64 {
        match self {
            Self::Center => 0,
            Self::Top => -(height as i64 / 2),
        }
    }

    /// The occupied rectangle around an attachment point; X remains centered.
    pub fn rect(self, position: WorldPos, size: (u64, u64)) -> WorldRect {
        WorldRect::from_center_and_size(
            WorldPos::new(position.x, position.y + self.center_offset(size.1)),
            size,
        )
    }
}

/// Layout graphs contain two types of nodes: nodes that represent the input nodes,
/// and new nodes that were added to route the edges during layout. The role field
/// with NodeRole enum indicate which type the node is.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutNode {
    pub role: NodeRole,
    /// Edge attachment point: horizontal center and the selected vertical anchor.
    pub pos: LocalPos,
    /// The row positioned at `pos.y`; remaining rows follow this anchor.
    #[serde(default)]
    pub vertical_anchor: VerticalAnchor,
    pub size: (u64, u64),
    /// The Sugiyama layer column this node was assembled into. Every node assembled from a
    /// window's structure has one - data, routing and wormhole nodes alike. Junctions reset it to
    /// `None`, nodes the edge router adds never have one, and compaction re-snaps the layer of
    /// Data nodes to the nearest anchor column.
    pub layer: Option<i32>,
    /// Fixed horizontal offset of a curved side port from its layer's center column.
    #[serde(default)]
    pub(crate) side_port_offset: i64,
    /// Data node whose row and column this side port follows during compaction.
    #[serde(default)]
    pub(crate) side_port_anchor: Option<NodeIndex<u32>>,
    /// Sides with curved self-edges, used to reserve room beyond the visible node border.
    #[serde(default)]
    pub(crate) hairpin_west: bool,
    #[serde(default)]
    pub(crate) hairpin_east: bool,
    /// A node this one stays a fixed number of rows from during vertical compaction, and that
    /// number of rows (negative above it).
    #[serde(default)]
    pub(crate) row_tether: Option<(NodeIndex<u32>, i64)>,
    /// A copy of a node shown once per neighbor (see `LayoutEngine::set_replicate_nodes`). It
    /// is drawn and can be selected through the domain node it represents.
    #[serde(default)]
    pub is_replica: bool,
}

impl LayoutNode {
    /// The occupied rectangle, translated by a world offset.
    pub fn rect(&self, offset: WorldPos) -> WorldRect {
        self.vertical_anchor.rect(
            WorldPos::new(self.pos.x + offset.x, self.pos.y + offset.y),
            self.size,
        )
    }

    /// Minimum distance to the next node in increasing world Y, before any blank rows.
    pub(crate) fn vertical_separation(&self, next: &Self) -> i64 {
        base_step(self.size.1 as i64, next.size.1 as i64)
            + self.vertical_anchor.center_offset(self.size.1)
            - next.vertical_anchor.center_offset(next.size.1)
    }

    pub fn new(role: NodeRole, pos: LocalPos, size: (u64, u64), layer: Option<i32>) -> Self {
        Self {
            role,
            vertical_anchor: VerticalAnchor::Center,
            pos,
            size,
            layer,
            side_port_offset: 0,
            side_port_anchor: None,
            hairpin_west: false,
            hairpin_east: false,
            row_tether: None,
            is_replica: false,
        }
    }

    pub fn data(
        domain_node_idx: NodeIndex,
        pos: LocalPos,
        size: (u64, u64),
        layer: Option<i32>,
    ) -> Self {
        Self::new(NodeRole::Data(domain_node_idx), pos, size, layer)
    }

    pub fn routing(pos: LocalPos, size: (u64, u64)) -> Self {
        Self::new(NodeRole::Routing, pos, size, None)
    }
}

/// One segment of a layout with the domain edges that run along it, its bundle. During layout,
/// multiple edges may be bundled together for simplified visualization and routing purposes.
/// Each entry names one domain edge in full, so membership alone says whether an edge uses the
/// segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayoutEdge {
    pub bundle: Vec<PortedEdge<NodeIndex>>,
    /// The side of its anchor that an edge between two nodes of one layer leaves from, for a
    /// lateral bend: the vertical edge from a node to the routing node seated beside it. `None`
    /// for an edge between layers. A curved layout draws it as a loop that bulges toward the side.
    pub(crate) in_layer_side: Option<NodeSide>,
}

impl LayoutEdge {
    pub fn new(domain_edge: PortedEdge<NodeIndex>) -> Self {
        Self {
            bundle: vec![domain_edge],
            in_layer_side: None,
        }
    }

    pub fn empty() -> Self {
        Self {
            bundle: Vec::new(),
            in_layer_side: None,
        }
    }
}

impl Default for LayoutEdge {
    fn default() -> Self {
        Self::empty()
    }
}

/// Which window-graph node this vertex stands for. `None` marks a routing dummy: every dummy
/// vertex here comes straight from `rust_sugiyama::from_edges_with_dummies`'s own
/// crossing-minimized placement, not something gen-tui synthesizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct StructureVertex {
    pub(crate) input_node_idx: Option<NodeIndex<u32>>,
}

/// Which window-graph edge (if any) this hop belongs to, so a dummy chain traces back to the
/// domain edge it routes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StructureEdge {
    pub(crate) domain_edge: WindowEdge,
}

/// Cached, size-independent Sugiyama layers and routing vertices for one window.
#[derive(Debug, Clone)]
pub struct WindowStructure {
    /// Post-layering vertex graph. Dummy routing vertices are present; each data vertex
    /// carries the window-graph node index it stands for in `StructureVertex::input_node_idx`.
    pub(crate) vertex_graph: StableDiGraph<StructureVertex, StructureEdge, u32>,
    /// Per-layer vertex ordering from crossing minimization. The outer index is the layer;
    /// the inner order is the within-layer ordering. Entries index `vertex_graph`.
    pub(crate) vertex_layers: Vec<Vec<NodeIndex<u32>>>,
}

impl WindowStructure {
    /// Locate the window-graph node `window_node` in the layered structure, returning its
    /// `(layer index, within-layer order)`. Both are indices into `vertex_layers`. Returns
    /// `None` when no vertex carries that window-graph node (for example a dummy routing
    /// vertex, which has no `input_node_idx`).
    pub fn locate(&self, window_node: NodeIndex<u32>) -> Option<(usize, usize)> {
        self.vertex_layers
            .iter()
            .enumerate()
            .find_map(|(layer_index, layer)| {
                layer
                    .iter()
                    .position(|&vertex_idx| {
                        self.vertex_graph
                            .node_weight(vertex_idx)
                            .and_then(|vertex| vertex.input_node_idx)
                            == Some(window_node)
                    })
                    .map(|order| (layer_index, order))
            })
    }
}

/// A builder for the size-independent Sugiyama structure of a crawled window's layout graph.
///
/// The cached layer framework is reused across zoom levels so the relative orientation of nodes
/// remains stable while `WindowGeometry::new` computes window geometry at the current detail.
#[derive(Debug)]
pub(crate) struct WindowStructureBuilder<'a> {
    window_graph: &'a StableDiGraph<WindowNode, WindowEdge, u32>,
    /// Pairs of data nodes that Sugiyama must layer in order. See `with_ordering_edges`.
    ordering_edges: Vec<(NodeIndex<u32>, NodeIndex<u32>)>,
    vertex_graph: StableDiGraph<StructureVertex, StructureEdge, u32>,
    vertex_layers: Option<Vec<Vec<NodeIndex<u32>>>>,
    config: Config,
    /// Copied from `WindowGraph::tie_sources_and_sinks` at construction.
    tie_sources_and_sinks: bool,
}

/// One slot in a recovered layer: a real window-graph node, or a routing dummy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LayerEntry {
    Real(NodeIndex<u32>),
    Dummy(u32),
}

/// Per-layer slot ordering: outer index is the layer, inner is `(layer entry, x)` sorted by x.
type LayerSlots = Vec<Vec<(LayerEntry, f64)>>;
/// Each multi-layer window-graph edge's routing-dummy chain, as returned by
/// `from_edges_with_dummies`, keyed by the edge's position among the window graph's edges so that
/// parallel edges between the same two nodes keep chains of their own.
type DummyChains = HashMap<usize, Vec<u32>>;
/// One dense edge fed to `from_edges_with_dummies`, paired with the window-graph endpoints it
/// came from so a returned `LayoutVertex::Dummy(edge_id)` can be traced back to them.
type DenseEdgeWithEndpoints = ((u32, u32), (NodeIndex<u32>, NodeIndex<u32>));
/// Raw per-vertex output from `from_edges_with_dummies`, grouped by layer before dummy ids are
/// minted (see `WindowStructureBuilder::build_layers`).
type RawLayerGroups = HashMap<u64, Vec<(LayoutVertex<usize, usize>, f64)>>;

impl<'a> WindowStructureBuilder<'a> {
    /// Create a new WindowStructureBuilder for the given window graph.
    pub fn new(window: &'a WindowGraph) -> Self {
        Self {
            window_graph: &window.graph,
            ordering_edges: Vec::new(),
            vertex_graph: StableDiGraph::new(),
            vertex_layers: None,
            config: Config::default(),
            tie_sources_and_sinks: window.tie_sources_and_sinks,
        }
    }

    /// Supply pairs of data nodes whose layers must stay in the given order while Sugiyama runs.
    /// Edges carried around their nodes by lateral bend nodes use them to keep their endpoints'
    /// layers in order; the pairs add no edge to the structure, and the dummies Sugiyama routes
    /// along them are dropped from the layers.
    pub(crate) fn with_ordering_edges(
        mut self,
        ordering_edges: Vec<(NodeIndex<u32>, NodeIndex<u32>)>,
    ) -> Self {
        self.ordering_edges = ordering_edges;
        self
    }

    /// Establish the detail-independent structure of the window: validate the graph, then layer
    /// and order every vertex - real and dummy alike - via
    /// `rust_sugiyama::from_edges_with_dummies` (see `StructureVertex`). Idempotent; a single-node
    /// window needs no layering.
    pub(crate) fn build_structure(&mut self) -> Result<(), String> {
        if self.window_graph.node_count() == 0 {
            return Err("Cannot compute layout for empty graph".to_string());
        }

        // Single node graph: bypasses Sugiyama and edge routing entirely, so there is no
        // structure to build.
        if self.window_graph.node_count() == 1 {
            return Ok(());
        }

        // A virtual source and sink give the layering a single entry and exit; they exist for the
        // layering alone and are dropped from the structure below.
        let mut working_graph = self.window_graph.clone();
        let virtual_elements = if self.tie_sources_and_sinks {
            add_virtual_source_and_sink(&mut working_graph)
        } else {
            VirtualElements::default()
        };

        // Sugiyama layering requires a connected graph.
        let components = count_connected_components(&working_graph);
        if components > 1 {
            return Err(format!(
                "Graph is disconnected ({} components). Layout requires a connected graph.",
                components
            ));
        }

        if self.vertex_layers.is_some() {
            return Ok(());
        }

        // Dense id map: window-graph `NodeIndex` -> contiguous u32 id fed to `from_edges`.
        // Dummy nodes get fresh ids past the end of this range (see below).
        let window_ids: Vec<NodeIndex<u32>> = working_graph.node_indices().collect();
        let dense_id: HashMap<NodeIndex<u32>, u32> = window_ids
            .iter()
            .enumerate()
            .map(|(dense, &window_idx)| (window_idx, dense as u32))
            .collect();

        let (layers_full, dummy_chains): (LayerSlots, DummyChains) =
            self.build_layers(&working_graph, &virtual_elements, &window_ids, &dense_id);

        // Build `vertex_graph`: one vertex per real/dummy layer entry, then wire each
        // window-graph edge through its dummy chain (if any).
        let mut vertex_graph = StableDiGraph::<StructureVertex, StructureEdge, u32>::new();
        let mut window_to_vertex: HashMap<NodeIndex<u32>, NodeIndex<u32>> = HashMap::new();
        let mut dummy_to_vertex: HashMap<u32, NodeIndex<u32>> = HashMap::new();
        let mut vertex_layers: Vec<Vec<NodeIndex<u32>>> = Vec::with_capacity(layers_full.len());
        for layer in &layers_full {
            let mut vertex_layer = Vec::with_capacity(layer.len());
            for &(entry, _) in layer {
                let vertex_idx = match entry {
                    LayerEntry::Real(window_idx) => {
                        let v = vertex_graph.add_node(StructureVertex {
                            input_node_idx: Some(window_idx),
                        });
                        window_to_vertex.insert(window_idx, v);
                        v
                    }
                    LayerEntry::Dummy(dummy_id) => {
                        let v = vertex_graph.add_node(StructureVertex {
                            input_node_idx: None,
                        });
                        dummy_to_vertex.insert(dummy_id, v);
                        v
                    }
                };
                vertex_layer.push(vertex_idx);
            }
            vertex_layers.push(vertex_layer);
        }

        for (edge_position, edge_idx) in working_graph.edge_indices().enumerate() {
            // The virtual nodes only shaped the layering: they and every edge touching them,
            // dummy chains included, are dropped before anything is assembled.
            if virtual_elements.edges.contains(&edge_idx) {
                continue;
            }
            let Some((tail_w, head_w)) = working_graph.edge_endpoints(edge_idx) else {
                continue;
            };
            let window_edge: WindowEdge = *working_graph
                .edge_weight(edge_idx)
                .expect("should find an edge weight");

            let mut tail_vertex = window_to_vertex[&tail_w];
            if let Some(chain) = dummy_chains.get(&edge_position) {
                for &dummy_id in chain {
                    let dummy_vertex = dummy_to_vertex[&dummy_id];
                    vertex_graph.add_edge(
                        tail_vertex,
                        dummy_vertex,
                        StructureEdge {
                            domain_edge: window_edge,
                        },
                    );
                    tail_vertex = dummy_vertex;
                }
            }
            let head_vertex = window_to_vertex[&head_w];
            vertex_graph.add_edge(
                tail_vertex,
                head_vertex,
                StructureEdge {
                    domain_edge: window_edge,
                },
            );
        }

        self.vertex_graph = vertex_graph;
        self.vertex_layers = Some(vertex_layers);

        Ok(())
    }

    /// Call `from_edges_with_dummies` once, which layers and orders every vertex - real and
    /// dummy alike - via full-graph crossing minimization. Every multi-layer edge's dummy chain
    /// comes straight from that single call; nothing is reconstructed or moved. The ordering edges
    /// (see `with_ordering_edges`) take part in the layering and crossing minimization, then their
    /// dummies are dropped, so they leave no trace in the layers.
    fn build_layers(
        &self,
        working_graph: &StableDiGraph<WindowNode, WindowEdge, u32>,
        virtual_elements: &VirtualElements,
        window_ids: &[NodeIndex<u32>],
        dense_id: &HashMap<NodeIndex<u32>, u32>,
    ) -> (LayerSlots, DummyChains) {
        // Build the dense edge list `from_edges_with_dummies` needs alongside a parallel list of
        // window-graph endpoints, in lockstep, so `edge_endpoints[edge_id]` always names the
        // input edge a returned `LayoutVertex::Dummy(edge_id)` subdivides.
        let dense_edges_with_endpoints: Vec<DenseEdgeWithEndpoints> = working_graph
            .edge_indices()
            .filter_map(|edge_idx| working_graph.edge_endpoints(edge_idx))
            .map(|(tail_w, head_w)| ((dense_id[&tail_w], dense_id[&head_w]), (tail_w, head_w)))
            .collect();
        let virtual_edge_ids: HashSet<usize> = working_graph
            .edge_indices()
            .enumerate()
            .filter(|(_, edge_idx)| virtual_elements.edges.contains(edge_idx))
            .map(|(position, _)| position)
            .collect();
        let mut dense_edges: Vec<(u32, u32)> =
            dense_edges_with_endpoints.iter().map(|&(e, _)| e).collect();
        let real_edges: HashSet<_> = dense_edges.iter().copied().collect();
        let mut edge_endpoints: Vec<(NodeIndex<u32>, NodeIndex<u32>)> =
            dense_edges_with_endpoints.iter().map(|&(_, w)| w).collect();
        // A pair already joined by a real edge is ordered by that edge and needs no extra one.
        let first_ordering_edge = dense_edges.len();
        let mut added_ordering_edges = Vec::new();
        for &(earlier, later) in &self.ordering_edges {
            let pair = (dense_id[&earlier], dense_id[&later]);
            if !real_edges.contains(&pair) && !added_ordering_edges.contains(&(earlier, later)) {
                dense_edges.push(pair);
                edge_endpoints.push((earlier, later));
                added_ordering_edges.push((earlier, later));
            }
        }

        let mut layouts = from_edges_with_dummies(&dense_edges, &self.config);
        let (positions, _width, _height) = layouts
            .pop()
            .expect("a connected, non-empty graph produces exactly one subgraph layout");
        debug_assert!(
            layouts.is_empty(),
            "window graph connectivity is validated above"
        );

        // Group by layer (y), keeping each vertex's raw `LayoutVertex` for now - the crate's
        // output order has no relationship to layer order, so dummy ids can only be minted once
        // layers are sorted low to high below; minting them here would scramble each edge's
        // chain into an arbitrary order instead of tail-to-head.
        let mut groups: RawLayerGroups = HashMap::new();
        for (vertex, (x, y)) in positions {
            groups.entry(y.to_bits()).or_default().push((vertex, x));
        }
        let mut layer_ys: Vec<f64> = groups.keys().map(|&bits| f64::from_bits(bits)).collect();
        layer_ys.sort_by(f64::total_cmp);

        // Now walk layers low to high, sorting each by x, minting a fresh globally-unique id for
        // each dummy vertex and appending it to its edge's chain accumulator - both in true layer
        // order, since that's the order this loop visits them in.
        let mut layers_full: LayerSlots = Vec::with_capacity(layer_ys.len());
        let mut chains_by_edge: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut next_id: u32 = 0;
        for y in &layer_ys {
            let mut layer = groups.remove(&y.to_bits()).unwrap();
            layer.sort_by(|a, b| a.1.total_cmp(&b.1));
            let layer: Vec<(LayerEntry, f64)> = layer
                .into_iter()
                .filter_map(|(vertex, x)| {
                    let entry = match vertex {
                        LayoutVertex::Node(dense)
                            if virtual_elements.nodes.contains(&window_ids[dense]) =>
                        {
                            return None;
                        }
                        LayoutVertex::Node(dense) => LayerEntry::Real(window_ids[dense]),
                        LayoutVertex::Dummy(edge_id)
                            if edge_id >= first_ordering_edge
                                || virtual_edge_ids.contains(&edge_id) =>
                        {
                            return None;
                        }
                        LayoutVertex::Dummy(edge_id) => {
                            let id = next_id;
                            next_id += 1;
                            chains_by_edge.entry(edge_id).or_default().push(id);
                            LayerEntry::Dummy(id)
                        }
                    };
                    Some((entry, x))
                })
                .collect();
            if !layer.is_empty() {
                layers_full.push(layer);
            }
        }

        absorb_virtual_chains(
            &mut layers_full,
            &mut chains_by_edge,
            working_graph,
            virtual_elements,
        );
        layers_full.retain(|layer| !layer.is_empty());

        let dummy_chains: DummyChains = chains_by_edge.into_iter().collect();

        (layers_full, dummy_chains)
    }

    /// Clone out the size-independent structure established by `build_structure`, or `None`
    /// if no layering was built (an empty or single-node window). The caller caches this
    /// on the window so later detail switches can reuse the layering without re-running
    /// Sugiyama.
    pub fn structure(&self) -> Option<WindowStructure> {
        self.vertex_layers
            .as_ref()
            .map(|vertex_layers| WindowStructure {
                vertex_graph: self.vertex_graph.clone(),
                vertex_layers: vertex_layers.clone(),
            })
    }
}

/// The virtual nodes and edges `add_virtual_source_and_sink` put in a working copy of a window
/// graph. Positions in the working copy's edge list identify them again after layering.
#[derive(Debug, Default)]
struct VirtualElements {
    nodes: HashSet<NodeIndex<u32>>,
    edges: HashSet<EdgeIndex<u32>>,
}

/// Give a window that has several pure sources (nodes with no incoming edge) one shared virtual
/// source upstream of all of them, and likewise one virtual sink downstream of all its pure
/// sinks, so the graph is connected through them and its sources and sinks are layered together.
/// A single source or sink needs no partner, so a window with one of each is left as it is. The working copy's added nodes and edges are returned so
/// `build_structure` can remove them again once the layers are known.
fn add_virtual_source_and_sink(
    graph: &mut StableDiGraph<WindowNode, WindowEdge, u32>,
) -> VirtualElements {
    let pure_sources: Vec<NodeIndex<u32>> = graph
        .node_indices()
        .filter(|&node| {
            graph
                .neighbors_directed(node, Direction::Incoming)
                .next()
                .is_none()
        })
        .collect();
    let pure_sinks: Vec<NodeIndex<u32>> = graph
        .node_indices()
        .filter(|&node| {
            graph
                .neighbors_directed(node, Direction::Outgoing)
                .next()
                .is_none()
        })
        .collect();

    let mut virtual_elements = VirtualElements::default();
    if pure_sources.len() > 1 {
        let source = graph.add_node(WindowNode::Source);
        virtual_elements.nodes.insert(source);
        for node in pure_sources {
            virtual_elements
                .edges
                .insert(graph.add_edge(source, node, None));
        }
    }
    if pure_sinks.len() > 1 {
        let sink = graph.add_node(WindowNode::Sink);
        virtual_elements.nodes.insert(sink);
        for node in pure_sinks {
            virtual_elements
                .edges
                .insert(graph.add_edge(node, sink, None));
        }
    }
    virtual_elements
}

/// Undo the long dummy chains that tying sources and sinks together leaves behind. The virtual
/// source pins every pure source to the first layer, so a source with a single neighbor ends up
/// with a dummy chain running all the way to that neighbor. The source takes the place of the last
/// dummy in that chain, directly upstream of its neighbor, and the rest of the chain and the
/// source's old slot are removed. A sink with a single neighbor is handled the other way round,
/// taking the first dummy of the chain that reaches it. Sources and sinks with several neighbors
/// stay where the tie put them.
fn absorb_virtual_chains(
    layers: &mut LayerSlots,
    chains_by_edge: &mut HashMap<usize, Vec<u32>>,
    working_graph: &StableDiGraph<WindowNode, WindowEdge, u32>,
    virtual_elements: &VirtualElements,
) {
    let edge_positions: HashMap<EdgeIndex<u32>, usize> = working_graph
        .edge_indices()
        .enumerate()
        .map(|(position, edge_idx)| (edge_idx, position))
        .collect();

    for direction in [Direction::Outgoing, Direction::Incoming] {
        let is_source_pass = direction == Direction::Outgoing;
        let mut tied_nodes: Vec<NodeIndex<u32>> = virtual_elements
            .edges
            .iter()
            .filter_map(|&edge_idx| {
                let (tail, head) = working_graph.edge_endpoints(edge_idx)?;
                let (virtual_node, real_node) = if is_source_pass {
                    (tail, head)
                } else {
                    (head, tail)
                };
                let expected = if is_source_pass {
                    matches!(
                        working_graph.node_weight(virtual_node),
                        Some(WindowNode::Source)
                    )
                } else {
                    matches!(
                        working_graph.node_weight(virtual_node),
                        Some(WindowNode::Sink)
                    )
                };
                expected.then_some(real_node)
            })
            .collect();
        tied_nodes.sort();

        for node in tied_nodes {
            let mut real_edges = working_graph
                .edges_directed(node, direction)
                .filter(|edge_ref| !virtual_elements.edges.contains(&edge_ref.id()));
            let (Some(only_edge), None) = (real_edges.next(), real_edges.next()) else {
                continue;
            };
            let Some(chain) = chains_by_edge.remove(&edge_positions[&only_edge.id()]) else {
                continue;
            };
            if chain.is_empty() {
                continue;
            }
            // The node keeps the dummy slot touching its neighbor; the others are dropped.
            let kept = if is_source_pass {
                chain[chain.len() - 1]
            } else {
                chain[0]
            };
            let removed: HashSet<LayerEntry> = chain
                .iter()
                .filter(|&&dummy_id| dummy_id != kept)
                .map(|&dummy_id| LayerEntry::Dummy(dummy_id))
                .chain([LayerEntry::Real(node)])
                .collect();
            for layer in layers.iter_mut() {
                layer.retain(|(entry, _)| !removed.contains(entry));
                for (entry, _) in layer.iter_mut() {
                    if *entry == LayerEntry::Dummy(kept) {
                        *entry = LayerEntry::Real(node);
                    }
                }
            }
        }
    }
}

/// Helper to count connected components in an undirected sense for a StableGraph
fn count_connected_components<N, E>(graph: &StableDiGraph<N, E, u32>) -> usize {
    let mut visited = std::collections::HashSet::new();
    let mut components = 0;

    for node in graph.node_indices() {
        if !visited.contains(&node) {
            components += 1;
            // BFS traversal
            let mut queue = std::collections::VecDeque::new();
            queue.push_back(node);
            visited.insert(node);

            while let Some(current) = queue.pop_front() {
                for neighbor in graph.neighbors_undirected(current) {
                    if !visited.contains(&neighbor) {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    components
}
