//! The crawled, coordinate-free form of a window.
//!
//! A [`WindowGraph`] is the first product of the window pipeline. `crawl::build_window_graph`
//! walks the domain graph around a batch of nodes and records its domain nodes and the
//! wormholes standing in for off-window neighbors, together with
//! the size-independent Sugiyama layering of all of them. `assembly::assemble_window` turns it
//! into an `AssembledLayout`, `layout::WindowGeometry::new` adds sizes, coordinates and routes,
//! and `RoutedWindowGraph::from_window_geometry` keys the result by world position. Nothing in
//! a `WindowGraph` depends on zoom, so `LayoutEngine` builds and caches it once per batch.

use std::{collections::HashSet, fmt};

use petgraph::stable_graph::{NodeIndex, StableDiGraph};

use crate::{edge_ports::PortedEdge, layout::WindowStructure};

/// A window's layout graph carries the domain nodes (a node a caller asked to replicate appears
/// once per neighbor, each copy carrying the same domain index) and the wormhole nodes standing in
/// for off-window neighbors. Both kinds are referenced by their `NodeIndex` during the actual
/// Layout phase. An edge that attaches to the wrong side of a node has no node of its own here; it
/// is carried around its nodes once the layers are placed (see [`crate::lateral_bends`]).
#[derive(Clone, Debug)]
pub enum WindowNode {
    Data(NodeIndex),
    /// A door standing in for one off-window neighbor of a windowed node (see
    /// `crawl::WormholeDoor`). Carries that neighbor as its navigation target.
    Wormhole(NodeIndex),
    /// Virtual node upstream of the pure sources of a window while it is layered. See
    /// `WindowStructureBuilder::build_structure`; never present in an assembled layout.
    Source,
    /// The mirror of [`Self::Source`], tying together the pure sinks.
    Sink,
}

/// Represents an edge in a window's layout graph.
/// Names the domain edge it stands for. A leg that several domain edges share names the first of
/// them (see `crate::edge_plan`), and a door's edge names the door (see
/// `crawl::WormholeDoor::domain_edge`).
/// None represents edges that don't correspond to original domain edges.
pub type WindowEdge = Option<PortedEdge<NodeIndex>>;

/// A single crawled window's directed layout graph and its cached LOD-invariant Sugiyama
/// structure. Geometry (coordinates, routing, compaction) is not resident here: `LayoutEngine`
/// assembles this once per batch and caches the result, and each `WindowScene` sizes and routes
/// that assembly again whenever zoom, node sizes or the layout mode change.
#[derive(Clone)]
pub struct WindowGraph {
    pub graph: StableDiGraph<WindowNode, WindowEdge, u32>,
    /// Level-of-detail-independent Sugiyama layering for this window (layers plus
    /// within-layer order). Computed once when the window is first laid out. `None` for
    /// empty or single-node windows, which have no layering.
    pub structure: Option<WindowStructure>,
    /// Whether layering ties the window's several pure sources (and sinks) to a shared virtual
    /// source (and sink), which are removed again before assembly. Off by default, so a window
    /// is layered exactly as it always was unless the builder asks for this.
    pub tie_sources_and_sinks: bool,
    /// The data nodes of `graph` that are copies of a replicated node. Assembly marks their
    /// layout nodes so their copies can be recognized by geometry and rendering.
    pub replica_nodes: HashSet<NodeIndex<u32>>,
}

impl Default for WindowGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowGraph {
    pub fn new() -> Self {
        WindowGraph {
            graph: StableDiGraph::new(),
            structure: None,
            tie_sources_and_sinks: false,
            replica_nodes: HashSet::new(),
        }
    }
}

impl fmt::Debug for WindowGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowGraph")
            .field("graph", &self.graph)
            .field("structure", &self.structure.as_ref().map(|_| "<Structure>"))
            .finish()
    }
}
