//! Which side of its two nodes an edge attaches to.
//!
//! Layouts read left to right, so an edge normally leaves the east side of its source and
//! arrives at the west side of its target. An edge that attaches elsewhere, such as the two
//! ends of a head-to-head repeat, is carried around its nodes by lateral bend nodes; see
//! `crate::edge_plan`.

use serde::{Deserialize, Serialize};

/// A side of a node: the end the layout reads first (west) or last (east).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NodeSide {
    West,
    East,
}

/// The sides an edge attaches to at its source and at its target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EdgePorts {
    pub source: NodeSide,
    pub target: NodeSide,
}

impl EdgePorts {
    pub const fn new(source: NodeSide, target: NodeSide) -> Self {
        Self { source, target }
    }
}

impl Default for EdgePorts {
    /// East to west, the way an edge reads in a plain left-to-right layout.
    fn default() -> Self {
        Self::new(NodeSide::East, NodeSide::West)
    }
}

/// A domain edge named in full: its source and target nodes plus the side each end attaches to
/// ([`EdgePorts`]). Two edges between the same pair of nodes that differ in their ports (for a
/// sequence graph, in their strands) are different edges, so this is what highlights and window
/// routes are keyed on rather than a node pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PortedEdge<N> {
    pub source: N,
    pub target: N,
    pub ports: EdgePorts,
}

impl<N> PortedEdge<N> {
    pub const fn new(source: N, target: N, ports: EdgePorts) -> Self {
        Self {
            source,
            target,
            ports,
        }
    }
}

impl<N: Eq> PortedEdge<N> {
    /// Whether the edge leaves a side of a node and returns to that same side.
    pub(crate) fn is_hairpin(&self) -> bool {
        self.source == self.target && self.ports.source == self.ports.target
    }
}

impl<N: Copy> PortedEdge<N> {
    /// The edge that runs the other way between the same two sides of the same two nodes.
    pub(crate) const fn reversed(&self) -> Self {
        Self::new(
            self.target,
            self.source,
            EdgePorts::new(self.ports.target, self.ports.source),
        )
    }

    /// The two nodes the edge joins, from source to target, whatever sides it attaches to. Layout
    /// decisions that do not depend on the sides compare edges by it.
    pub(crate) const fn node_pair(&self) -> (N, N) {
        (self.source, self.target)
    }
}

/// Which edge a highlight names.
///
/// `Exact` lights only the edge with those ports. `Between` is for callers that know only the
/// two nodes: it lights the regular west-to-east edge (default ports) between them, or, when
/// there is no such edge but exactly one edge joins the pair, that one. It never lights every
/// parallel edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeSelector<N> {
    Exact(PortedEdge<N>),
    Between { source: N, target: N },
}

impl<N: Copy> EdgeSelector<N> {
    pub const fn source(&self) -> N {
        match self {
            Self::Exact(ported_edge) => ported_edge.source,
            Self::Between { source, .. } => *source,
        }
    }

    pub const fn target(&self) -> N {
        match self {
            Self::Exact(ported_edge) => ported_edge.target,
            Self::Between { target, .. } => *target,
        }
    }
}

impl<N> From<PortedEdge<N>> for EdgeSelector<N> {
    fn from(ported_edge: PortedEdge<N>) -> Self {
        Self::Exact(ported_edge)
    }
}

impl<N> From<(N, N)> for EdgeSelector<N> {
    fn from((source, target): (N, N)) -> Self {
        Self::Between { source, target }
    }
}
