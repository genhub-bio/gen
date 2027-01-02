//! Converts a crawled window's cached Sugiyama structure into a layout graph.
//!
//! Assembly preserves the layer and within-layer order but leaves sizing, routing, and
//! compaction to `window_geometry`, which a `WindowScene` runs whenever zoom, node sizes or the
//! layout mode change.

use std::collections::{BTreeMap, HashMap};

use petgraph::{
    Undirected,
    stable_graph::{NodeIndex, StableGraph},
    visit::{EdgeRef, IntoEdgeReferences},
};

use crate::{
    crawl::WormholeDoor,
    edge_plan::MirroredEdges,
    edge_ports::PortedEdge,
    geometry::LocalPos,
    layout::{LayoutEdge, LayoutNode, NodeRole},
    window_graph::{WindowGraph, WindowNode},
};

/// Domain-edge instances aggregated by their assembled endpoint pair, so a bundle of parallel
/// domain edges collapses into one `LayoutEdge`. Ordered, because the layout graph's edge indices
/// follow it and later stages break ties by edge order.
type EdgeBundles = BTreeMap<(NodeIndex<u32>, NodeIndex<u32>), Vec<PortedEdge<NodeIndex>>>;

/// The assembled structure of one crawled neighborhood window.
///
/// Positions contain only a layer column and within-layer order; `LayoutEngine` caches this
/// per batch, and `WindowGeometry::new` turns it into final geometry after
/// `build_window_geometry_with_anchors` applies current-detail sizes.
#[derive(Clone)]
pub struct AssembledLayout {
    pub graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    pub width: i64,
    pub height: i64,
    /// Boundary edges to off-window nodes, filled by `LayoutEngine` after assembly.
    pub wormhole_doors: Vec<WormholeDoor<NodeIndex<u32>>>,
    /// The source, target and ports of each domain edge, filled by `LayoutEngine`; routing and
    /// arrow placement read the ports to know which side of each node an edge attaches to.
    pub domain_edges: Vec<PortedEdge<NodeIndex>>,
    /// The `(kept, dropped)` pairs among `domain_edges` that a curved layout draws as one route,
    /// filled by `LayoutEngine`. Only the kept edge of a pair is laid out.
    pub mirrors: MirroredEdges,
}

impl AssembledLayout {
    /// The domain edges that take part in the layout: all but the dropped edge of each mirrored
    /// pair.
    pub fn laid_out_edges(&self) -> Vec<PortedEdge<NodeIndex>> {
        self.domain_edges
            .iter()
            .filter(|edge| !self.mirrors.iter().any(|(_, dropped)| dropped == *edge))
            .copied()
            .collect()
    }
}

/// Assemble a window's cached Sugiyama structure into a layout graph.
pub fn assemble_window(window: &WindowGraph) -> Option<AssembledLayout> {
    let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> = StableGraph::default();

    // A single-node window bypasses Sugiyama entirely (see
    // `WindowStructureBuilder::build_structure`), so it has no cached structure. Assemble its
    // lone node directly instead of treating the window as empty.
    let Some(structure) = window.structure.as_ref() else {
        let node_index = window.graph.node_indices().next()?;
        let role = match window.graph.node_weight(node_index)? {
            WindowNode::Data(domain_idx) => NodeRole::Data(*domain_idx),
            WindowNode::Wormhole(target) => NodeRole::Wormhole(*target),
            WindowNode::Source => NodeRole::Source,
            WindowNode::Sink => NodeRole::Sink,
        };
        graph.add_node(LayoutNode::new(
            role,
            LocalPos::new_xy(0, 0),
            (1, 1),
            Some(0),
        ));
        return Some(AssembledLayout {
            graph,
            width: 0,
            height: 0,
            wormhole_doors: Vec::new(),
            domain_edges: Vec::new(),
            mirrors: Vec::new(),
        });
    };

    let mut vertex_to_assembled: HashMap<NodeIndex<u32>, NodeIndex<u32>> = HashMap::new();

    for (layer_index, layer) in structure.vertex_layers.iter().enumerate() {
        for (order, &vertex_idx) in layer.iter().enumerate() {
            let vertex = structure.vertex_graph.node_weight(vertex_idx)?;
            let role = match vertex.input_node_idx {
                Some(window_node_idx) => match window.graph.node_weight(window_node_idx)? {
                    WindowNode::Data(domain_idx) => NodeRole::Data(*domain_idx),
                    WindowNode::Wormhole(target) => NodeRole::Wormhole(*target),
                    WindowNode::Source => NodeRole::Source,
                    WindowNode::Sink => NodeRole::Sink,
                },
                None => NodeRole::Routing,
            };
            let position = LocalPos::new_xy(layer_index as i64, order as i64);
            let mut node = LayoutNode::new(role, position, (1, 1), Some(layer_index as i32));
            node.is_replica = vertex
                .input_node_idx
                .is_some_and(|window_node_idx| window.replica_nodes.contains(&window_node_idx));
            let assembled_idx = graph.add_node(node);
            vertex_to_assembled.insert(vertex_idx, assembled_idx);
        }
    }

    // Copy edges, aggregating domain-edge bundles per endpoint pair.
    let mut edge_bundles = EdgeBundles::new();
    for edge_ref in structure.vertex_graph.edge_references() {
        let domain_edge = edge_ref.weight().domain_edge;
        let (Some(&source), Some(&target)) = (
            vertex_to_assembled.get(&edge_ref.source()),
            vertex_to_assembled.get(&edge_ref.target()),
        ) else {
            continue;
        };
        let entry = edge_bundles.entry((source, target)).or_default();
        if let Some(domain_edge) = domain_edge {
            entry.push(domain_edge);
        }
    }
    for ((source, target), bundle) in edge_bundles {
        graph.add_edge(
            source,
            target,
            LayoutEdge {
                bundle,
                in_layer_side: None,
            },
        );
    }

    let (min_x, max_x, min_y, max_y) = graph.node_weights().fold(
        (i64::MAX, i64::MIN, i64::MAX, i64::MIN),
        |(min_x, max_x, min_y, max_y), node| {
            (
                min_x.min(node.pos.x),
                max_x.max(node.pos.x),
                min_y.min(node.pos.y),
                max_y.max(node.pos.y),
            )
        },
    );
    let (width, height) = if min_x > max_x {
        (0, 0)
    } else {
        (max_x - min_x, max_y - min_y)
    };

    Some(AssembledLayout {
        graph,
        width,
        height,
        wormhole_doors: Vec::new(),
        domain_edges: Vec::new(),
        mirrors: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::{
        crawl::{EagerSource, GraphCursor, WindowOptions, build_window_graph, neighborhood},
        testing::mocks::MockDomainGraph,
    };

    #[test]
    fn test_assemble_carries_data_and_routing_roles() {
        // 0 -> 1 -> 2 -> 3 with a backward edge 3 -> 0: a long enough chain to force at least one
        // Sugiyama routing dummy on the bypass.
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..4).map(|_| domain_graph.add_node(())).collect();
        for window in nodes.windows(2) {
            domain_graph.add_edge(window[0], window[1], ());
        }
        domain_graph.add_edge(nodes[3], nodes[0], ());

        let subgraph = neighborhood(
            nodes[0],
            10,
            &mut GraphCursor::new(&mut domain_graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();
        let window = build_window_graph(&subgraph, &domain_graph, &WindowOptions::default())
            .unwrap()
            .window;

        let assembled = assemble_window(&window).expect("should assemble the window");

        let data_count = assembled
            .graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Data(_)))
            .count();
        assert_eq!(data_count, 4, "every domain node should carry over");
        let routing_count = assembled
            .graph
            .node_weights()
            .filter(|node| matches!(node.role, NodeRole::Routing))
            .count();
        assert!(routing_count > 0, "the bypass should carry a routing dummy");
    }

    #[test]
    fn test_assemble_aggregates_parallel_edges_into_one_bundle() {
        // Assembly emits at most one edge for each endpoint pair.
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..4).map(|_| domain_graph.add_node(())).collect();
        domain_graph.add_edge(nodes[0], nodes[1], ());
        domain_graph.add_edge(nodes[0], nodes[2], ());
        domain_graph.add_edge(nodes[1], nodes[3], ());
        domain_graph.add_edge(nodes[2], nodes[3], ());

        let subgraph = neighborhood(
            nodes[0],
            10,
            &mut GraphCursor::new(&mut domain_graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();
        let window = build_window_graph(&subgraph, &domain_graph, &WindowOptions::default())
            .unwrap()
            .window;
        let assembled = assemble_window(&window).unwrap();

        let mut seen_pairs: HashSet<(NodeIndex<u32>, NodeIndex<u32>)> = HashSet::new();
        for edge_index in assembled.graph.edge_indices() {
            let (source, target) = assembled.graph.edge_endpoints(edge_index).unwrap();
            let pair = if source.index() <= target.index() {
                (source, target)
            } else {
                (target, source)
            };
            assert!(
                seen_pairs.insert(pair),
                "each assembled node pair should carry at most one aggregated edge"
            );
        }
    }

    #[test]
    fn test_assemble_single_node_window_has_no_structure_dependency() {
        let mut domain_graph = MockDomainGraph::new();
        let node = domain_graph.add_node(());

        let subgraph = neighborhood(
            node,
            10,
            &mut GraphCursor::new(&mut domain_graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();
        let window = build_window_graph(&subgraph, &domain_graph, &WindowOptions::default())
            .unwrap()
            .window;
        assert!(
            window.structure.is_none(),
            "a single-node window should have no Sugiyama structure"
        );

        let assembled = assemble_window(&window).expect("should assemble a single-node window");
        assert_eq!(assembled.graph.node_count(), 1);
        assert_eq!(assembled.width, 0);
        assert_eq!(assembled.height, 0);
    }

    #[test]
    fn test_assemble_edges_span_adjacent_columns() {
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..6).map(|_| domain_graph.add_node(())).collect();
        for window in nodes.windows(2) {
            domain_graph.add_edge(window[0], window[1], ());
        }

        let subgraph = neighborhood(
            nodes[0],
            10,
            &mut GraphCursor::new(&mut domain_graph, &mut EagerSource),
            &|_| false,
        )
        .unwrap();
        let window = build_window_graph(&subgraph, &domain_graph, &WindowOptions::default())
            .unwrap()
            .window;
        let assembled = assemble_window(&window).unwrap();

        // `make_rectilinear` only routes between adjacent occupied columns, so every assembled
        // edge must join nodes at most one column apart - Sugiyama's own dummy insertion
        // already guarantees this for a single window with no seam gaps to bridge.
        for edge in assembled.graph.edge_indices() {
            let (source, target) = assembled.graph.edge_endpoints(edge).unwrap();
            let source_x = assembled.graph.node_weight(source).unwrap().pos.x;
            let target_x = assembled.graph.node_weight(target).unwrap().pos.x;
            assert!(
                (source_x - target_x).abs() <= 1,
                "edge spans columns {} and {}",
                source_x,
                target_x
            );
        }
    }
}
