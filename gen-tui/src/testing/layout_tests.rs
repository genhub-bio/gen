#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use petgraph::graph::NodeIndex;
#[cfg(test)]
use ratatui::style::Color;

#[cfg(test)]
use crate::geometry::WorldRect;
#[cfg(test)]
use crate::graph_painter::Camera;
#[cfg(test)]
use crate::graph_view::GraphViewState;
#[cfg(test)]
use crate::highlight_style::PathStyle;
#[cfg(test)]
use crate::layout::VisualDetail;
#[cfg(test)]
use crate::layout_compaction::{GapPolicy, GapTransform};
#[cfg(test)]
use crate::layout_engine::LayoutEngine;
#[cfg(test)]
use crate::layout_mode::LayoutMode;
#[cfg(test)]
use crate::overlay_primitive::OverlayPrimitive;
#[cfg(test)]
use crate::testing::mocks::{
    FixedNodeSizer, MockDomainGraph, MockRenderer, MockVisual, TestGraphs, TestNodeSizers,
    TestRenderers, replicate_sources_and_sinks,
};
#[cfg(test)]
use crate::testing::{create_test_terminal, draw_graph};
#[cfg(test)]
use crate::world_buffer::WorldBuffer;

#[cfg(test)]
const TARGET_GAP_COMBINATIONS: [(u64, u64); 6] = [(0, 0), (1, 0), (4, 0), (0, 2), (1, 2), (4, 2)];

#[cfg(test)]
const COMPLEX_DAG_ADDITIONAL_Y_GAP_COMBINATIONS: [(u64, u64); 2] = [(1, 1), (1, 3)];

#[cfg(test)]
fn fixed_gap(gap: u64) -> GapTransform {
    match gap {
        0 => |_| 0,
        1 => |_| 1,
        2 => |_| 2,
        3 => |_| 3,
        4 => |_| 4,
        _ => panic!("unsupported test gap {gap}"),
    }
}

/// How the view of [`snapshot_engine_with`] lays the graph out; the defaults are a new view's.
#[cfg(test)]
#[derive(Default)]
struct FrameOptions {
    gap_policy: GapPolicy,
    layout_mode: LayoutMode,
}

/// Draw `engine` at full detail into a test terminal with `node_sizer`, `renderer` and `options`.
/// Tests build and configure the engine themselves, so each one states what it exercises: edge
/// ports, an order hint, replicated nodes.
#[cfg(test)]
fn snapshot_engine_with<S, R>(
    engine: &mut LayoutEngine<MockDomainGraph>,
    viewport_width: u16,
    viewport_height: u16,
    node_sizer: S,
    renderer: R,
    options: FrameOptions,
) -> String
where
    S: MockRenderer<MockDomainGraph>,
    R: MockRenderer<MockDomainGraph>,
{
    let mut visual = MockVisual::new(node_sizer, renderer);
    visual.detail = VisualDetail::Full;
    let mut state = GraphViewState::default();
    state.gap_policy = options.gap_policy;
    state.layout_mode = options.layout_mode;
    let mut terminal = create_test_terminal(viewport_width, viewport_height);
    draw_graph(&mut terminal, engine, &visual, &mut state)
}

/// [`snapshot_engine_with`] with 5 by 3 nodes, the debug renderer and the default options.
#[cfg(test)]
fn snapshot_engine(
    engine: &mut LayoutEngine<MockDomainGraph>,
    viewport_width: u16,
    viewport_height: u16,
) -> String {
    snapshot_engine_with(
        engine,
        viewport_width,
        viewport_height,
        TestNodeSizers::fixed_5x3(),
        TestRenderers::debug(),
        FrameOptions::default(),
    )
}

/// A gap policy with fixed data-to-data gaps along x and y.
#[cfg(test)]
fn fixed_gap_policy(target_gaps: (u64, u64)) -> GapPolicy {
    let (data_data_x, data_data_y) = target_gaps;
    GapPolicy {
        data_data_x: fixed_gap(data_data_x),
        data_data_y: fixed_gap(data_data_y),
        ..GapPolicy::default()
    }
}

/// An engine over a graph with cycles that is told a left to right order for the nodes
/// `order_hint` answers for. The edges running against that order are laid out backward.
#[cfg(test)]
fn engine_with_order_hint(
    graph: MockDomainGraph,
    order_hint: fn(NodeIndex) -> Option<i64>,
) -> LayoutEngine<MockDomainGraph> {
    let mut engine = LayoutEngine::new(graph);
    engine.set_order_hint(Arc::new(order_hint));
    engine
}

/// An order hint placing every node by its index.
#[cfg(test)]
fn index_order(node: NodeIndex) -> Option<i64> {
    Some(node.index() as i64)
}

#[test]
fn test_window_visual_regression_simple_chain() {
    let _ = env_logger::try_init();
    // Create a simple chain domain graph: 0 -> 1 -> 2
    let mut domain_graph = MockDomainGraph::new();
    let node_0 = domain_graph.add_node(());
    let node_1 = domain_graph.add_node(());
    let node_2 = domain_graph.add_node(());
    domain_graph.add_edge(node_0, node_1, ());
    domain_graph.add_edge(node_1, node_2, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("simple_chain", snapshot);
}

#[test]
fn test_window_visual_regression_diamond() {
    let _ = env_logger::try_init();
    // Create a diamond domain graph: 0 -> {1, 2} -> 3
    let mut domain_graph = MockDomainGraph::new();
    let node_0 = domain_graph.add_node(());
    let node_1 = domain_graph.add_node(());
    let node_2 = domain_graph.add_node(());
    let node_3 = domain_graph.add_node(());
    domain_graph.add_edge(node_0, node_1, ());
    domain_graph.add_edge(node_0, node_2, ());
    domain_graph.add_edge(node_1, node_3, ());
    domain_graph.add_edge(node_2, node_3, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("diamond", snapshot);
}

#[test]
fn test_target_gap_combinations_diamond() {
    let domain_graph = TestGraphs::domain_diamond();

    for target_gaps @ (gap_x, gap_y) in TARGET_GAP_COMBINATIONS {
        let snapshot = snapshot_engine_with(
            &mut LayoutEngine::new(domain_graph.clone()),
            80,
            24,
            TestNodeSizers::fixed_5x3(),
            TestRenderers::debug(),
            FrameOptions {
                gap_policy: fixed_gap_policy(target_gaps),
                ..FrameOptions::default()
            },
        );
        insta::assert_snapshot!(format!("target_gaps_diamond_x_{gap_x}_y_{gap_y}"), snapshot);
    }
}

#[test]
fn test_window_visual_regression_single_node() {
    let _ = env_logger::try_init();
    // Create a single node domain graph
    let mut domain_graph = MockDomainGraph::new();
    domain_graph.add_node(());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("single_node", snapshot);
}

#[test]
fn test_window_visual_regression_subcombinatorial_dag() {
    let _ = env_logger::try_init();
    // Create a DAG in which two subsequent layers are not fully connected all-to-all.
    // This tests the challenge of handling complex edge routing between layers.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..6).map(|_| domain_graph.add_node(())).collect();

    // Create edges: 0->{1,2}, 1->3, 2->{3,4}, 3->5, 4->5
    domain_graph.add_edge(nodes[0], nodes[1], ());
    domain_graph.add_edge(nodes[0], nodes[2], ());
    domain_graph.add_edge(nodes[1], nodes[3], ());
    domain_graph.add_edge(nodes[2], nodes[3], ());
    domain_graph.add_edge(nodes[2], nodes[4], ());
    domain_graph.add_edge(nodes[3], nodes[5], ());
    domain_graph.add_edge(nodes[4], nodes[5], ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("subcombinatorial_dag", snapshot);
}

#[test]
fn test_window_visual_regression_complex_dag() {
    let _ = env_logger::try_init();
    // Create the original complex DAG structure matching TestGraphs::complex_dag()
    // This is a hierarchical 9-node DAG with multiple levels and convergence points
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..9).map(|_| domain_graph.add_node(())).collect();

    // Create the complex hierarchical structure:
    // 0 -> {1, 2}
    // 1 -> {3, 4}
    // 2 -> {4, 5}
    // 3 -> 6
    // 4 -> {6, 7}
    // 5 -> 7
    // 6 -> 8
    // 7 -> 8
    domain_graph.add_edge(nodes[0], nodes[1], ());
    domain_graph.add_edge(nodes[0], nodes[2], ());
    domain_graph.add_edge(nodes[1], nodes[3], ());
    domain_graph.add_edge(nodes[1], nodes[4], ());
    domain_graph.add_edge(nodes[2], nodes[4], ());
    domain_graph.add_edge(nodes[2], nodes[5], ());
    domain_graph.add_edge(nodes[3], nodes[6], ());
    domain_graph.add_edge(nodes[4], nodes[6], ());
    domain_graph.add_edge(nodes[4], nodes[7], ());
    domain_graph.add_edge(nodes[5], nodes[7], ());
    domain_graph.add_edge(nodes[6], nodes[8], ());
    domain_graph.add_edge(nodes[7], nodes[8], ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("complex_dag", snapshot);
}

#[test]
fn test_target_gap_combinations_complex_dag() {
    let domain_graph = TestGraphs::domain_complex_dag();

    for target_gaps @ (gap_x, gap_y) in TARGET_GAP_COMBINATIONS
        .into_iter()
        .chain(COMPLEX_DAG_ADDITIONAL_Y_GAP_COMBINATIONS)
    {
        let snapshot = snapshot_engine_with(
            &mut LayoutEngine::new(domain_graph.clone()),
            80,
            24,
            TestNodeSizers::fixed_5x3(),
            TestRenderers::debug(),
            FrameOptions {
                gap_policy: fixed_gap_policy(target_gaps),
                ..FrameOptions::default()
            },
        );
        insta::assert_snapshot!(
            format!("target_gaps_complex_dag_x_{gap_x}_y_{gap_y}"),
            snapshot
        );
    }

    let identity_y = GapPolicy {
        data_data_x: |_| 1,
        data_data_y: |gap| gap,
        data_routing_y: |gap| gap,
        routing_routing_y: |gap| gap,
        ..GapPolicy::default()
    };
    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        80,
        24,
        TestNodeSizers::fixed_5x3(),
        TestRenderers::debug(),
        FrameOptions {
            gap_policy: identity_y,
            ..FrameOptions::default()
        },
    );
    insta::assert_snapshot!("target_gaps_complex_dag_x_1_y_identity", snapshot);
}

#[test]
fn test_window_wide_chain_go_to_node() {
    let _ = env_logger::try_init();

    // A wide chain, long enough to require panning to reach the tail.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..20).map(|_| domain_graph.add_node(())).collect();
    for i in 0..19 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }

    let node_sizer = FixedNodeSizer {
        width: 5,
        height: 3,
    };
    let mut engine = LayoutEngine::new(domain_graph.clone());
    let mut visual = MockVisual::new(node_sizer, TestRenderers::debug());
    visual.detail = VisualDetail::Full;
    let mut terminal = create_test_terminal(80, 24);
    let mut state = GraphViewState::default();
    // Snapshot 1: default view, anchored at the start of the chain.
    let start_snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    insta::assert_snapshot!("wide_chain_start", start_snapshot);

    // Snapshot 2: jump to the last node to see the tail end, rather than widening the
    // viewport to fit all 20 nodes in one shot.
    state.go_to_node(nodes[19], (0.0, 0.0));
    let end_snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    insta::assert_snapshot!("wide_chain_end", end_snapshot);
}

#[test]
fn test_window_long_chain_middle_window_wormholes() {
    // Odd, because each shell around a middle anchor adds one node on each side and the crawl
    // only stops between shells.
    const NODE_BUDGET: usize = 11;
    const NODE_COUNT: usize = 100;

    let domain_graph = TestGraphs::domain_long_chain(NODE_COUNT);
    let anchor = NodeIndex::new(50);
    let mut engine = crate::layout_engine::LayoutEngine::new(domain_graph);
    engine
        .activate_batch_containing(anchor, NODE_BUDGET)
        .expect("should build the middle window");
    let world = engine.active_world().expect("should have an active world");
    assert_eq!(
        world.members().count(),
        NODE_BUDGET,
        "The node budget should count domain nodes, not wormholes"
    );
    assert_eq!(
        world.layout().wormhole_doors.len(),
        2,
        "A middle window in a linear chain should have one wormhole on each side"
    );

    let mut visual = MockVisual::new(
        FixedNodeSizer {
            width: 5,
            height: 3,
        },
        TestRenderers::debug(),
    );
    visual.detail = VisualDetail::Full;
    let mut state = GraphViewState::default();
    state.go_to_node(anchor, (0.5, 0.5));
    state.hide_cursor();
    let mut terminal = create_test_terminal(90, 12);
    let snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);

    assert_eq!(
        state.frame.ids().count(),
        NODE_BUDGET,
        "The rendered frame should contain exactly the budgeted domain nodes"
    );
    assert_eq!(
        state.frame.doors().len(),
        2,
        "The rendered frame should contain two wormholes in addition to the domain nodes"
    );
    for door in state.frame.doors() {
        let (stub, boundary, target) = (door.rect, door.boundary, door.target);
        let boundary_rect = state
            .frame
            .rect_of(boundary)
            .expect("should place each wormhole boundary node");
        if target.index() < boundary.index() {
            assert!(
                stub.right() < boundary_rect.left(),
                "A predecessor wormhole should be left of its boundary node"
            );
        } else {
            assert!(
                stub.left() > boundary_rect.right(),
                "A successor wormhole should be right of its boundary node"
            );
        }
    }
    insta::assert_snapshot!("long_chain_middle_window_wormholes", snapshot);
}

#[test]
fn test_window_visual_regression_extended_complex_dag() {
    let _ = env_logger::try_init();
    use crate::testing::mocks::TestGraphs;
    let domain_graph = TestGraphs::domain_complex_dag();

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("extended_complex_dag", snapshot);
}

#[test]
fn test_window_visual_regression_extended_diamond() {
    let _ = env_logger::try_init();
    use crate::testing::mocks::TestGraphs;
    let domain_graph = TestGraphs::domain_extended_diamond();

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("extended_diamond", snapshot);
}

#[test]
fn test_layer_coordinate_alignment_and_ordering() {
    let _ = env_logger::try_init();

    use crate::{
        layout::NodeRole,
        layout_engine::LayoutEngine,
        node_renderer::NodeRenderer,
        routed_window_graph::RoutedWindowGraph,
        testing::mocks::{FixedNodeSizer, MockDomainGraph, TestGraphs},
    };

    let domain_graph = TestGraphs::domain_extended_diamond();

    let node_sizer = FixedNodeSizer {
        width: 5,
        height: 3,
    };

    let mut engine = LayoutEngine::new(domain_graph.clone());

    let anchor = engine.default_anchor().expect("should have graph nodes");
    let assembled = engine
        .window_for(anchor, domain_graph.node_count() * 8)
        .expect("should build a window covering the graph");
    let domain_edges = assembled.domain_edges.clone();
    let mirrors = assembled.mirrors.clone();

    let geometry = {
        let visual = &node_sizer;
        crate::window_geometry::build_window_geometry(
            assembled,
            &GapPolicy {
                data_data_x: |_| 1,
                data_data_y: |_| 0,
                ..GapPolicy::default()
            },
            |role| match role {
                NodeRole::Data(domain_index) => {
                    NodeRenderer::<MockDomainGraph>::get_node_size(visual, domain_index)
                }
                _ => NodeRenderer::<MockDomainGraph>::get_dummy_size(visual),
            },
            |_| true,
            |_| false,
        )
    };
    let routed_window_graph =
        RoutedWindowGraph::from_window_geometry(&geometry, &domain_edges, &mirrors);
    let routed_window_graph = &routed_window_graph;

    assert!(routed_window_graph.layer_count() > 0);

    // Group nodes by layer and collect their x-coordinates
    let mut layer_x_coords: Vec<Vec<i64>> = Vec::new();

    for layer_index in 0..routed_window_graph.layer_count() {
        if let Some(layer_nodes) = routed_window_graph.get_layer(layer_index) {
            let mut x_coords = Vec::new();

            for &domain_node in layer_nodes {
                let world_pos = routed_window_graph
                    .node_positions
                    .get(&domain_node)
                    .expect("should position every layered domain node");
                x_coords.push(world_pos.x);
            }
            layer_x_coords.push(x_coords);
        }
    }

    for (layer_index, x_coords) in layer_x_coords.iter().enumerate() {
        if !x_coords.is_empty() {
            let first_x = x_coords[0];
            for &x in x_coords {
                assert_eq!(
                    x, first_x,
                    "Layer {} has nodes with different x-coordinates: expected all to be {}, but found {}",
                    layer_index, first_x, x
                );
            }
        }
    }

    let layer_x_representatives: Vec<i64> = layer_x_coords
        .iter()
        .filter(|coords| !coords.is_empty())
        .map(|coords| coords[0])
        .collect();

    for i in 1..layer_x_representatives.len() {
        let prev_x = layer_x_representatives[i - 1];
        let curr_x = layer_x_representatives[i];
        assert!(
            curr_x > prev_x,
            "Layer {} x-coordinate ({}) should be greater than layer {} x-coordinate ({})",
            i,
            curr_x,
            i - 1,
            prev_x
        );
    }

    let layer_sizes: Vec<usize> = layer_x_coords.iter().map(|coords| coords.len()).collect();
    assert!(layer_sizes.iter().any(|&size| size > 1));
}

#[test]
fn test_window_visual_regression_bridge_position_with_variable_node_widths() {
    use crate::{
        layout::VisualDetail,
        testing::mocks::{MockDomainGraph, MockRenderer, TestGraphs, TestRenderers},
    };

    let _ = env_logger::try_init();

    // Custom node sizer with dramatically different widths for middle layer
    #[derive(Debug, Clone)]
    struct VariableWidthSizer;

    impl MockRenderer<MockDomainGraph> for VariableWidthSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) -> (u64, u64) {
            match node.index() {
                0 => (4, 1),  // Start node: medium width
                1 => (15, 2), // Left middle node: very wide
                2 => (2, 1),  // Right middle node: very narrow
                3 => (5, 1),  // End node: medium width
                _ => (3, 1),  // Default
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    let node_sizer = VariableWidthSizer;
    let renderer = TestRenderers::debug();

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(TestGraphs::domain_diamond()),
        80,
        24,
        node_sizer,
        renderer,
        FrameOptions::default(),
    );

    insta::assert_snapshot!("bridge_position_variable_widths", snapshot);
}

#[test]
fn test_skip_layer() {
    let _ = env_logger::try_init();
    use crate::testing::mocks::TestGraphs;

    let domain_graph = TestGraphs::domain_skip_layer();
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("skip_layer", snapshot);
}

/// Sizes every node 5x3 and marks a chosen set as aligned.
#[cfg(test)]
struct AlignedSizer {
    aligned_nodes: Vec<NodeIndex>,
}

#[cfg(test)]
impl MockRenderer<MockDomainGraph> for AlignedSizer {
    fn get_node_size(&self, _node: &NodeIndex, _detail_level: VisualDetail) -> (u64, u64) {
        (5, 3)
    }

    fn is_aligned(&self, node: &NodeIndex) -> bool {
        self.aligned_nodes.contains(node)
    }
}

#[test]
fn test_aligned_path_anchor_returns_to_world_row_zero_after_compaction() {
    let mut domain_graph = MockDomainGraph::new();
    let [source, reference, alternate, sink] = [(); 4].map(|_| domain_graph.add_node(()));
    for (from, to) in [
        (source, reference),
        (source, alternate),
        (reference, sink),
        (alternate, sink),
    ] {
        domain_graph.add_edge(from, to, ());
    }

    let mut engine = crate::layout_engine::LayoutEngine::new(domain_graph.clone());
    let anchor = engine.default_anchor().expect("should have graph nodes");
    let assembled = engine
        .window_for(anchor, domain_graph.node_count() * 8)
        .expect("should build a window covering the graph");
    let geometry = crate::window_geometry::build_window_geometry(
        assembled,
        &GapPolicy::default(),
        |_| (5, 3),
        |_| true,
        |node| [source, reference, sink].contains(&node),
    );

    let source_y = geometry
        .graph
        .node_weights()
        .find_map(|node| {
            matches!(node.role, crate::layout::NodeRole::Data(domain_index) if domain_index == source)
                .then_some(node.pos.y)
        })
        .expect("should retain the aligned source node");
    assert_eq!(source_y, 0, "the first aligned node should return to Y=0");
}

/// Forks, merges, and edges that skip an aligned node (`A -> C` over `B`) and an unaligned
/// one (`X -> D` over `Y`). The aligned nodes `A -> B -> C -> D -> E` form a complete path and should share one straight row.
#[test]
fn test_aligned_nodes_pin_their_layers_across_forks_and_skips() {
    let _ = env_logger::try_init();
    let mut domain_graph = MockDomainGraph::new();
    let [a, b, x, c, y, d, e] = [(); 7].map(|_| domain_graph.add_node(()));
    for (source, target) in [
        (a, b),
        (a, x),
        (a, c),
        (b, c),
        (x, y),
        (x, d),
        (c, d),
        (y, d),
        (d, e),
    ] {
        domain_graph.add_edge(source, target, ());
    }

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        80,
        30,
        AlignedSizer {
            aligned_nodes: vec![a, b, c, d, e],
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    insta::assert_snapshot!("centered_nodes_pin_layers_forks_and_skips", snapshot);
}

/// The aligned path skips `B` and `C` along `A -> D`, so the layers of `B` and `C` hold no
/// aligned data node; the routing node of that edge pins them instead, keeping the path one
/// straight row.
#[test]
fn test_aligned_edge_pins_layers_it_crosses_without_an_aligned_node() {
    let _ = env_logger::try_init();
    let mut domain_graph = MockDomainGraph::new();
    let [a, b, c, d] = [(); 4].map(|_| domain_graph.add_node(()));
    for (source, target) in [(a, b), (b, c), (c, d), (a, d)] {
        domain_graph.add_edge(source, target, ());
    }

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        80,
        20,
        AlignedSizer {
            aligned_nodes: vec![a, d],
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    insta::assert_snapshot!("centered_edge_pins_layers_without_centered_node", snapshot);
}

#[test]
fn test_aligned_circular_bubble_keeps_return_edge_straight() {
    let mut domain_graph = MockDomainGraph::new();
    let [source, alternate, reference, sink] = [(); 4].map(|_| domain_graph.add_node(()));
    for (from, to) in [
        (source, alternate),
        (source, reference),
        (alternate, sink),
        (reference, sink),
        (sink, source),
    ] {
        domain_graph.add_edge(from, to, ());
    }

    let snapshot = snapshot_engine_with(
        &mut engine_with_order_hint(domain_graph, index_order),
        80,
        24,
        AlignedSizer {
            aligned_nodes: vec![source, reference, sink],
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    insta::assert_snapshot!("centered_circular_bubble", snapshot);
}

/// Five fully connected layers of 1, 3, 3, 2 and 1 nodes, numbered layer by layer: `0`, `1..=3`,
/// `4..=6`, `7..=8`, `9`. Every interior node forks and merges, so no branch is a simple chain.
#[cfg(test)]
fn fully_connected_layers() -> (MockDomainGraph, Vec<Vec<NodeIndex>>) {
    let mut domain_graph = MockDomainGraph::new();
    let layers: Vec<Vec<NodeIndex>> = [1, 3, 3, 2, 1]
        .into_iter()
        .map(|width| (0..width).map(|_| domain_graph.add_node(())).collect())
        .collect();
    for pair in layers.windows(2) {
        for &source in &pair[0] {
            for &target in &pair[1] {
                domain_graph.add_edge(source, target, ());
            }
        }
    }
    (domain_graph, layers)
}

/// Sugiyama puts the aligned nodes `1`, `6` and `7` at different positions in their layers. The
/// other nodes of every layer should still end up above the aligned path instead of snaking
/// around it.
#[test]
fn test_aligned_path_keeps_fully_connected_layers_above_it() {
    let (domain_graph, layers) = fully_connected_layers();

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        80,
        24,
        AlignedSizer {
            aligned_nodes: vec![
                layers[0][0],
                layers[1][0],
                layers[2][2],
                layers[3][0],
                layers[4][0],
            ],
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    insta::assert_snapshot!("aligned_path_fully_connected_layers", snapshot);
}

/// The edge that closes the circle runs below the aligned path, not between it and the other nodes.
#[test]
fn test_aligned_path_keeps_return_edge_below_it() {
    let (mut domain_graph, layers) = fully_connected_layers();
    domain_graph.add_edge(layers[4][0], layers[0][0], ());

    let snapshot = snapshot_engine_with(
        &mut engine_with_order_hint(domain_graph, index_order),
        80,
        24,
        AlignedSizer {
            aligned_nodes: vec![
                layers[0][0],
                layers[1][0],
                layers[2][2],
                layers[3][0],
                layers[4][0],
            ],
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    insta::assert_snapshot!("aligned_path_circular_fully_connected_layers", snapshot);
}

/// Draw `edges` over nodes `0..node_count` laid out in index order, with `path` aligned.
#[cfg(test)]
fn snapshot_aligned_path(node_count: usize, edges: &[(usize, usize)], path: &[usize]) -> String {
    let mut domain_graph = MockDomainGraph::new();
    for _ in 0..node_count {
        domain_graph.add_node(());
    }
    for &(source, target) in edges {
        domain_graph.add_edge(NodeIndex::new(source), NodeIndex::new(target), ());
    }
    snapshot_engine_with(
        &mut engine_with_order_hint(domain_graph, index_order),
        80,
        24,
        AlignedSizer {
            aligned_nodes: path.iter().map(|&index| NodeIndex::new(index)).collect(),
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    )
}

/// A combinatorial library after an edit split the path's part in the third layer into `4 -> 5`.
/// The alternative part `6` is one layer shorter, so its edges to `7` and `8` pass node `5`; they
/// should run above it instead of dipping under the path and back.
#[test]
fn test_aligned_path_keeps_edges_of_shorter_branch_above_it() {
    let edges = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (2, 4),
        (3, 4),
        (1, 6),
        (2, 6),
        (3, 6),
        (4, 5),
        (5, 7),
        (5, 8),
        (6, 7),
        (6, 8),
        (7, 9),
        (8, 9),
    ];

    let snapshot = snapshot_aligned_path(10, &edges, &[0, 1, 4, 5, 7, 9]);

    insta::assert_snapshot!("aligned_path_shorter_branch", snapshot);
}

/// The edge `0 -> 5` leaves the path for a node off it several layers later and runs above the path
/// all the way.
#[test]
fn test_aligned_path_keeps_long_edge_to_variant_above_it() {
    let edges = [
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (3, 5),
        (4, 6),
        (5, 6),
        (0, 5),
    ];

    let snapshot = snapshot_aligned_path(7, &edges, &[0, 1, 3, 4, 6]);

    insta::assert_snapshot!("aligned_path_long_edge_to_variant", snapshot);
}

/// The edge `4 -> 0` closes a cycle from a node off the path and still returns below the path.
#[test]
fn test_aligned_path_keeps_return_edge_of_variant_below_it() {
    let edges = [(0, 1), (1, 2), (2, 3), (3, 5), (2, 4), (4, 5), (4, 0)];

    let snapshot = snapshot_aligned_path(6, &edges, &[0, 1, 2, 3, 5]);

    insta::assert_snapshot!("aligned_path_return_edge_of_variant", snapshot);
}

/// The loopback `8 -> 1` is nested inside `9 -> 2`, which spans one layer more, and should run
/// between it and the path without crossing it.
#[test]
fn test_aligned_path_nests_loopbacks_below_it() {
    let edges = [
        (0, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 7),
        (7, 8),
        (8, 10),
        (0, 1),
        (1, 4),
        (5, 6),
        (6, 7),
        (8, 9),
        (9, 10),
        (8, 1),
        (9, 2),
    ];

    let snapshot = snapshot_aligned_path(11, &edges, &[0, 2, 3, 4, 5, 7, 8, 10]);

    insta::assert_snapshot!("aligned_path_nested_loopbacks", snapshot);
}

#[test]
fn test_window_chain_long_spanning_edge() {
    let _ = env_logger::try_init();
    // A chain with one edge that skips several ranks entirely.
    //
    // Regular chain edges: 0->1->2->3->4->5
    // Spanning edge: 1->4
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..6).map(|_| domain_graph.add_node(())).collect();

    for i in 0..5 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[1], nodes[4], ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("chain_long_spanning_edge", snapshot);
}

#[test]
fn test_window_chain_very_long_spanning_edge() {
    let _ = env_logger::try_init();
    // A longer chain with one edge that skips most of the graph.
    //
    // Regular chain edges: 0->1->2->3->4->5->6->7->8->9
    // Long spanning edge: 1->8
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..10).map(|_| domain_graph.add_node(())).collect();

    for i in 0..9 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[1], nodes[8], ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("chain_very_long_spanning_edge", snapshot);
}

#[test]
fn test_skip_layer_edges_carry_bundles() {
    let _ = env_logger::try_init();

    use crate::{
        layout::NodeRole,
        layout_engine::LayoutEngine,
        node_renderer::NodeRenderer,
        routed_window_graph::RoutedWindowGraph,
        testing::mocks::{FixedNodeSizer, TestGraphs},
    };

    let domain_graph = TestGraphs::domain_skip_layer();

    let node_sizer = FixedNodeSizer {
        width: 5,
        height: 3,
    };

    let mut engine = LayoutEngine::new(domain_graph.clone());

    let anchor = engine.default_anchor().expect("should have graph nodes");
    let assembled = engine
        .window_for(anchor, domain_graph.node_count() * 8)
        .expect("should build a window covering the graph");
    let domain_edges = assembled.domain_edges.clone();
    let mirrors = assembled.mirrors.clone();

    let geometry = {
        let visual = &node_sizer;
        crate::window_geometry::build_window_geometry(
            assembled,
            &GapPolicy {
                data_data_x: |_| 1,
                data_data_y: |_| 0,
                ..GapPolicy::default()
            },
            |role| match role {
                NodeRole::Data(domain_index) => {
                    NodeRenderer::<MockDomainGraph>::get_node_size(visual, domain_index)
                }
                _ => NodeRenderer::<MockDomainGraph>::get_dummy_size(visual),
            },
            |_| true,
            |_| false,
        )
    };
    let routed_window_graph =
        RoutedWindowGraph::from_window_geometry(&geometry, &domain_edges, &mirrors);

    // Every edge in the assembled routed window graph should carry a bundle back to the domain
    // edge(s) it represents.
    let edges_without_bundles = routed_window_graph
        .graph
        .all_edges()
        .filter(|(_, _, bundle)| bundle.is_empty())
        .count();
    assert_eq!(
        edges_without_bundles, 0,
        "expected every viewport edge to carry a bundle, but found {}",
        edges_without_bundles
    );
}

#[test]
fn test_window_even_width_node_spacing() {
    let _ = env_logger::try_init();
    // Test that even-width nodes have proper spacing for edge routing
    use crate::{
        layout::VisualDetail,
        testing::mocks::{MockDomainGraph, MockRenderer, TestRenderers},
    };

    // Create a simple diamond graph
    let mut domain_graph = MockDomainGraph::new();
    let node_0 = domain_graph.add_node(());
    let node_1 = domain_graph.add_node(());
    let node_2 = domain_graph.add_node(());
    let node_3 = domain_graph.add_node(());
    domain_graph.add_edge(node_0, node_1, ());
    domain_graph.add_edge(node_0, node_2, ());
    domain_graph.add_edge(node_1, node_3, ());
    domain_graph.add_edge(node_2, node_3, ());

    // Custom node sizer to test asymmetric extent handling
    #[derive(Debug, Clone)]
    struct OddEvenSizer;

    impl MockRenderer<MockDomainGraph> for OddEvenSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) -> (u64, u64) {
            match node.index() {
                0 => (3, 1),
                1 => (6, 1),
                2 => (8, 1),
                3 => (9, 1),
                _ => (4, 1),
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    let node_sizer = OddEvenSizer;
    let renderer = TestRenderers::debug();

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        80,
        43,
        node_sizer,
        renderer,
        FrameOptions::default(),
    );

    insta::assert_snapshot!("even_width_nodes", snapshot);
}

/// Test for determinism by running the same layout multiple times and comparing snapshots.
/// This test uses the complex_dag graph to ensure that HashMap/HashSet iterations produce
/// consistent results.
#[test]
fn test_layout_determinism() {
    let _ = env_logger::try_init();
    use crate::testing::mocks::TestGraphs;

    // Generate the same layout 10 times
    let num_iterations = 10;
    let mut snapshots = Vec::new();

    for i in 0..num_iterations {
        let graph = TestGraphs::domain_complex_dag();
        let snapshot = snapshot_engine(&mut LayoutEngine::new(graph), 80, 24);
        snapshots.push(snapshot);
        log::trace!("Generated snapshot {} for determinism test", i);
    }

    // All snapshots should be identical
    let first = &snapshots[0];
    for (i, snapshot) in snapshots.iter().enumerate().skip(1) {
        assert_eq!(
            first, snapshot,
            "Layout iteration {} produced different output than iteration 0. \
             This indicates non-determinism in the layout algorithm. \
             The difference suggests HashMap or HashSet iteration order is affecting the result.",
            i
        );
    }

    // Also verify against the stored snapshot to ensure the output is correct
    insta::assert_snapshot!("determinism_check_complex_dag", first);
}

/// Proves crossing-reduction tie handling is deterministic by constructing the same symmetric
/// graph twice, but inserting edges in a different order (which affects DFS-based init order).
/// With the tiebreaker in `rust_sugiyama`, these should render identically.
#[test]
fn test_layout_determinism_across_edge_insertion_order_symmetric_fan() {
    let _ = env_logger::try_init();

    // Graph:
    //   node_0 -> {node_1, node_2, node_3} -> node_4
    // The three middle nodes are perfectly symmetric, so their barycenters tie.
    // Without a deterministic tiebreaker, the middle layer can preserve the DFS visit order.

    let mut graph_1 = MockDomainGraph::new();
    let node_0 = graph_1.add_node(());
    let node_1 = graph_1.add_node(());
    let node_2 = graph_1.add_node(());
    let node_3 = graph_1.add_node(());
    let node_4 = graph_1.add_node(());
    graph_1.add_edge(node_0, node_1, ());
    graph_1.add_edge(node_0, node_2, ());
    graph_1.add_edge(node_0, node_3, ());
    graph_1.add_edge(node_1, node_4, ());
    graph_1.add_edge(node_2, node_4, ());
    graph_1.add_edge(node_3, node_4, ());

    let mut graph_2 = MockDomainGraph::new();
    let node_0 = graph_2.add_node(());
    let node_1 = graph_2.add_node(());
    let node_2 = graph_2.add_node(());
    let node_3 = graph_2.add_node(());
    let node_4 = graph_2.add_node(());
    // Same edges, different insertion order.
    graph_2.add_edge(node_0, node_3, ());
    graph_2.add_edge(node_0, node_1, ());
    graph_2.add_edge(node_0, node_2, ());
    graph_2.add_edge(node_3, node_4, ());
    graph_2.add_edge(node_1, node_4, ());
    graph_2.add_edge(node_2, node_4, ());

    let snapshot1 = snapshot_engine(&mut LayoutEngine::new(graph_1), 80, 24);
    let snapshot2 = snapshot_engine(&mut LayoutEngine::new(graph_2), 80, 24);

    assert_eq!(
        snapshot1, snapshot2,
        "Symmetric fan layout should be identical regardless of edge insertion order"
    );
}

#[test]
fn test_double_chain() {
    let _ = env_logger::try_init();

    // Two ten-node chains share their first and last nodes.

    let mut domain_graph = MockDomainGraph::new();

    let nodes: Vec<_> = (0..18).map(|_| domain_graph.add_node(())).collect();

    // Chain 1: node_1(0) -> node_2(1) -> node_3(2) -> node_4(3) -> node_5(4) -> node_6(5) -> node_7(6) -> node_8(7) -> node_9(8) -> node_10(9)
    for i in 0..9 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }

    // Chain 2: node_1(0) -> node_12(10) -> node_13(11) -> node_14(12) -> node_15(13) -> node_16(14) -> node_17(15) -> node_18(16) -> node_19(17) -> node_10(9)
    domain_graph.add_edge(nodes[0], nodes[10], ());
    for i in 10..17 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[17], nodes[9], ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("double_chain", snapshot);
}

#[test]
fn test_asymmetric_diamond() {
    let _ = env_logger::try_init();

    // Create an asymmetric diamond graph:
    //   A-B-C-D-E
    //    \     /
    //     --F--
    //
    // Edges:
    // A -> B, B -> C, C -> D, D -> E (main chain)
    // A -> F, F -> E (bypass through single intermediate node)

    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());
    let node_e = domain_graph.add_node(());
    let node_f = domain_graph.add_node(());

    // Main chain: A -> B -> C -> D -> E
    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_b, node_c, ());
    domain_graph.add_edge(node_c, node_d, ());
    domain_graph.add_edge(node_d, node_e, ());

    // Bypass: A -> F -> E
    domain_graph.add_edge(node_a, node_f, ());
    domain_graph.add_edge(node_f, node_e, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("asymmetric_diamond", snapshot);
}

#[test]
fn test_asymmetric_diamond_2_1() {
    let _ = env_logger::try_init();

    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());
    let node_e = domain_graph.add_node(());

    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_b, node_c, ());
    domain_graph.add_edge(node_c, node_d, ());

    domain_graph.add_edge(node_a, node_e, ());
    domain_graph.add_edge(node_e, node_d, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("asymmetric_diamond_2_1", snapshot);
}

#[test]
fn test_asymmetric_diamond_4_1() {
    let _ = env_logger::try_init();

    // Longer leg: 4 intermediate nodes (6 total), shorter leg: 1 intermediate (2 total)
    // A -> B -> C -> D -> E -> F
    // A -> G -> E

    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());
    let node_e = domain_graph.add_node(());
    let node_f = domain_graph.add_node(());
    let node_g = domain_graph.add_node(());

    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_b, node_c, ());
    domain_graph.add_edge(node_c, node_d, ());
    domain_graph.add_edge(node_d, node_e, ());
    domain_graph.add_edge(node_e, node_f, ());

    domain_graph.add_edge(node_a, node_g, ());
    domain_graph.add_edge(node_g, node_f, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("asymmetric_diamond_4_1", snapshot);
}

#[test]
fn test_asymmetric_diamond_3_2() {
    let _ = env_logger::try_init();

    // A -> B -> C -> D -> E
    // A -> F1 -> F2 -> E

    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());
    let node_e = domain_graph.add_node(());
    let node_f1 = domain_graph.add_node(());
    let node_f2 = domain_graph.add_node(());

    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_b, node_c, ());
    domain_graph.add_edge(node_c, node_d, ());
    domain_graph.add_edge(node_d, node_e, ());

    domain_graph.add_edge(node_a, node_f1, ());
    domain_graph.add_edge(node_f1, node_f2, ());
    domain_graph.add_edge(node_f2, node_e, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("asymmetric_diamond_3_2", snapshot);
}

#[test]
fn test_asymmetric_diamond_4_2() {
    let _ = env_logger::try_init();

    // A -> B -> C -> D -> E -> F
    // A -> X -> Y -> F

    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());
    let node_e = domain_graph.add_node(());
    let node_f = domain_graph.add_node(());
    let node_x = domain_graph.add_node(());
    let node_y = domain_graph.add_node(());

    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_b, node_c, ());
    domain_graph.add_edge(node_c, node_d, ());
    domain_graph.add_edge(node_d, node_e, ());
    domain_graph.add_edge(node_e, node_f, ());

    domain_graph.add_edge(node_a, node_x, ());
    domain_graph.add_edge(node_x, node_y, ());
    domain_graph.add_edge(node_y, node_f, ());

    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("asymmetric_diamond_4_2", snapshot);
}

/// Test a complex multi-level DAG with dense intermediate connectivity.
///
/// Uses alphabetic single-character labels (node N → Nth letter A-Z) with 1×1 cells,
/// except N17 (4×1) and N3 (6×1) which are wider to stress horizontal spacing.
#[test]
fn test_complex_multipath_dag() {
    let _ = env_logger::try_init();

    use crate::{geometry::WorldPos, testing::mocks::MockRenderer};

    #[derive(Debug, Clone)]
    struct AlphabeticSizer;

    impl MockRenderer<MockDomainGraph> for AlphabeticSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) -> (u64, u64) {
            match node.index() {
                17 => (4, 1),
                3 => (6, 1),
                _ => (1, 1),
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    #[derive(Debug, Clone)]
    struct AlphabeticRenderer;

    impl MockRenderer<MockDomainGraph> for AlphabeticRenderer {
        fn render_node(
            &self,
            buffer: &mut crate::world_buffer::WorldBuffer,
            area: crate::geometry::WorldRect,
            node_id: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) {
            let letter = char::from_u32(b'A' as u32 + node_id.index() as u32).unwrap_or('?');
            let Some(visible) = buffer.calculate_visible_area(area) else {
                return;
            };
            for y in visible.min.y..=visible.max.y {
                let width = (visible.max.x - visible.min.x + 1) as usize;
                let content = letter.to_string().repeat(width);
                buffer.set_string(WorldPos::new(visible.min.x, y), &content);
            }
        }
    }

    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..22).map(|_| domain_graph.add_node(())).collect();

    let edges: &[(usize, usize)] = &[
        (0, 10),
        (0, 11),
        (0, 8),
        (0, 19),
        (1, 7),
        (1, 12),
        (1, 13),
        (1, 18),
        (2, 11),
        (2, 10),
        (2, 19),
        (2, 8),
        (3, 21),
        (4, 10),
        (4, 8),
        (4, 11),
        (4, 19),
        (5, 11),
        (5, 19),
        (5, 10),
        (5, 8),
        (6, 21),
        (7, 2),
        (7, 0),
        (7, 5),
        (7, 4),
        (8, 6),
        (9, 7),
        (9, 18),
        (9, 13),
        (9, 12),
        (10, 6),
        (11, 6),
        (12, 2),
        (12, 4),
        (12, 0),
        (12, 5),
        (13, 0),
        (13, 4),
        (13, 2),
        (13, 5),
        (14, 18),
        (14, 13),
        (14, 12),
        (14, 7),
        (15, 1),
        (15, 17),
        (15, 14),
        (15, 9),
        (15, 16),
        (16, 7),
        (16, 12),
        (16, 18),
        (16, 13),
        (17, 6),
        (18, 2),
        (18, 4),
        (18, 0),
        (18, 5),
        (19, 6),
        (20, 3),
        (20, 15),
    ];

    for &(from, to) in edges {
        domain_graph.add_edge(nodes[from], nodes[to], ());
    }

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        132,
        43,
        AlphabeticSizer,
        AlphabeticRenderer,
        FrameOptions::default(),
    );
    insta::assert_snapshot!("complex_multipath_dag", snapshot);
}

/// Build a dense all-to-all grid with a bypass node.
///
/// Structure (`layer_count` + 2 layers):
/// Layer 0: single source node (index 0)
/// Layers 1..=layer_count: `nodes_per_layer` nodes each, connected all-to-all
///   between consecutive layers
/// Last layer: single sink node
/// Bypass: source -> bypass (highest index) -> sink, skipping the grid entirely
#[cfg(test)]
fn make_grid_all_to_all_with_bypass(layer_count: usize, nodes_per_layer: usize) -> MockDomainGraph {
    let mut domain_graph = MockDomainGraph::new();

    let source = domain_graph.add_node(());

    let grid_layers: Vec<Vec<_>> = (0..layer_count)
        .map(|_| {
            (0..nodes_per_layer)
                .map(|_| domain_graph.add_node(()))
                .collect()
        })
        .collect();

    let sink = domain_graph.add_node(());
    let bypass = domain_graph.add_node(());

    // Source fans out to the first grid layer
    for &node in &grid_layers[0] {
        domain_graph.add_edge(source, node, ());
    }

    // All-to-all between consecutive grid layers
    for pair in grid_layers.windows(2) {
        for &from in &pair[0] {
            for &to in &pair[1] {
                domain_graph.add_edge(from, to, ());
            }
        }
    }

    // Last grid layer fans in to the sink
    for &node in &grid_layers[layer_count - 1] {
        domain_graph.add_edge(node, sink, ());
    }

    // Bypass: source -> bypass -> sink
    domain_graph.add_edge(source, bypass, ());
    domain_graph.add_edge(bypass, sink, ());

    domain_graph
}

#[test]
fn test_grid_all_to_all_with_bypass() {
    let _ = env_logger::try_init();

    let domain_graph = make_grid_all_to_all_with_bypass(4, 4);
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("grid_all_to_all_with_bypass", snapshot);
}

/// Raising `data_data_y` of the `GapPolicy` must survive dead-space compression: rows keep their
/// wider spacing uniformly, and lowering it again returns to the original layout.
#[test]
fn test_grid_row_spacing_follows_data_gap_policy() {
    let _ = env_logger::try_init();

    use crate::{
        layout::NodeRole, layout_engine::LayoutEngine, node_renderer::NodeRenderer,
        routed_window_graph::RoutedWindowGraph, testing::mocks::FixedNodeSizer,
    };

    let domain_graph = make_grid_all_to_all_with_bypass(4, 4);
    let node_sizer = FixedNodeSizer {
        width: 5,
        height: 3,
    };

    let mut engine = LayoutEngine::new(domain_graph.clone());

    // First grid layer (domain indices 1-4) plus the bypass node (index 18)
    // span all distinct rows of the layout.
    let row_node_indices = [1u32, 2, 3, 4, 18];

    let collect_row_ys = |engine: &mut LayoutEngine<MockDomainGraph>, gap_y: u64| {
        let anchor = engine.default_anchor().expect("should have graph nodes");
        // Cover the full graph so boundary doors do not affect row spacing.
        let assembled = engine
            .window_for(anchor, domain_graph.node_count() * 30)
            .expect("should build a window covering the graph");
        let domain_edges = assembled.domain_edges.clone();
        let mirrors = assembled.mirrors.clone();
        let geometry = {
            let visual = &node_sizer;
            crate::window_geometry::build_window_geometry(
                assembled,
                &GapPolicy {
                    data_data_x: |_| 1,
                    data_data_y: fixed_gap(gap_y),
                    ..GapPolicy::default()
                },
                |role| match role {
                    NodeRole::Data(domain_index) => {
                        NodeRenderer::<MockDomainGraph>::get_node_size(visual, domain_index)
                    }
                    _ => NodeRenderer::<MockDomainGraph>::get_dummy_size(visual),
                },
                |_| true,
                |_| false,
            )
        };
        let routed_window_graph =
            RoutedWindowGraph::from_window_geometry(&geometry, &domain_edges, &mirrors);
        let mut ys: Vec<i64> = row_node_indices
            .iter()
            .map(|&node_index| {
                routed_window_graph
                    .node_positions
                    .get(&petgraph::graph::NodeIndex::new(node_index as usize))
                    .expect("should include the node in the routed window graph")
                    .y
            })
            .collect();
        ys.sort();
        ys
    };

    let uniform_gaps =
        |ys: &[i64]| -> Vec<i64> { ys.windows(2).map(|pair| pair[1] - pair[0]).collect() };

    // Default data-data Y gap: rows must be uniformly spaced (no dead space)
    let default_gap_y = 0;
    let initial_ys = collect_row_ys(&mut engine, default_gap_y);
    let initial_gaps = uniform_gaps(&initial_ys);
    assert!(
        initial_gaps.iter().all(|&gap| gap == initial_gaps[0]),
        "Rows must be uniformly spaced at default zoom, got gaps {:?}",
        initial_gaps
    );

    // Larger data-data Y gap: row gaps grow to height + gap_y
    let wider_gap_y = default_gap_y + 4;
    let wider_ys = collect_row_ys(&mut engine, wider_gap_y);
    let wider_gaps = uniform_gaps(&wider_ys);
    assert!(
        wider_gaps.iter().all(|&gap| gap == wider_gaps[0]),
        "Rows must stay uniformly spaced with a larger gap, got gaps {:?}",
        wider_gaps
    );
    assert!(
        wider_gaps[0] > initial_gaps[0],
        "A larger gap must increase row spacing: {} -> {}",
        initial_gaps[0],
        wider_gaps[0]
    );

    // Back to the default data-data Y gap: layout must return to the original
    let restored_ys = collect_row_ys(&mut engine, default_gap_y);
    assert_eq!(
        restored_ys, initial_ys,
        "Returning to the default gap must restore the original row positions"
    );
}

/// 5 grid layers of 4 nodes: probes whether the dead space around the bypass
/// node depends on an odd number of layers.
#[test]
fn test_grid_5_layers_by_4_with_bypass() {
    let _ = env_logger::try_init();

    let domain_graph = make_grid_all_to_all_with_bypass(5, 4);
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("grid_5_layers_by_4_with_bypass", snapshot);
}

/// 4 grid layers of 5 nodes: probes whether the dead space around the bypass
/// node depends on an odd number of nodes per layer.
#[test]
fn test_grid_4_layers_by_5_with_bypass() {
    let _ = env_logger::try_init();

    let domain_graph = make_grid_all_to_all_with_bypass(4, 5);
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);

    insta::assert_snapshot!("grid_4_layers_by_5_with_bypass", snapshot);
}

/// Same grid-with-bypass structure, but with variable node widths where the
/// bypass node is wider than every other node.
#[test]
fn test_grid_all_to_all_with_bypass_variable_widths() {
    let _ = env_logger::try_init();

    use crate::testing::mocks::MockRenderer;

    #[derive(Debug, Clone)]
    struct WideBypassSizer;

    impl MockRenderer<MockDomainGraph> for WideBypassSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) -> (u64, u64) {
            match node.index() {
                // Bypass node: wider than everything else
                18 => (13, 3),
                // Source and sink: medium width
                0 | 17 => (5, 3),
                // Grid nodes: alternating widths
                i if i % 2 == 0 => (7, 3),
                _ => (4, 3),
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    let domain_graph = make_grid_all_to_all_with_bypass(4, 4);
    let renderer = TestRenderers::debug();

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        132,
        43,
        WideBypassSizer,
        renderer,
        FrameOptions::default(),
    );

    insta::assert_snapshot!("grid_all_to_all_with_bypass_variable_widths", snapshot);
}

/// Very wide nodes must not overflow coordinates or destabilize the camera during zoom.
#[test]
fn test_large_node_rendering_with_zoom() {
    let _ = env_logger::try_init();

    // 1. Create a 3-node chain graph: 0 -> 1 -> 2
    let mut domain_graph = MockDomainGraph::new();
    let node_0 = domain_graph.add_node(());
    let node_1 = domain_graph.add_node(());
    let node_2 = domain_graph.add_node(());
    domain_graph.add_edge(node_0, node_1, ());
    domain_graph.add_edge(node_1, node_2, ());

    // 2. Custom NodeSizer with adjustable node length
    #[derive(Debug, Clone)]
    struct VariableDetailSizer;

    impl MockRenderer<MockDomainGraph> for VariableDetailSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            scale: VisualDetail,
        ) -> (u64, u64) {
            match scale {
                VisualDetail::Minimal => (1, 1),
                VisualDetail::Truncated => (10, 1),
                VisualDetail::Full => match node.index() {
                    0 => (5, 1),
                    1 => (1000, 1),
                    2 => (5, 1),
                    _ => (1, 1),
                },
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    #[derive(Debug, Clone)]
    struct UltrawideRenderer;

    impl MockRenderer<MockDomainGraph> for UltrawideRenderer {
        fn render_node(
            &self,
            buffer: &mut WorldBuffer,
            area: WorldRect,
            node_id: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) {
            // Viewport-aware rendering: only render the visible portion of large nodes
            // This is critical for performance with very large nodes (1000+ width)

            let Some(visible_area) = buffer.calculate_visible_area(area) else {
                // Node is completely outside viewport - don't render anything
                return;
            };

            let symbol = format!("{}", node_id.index()).chars().next().unwrap();

            // Only render the visible portion
            for y in visible_area.min.y..=visible_area.max.y {
                // Calculate the visible width for this row
                let visible_width = (visible_area.max.x - visible_area.min.x + 1) as usize;
                let content = symbol.to_string().repeat(visible_width);

                let start_pos = crate::geometry::WorldPos::new(visible_area.min.x, y);
                buffer.set_string(start_pos, &content);
            }
        }
    }

    let viewport_width = 132;
    let viewport_height = 43;
    let mut terminal = create_test_terminal(viewport_width, viewport_height);

    let mut engine = LayoutEngine::new(domain_graph.clone());
    let mut visual = MockVisual::new(VariableDetailSizer, UltrawideRenderer);

    // 4. Starts in minimal level-of-detail
    visual.detail = VisualDetail::Minimal;
    let mut state = GraphViewState::default();
    // 5. Cursor/camera setup, anchored at the center of the viewport.
    let vp_center_x = viewport_width / 2;
    let vp_center_y = viewport_height / 2;
    state.cursor.set_node(node_0, (0.0, 0.0));
    state.show_cursor();
    let initial_anchor_screen = (vp_center_x as i64, vp_center_y as i64);
    state.camera = Some(Camera {
        anchor: node_0,
        anchor_door: None,
        anchor_fraction: (0.0, 0.0),
        anchor_screen: initial_anchor_screen,
        hard_zone: 2,
    });

    // 6. Snapshot 1: Minimal detail level
    let minimal_snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    insta::assert_snapshot!("variable_detail_chain_minimal", minimal_snapshot);

    // 7. Zoom in (goes to Truncated)
    visual.detail = VisualDetail::Truncated;

    // Snapshot 2: Truncated detail level
    let truncated_snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    insta::assert_snapshot!("variable_detail_chain_truncated", truncated_snapshot);

    // 8. Zoom in again (goes to Full)
    visual.detail = VisualDetail::Full;

    // Snapshot 3: Full detail level
    let full_snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    insta::assert_snapshot!("variable_detail_chain_full", full_snapshot);

    // 9. Confirms node 1's minimum x is to the right of node 0's maximum x

    let rect0 = state.frame.rect_of(node_0).unwrap();
    let rect1 = state.frame.rect_of(node_1).unwrap();

    assert!(
        rect1.left() > rect0.right(),
        "Node 1's minimum x ({}) should be to the right of node 0's maximum x ({})",
        rect1.left(),
        rect0.right()
    );

    // Verify that the camera's pinned anchor position remained stable throughout the zoom
    // operations - zooming must not silently perturb it.
    let final_anchor_screen = state
        .camera
        .expect("should retain the camera")
        .anchor_screen;
    assert_eq!(
        initial_anchor_screen, final_anchor_screen,
        "Camera anchor screen position should remain stable during zoom operations. Initial: {:?}, Final: {:?}",
        initial_anchor_screen, final_anchor_screen
    );
}

/// Test diamond graph with variable width nodes on parallel branches.
/// This tests horizontal compaction of a chain with nodes of different sizes.
#[test]
fn test_diamond_variable_width_parallel_nodes() {
    let _ = env_logger::try_init();

    use crate::testing::mocks::MockRenderer;

    // Create diamond: A -> {B, C} -> D
    let mut domain_graph = MockDomainGraph::new();
    let node_a = domain_graph.add_node(());
    let node_b = domain_graph.add_node(());
    let node_c = domain_graph.add_node(());
    let node_d = domain_graph.add_node(());

    domain_graph.add_edge(node_a, node_b, ());
    domain_graph.add_edge(node_a, node_c, ());
    domain_graph.add_edge(node_b, node_d, ());
    domain_graph.add_edge(node_c, node_d, ());

    // Custom NodeSizer: B=3 wide, C=2 wide, others=5 wide
    #[derive(Debug, Clone)]
    struct VariableWidthSizer;

    impl MockRenderer<MockDomainGraph> for VariableWidthSizer {
        fn get_node_size(
            &self,
            node: &petgraph::stable_graph::NodeIndex<u32>,
            _scale: VisualDetail,
        ) -> (u64, u64) {
            match node.index() {
                1 => (15, 3), // B - 3 units wide (15 chars = 3 * 5-char units)
                2 => (10, 3), // C - 2 units wide (10 chars = 2 * 5-char units)
                _ => (5, 3),  // A and D - 1 unit wide (5 chars)
            }
        }

        fn get_dummy_size(&self) -> (u64, u64) {
            (1, 1)
        }
    }

    let renderer = TestRenderers::debug();
    let node_sizer = VariableWidthSizer;

    let snapshot = snapshot_engine_with(
        &mut LayoutEngine::new(domain_graph),
        132,
        43,
        node_sizer,
        renderer,
        FrameOptions::default(),
    );

    insta::assert_snapshot!("diamond_variable_width_parallel", snapshot);
}

#[test]
fn test_window_visual_regression_circular_genome_loop() {
    let _ = env_logger::try_init();
    // a -> b -> c -> d, plus a backward edge d -> a closing the loop, mirroring a
    // circular genome's PATH_END -> PATH_START edge.
    let mut domain_graph = MockDomainGraph::new();
    let a = domain_graph.add_node(());
    let b = domain_graph.add_node(());
    let c = domain_graph.add_node(());
    let d = domain_graph.add_node(());
    domain_graph.add_edge(a, b, ());
    domain_graph.add_edge(b, c, ());
    domain_graph.add_edge(c, d, ());
    domain_graph.add_edge(d, a, ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        80,
        24,
    );

    insta::assert_snapshot!("circular_genome_loop", snapshot);
}

#[test]
fn test_backward_edge_lateral_bends() {
    let _ = env_logger::try_init();
    // Linear chain 0→1→2→3→4 with a backward edge (4, 0) closing the loop, exercising the
    // routing/dummy/data interplay in the simplest possible subgraph.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..5).map(|_| domain_graph.add_node(())).collect();
    for i in 0..4 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[4], nodes[0], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_lateral_bends", snapshot);
}

#[test]
fn test_backward_edge_minimal_triangle() {
    let _ = env_logger::try_init();
    // Smallest possible cycle: 3 nodes, backward edge 2 → 0.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..3).map(|_| domain_graph.add_node(())).collect();
    domain_graph.add_edge(nodes[0], nodes[1], ());
    domain_graph.add_edge(nodes[1], nodes[2], ());
    domain_graph.add_edge(nodes[2], nodes[0], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_minimal_triangle", snapshot);
}

#[test]
fn test_backward_edge_tall_nodes_marks_only_horizontal_runs() {
    let _ = env_logger::try_init();
    // Tall nodes make the bypass's endpoint legs long, but only horizontal runs carry markers.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..3).map(|_| domain_graph.add_node(())).collect();
    domain_graph.add_edge(nodes[0], nodes[1], ());
    domain_graph.add_edge(nodes[1], nodes[2], ());
    domain_graph.add_edge(nodes[2], nodes[0], ());

    let snapshot = snapshot_engine_with(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        50,
        FixedNodeSizer {
            width: 5,
            height: 31,
        },
        TestRenderers::debug(),
        FrameOptions::default(),
    );

    assert!(
        !snapshot.contains('▲') && !snapshot.contains('▼'),
        "vertical legs should carry no direction markers"
    );
    insta::assert_snapshot!(
        "backward_edge_tall_nodes_marks_only_horizontal_runs",
        snapshot
    );
}

#[test]
fn test_backward_edge_six_node_cycle() {
    let _ = env_logger::try_init();
    // 6-node cycle mirroring the cycle_no_path.gfa fixture from the view-cycles branch.
    // Forward: 0 → 1 → 2 → 3 → 4 → 5, backward edge 5 → 0.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..6).map(|_| domain_graph.add_node(())).collect();
    for i in 0..5 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[5], nodes[0], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_six_node_cycle", snapshot);
}

#[test]
fn test_backward_edge_partial_loop() {
    let _ = env_logger::try_init();
    // Backward edge that doesn't close to the start node.
    // Chain: 0 → 1 → 2 → 3 → 4, backward edge 3 → 1 creates an inner loop.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..5).map(|_| domain_graph.add_node(())).collect();
    for i in 0..4 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[3], nodes[1], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_partial_loop", snapshot);
}

#[test]
fn test_target_gap_combinations_partial_loopback() {
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..5).map(|_| domain_graph.add_node(())).collect();
    for i in 0..4 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[3], nodes[1], ());

    for target_gaps @ (gap_x, gap_y) in TARGET_GAP_COMBINATIONS {
        let snapshot = snapshot_engine_with(
            &mut engine_with_order_hint(domain_graph.clone(), index_order),
            132,
            43,
            TestNodeSizers::fixed_5x3(),
            TestRenderers::debug(),
            FrameOptions {
                gap_policy: fixed_gap_policy(target_gaps),
                ..FrameOptions::default()
            },
        );
        insta::assert_snapshot!(
            format!("target_gaps_partial_loopback_x_{gap_x}_y_{gap_y}"),
            snapshot
        );
    }
}

#[test]
fn test_backward_edge_diamond_loop() {
    let _ = env_logger::try_init();
    // Diamond 0 → {1, 2} → 3 with a backward edge 3 → 0 creating a loop
    // around the entire structure.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..4).map(|_| domain_graph.add_node(())).collect();
    domain_graph.add_edge(nodes[0], nodes[1], ());
    domain_graph.add_edge(nodes[0], nodes[2], ());
    domain_graph.add_edge(nodes[1], nodes[3], ());
    domain_graph.add_edge(nodes[2], nodes[3], ());
    domain_graph.add_edge(nodes[3], nodes[0], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_diamond_loop", snapshot);
}

#[test]
fn test_backward_edge_branched_cycle() {
    let _ = env_logger::try_init();
    // Main chain with an external branch that merges in mid-cycle.
    // Chain: 0 → 1 → 2 → 3 → 4, branch: 5 → 2, backward edge 4 → 0.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..6).map(|_| domain_graph.add_node(())).collect();
    for i in 0..4 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[5], nodes[2], ());
    domain_graph.add_edge(nodes[4], nodes[0], ());

    // The order hint covers the chain only: hinting the branch by its index would place it after
    // node 4, and its edge into node 2 would then run backward too.
    let mut engine = engine_with_order_hint(domain_graph, |node| {
        (node.index() < 5).then_some(node.index() as i64)
    });
    let snapshot = snapshot_engine(&mut engine, 132, 43);

    insta::assert_snapshot!("backward_edge_branched_cycle", snapshot);
}

#[test]
fn test_backward_edge_local_loop() {
    let _ = env_logger::try_init();
    // Long chain 0→1→…→7 with a backward edge 5→2 that only loops over the middle. The
    // bypass should span just the 2→5 region, not the whole graph - contrast with
    // backward_edge_six_node_cycle's full-width loop.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..8).map(|_| domain_graph.add_node(())).collect();
    for i in 0..7 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[5], nodes[2], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_local_loop", snapshot);
}

#[test]
fn test_backward_edge_two_independent_local_loops() {
    let _ = env_logger::try_init();
    // Two disjoint local cycles on one chain: 2→0 on the left and 7→5 on the right. Each
    // should render as its own compact bypass over its own region, rather than both
    // stacking as full-width lines competing across the whole canvas. The cycles are real
    // edges of the graph, and the order hint decides which edge closes each one.
    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..8).map(|_| domain_graph.add_node(())).collect();
    for i in 0..7 {
        domain_graph.add_edge(nodes[i], nodes[i + 1], ());
    }
    domain_graph.add_edge(nodes[2], nodes[0], ());
    domain_graph.add_edge(nodes[7], nodes[5], ());

    let snapshot = snapshot_engine(
        &mut engine_with_order_hint(domain_graph, index_order),
        132,
        43,
    );

    insta::assert_snapshot!("backward_edge_two_independent_local_loops", snapshot);
}

// Cycle auto-detection tests. Unlike the `backward_edge_*` tests above, these set no order hint
// and let `cycle_removal::remove_cycles` pick the backward edges, so they exercise detection and
// self-loops end to end. The exception is `test_cycle_forced_first_node`, which hints an order to
// move the break to a chosen node.

/// Build a graph from an explicit node count and edge list.
#[cfg(test)]
fn graph_from_edges(node_count: usize, edges: &[(usize, usize)]) -> MockDomainGraph {
    let mut graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..node_count).map(|_| graph.add_node(())).collect();
    for &(source, target) in edges {
        graph.add_edge(nodes[source], nodes[target], ());
    }
    graph
}

/// Build a single directed cycle `0 -> 1 -> ... -> node_count-1 -> 0`.
#[cfg(test)]
fn cycle_graph(node_count: usize) -> MockDomainGraph {
    let mut graph = MockDomainGraph::new();
    let nodes: Vec<_> = (0..node_count).map(|_| graph.add_node(())).collect();
    for i in 0..node_count {
        graph.add_edge(nodes[i], nodes[(i + 1) % node_count], ());
    }
    graph
}

/// Add an edge between two nodes identified by their positional index.
#[cfg(test)]
fn add_edge_by_index(graph: &mut MockDomainGraph, source: usize, target: usize) {
    let nodes: Vec<_> = graph.node_indices().collect();
    graph.add_edge(nodes[source], nodes[target], ());
}

#[test]
fn test_cycle_simple_autodetected() {
    let _ = env_logger::try_init();
    // A bare 3-cycle with no order hint: detection finds the loop-closing edge.
    let snapshot = snapshot_engine(
        &mut LayoutEngine::new(graph_from_edges(3, &[(0, 1), (1, 2), (2, 0)])),
        132,
        43,
    );
    insta::assert_snapshot!("cycle_simple_autodetected", snapshot);
}

#[test]
fn test_cycle_self_loop_autodetected() {
    let _ = env_logger::try_init();
    // A single node with a self-loop (0 -> 0): the edge leaves one side and returns on the
    // other, so a lateral bend node beside the node carries it and the loop stays entirely local.
    let snapshot = snapshot_engine(
        &mut LayoutEngine::new(graph_from_edges(1, &[(0, 0)])),
        80,
        24,
    );
    insta::assert_snapshot!("cycle_self_loop_autodetected", snapshot);
}

#[test]
fn test_cycle_with_chord_autodetected() {
    let _ = env_logger::try_init();
    // An 8-cycle plus a chord (6 -> 3): two backward edges, each scoped to its own span.
    let mut domain_graph = cycle_graph(8);
    add_edge_by_index(&mut domain_graph, 6, 3);
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("cycle_with_chord_autodetected", snapshot);
}

#[test]
fn test_cycle_with_two_chords_autodetected() {
    let _ = env_logger::try_init();
    // An 8-cycle plus two chords (6 -> 3, 4 -> 1): three independent backward edges.
    let mut domain_graph = cycle_graph(8);
    add_edge_by_index(&mut domain_graph, 6, 3);
    add_edge_by_index(&mut domain_graph, 4, 1);
    let snapshot = snapshot_engine(&mut LayoutEngine::new(domain_graph), 80, 24);
    insta::assert_snapshot!("cycle_with_two_chords_autodetected", snapshot);
}

#[test]
fn test_cycle_forced_first_node() {
    let _ = env_logger::try_init();
    // A 12-cycle hinted in an order that starts at node 6: node 6 comes first, so the edge from
    // node 5 into it runs backward rather than the edge detection alone would pick.
    let mut engine = engine_with_order_hint(cycle_graph(12), |node| {
        Some(((node.index() + 6) % 12) as i64)
    });
    let snapshot = snapshot_engine(&mut engine, 80, 24);
    insta::assert_snapshot!("cycle_pinned_source", snapshot);
}

#[test]
fn test_window_lattice_window_from_its_root() {
    // A triangular lattice: layer `l` has `l + 1` nodes and (l, i) leads to (l + 1, i) and
    // (l + 1, i + 1), so neighboring nodes share one child. From the root every shell is one
    // whole layer, and a budget of 21 claims layers 0 to 5.
    const LAYERS: usize = 12;
    const NODE_BUDGET: usize = 21;

    let mut domain_graph = MockDomainGraph::new();
    let nodes: Vec<Vec<NodeIndex>> = (0..LAYERS)
        .map(|layer| (0..=layer).map(|_| domain_graph.add_node(())).collect())
        .collect();
    for layer in 0..LAYERS - 1 {
        for (index, &node) in nodes[layer].iter().enumerate() {
            domain_graph.add_edge(node, nodes[layer + 1][index], ());
            domain_graph.add_edge(node, nodes[layer + 1][index + 1], ());
        }
    }
    let root = nodes[0][0];
    let mut engine = crate::layout_engine::LayoutEngine::new(domain_graph);
    engine
        .activate_batch_containing(root, NODE_BUDGET)
        .expect("should build the lattice window");
    assert_eq!(
        engine
            .active_world()
            .expect("should have an active world")
            .members()
            .count(),
        NODE_BUDGET,
        "six whole layers should meet the budget exactly"
    );

    let mut visual = MockVisual::new(TestNodeSizers::fixed_1x1(), TestRenderers::minimal());
    visual.detail = VisualDetail::Minimal;
    let mut state = GraphViewState::default();
    state.go_to_node(root, (0.5, 0.5));
    state.hide_cursor();
    let mut terminal = create_test_terminal(100, 40);
    let snapshot = draw_graph(&mut terminal, &mut engine, &visual, &mut state);

    assert_eq!(state.frame.ids().count(), NODE_BUDGET);
    insta::assert_snapshot!("lattice_window_from_its_root", snapshot);
}

/// A self-edge leaves and returns to the east side of node 0 or 1, and to the west side of node
/// 2; every other edge reads west to east.
#[cfg(test)]
fn hairpins_on_self_edges(
    graph: &MockDomainGraph,
    edge: &petgraph::graph::EdgeIndex,
) -> crate::edge_ports::EdgePorts {
    use crate::edge_ports::{EdgePorts, NodeSide};

    match graph.edge_endpoints(*edge) {
        Some((source, target)) if source == target && source.index() == 2 => {
            EdgePorts::new(NodeSide::West, NodeSide::West)
        }
        Some((source, target)) if source == target => {
            EdgePorts::new(NodeSide::East, NodeSide::East)
        }
        _ => EdgePorts::default(),
    }
}

#[test]
fn test_hairpin_on_the_east_side_of_the_last_node() {
    let mut engine = LayoutEngine::new(graph_from_edges(2, &[(0, 1), (1, 1)]));
    engine.set_edge_ports(hairpins_on_self_edges);
    let snapshot = snapshot_engine(&mut engine, 60, 12);
    insta::assert_snapshot!("hairpin_on_the_east_side_of_the_last_node", snapshot);
}

/// Ports that make every edge from a later node to an earlier one attach west to east, so it reads
/// from the earlier node to the later one on the page just like the edge the other way does, but
/// in the opposite direction.
#[cfg(test)]
fn opposite_twin_on_the_second_edge(
    graph: &MockDomainGraph,
    edge: &petgraph::graph::EdgeIndex,
) -> crate::edge_ports::EdgePorts {
    use crate::edge_ports::{EdgePorts, NodeSide};

    match graph.edge_endpoints(*edge) {
        Some((source, target)) if source.index() > target.index() => {
            EdgePorts::new(NodeSide::West, NodeSide::East)
        }
        _ => EdgePorts::default(),
    }
}

#[test]
fn test_edges_in_opposite_directions_between_adjacent_nodes() {
    let mut engine = LayoutEngine::new(graph_from_edges(2, &[(0, 1), (1, 0)]));
    engine.set_edge_ports(opposite_twin_on_the_second_edge);
    let snapshot = snapshot_engine(&mut engine, 40, 10);
    insta::assert_snapshot!(
        "edges_in_opposite_directions_between_adjacent_nodes",
        snapshot
    );
}

#[test]
fn test_edges_in_opposite_directions_across_a_layer() {
    // 0 -> 2 skips the layer of node 1, so it has a routing node there, and 2 -> 0 runs beside it.
    let mut engine = LayoutEngine::new(graph_from_edges(3, &[(0, 1), (1, 2), (0, 2), (2, 0)]));
    engine.set_edge_ports(opposite_twin_on_the_second_edge);
    let snapshot = snapshot_engine(&mut engine, 60, 14);
    insta::assert_snapshot!("edges_in_opposite_directions_across_a_layer", snapshot);
}

#[test]
fn test_edge_read_right_to_left_between_adjacent_nodes() {
    let mut engine = LayoutEngine::new(graph_from_edges(2, &[(1, 0)]));
    engine.set_edge_ports(opposite_twin_on_the_second_edge);
    let snapshot = snapshot_engine(&mut engine, 40, 10);
    insta::assert_snapshot!("edge_read_right_to_left_between_adjacent_nodes", snapshot);
}

#[test]
fn test_hairpin_on_the_east_side_of_the_middle_node() {
    // The loop is a lane in the channel beside the middle node, in a net of its own with two
    // terminals of the node, apart from the edge to the last node.
    let mut engine = LayoutEngine::new(graph_from_edges(3, &[(0, 1), (1, 2), (1, 1)]));
    engine.set_edge_ports(hairpins_on_self_edges);
    let snapshot = snapshot_engine(&mut engine, 60, 14);
    insta::assert_snapshot!("hairpin_on_the_east_side_of_the_middle_node", snapshot);
}

#[test]
fn test_hairpins_on_the_east_and_west_sides_of_the_ends_of_a_chain() {
    let mut engine = LayoutEngine::new(graph_from_edges(3, &[(0, 1), (1, 2), (0, 0), (2, 2)]));
    engine.set_edge_ports(hairpins_on_self_edges);
    let snapshot = snapshot_engine(&mut engine, 70, 16);
    insta::assert_snapshot!(
        "hairpins_on_the_east_and_west_sides_of_the_ends_of_a_chain",
        snapshot
    );
}

#[test]
fn test_replicated_start_and_end_of_a_diamond() {
    // 0 -> {1, 2} -> 3 reads as two chains 0-1-3 and 0-2-3 with their own copies of both ends.
    let mut engine = LayoutEngine::new(graph_from_edges(4, &[(0, 1), (0, 2), (1, 3), (2, 3)]));
    let replicate = replicate_sources_and_sinks(engine.graph());
    engine
        .set_replicate_nodes(replicate)
        .expect("should replicate the termini");
    let snapshot = snapshot_engine(&mut engine, 60, 16);
    insta::assert_snapshot!("replicated_start_and_end_of_a_diamond", snapshot);
}

#[test]
fn test_replicated_start_and_end_of_two_parallel_chains() {
    let mut engine = LayoutEngine::new(graph_from_edges(
        6,
        &[(0, 1), (1, 2), (2, 5), (0, 3), (3, 4), (4, 5)],
    ));
    let replicate = replicate_sources_and_sinks(engine.graph());
    engine
        .set_replicate_nodes(replicate)
        .expect("should replicate the termini");
    let snapshot = snapshot_engine(&mut engine, 70, 16);
    insta::assert_snapshot!("replicated_start_and_end_of_two_parallel_chains", snapshot);
}

#[test]
fn test_replicated_start_and_end_with_a_long_bypass() {
    // The edge 0 -> 5 skips the whole chain 0-1-2-3-4-5; its copies of both ends sit alone.
    let mut engine = LayoutEngine::new(graph_from_edges(
        6,
        &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)],
    ));
    let replicate = replicate_sources_and_sinks(engine.graph());
    engine
        .set_replicate_nodes(replicate)
        .expect("should replicate the termini");
    let snapshot = snapshot_engine(&mut engine, 90, 16);
    insta::assert_snapshot!("replicated_start_and_end_with_a_long_bypass", snapshot);
}

/// One-column nodes for the sources and sinks that replication copies, as the start and end
/// markers of a notebook figure are, and nodes of several widths for the rest: 2 and 3 are
/// narrower than the nodes 7 and 8 that share their layers.
#[cfg(test)]
struct WideNodesNarrowTermini;

#[cfg(test)]
impl MockRenderer<MockDomainGraph> for WideNodesNarrowTermini {
    fn get_node_size(&self, node: &NodeIndex<u32>, _detail_level: VisualDetail) -> (u64, u64) {
        match node.index() {
            5 | 6 => (1, 1),
            2 | 3 => (5, 3),
            7 | 8 => (21, 3),
            _ => (11, 3),
        }
    }
}

/// A chain 0-1-2-3-4 with a wider path 1-7-8-4 beside it, a second source 5 that leads into 3
/// and 4, and a second sink 6 that 1 and 2 lead into. Replication gives 5 one copy per neighbor
/// and 6 likewise.
#[cfg(test)]
const TERMINI_EDGES: [(usize, usize); 11] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 7),
    (7, 8),
    (8, 4),
    (5, 3),
    (5, 4),
    (1, 6),
    (2, 6),
];

#[cfg(test)]
fn termini_beside_wide_nodes() -> LayoutEngine<MockDomainGraph> {
    let mut engine = LayoutEngine::new(graph_from_edges(9, &TERMINI_EDGES));
    let replicate = replicate_sources_and_sinks(engine.graph());
    engine
        .set_replicate_nodes(replicate)
        .expect("should replicate the termini");
    engine
}

/// Known to be wrong in the rectilinear mode: each copy of the source 5 and the sink 6 sits at
/// the column of its layer, several columns from the node it leads to, with the edge running
/// flat across them. The curved mode has side ports to pull the copies against; the rectilinear
/// router has no equivalent yet.
#[test]
fn test_replicated_termini_long_line_in_rectilinear_mode() {
    let snapshot = snapshot_engine_with(
        &mut termini_beside_wide_nodes(),
        120,
        24,
        WideNodesNarrowTermini,
        TestRenderers::debug(),
        FrameOptions {
            layout_mode: LayoutMode::Rectilinear,
            ..FrameOptions::default()
        },
    );
    insta::assert_snapshot!("replicated_termini_long_line_in_rectilinear_mode", snapshot);
}

#[test]
fn test_replicated_start_only_when_the_end_has_one_neighbor() {
    // The sink 4 has a single neighbor and stays as it is, so only the source 0 is replicated:
    // its two copies each lead to their own branch, and both branches meet at node 3.
    let mut engine = LayoutEngine::new(graph_from_edges(
        5,
        &[(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)],
    ));
    let replicate = replicate_sources_and_sinks(engine.graph());
    engine
        .set_replicate_nodes(replicate)
        .expect("should replicate the termini");
    let snapshot = snapshot_engine(&mut engine, 60, 16);
    insta::assert_snapshot!(
        "replicated_start_only_when_the_end_has_one_neighbor",
        snapshot
    );
}

#[test]
fn test_bubbles_stay_symmetric_beside_overlapping_long_edges() {
    // A chain 0-1-...-9 with an insert-or-skip bubble on 0-1, 2-3 and 4-5, under three long
    // edges. Centering the free bypass segments in the slack the long edges leave would drift
    // each bypass away from its bubble while the insert stays beside the chain.
    let mut engine = LayoutEngine::new(graph_from_edges(
        13,
        &[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (0, 10),
            (10, 1),
            (2, 11),
            (11, 3),
            (4, 12),
            (12, 5),
            (0, 9),
            (1, 8),
            (2, 7),
        ],
    ));
    let snapshot = snapshot_engine(&mut engine, 120, 24);
    insta::assert_snapshot!(
        "bubbles_stay_symmetric_beside_overlapping_long_edges",
        snapshot
    );
}

/// The golden-gate ring as the notebook draws it: the three middle blocks (promoter, gene,
/// backbone) joined in a cycle, with the graph's start and end hanging off every block. Node
/// indices: 0 promoter, 1 gene, 2 backbone, 3 start, 4 end.
#[cfg(test)]
const RING_VISIBLE_EDGES: [(usize, usize); 9] = [
    (3, 0),
    (3, 1),
    (3, 2),
    (0, 4),
    (1, 4),
    (2, 4),
    (0, 1),
    (1, 2),
    (2, 0),
];

/// Known to be crooked: promoter, gene and backbone should share one row with the return edge
/// looping beneath, but they climb a staircase and the return edge is one straight line.
#[test]
fn test_ring_layout_return_edge_staircase() {
    let _ = env_logger::try_init();
    let mut engine = LayoutEngine::new(graph_from_edges(5, &RING_VISIBLE_EDGES));
    let snapshot = snapshot_engine(&mut engine, 100, 30);
    insta::assert_snapshot!("ring_layout_return_edge_staircase", snapshot);
}

/// Which edges of the notebook's EcoRI circle (after `keep_component(topology="circular")`) a test
/// draws. The viewer contracts the zero-width tail node and drops the mirror of the overhang to
/// middle `++` spelling before the engine sees the graph, so the engine gets four nodes: 0
/// overhang (AATT), 1 middle (CAGAGAGG), 2 start and 3 end, and these edges, in this order. The
/// strand pairs `++`, `+-`, `-+` attach east to west, east to east and west to west.
#[cfg(test)]
#[derive(Clone, Copy)]
enum EcoriCircle {
    /// The forward circle only.
    Forward,
    /// The forward circle and the middle to overhang `+-`.
    WithInversion,
    /// The forward circle and the middle to overhang `-+`.
    WithReverseForward,
    /// What the viewer hands the engine.
    Projected,
    /// The graph before the viewer contracts the tail node, with the middle to tail strand pairs
    /// all stored: 0 overhang, 1 middle, 2 tail, 3 start, 4 end.
    Raw,
}

#[cfg(test)]
impl EcoriCircle {
    /// Each edge as (source, target, strand pair), the strand pair being 0 for `++`, 1 for `+-`
    /// and 2 for `-+`, or 3 for `--` in the raw graph.
    fn edges(self) -> Vec<(usize, usize, usize)> {
        match self {
            Self::Forward => vec![(0, 1, 0), (1, 0, 0), (1, 3, 0), (2, 0, 0)],
            Self::WithInversion => vec![(0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 3, 0), (2, 0, 0)],
            Self::WithReverseForward => {
                vec![(0, 1, 0), (1, 0, 0), (1, 0, 2), (1, 3, 0), (2, 0, 0)]
            }
            Self::Projected => vec![
                (0, 1, 0),
                (1, 0, 0),
                (1, 0, 1),
                (1, 0, 2),
                (1, 3, 0),
                (2, 0, 0),
            ],
            Self::Raw => vec![
                (3, 0, 0),
                (0, 1, 0),
                (1, 0, 0),
                (1, 0, 1),
                (1, 0, 2),
                (1, 2, 0),
                (1, 2, 1),
                (1, 2, 2),
                (1, 2, 3),
                (2, 4, 0),
            ],
        }
    }

    fn node_count(self) -> usize {
        match self {
            Self::Raw => 5,
            _ => 4,
        }
    }

    fn ports_of(self, edge_index: usize) -> crate::edge_ports::EdgePorts {
        use crate::edge_ports::{EdgePorts, NodeSide};

        match self.edges()[edge_index].2 {
            1 => EdgePorts::new(NodeSide::East, NodeSide::East),
            2 => EdgePorts::new(NodeSide::West, NodeSide::West),
            3 => EdgePorts::new(NodeSide::West, NodeSide::East),
            _ => EdgePorts::default(),
        }
    }

    fn engine(self) -> LayoutEngine<MockDomainGraph> {
        let mut graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..self.node_count()).map(|_| graph.add_node(())).collect();
        for (source, target, _) in self.edges() {
            graph.add_edge(nodes[source], nodes[target], ());
        }
        let mut engine = LayoutEngine::new(graph);
        engine.set_edge_ports(match self {
            Self::Forward => ecori_forward_ports,
            Self::WithInversion => ecori_inversion_ports,
            Self::WithReverseForward => ecori_reverse_forward_ports,
            Self::Projected => ecori_projected_ports,
            Self::Raw => ecori_raw_ports,
        });
        engine
    }
}

/// An edge ports function reading `$variant`'s strand pair for each edge by insertion order.
#[cfg(test)]
macro_rules! ecori_ports_function {
    ($name:ident, $variant:expr) => {
        fn $name(
            _graph: &MockDomainGraph,
            edge: &petgraph::graph::EdgeIndex,
        ) -> crate::edge_ports::EdgePorts {
            $variant.ports_of(edge.index())
        }
    };
}

#[cfg(test)]
ecori_ports_function!(ecori_forward_ports, EcoriCircle::Forward);
#[cfg(test)]
ecori_ports_function!(ecori_inversion_ports, EcoriCircle::WithInversion);
#[cfg(test)]
ecori_ports_function!(ecori_reverse_forward_ports, EcoriCircle::WithReverseForward);
#[cfg(test)]
ecori_ports_function!(ecori_projected_ports, EcoriCircle::Projected);
#[cfg(test)]
ecori_ports_function!(ecori_raw_ports, EcoriCircle::Raw);

/// The forward circle alone: start, overhang, middle and end on one row, return edge beneath.
#[test]
fn test_ecori_circle_with_forward_edges() {
    let _ = env_logger::try_init();
    let snapshot = snapshot_engine(&mut EcoriCircle::Forward.engine(), 80, 24);
    insta::assert_snapshot!("ecori_circle_with_forward_edges", snapshot);
}

/// Known to be crooked in rectilinear mode: the forward circle with the middle to overhang `+-`
/// spelling added.
#[test]
fn test_ecori_circle_with_one_inversion_edge() {
    let _ = env_logger::try_init();
    let snapshot = snapshot_engine(&mut EcoriCircle::WithInversion.engine(), 80, 24);
    insta::assert_snapshot!("ecori_circle_with_one_inversion_edge", snapshot);
}

/// The forward circle with the middle to overhang `-+` spelling added.
#[test]
fn test_ecori_circle_with_one_reverse_forward_edge() {
    let _ = env_logger::try_init();
    let snapshot = snapshot_engine(&mut EcoriCircle::WithReverseForward.engine(), 80, 24);
    insta::assert_snapshot!("ecori_circle_with_one_reverse_forward_edge", snapshot);
}

/// The graph the viewer hands the engine for the notebook's circle, in rectilinear mode, with
/// its return edges carried around the blocks by lateral bend nodes.
#[test]
fn test_ecori_circle_return_edges_staircase() {
    let _ = env_logger::try_init();
    let snapshot = snapshot_engine(&mut EcoriCircle::Projected.engine(), 80, 24);
    insta::assert_snapshot!("ecori_circle_return_edges_staircase", snapshot);
}

/// The forward circle in curved mode.
#[test]
fn test_ecori_circle_with_forward_edges_in_curved_mode() {
    let _ = env_logger::try_init();
    // The PNG renderer draws in this mode.
    let snapshot = snapshot_engine_with(
        &mut EcoriCircle::Forward.engine(),
        80,
        24,
        TestNodeSizers::fixed_5x3(),
        TestRenderers::debug(),
        FrameOptions {
            layout_mode: LayoutMode::Curved,
            ..FrameOptions::default()
        },
    );
    insta::assert_snapshot!("ecori_circle_with_forward_edges_in_curved_mode", snapshot);
}

/// The circle before the viewer contracts its zero-width tail node, kept to show whether the
/// contraction matters to the layout.
#[test]
fn test_ecori_raw_circle_with_tail_node() {
    let _ = env_logger::try_init();
    let snapshot = snapshot_engine(&mut EcoriCircle::Raw.engine(), 80, 24);
    insta::assert_snapshot!("ecori_raw_circle_with_tail_node", snapshot);
}

/// A chain of five blocks with bubbles, return edges, a hairpin, a mirrored pair and an edge
/// returning to the east side, so several edges compete for the same bends. Such a window comes
/// out differently when the layout visits its edges in a different order.
#[cfg(test)]
const CONTESTED_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 1),
    (1, 3),
    (4, 0),
    (2, 2),
    (3, 2),
];

#[cfg(test)]
fn contested_ports(
    _graph: &MockDomainGraph,
    edge: &petgraph::graph::EdgeIndex,
) -> crate::edge_ports::EdgePorts {
    use crate::edge_ports::{EdgePorts, NodeSide};

    match edge.index() {
        // The second spelling of 1 -> 3 is the mirror of 3 -> 1.
        8 => EdgePorts::new(NodeSide::West, NodeSide::East),
        10 | 11 => EdgePorts::new(NodeSide::East, NodeSide::East),
        _ => EdgePorts::default(),
    }
}

/// Everything a view draws of [`CONTESTED_EDGES`] with every node highlighted: the text cells
/// and, in the order they are painted, the overlay primitives.
#[cfg(test)]
fn draw_contested_window(layout_mode: LayoutMode) -> (String, Vec<OverlayPrimitive>) {
    let graph = graph_from_edges(5, &CONTESTED_EDGES);
    let nodes: Vec<_> = graph.node_indices().collect();
    let mut engine = LayoutEngine::new(graph);
    engine.set_edge_ports(contested_ports);
    let mut visual = MockVisual::new(
        FixedNodeSizer {
            width: 5,
            height: 3,
        },
        TestRenderers::debug(),
    );
    visual.detail = VisualDetail::Full;
    let mut state = GraphViewState::default();
    state.layout_mode = layout_mode;
    for node in nodes {
        state.set_node_highlight(node, PathStyle::new(Color::Red));
    }
    let mut terminal = create_test_terminal(160, 60);
    let cells = draw_graph(&mut terminal, &mut engine, &visual, &mut state);
    (cells, state.overlay_primitives)
}

/// Every hash map instance iterates in an order of its own, so building and drawing one window
/// repeatedly catches any step of the layout whose result follows such an order.
#[test]
fn test_repeated_layouts_of_one_window_are_identical() {
    let _ = env_logger::try_init();
    for layout_mode in [LayoutMode::Curved, LayoutMode::Rectilinear] {
        let (first_cells, first_primitives) = draw_contested_window(layout_mode);
        for repeat in 1..20 {
            let (cells, primitives) = draw_contested_window(layout_mode);
            assert_eq!(
                cells, first_cells,
                "{layout_mode:?} cells should not change on repeat {repeat}"
            );
            assert_eq!(
                primitives, first_primitives,
                "{layout_mode:?} overlay primitives should not change on repeat {repeat}"
            );
        }
    }
}
