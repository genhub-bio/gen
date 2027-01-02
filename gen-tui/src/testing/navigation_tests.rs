#[cfg(test)]
mod tests {
    use ratatui::{buffer::Buffer, layout::Rect, widgets::StatefulWidget as _};

    use crate::{
        frame_index::Direction,
        graph_view::{GraphView, GraphViewState},
        layout_engine::LayoutEngine,
        navigator::Navigator,
        testing::mocks::{MockDomainGraph, TestNodeSizers, replicate_sources_and_sinks},
    };

    #[test]
    fn test_layer_based_navigation() {
        // Create a diamond-shaped test graph to test layer navigation
        // Layer 0: node 0
        // Layer 1: nodes 1, 2
        // Layer 2: node 3
        let mut domain_graph = MockDomainGraph::new();
        let n0 = domain_graph.add_node(());
        let n1 = domain_graph.add_node(());
        let n2 = domain_graph.add_node(());
        let n3 = domain_graph.add_node(());
        // Create diamond structure
        domain_graph.add_edge(n0, n1, ());
        domain_graph.add_edge(n0, n2, ());
        domain_graph.add_edge(n1, n3, ());
        domain_graph.add_edge(n2, n3, ());
        // Use 1x1 nodes to make navigation easier - any movement crosses boundaries
        let node_sizer = TestNodeSizers::fixed_1x1();
        let mut engine = LayoutEngine::new(domain_graph.clone());
        let mut state = GraphViewState::default();

        // Render once (also initializes the cursor onto the engine's default anchor) to see
        // the entire graph.
        let area = Rect::new(0, 0, 100, 50);
        let mut buffer = Buffer::empty(area);
        GraphView::new(&mut engine, &node_sizer).render(area, &mut buffer, &mut state);

        let initial_node = state.cursor.node.expect("should initialize the cursor");
        Navigator::move_horizontal(&mut state.cursor, 1, &state.frame)
            .expect("should move to the next layer");
        let node_after_right = state.cursor.node.expect("should keep a cursor node");
        let initial_layer = state
            .frame
            .layer_of(initial_node)
            .expect("should place the initial node in a layer");
        let right_layer = state
            .frame
            .layer_of(node_after_right)
            .expect("should place the next node in a layer");
        assert_ne!(initial_layer, right_layer);

        Navigator::move_horizontal(&mut state.cursor, 1, &state.frame)
            .expect("should move to the final layer");
        let final_node = state.cursor.node.expect("should keep a cursor node");
        let final_layer = state
            .frame
            .layer_of(final_node)
            .expect("should place the final node in a layer");
        assert_ne!(right_layer, final_layer);

        Navigator::move_horizontal(&mut state.cursor, -1, &state.frame)
            .expect("should return to the middle layer");
        let middle_node = state.cursor.node.expect("should keep a cursor node");
        assert_eq!(state.frame.layer_of(middle_node), Some(right_layer));

        Navigator::move_horizontal(&mut state.cursor, -1, &state.frame)
            .expect("should return to the initial layer");
        let returned_node = state.cursor.node.expect("should keep a cursor node");
        assert_eq!(state.frame.layer_of(returned_node), Some(initial_layer));
    }

    #[test]
    fn test_cursor_navigates_along_chain() {
        let mut domain_graph = MockDomainGraph::new();
        let nodes: Vec<_> = (0..5).map(|_| domain_graph.add_node(())).collect();
        for i in 0..4 {
            domain_graph.add_edge(nodes[i], nodes[i + 1], ());
        }

        let node_sizer = TestNodeSizers::fixed_1x1();
        let mut engine = LayoutEngine::new(domain_graph.clone());
        let mut state = GraphViewState::default();

        let area = Rect::new(0, 0, 200, 50);
        let mut buffer = Buffer::empty(area);
        GraphView::new(&mut engine, &node_sizer).render(area, &mut buffer, &mut state);

        state.cursor.set_node(nodes[1], (1.0, 0.5));
        Navigator::move_horizontal(&mut state.cursor, 1, &state.frame).unwrap();

        assert_eq!(state.cursor.node, Some(nodes[2]));
    }

    #[test]
    fn test_cursor_reaches_replicated_termini_from_either_branch() {
        let mut domain_graph = MockDomainGraph::new();
        let source = domain_graph.add_node(());
        let upper = domain_graph.add_node(());
        let lower = domain_graph.add_node(());
        let sink = domain_graph.add_node(());
        for (from, to) in [
            (source, upper),
            (source, lower),
            (upper, sink),
            (lower, sink),
        ] {
            domain_graph.add_edge(from, to, ());
        }

        let mut engine = LayoutEngine::new(domain_graph);
        let replicate = replicate_sources_and_sinks(engine.graph());
        engine
            .set_replicate_nodes(replicate)
            .expect("should replicate the termini");
        let mut state = GraphViewState::default();
        let area = Rect::new(0, 0, 100, 50);
        let mut buffer = Buffer::empty(area);
        GraphView::new(&mut engine, &TestNodeSizers::fixed_1x1()).render(
            area,
            &mut buffer,
            &mut state,
        );

        assert_eq!(state.frame.ids().filter(|&node| node == source).count(), 2);
        assert_eq!(state.frame.ids().filter(|&node| node == sink).count(), 2);
        for branch in [upper, lower] {
            state.cursor.set_node(branch, (1.0, 0.5));
            Navigator::move_horizontal(&mut state.cursor, 1, &state.frame)
                .expect("should reach the replicated sink");
            assert_eq!(state.cursor.node, Some(sink));
            assert!(
                state.cursor.copy.is_some(),
                "should retain the selected sink copy"
            );
            GraphView::new(&mut engine, &TestNodeSizers::fixed_1x1()).render(
                area,
                &mut buffer,
                &mut state,
            );
            Navigator::move_horizontal(&mut state.cursor, -1, &state.frame)
                .expect("should return along the same branch");
            assert_eq!(state.cursor.node, Some(branch));

            state.cursor.set_node(branch, (1.0, 0.5));
            Navigator::move_to_stop(&mut state.cursor, Direction::Right, &state.frame, |node| {
                if node == sink { vec![0] } else { Vec::new() }
            })
            .expect("should find a stop on the branch's sink copy");
            Navigator::move_horizontal(&mut state.cursor, -1, &state.frame)
                .expect("should leave the stop along the same branch");
            assert_eq!(state.cursor.node, Some(branch));

            state.cursor.set_node(branch, (0.0, 0.5));
            Navigator::move_horizontal(&mut state.cursor, -1, &state.frame)
                .expect("should reach the replicated source");
            assert_eq!(state.cursor.node, Some(source));
            assert!(
                state.cursor.copy.is_some(),
                "should retain the selected source copy"
            );
            GraphView::new(&mut engine, &TestNodeSizers::fixed_1x1()).render(
                area,
                &mut buffer,
                &mut state,
            );
            Navigator::move_horizontal(&mut state.cursor, 1, &state.frame)
                .expect("should return along the same branch");
            assert_eq!(state.cursor.node, Some(branch));
        }
    }
}
