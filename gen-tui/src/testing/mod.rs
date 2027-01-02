//! Shared layout fixtures, renderers, validation, and snapshot tests.

pub mod graph_validation;
pub mod layout_tests;
pub mod mocks;
pub mod navigation_tests;
#[cfg(test)]
mod subsetting_tests;

pub use graph_validation::{
    GraphValidationResult, assert_valid_layout_graph, validate_layout_graph,
};
pub use mocks::{MockDomainGraph, TestGraphs, TestNodeSizers, TestRenderers};
use petgraph::visit::GraphBase;
use ratatui::{Terminal, backend::TestBackend, widgets::StatefulWidget};

use crate::{
    graph_view::{GraphView, GraphViewState},
    layout_engine::LayoutEngine,
};

/// Create a test terminal with the requested dimensions.
pub fn create_test_terminal(width: u16, height: u16) -> Terminal<TestBackend> {
    let backend = TestBackend::new(width, height);
    Terminal::new(backend).expect("should create a test terminal")
}

/// Draw one frame of `engine` over the whole of `terminal` as `visual` and `state` describe it,
/// and return the terminal's text. Drawing again with the same `engine` and `state` gives the next
/// frame of the same view.
pub fn draw_graph<G, V, S>(
    terminal: &mut Terminal<TestBackend>,
    engine: &mut LayoutEngine<G, S>,
    visual: &V,
    state: &mut GraphViewState<G::NodeId>,
) -> String
where
    G: GraphBase,
    for<'view> GraphView<'view, G, V, S>: StatefulWidget<State = GraphViewState<G::NodeId>>,
{
    terminal
        .draw(|frame| {
            let area = frame.area();
            GraphView::new(engine, visual).render(area, frame.buffer_mut(), state);
        })
        .expect("should draw the graph");
    terminal.backend().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terminal_creation() {
        let terminal = create_test_terminal(80, 24);
        assert_eq!(terminal.size().unwrap().width, 80);
        assert_eq!(terminal.size().unwrap().height, 24);
    }
}
