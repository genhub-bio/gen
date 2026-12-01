//! A Ratatui widget to render very large graphs, originally developed for
//! the Gen version control system for graph genome sequences.

pub(crate) mod assembly;
pub(crate) mod compaction;
pub mod crawl;
pub(crate) mod cross_coordinates;
pub(crate) mod curved_bends;
pub mod curved_edges;
pub(crate) mod cycle_removal;
pub(crate) mod edge_offsets;
pub(crate) mod edge_plan;
pub mod edge_ports;
pub(crate) mod edge_router;
pub mod frame_index;
pub mod geometry;
pub mod graph_painter;
pub mod graph_view;
pub mod highlight_style;
pub mod key_event;
#[cfg(feature = "crossterm")]
pub mod kitty_graphics;
pub(crate) mod lateral_bends;
pub mod layout;
pub mod layout_compaction;
pub mod layout_engine;
pub mod layout_mode;
pub(crate) mod navigator;
pub mod node_renderer;
pub mod overlay_primitive;
pub mod pixel_overlay;
pub mod plotter;
pub mod raster_config;
pub(crate) mod routed_window_graph;
pub(crate) mod source;
pub mod testing;
pub mod theme;
pub mod window_geometry;
pub(crate) mod window_graph;
pub mod world_buffer;

pub use edge_ports::{EdgePorts, EdgeSelector, NodeSide, PortedEdge};
pub use geometry::WorldPos;
pub use graph_view::{GraphView, GraphViewState};
pub use highlight_style::{LineStyle, PathStyle};
pub use layout::{LayoutEdge, LayoutNode, NodeRole, VerticalAnchor, VisualDetail};
pub use layout_mode::LayoutMode;
pub use node_renderer::{CursorColumns, Endcap};
pub use overlay_primitive::{
    ArrowMark, BezierCurve, NodeGlow, OverlayPrimitive, StraightSegment, SymbolGlow,
};
pub use raster_config::{RasterConfig, color_to_rgb};
pub use theme::{Theme, current_theme, set_theme};
