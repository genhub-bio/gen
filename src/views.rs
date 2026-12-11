pub mod annotation_files;
pub mod annotation_groups;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
mod annotation_loading;
pub mod annotation_search;
pub mod annotation_track;
pub mod annotations;
mod block_cache;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod block_group;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod block_group_inline;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod collection;
mod compact_annotations;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod diff;
pub mod diff_graph;
pub mod dot_export;
pub mod gen_graph_controller;
pub mod gen_graph_widget;
pub mod graph_database;
pub mod graph_dimming;
pub mod graph_overlay;
pub mod graph_session;
pub mod helpers;
pub mod inline_label_placement;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
mod input_coalescing;
pub mod junction_projection;
pub mod lazy_graph_source;
pub mod messages;
pub(crate) mod mirror_edges;
mod multigraph;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod operations;
pub mod panels;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod patch;
pub mod path_scale;
pub mod png_export;
pub mod port_graph_source;
pub mod region_match;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod region_search;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod samples;
#[cfg(all(feature = "cli", not(target_os = "emscripten")))]
pub mod tui_runtime;

#[cfg(all(test, feature = "cli"))]
pub mod testing;
