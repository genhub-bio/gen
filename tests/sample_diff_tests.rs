use std::{collections::HashSet, path::PathBuf};

use r#gen::{
    imports::fasta::import_fasta,
    test_helpers::{TestContext, setup_gen},
    updates::vcf::update_with_vcf,
    views::{diff_graph::build_diff_graph_component, gen_graph_widget::stored_ported_edge},
};
use gen_diff::{
    graph::DiffChangeKind,
    sample::{SampleDiff, build_sample_diff},
};
use gen_models::{db::DbContext, node::Node};
use gen_tui::theme::current_theme;

fn simple_vcf_sample_diff(query_name: &str, base_name: &str) -> (TestContext, SampleDiff) {
    let context = setup_gen();
    let collection_name = "test";
    let fasta_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.fa");
    let vcf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/simple.vcf");
    let fasta_path = fasta_path
        .to_str()
        .expect("should encode simple FASTA fixture path")
        .to_string();
    let vcf_path = vcf_path
        .to_str()
        .expect("should encode simple VCF fixture path")
        .to_string();

    import_fasta(
        &context,
        &fasta_path,
        collection_name,
        "reference",
        None,
        None,
    )
    .expect("should import simple FASTA fixture");
    update_with_vcf(
        &context,
        &vcf_path,
        collection_name,
        String::new(),
        None,
        vec!["reference".to_string()],
        false,
    )
    .expect("should update simple FASTA with simple VCF");

    let diff = build_sample_diff(
        context.graph().conn(),
        collection_name,
        "m123",
        query_name,
        base_name,
        None,
    )
    .expect("should build sample diff");
    (context, diff)
}

fn changed_sequences(
    context: &DbContext,
    diff: &SampleDiff,
    change_kind: DiffChangeKind,
) -> HashSet<String> {
    let node_ids = diff
        .graph
        .nodes()
        .map(|node| node.node.node_id)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let sequences_by_node_id = Node::get_sequences_by_node_ids(
        context.graph().conn(),
        context.workspace(),
        &node_ids,
        None,
    );

    diff.graph
        .nodes()
        .filter(|node| {
            node.change.kind == change_kind && node.node.sequence_start < node.node.sequence_end
        })
        .map(|node| {
            sequences_by_node_id[&node.node.node_id]
                .get_sequence(node.node.sequence_start, node.node.sequence_end)
                .expect("should read changed graph-node sequence")
        })
        .collect()
}

#[test]
fn test_query_foo_base_unknown_marks_unknown_insertion_removed() {
    let (context, diff) = simple_vcf_sample_diff("foo", "unknown");

    assert_eq!(diff.query_block_group.sample_name, "foo");
    assert_eq!(diff.base_block_group.sample_name, "unknown");
    assert_eq!(
        changed_sequences(&context, &diff, DiffChangeKind::Removed),
        HashSet::from(["AGA".to_string()]),
        "base-only insertion should be removed"
    );
    assert!(
        changed_sequences(&context, &diff, DiffChangeKind::Added).is_empty(),
        "foo should not add sequence relative to unknown"
    );

    let node_ids = diff
        .graph
        .nodes()
        .map(|node| node.node.node_id)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let sequences_by_node_id = Node::get_sequences_by_node_ids(
        context.graph().conn(),
        context.workspace(),
        &node_ids,
        None,
    );
    let reference_node_id = sequences_by_node_id
        .iter()
        .find_map(|(node_id, sequence)| {
            (sequence
                .get_sequence(0, 34)
                .is_ok_and(|sequence| sequence == "ATCGATCGATCGATCGATCGGGAACACACAGAGA"))
            .then_some(*node_id)
        })
        .expect("should retain the simple FASTA backing node");
    let shared_reference_slices = diff
        .graph
        .nodes()
        .filter(|node| node.node.node_id == reference_node_id)
        .map(|node| {
            (
                node.node.sequence_start,
                node.node.sequence_end,
                node.change.kind,
            )
        })
        .collect::<HashSet<_>>();
    assert!(
        shared_reference_slices.contains(&(4, 10, DiffChangeKind::Unchanged))
            && shared_reference_slices.contains(&(10, 34, DiffChangeKind::Unchanged)),
        "the base-only insertion boundary should split shared query sequence: {shared_reference_slices:?}"
    );

    let neutral_query_continuation = diff.graph.all_edges().any(|(source, target, edges)| {
        source.node.node_id == reference_node_id
            && source.node.sequence_start == 4
            && source.node.sequence_end == 10
            && target.node.node_id == reference_node_id
            && target.node.sequence_start == 10
            && target.node.sequence_end == 34
            && edges
                .iter()
                .all(|edge| edge.change.kind == DiffChangeKind::Unchanged)
    });
    assert!(
        neutral_query_continuation,
        "foo's boundary reconnection around unknown's insertion should stay neutral"
    );

    let component = build_diff_graph_component(&diff.graph, String::new());
    assert!(
        component
            .highlighted_nodes
            .iter()
            .any(|(_, color)| *color == current_theme()[0x08]),
        "removed base-only sequence should use the theme’s removal accent"
    );
    assert!(
        !component.highlighted_edges.iter().any(|(edge, _)| {
            let (source, target) = (edge.source, edge.target);
            source.node_id == reference_node_id
                && source.sequence_start == 4
                && source.sequence_end == 10
                && target.node_id == reference_node_id
                && target.sequence_start == 10
                && target.sequence_end == 34
        }),
        "boundary reconnection should not receive a diff highlight"
    );
}

#[test]
fn test_reversing_query_and_base_marks_unknown_insertion_added() {
    let (context, diff) = simple_vcf_sample_diff("unknown", "foo");

    assert_eq!(
        changed_sequences(&context, &diff, DiffChangeKind::Added),
        HashSet::from(["AGA".to_string()]),
        "query-only insertion should be added"
    );
    assert!(
        changed_sequences(&context, &diff, DiffChangeKind::Removed).is_empty(),
        "unknown should not remove sequence relative to foo"
    );
}

/// Every edge that touches a node only one side has must be lit like that node, so a removed
/// node and an added node are flanked by edges in their respective theme colors.
fn assert_edges_flanking_changed_nodes_match(diff: &SampleDiff, expected_changed: usize) {
    let component = build_diff_graph_component(&diff.graph, String::new());
    let mut checked = 0;
    for (source, target, diff_edges) in diff.graph.all_edges() {
        let expected = [source.change.kind, target.change.kind]
            .into_iter()
            .find_map(|kind| match kind {
                DiffChangeKind::Added => Some(current_theme()[0x0B]),
                DiffChangeKind::Removed => Some(current_theme()[0x08]),
                _ => None,
            });
        let Some(expected) = expected else {
            continue;
        };
        for diff_edge in diff_edges {
            let key = stored_ported_edge(source.node, target.node, &diff_edge.edge);
            let color = component
                .highlighted_edges
                .iter()
                .find(|(highlighted, _)| *highlighted == key)
                .map(|(_, color)| *color);
            assert_eq!(
                color,
                Some(expected),
                "edge {:?}..{:?} -> {:?}..{:?} touches a changed node",
                source.node.sequence_start,
                source.node.sequence_end,
                target.node.sequence_start,
                target.node.sequence_end,
            );
            checked += 1;
        }
    }
    assert!(
        checked >= expected_changed,
        "the diff should have edges flanking changed nodes, found {checked}"
    );
}

#[test]
fn test_edges_flanking_removed_and_added_nodes_take_their_color() {
    // Unknown deletes a base from the reference (a re-cut of the reference node) and inserts
    // AGA, so the diff has a removed slice and an added node.
    let (_context, diff) = simple_vcf_sample_diff("unknown", "reference");

    assert_edges_flanking_changed_nodes_match(&diff, 6);
}

#[test]
fn test_edges_flanking_changed_nodes_take_their_color_when_query_and_base_swap() {
    let (_context, diff) = simple_vcf_sample_diff("reference", "unknown");

    assert_edges_flanking_changed_nodes_match(&diff, 6);
}
