use std::collections::{HashMap, HashSet};

use gen_core::HashId;
use gen_models::{
    annotations::AnnotationGroup, block_group::BlockGroup, db::GraphConnection,
    lineage::SqlLineage, sample_lineage::SampleLineage,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnnotationGroupEntry {
    pub id: String,
    pub name: String,
    pub sample_name: String,
    pub source_block_group_id: HashId,
    pub origin: AnnotationGroupOrigin,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnnotationGroupOrigin {
    CurrentSample,
    ParentSample,
    AncestorSample,
}

pub fn load_annotation_group_entries(
    conn: &GraphConnection,
    block_group: &BlockGroup,
    history_ref: Option<&str>,
) -> Vec<AnnotationGroupEntry> {
    let mut entries = Vec::new();
    let parent_sample_name = block_group.parent_block_group_id.map(|parent_id| {
        BlockGroup::get_by_id(conn, &parent_id, history_ref)
            .unwrap()
            .sample_name
    });
    let ancestor_samples =
        SampleLineage::get_ancestors(conn, &block_group.sample_name, None, history_ref);
    let sample_order = std::iter::once(block_group.sample_name.clone())
        .chain(ancestor_samples.iter().cloned())
        .enumerate()
        .map(|(index, sample_name)| (sample_name, index))
        .collect::<HashMap<_, _>>();
    let ancestor_block_groups_by_sample = if ancestor_samples.is_empty() {
        HashMap::new()
    } else {
        let ancestor_block_groups = BlockGroup::find_parent_block_groups(
            conn,
            &block_group.collection_name,
            &block_group.sample_name,
            &block_group.name,
            &ancestor_samples,
            history_ref,
        )
        .unwrap_or_default();
        let mut grouped = HashMap::<String, Vec<BlockGroup>>::new();
        for ancestor_block_group in ancestor_block_groups {
            grouped
                .entry(ancestor_block_group.sample_name.clone())
                .or_default()
                .push(ancestor_block_group);
        }
        grouped
    };

    entries.extend(
        AnnotationGroup::query_by_sample(conn, &block_group.sample_name, history_ref)
            .into_iter()
            .map(|group| AnnotationGroupEntry {
                id: format!("{}::{}", block_group.sample_name, group.name),
                name: group.name,
                sample_name: block_group.sample_name.clone(),
                source_block_group_id: block_group.id,
                origin: AnnotationGroupOrigin::CurrentSample,
            }),
    );

    for ancestor_sample in ancestor_samples {
        let origin = if parent_sample_name.as_deref() == Some(ancestor_sample.as_str()) {
            AnnotationGroupOrigin::ParentSample
        } else {
            AnnotationGroupOrigin::AncestorSample
        };
        let groups = AnnotationGroup::query_by_sample(conn, &ancestor_sample, history_ref);
        for ancestor_block_group in ancestor_block_groups_by_sample
            .get(&ancestor_sample)
            .into_iter()
            .flatten()
        {
            entries.extend(groups.iter().cloned().map(|group| AnnotationGroupEntry {
                id: format!("{}::{}", ancestor_block_group.sample_name, group.name),
                name: group.name,
                sample_name: ancestor_block_group.sample_name.clone(),
                source_block_group_id: ancestor_block_group.id,
                origin,
            }));
        }
    }

    entries.sort_by(|left, right| {
        origin_rank(left.origin)
            .cmp(&origin_rank(right.origin))
            .then(
                sample_order
                    .get(&left.sample_name)
                    .copied()
                    .unwrap_or(usize::MAX)
                    .cmp(
                        &sample_order
                            .get(&right.sample_name)
                            .copied()
                            .unwrap_or(usize::MAX),
                    ),
            )
            .then(left.name.cmp(&right.name))
    });
    entries.dedup_by(|left, right| left.id == right.id);
    entries
}

/// Distinct annotation-group names visible from a block group, in the order
/// produced by [`load_annotation_group_entries`]. Shared discovery used by the
/// Python and R auto-load paths so the logic lives in one place.
pub fn annotation_group_names(
    conn: &GraphConnection,
    block_group: &BlockGroup,
    history_ref: Option<&str>,
) -> Vec<String> {
    let mut seen = HashSet::new();
    load_annotation_group_entries(conn, block_group, history_ref)
        .into_iter()
        .filter(|entry| seen.insert(entry.name.clone()))
        .map(|entry| entry.name)
        .collect()
}

/// One side of a comparison: the block group whose annotation groups, inherited ones
/// included, a diff page shows, and the revision the side is read at.
#[derive(Clone, Debug)]
pub struct DiffAnnotationSource {
    pub block_group: BlockGroup,
    pub history_ref: Option<String>,
}

/// The annotation groups of every side of a comparison, each with the revision its
/// annotations are read at. Annotations are stored on nodes, so a group projects onto the
/// diff graph's nodes whichever side drew them, the other side's own nodes included.
#[derive(Clone, Debug, Default)]
pub struct DiffAnnotationGroups {
    pub entries: Vec<AnnotationGroupEntry>,
    /// The revision to read each entry's annotations at, by entry id.
    pub history_refs: HashMap<String, Option<String>>,
}

impl DiffAnnotationGroups {
    /// Load the groups of `sources` in order. A group both sides list is read at the first
    /// side's revision, so callers put the side the diff is drawn for first.
    pub fn load(conn: &GraphConnection, sources: &[DiffAnnotationSource]) -> Self {
        let mut groups = Self::default();
        for source in sources {
            let entries = load_annotation_group_entries(
                conn,
                &source.block_group,
                source.history_ref.as_deref(),
            );
            for entry in entries {
                if groups.history_refs.contains_key(&entry.id) {
                    continue;
                }
                groups
                    .history_refs
                    .insert(entry.id.clone(), source.history_ref.clone());
                groups.entries.push(entry);
            }
        }
        groups
    }
}

fn origin_rank(origin: AnnotationGroupOrigin) -> usize {
    match origin {
        AnnotationGroupOrigin::CurrentSample => 0,
        AnnotationGroupOrigin::ParentSample => 1,
        AnnotationGroupOrigin::AncestorSample => 2,
    }
}

#[cfg(test)]
mod tests {
    use gen_models::{
        annotations::AnnotationGroupSample,
        block_group::{BlockGroup, NewBlockGroup},
        collection::Collection,
        sample::Sample,
        sample_lineage::SampleLineage,
    };

    use super::*;
    use crate::test_helpers::setup_gen;

    #[test]
    fn test_loads_current_parent_and_ancestor_annotation_groups() {
        let context = setup_gen();
        let conn = context.graph().conn();
        let _ = Collection::create(conn, "/test");

        for sample in ["grand", "parent", "child"] {
            let _ = Sample::get_or_create(
                conn,
                gen_models::sample::NewSample {
                    name: sample,
                    ..Default::default()
                },
            );
        }
        SampleLineage::create(conn, "grand", "parent").unwrap();
        SampleLineage::create(conn, "parent", "child").unwrap();

        let grand = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "/test",
                sample_name: "grand",
                name: "region",
                ..Default::default()
            },
        )
        .unwrap();
        let parent = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "/test",
                sample_name: "parent",
                name: "region",
                parent_block_group_id: Some(&grand.id),
                ..Default::default()
            },
        )
        .unwrap();
        let child = BlockGroup::create(
            conn,
            NewBlockGroup {
                collection_name: "/test",
                sample_name: "child",
                name: "region",
                parent_block_group_id: Some(&parent.id),
                ..Default::default()
            },
        )
        .unwrap();

        AnnotationGroupSample::create(conn, "child-group", "child").unwrap();
        AnnotationGroupSample::create(conn, "parent-group", "parent").unwrap();
        AnnotationGroupSample::create(conn, "grand-group", "grand").unwrap();

        let child = BlockGroup::get_by_id(conn, &child.id, None).unwrap();
        let entries = load_annotation_group_entries(conn, &child, None);

        assert_eq!(
            entries
                .iter()
                .map(|entry| (&entry.name, &entry.sample_name, entry.origin))
                .collect::<Vec<_>>(),
            vec![
                (
                    &"child-group".to_string(),
                    &"child".to_string(),
                    AnnotationGroupOrigin::CurrentSample,
                ),
                (
                    &"parent-group".to_string(),
                    &"parent".to_string(),
                    AnnotationGroupOrigin::ParentSample,
                ),
                (
                    &"grand-group".to_string(),
                    &"grand".to_string(),
                    AnnotationGroupOrigin::AncestorSample,
                ),
            ]
        );
    }
}
