//! Project routes through junctions into direct connections between displayed nodes.

use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    sync::Arc,
};

use gen_core::{
    HashId, INDETERMINATE_CHROMOSOME_INDEX, NO_CHROMOSOME_INDEX,
    PRESERVE_EDIT_SITE_CHROMOSOME_INDEX, Strand, calculate_hash,
};
use gen_graph::{GenGraph, GraphEdge, GraphNode};
use petgraph::{Direction, algo::kosaraju_scc, graphmap::DiGraphMap};

use super::multigraph::{DiMultiGraphMap, EdgeKey};

// Classify records at their original source before contraction combines independent edit legs.
// Match BlockGroup::prune_graph: every projection of the newest origin per chromosome survives.
struct EdgePruning {
    newest_by_chromosome: HashMap<i64, (i64, HashId)>,
}

impl EdgePruning {
    fn new(graph: &GenGraph, source: GraphNode) -> Self {
        let mut newest_by_chromosome: HashMap<i64, (i64, HashId)> = HashMap::new();
        for (_, _, graph_edges) in graph.edges(source) {
            for graph_edge in graph_edges {
                if graph_edge.chromosome_index == NO_CHROMOSOME_INDEX
                    || graph_edge.chromosome_index == INDETERMINATE_CHROMOSOME_INDEX
                    || graph_edge.chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX
                {
                    continue;
                }
                match newest_by_chromosome.entry(graph_edge.chromosome_index) {
                    Entry::Vacant(entry) => {
                        entry.insert((graph_edge.created_on, graph_edge.edge_id));
                    }
                    Entry::Occupied(mut entry) => {
                        if graph_edge.created_on > entry.get().0 {
                            entry.insert((graph_edge.created_on, graph_edge.edge_id));
                        }
                    }
                }
            }
        }
        Self {
            newest_by_chromosome,
        }
    }

    fn retains(&self, graph_edge: &GraphEdge) -> bool {
        let chromosome_index = graph_edge.chromosome_index;
        if chromosome_index == NO_CHROMOSOME_INDEX
            || chromosome_index == INDETERMINATE_CHROMOSOME_INDEX
        {
            return true;
        }
        if chromosome_index == PRESERVE_EDIT_SITE_CHROMOSOME_INDEX {
            return false;
        }
        self.newest_by_chromosome
            .get(&chromosome_index)
            .is_some_and(|&(_, edge_id)| edge_id == graph_edge.edge_id)
    }
}

/// One route between displayed nodes.
/// A route through junctions retains the original edge records in traversal order, so a
/// single projected edge can carry multiple original edge IDs.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ProjectedEdge {
    legs: Arc<[GraphEdge]>,
    junctions: Arc<[GraphNode]>,
    key: HashId,
}

impl ProjectedEdge {
    fn new(legs: Arc<[GraphEdge]>, junctions: Arc<[GraphNode]>) -> Self {
        // Layout retains edge IDs across lazy refreshes, so identify the route by its contents.
        let identity = serde_json::to_string(&(&*legs, &*junctions))
            .expect("should serialize the route's records and junctions");
        let key = HashId(calculate_hash(&identity));
        Self {
            legs,
            junctions,
            key,
        }
    }

    fn single(record: Option<&GraphEdge>) -> Self {
        Self::new(record.into_iter().copied().collect(), Arc::from([]))
    }

    pub(crate) fn fingerprint(&self) -> HashId {
        self.key
    }

    pub fn legs(&self) -> &[GraphEdge] {
        &self.legs
    }

    /// The source strand of the first leg and the target strand of the last leg.
    pub fn strands(&self) -> (Strand, Strand) {
        (
            self.legs
                .first()
                .map_or(Strand::Forward, |edge| edge.source_strand),
            self.legs
                .last()
                .map_or(Strand::Forward, |edge| edge.target_strand),
        )
    }
}

/// A directed multigraph with one edge per projected route.
/// Parallel edges let routes between the same nodes attach on different strands.
pub type ProjectedGraph = DiMultiGraphMap<GraphNode, ProjectedEdge, ProjectedEdgeKey>;

#[derive(Clone, Debug)]
pub struct ProjectedEdgeKey;

impl EdgeKey<ProjectedEdge> for ProjectedEdgeKey {
    type Key = HashId;

    fn key(weight: &ProjectedEdge) -> Self::Key {
        weight.fingerprint()
    }
}

pub trait DisplayEdge {
    fn strands(&self) -> (Strand, Strand);

    fn has_original_id(&self, ids: &HashSet<HashId>) -> bool;
}

impl DisplayEdge for ProjectedEdge {
    fn strands(&self) -> (Strand, Strand) {
        self.strands()
    }

    fn has_original_id(&self, ids: &HashSet<HashId>) -> bool {
        self.legs().iter().any(|leg| ids.contains(&leg.edge_id))
    }
}

impl DisplayEdge for GraphEdge {
    fn strands(&self) -> (Strand, Strand) {
        (self.source_strand, self.target_strand)
    }

    fn has_original_id(&self, ids: &HashSet<HashId>) -> bool {
        ids.contains(&self.edge_id)
    }
}

pub(crate) fn project_seed(graph: &GenGraph) -> ProjectedGraph {
    let mut seed = ProjectedGraph::default();
    for node in graph.nodes() {
        seed.add_node(node);
    }
    for (source, target, records) in graph.all_edges() {
        let routes = if records.is_empty() {
            vec![ProjectedEdge::single(None)]
        } else {
            records
                .iter()
                .map(|record| ProjectedEdge::single(Some(record)))
                .collect()
        };
        seed.add_edge(source, target, routes);
    }
    seed
}

pub(crate) struct DisplayProjection {
    pub(crate) graph: ProjectedGraph,
    pub(crate) surviving_routes: GenGraph,
}

#[derive(Clone)]
struct Route {
    edge: ProjectedEdge,
    survives: bool,
}

impl Route {
    fn through(&self, junction: GraphNode, outgoing: &Self, inherit: Survival) -> Option<Self> {
        if !self.edge.legs.is_empty()
            && !outgoing.edge.legs.is_empty()
            && !Strand::is_compatible(self.edge.strands().1, outgoing.edge.strands().0)
        {
            return None;
        }
        let legs = self
            .edge
            .legs
            .iter()
            .chain(outgoing.edge.legs.iter())
            .copied()
            .collect();
        let junctions = self
            .edge
            .junctions
            .iter()
            .copied()
            .chain(core::iter::once(junction))
            .chain(outgoing.edge.junctions.iter().copied())
            .collect();
        let survives = match inherit {
            Survival::Entrance => self.survives,
            Survival::Exit => outgoing.survives,
            Survival::Both => self.survives && outgoing.survives,
        };
        Some(Self {
            edge: ProjectedEdge::new(legs, junctions),
            survives,
        })
    }
}

#[derive(Clone, Copy)]
enum Survival {
    Entrance,
    Exit,
    Both,
}

fn is_junction(node: &GraphNode) -> bool {
    !gen_core::is_terminal(node.node_id) && node.sequence_start == node.sequence_end
}

/// Project Cartesian endpoint pairs and retain their original pruning dependencies.
pub(crate) fn project_junctions(graph: &GenGraph) -> DisplayProjection {
    let component_by_node: HashMap<_, _> = kosaraju_scc(graph)
        .into_iter()
        .enumerate()
        .flat_map(|(component, nodes)| nodes.into_iter().map(move |node| (node, component)))
        .collect();
    let mut connections = DiGraphMap::<GraphNode, Vec<Route>>::new();
    for node in graph.nodes() {
        connections.add_node(node);
        let pruning = EdgePruning::new(graph, node);
        for (_, target, records) in graph.edges(node) {
            let routes = if records.is_empty() {
                vec![Route {
                    edge: ProjectedEdge::single(None),
                    survives: true,
                }]
            } else {
                records
                    .iter()
                    .map(|record| Route {
                        edge: ProjectedEdge::single(Some(record)),
                        survives: pruning.retains(record),
                    })
                    .collect()
            };
            connections.add_edge(node, target, routes);
        }
    }

    for junction in graph.nodes().filter(is_junction) {
        let incoming: Vec<_> = connections
            .neighbors_directed(junction, Direction::Incoming)
            .filter(|source| *source != junction)
            .map(|source| (source, connections[(source, junction)].clone()))
            .collect();
        let outgoing: Vec<_> = connections
            .neighbors_directed(junction, Direction::Outgoing)
            .filter(|target| *target != junction)
            .map(|target| (target, connections[(junction, target)].clone()))
            .collect();

        for (source, entrance) in &incoming {
            for (target, exit) in &outgoing {
                if source == target {
                    continue;
                }
                let enters_by_continuation = source.node_id == junction.node_id
                    && source.sequence_end == junction.sequence_start;
                let exits_by_continuation = target.node_id == junction.node_id
                    && target.sequence_start == junction.sequence_end;
                let returns_to_insertion =
                    component_by_node.get(source) == component_by_node.get(&junction);
                // Reference continuations carry no extra edit choice when entering an edit
                // or exiting an insertion cycle, but still contribute to the route's provenance.
                let inherit = if enters_by_continuation && !exits_by_continuation {
                    Survival::Exit
                } else if !enters_by_continuation && exits_by_continuation && returns_to_insertion {
                    Survival::Entrance
                } else {
                    Survival::Both
                };
                for route in entrance.iter().flat_map(|entering| {
                    exit.iter()
                        .filter_map(move |leaving| entering.through(junction, leaving, inherit))
                }) {
                    if let Some(existing) = connections.edge_weight_mut(*source, *target) {
                        if let Some(same_route) =
                            existing.iter_mut().find(|item| item.edge == route.edge)
                        {
                            same_route.survives |= route.survives;
                        } else {
                            existing.push(route);
                        }
                    } else {
                        connections.add_edge(*source, *target, vec![route]);
                    }
                }
            }
        }
        connections.remove_node(junction);
    }

    // Preserve input order so contraction does not change layout tie-breaking.
    let retained_nodes: Vec<_> = graph.nodes().filter(|node| !is_junction(node)).collect();
    let node_order: HashMap<_, _> = retained_nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (*node, index))
        .collect();
    let mut projection = DisplayProjection {
        graph: ProjectedGraph::default(),
        surviving_routes: GenGraph::new(),
    };
    for node in &retained_nodes {
        projection.graph.add_node(*node);
        projection.surviving_routes.add_node(*node);
    }
    for source in retained_nodes {
        let mut targets: Vec<_> = connections
            .neighbors_directed(source, Direction::Outgoing)
            .collect();
        targets.sort_unstable_by_key(|target| node_order[target]);
        for target in targets {
            let connection = &connections[(source, target)];
            projection.graph.add_edge(
                source,
                target,
                connection.iter().map(|route| route.edge.clone()).collect(),
            );
            if connection.iter().any(|route| route.survives) {
                projection
                    .surviving_routes
                    .add_edge(source, target, Vec::new());
            }
        }
    }
    projection
}

#[cfg(test)]
mod tests {
    use gen_core::{
        HashId, NO_CHROMOSOME_INDEX, PATH_START_NODE_ID, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX,
        Strand, Workspace,
    };
    use gen_graph::{GenGraph, GraphEdge, GraphNode};
    use gen_models::{
        block_group::BlockGroup,
        block_group_edge::{BlockGroupEdge, BlockGroupEdgeData},
        db::get_connection,
        edge::Edge,
    };

    use super::project_junctions;
    use crate::views::lazy_graph_source::tests::setup_labelled_chain_block_group;

    fn node(label: &str, start: i64, end: i64) -> GraphNode {
        GraphNode {
            node_id: HashId::convert_str(label),
            sequence_start: start,
            sequence_end: end,
        }
    }

    fn edge(label: &str, chromosome_index: i64, created_on: i64) -> GraphEdge {
        GraphEdge {
            edge_id: HashId::convert_str(label),
            source_strand: Strand::Forward,
            target_strand: Strand::Forward,
            chromosome_index,
            phased: 1,
            created_on,
        }
    }

    fn insertion_graph(reference_chromosome_index: i64) -> GenGraph {
        let mut graph = GenGraph::new();
        let upstream = node("reference", 0, 2);
        let junction = node("reference", 2, 2);
        let downstream = node("reference", 2, 4);
        let inserted = node("inserted", 0, 3);
        let marker = vec![edge("marker", reference_chromosome_index, 2)];
        let start = GraphNode {
            node_id: PATH_START_NODE_ID,
            sequence_start: 0,
            sequence_end: 0,
        };
        graph.add_edge(start, upstream, vec![edge("start", NO_CHROMOSOME_INDEX, 0)]);
        graph.add_edge(upstream, junction, marker.clone());
        graph.add_edge(junction, downstream, marker);
        graph.add_edge(junction, inserted, vec![edge("enter-insertion", 1, 2)]);
        graph.add_edge(inserted, junction, vec![edge("leave-insertion", 1, 2)]);
        graph
    }

    #[test]
    fn test_synthetic_block_group_preserves_projected_route_legs() {
        let temporary = tempfile::tempdir().unwrap();
        let db_path = temporary.path().join("graph.db");
        let (block_group_id, chain_edge_ids) =
            setup_labelled_chain_block_group(&db_path, &["x", "y", "z"]);
        let connection = get_connection(&db_path).unwrap();
        let [source, junction, target] = [node("x", 0, 5), node("y", 0, 0), node("z", 0, 5)];
        let parallel = Edge::create(
            &connection,
            source.node_id,
            5,
            Strand::Reverse,
            junction.node_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        let exit = Edge::create(
            &connection,
            junction.node_id,
            0,
            Strand::Forward,
            target.node_id,
            0,
            Strand::Forward,
        )
        .unwrap();
        BlockGroupEdge::bulk_create(
            &connection,
            &[&parallel, &exit].map(|edge| BlockGroupEdgeData {
                block_group_id,
                edge_id: edge.id,
                chromosome_index: 1,
                phased: 0,
            }),
        );
        let raw = BlockGroup::get_graph(
            &connection,
            &Workspace::new(temporary.path()),
            &block_group_id,
            None,
        )
        .unwrap();
        assert_eq!(raw[(source, junction)].len(), 2);
        let projection = project_junctions(&raw);
        let mut routes = projection.graph[(source, target)]
            .iter()
            .map(|route| {
                let ids = route
                    .legs()
                    .iter()
                    .map(|leg| leg.edge_id)
                    .collect::<Vec<_>>();
                (route.strands(), ids)
            })
            .collect::<Vec<_>>();
        routes.sort_unstable();
        assert_eq!(
            routes,
            vec![
                (
                    (Strand::Forward, Strand::Forward),
                    vec![chain_edge_ids[1], exit.id]
                ),
                (
                    (Strand::Reverse, Strand::Forward),
                    vec![parallel.id, exit.id]
                ),
            ],
        );
    }

    #[test]
    fn test_insertion_entrance_and_return_inherit_the_edit_chromosome() {
        for reference_chromosome_index in [0, PRESERVE_EDIT_SITE_CHROMOSOME_INDEX] {
            let graph = insertion_graph(reference_chromosome_index);
            let projection = project_junctions(&graph);
            let upstream = node("reference", 0, 2);
            let inserted = node("inserted", 0, 3);
            let downstream = node("reference", 2, 4);
            assert_eq!(
                projection.graph[(upstream, inserted)][0].legs(),
                &[
                    edge("marker", reference_chromosome_index, 2),
                    edge("enter-insertion", 1, 2)
                ],
                "keep the reference leg even when survival depends only on the edit"
            );
            assert_eq!(
                projection.graph[(inserted, downstream)][0].legs(),
                &[
                    edge("leave-insertion", 1, 2),
                    edge("marker", reference_chromosome_index, 2)
                ],
                "keep both legs of the insertion return in traversal order"
            );
            assert!(
                projection
                    .surviving_routes
                    .contains_edge(upstream, inserted)
            );
            assert!(
                projection
                    .surviving_routes
                    .contains_edge(inserted, downstream)
            );
            assert_eq!(
                projection
                    .surviving_routes
                    .contains_edge(upstream, downstream),
                reference_chromosome_index == 0,
                "only an ordinary reference-copy marker should keep the unedited route lit"
            );
            assert!(graph.contains_node(node("reference", 2, 2)));
            assert!(!projection.graph.contains_node(node("reference", 2, 2)));
        }
    }

    #[test]
    fn test_contracted_connection_takes_each_strand_from_the_leg_at_that_end() {
        let source = node("source", 0, 2);
        let junction = node("junction", 1, 1);
        let target = node("target", 0, 2);
        let stranded = |label: &str, source_strand, target_strand| GraphEdge {
            source_strand,
            target_strand,
            ..edge(label, NO_CHROMOSOME_INDEX, 0)
        };
        let mut graph = GenGraph::new();
        graph.add_edge(
            source,
            junction,
            vec![stranded("entrance", Strand::Reverse, Strand::Forward)],
        );
        graph.add_edge(
            junction,
            target,
            vec![stranded("exit", Strand::Forward, Strand::Reverse)],
        );

        let projection = project_junctions(&graph);

        let strands = projection.graph[(source, target)]
            .iter()
            .map(super::ProjectedEdge::strands)
            .collect::<Vec<_>>();
        assert_eq!(
            strands,
            vec![(Strand::Reverse, Strand::Reverse)],
            "the connection should read the source as it enters and the target as it leaves"
        );
    }

    #[test]
    fn test_projection_preserves_orientation_and_order_across_two_junctions() {
        let source = node("source", 0, 2);
        let first = node("first", 1, 1);
        let second = node("second", 1, 1);
        let target = node("target", 0, 2);
        let forward = edge("forward", NO_CHROMOSOME_INDEX, 0);
        let reverse = GraphEdge {
            source_strand: Strand::Reverse,
            target_strand: Strand::Reverse,
            ..edge("reverse", NO_CHROMOSOME_INDEX, 0)
        };
        let middle = edge("middle", NO_CHROMOSOME_INDEX, 0);
        let exit = edge("exit", NO_CHROMOSOME_INDEX, 0);
        let mut graph = GenGraph::new();
        graph.add_edge(source, first, vec![forward, reverse]);
        graph.add_edge(first, second, vec![middle]);
        graph.add_edge(second, target, vec![exit]);
        let projection = project_junctions(&graph);
        let routes = &projection.graph[(source, target)];
        assert_eq!(routes.len(), 1, "only matching junction strands can join");
        assert_eq!(routes[0].legs(), &[forward, middle, exit]);
    }

    #[test]
    fn test_identical_leg_records_through_parallel_junctions_have_distinct_keys() {
        let source = node("source", 0, 2);
        let target = node("target", 0, 2);
        let entrance = edge("entrance", NO_CHROMOSOME_INDEX, 0);
        let exit = edge("exit", NO_CHROMOSOME_INDEX, 0);
        let mut graph = GenGraph::new();
        for junction in [node("first", 1, 1), node("second", 1, 1)] {
            graph.add_edge(source, junction, vec![entrance]);
            graph.add_edge(junction, target, vec![exit]);
        }

        let projection = project_junctions(&graph);
        let routes = &projection.graph[(source, target)];
        assert_eq!(routes.len(), 2);
        assert!(routes.iter().all(|route| route.legs() == [entrance, exit]));
        assert_ne!(routes[0].key, routes[1].key);
        assert_eq!(routes, &project_junctions(&graph).graph[(source, target)]);
    }

    #[test]
    fn test_insertion_return_retains_all_chromosome_records() {
        let mut graph = insertion_graph(PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);
        let junction = node("reference", 2, 2);
        let inserted = node("inserted", 0, 3);
        graph
            .edge_weight_mut(inserted, junction)
            .unwrap()
            .push(edge("leave-insertion", 0, 2));
        let projection = project_junctions(&graph);
        assert_eq!(
            projection.graph[(inserted, node("reference", 2, 4))]
                .iter()
                .map(|route| route.legs()[0])
                .collect::<Vec<_>>(),
            graph[(inserted, junction)],
            "each original return record should have its own route"
        );
    }

    #[test]
    fn test_acyclic_edit_does_not_restore_a_replaced_reference_continuation() {
        let mut graph = insertion_graph(PRESERVE_EDIT_SITE_CHROMOSOME_INDEX);
        graph.remove_edge(node("reference", 2, 2), node("inserted", 0, 3));
        let projection = project_junctions(&graph);
        assert!(
            projection
                .graph
                .contains_edge(node("inserted", 0, 3), node("reference", 2, 4))
        );
        assert!(
            !projection
                .surviving_routes
                .contains_edge(node("inserted", 0, 3), node("reference", 2, 4)),
            "a marker-only exit should still block an acyclic route into a replaced base"
        );
    }

    #[test]
    fn test_downstream_timestamp_cannot_revive_a_superseded_entrance() {
        let source = node("source", 0, 2);
        let junction = node("junction", 1, 1);
        let downstream = node("downstream", 0, 2);
        let replacement = node("replacement", 0, 2);
        let mut graph = GenGraph::new();
        graph.add_edge(source, junction, vec![edge("old-entrance", 0, 1)]);
        graph.add_edge(source, replacement, vec![edge("new-entrance", 0, 2)]);
        graph.add_edge(junction, downstream, vec![edge("later-exit", 0, 100)]);
        let projection = project_junctions(&graph);
        assert!(projection.graph.contains_edge(source, downstream));
        assert!(
            !projection
                .surviving_routes
                .contains_edge(source, downstream)
        );
        assert!(
            projection
                .surviving_routes
                .contains_edge(source, replacement)
        );
    }

    #[test]
    fn test_superseded_exit_stays_dim_after_sources_are_collapsed() {
        let source = node("source", 0, 2);
        let junction = node("junction", 1, 1);
        let retired = node("retired", 0, 2);
        let current = node("current", 0, 2);
        let mut graph = GenGraph::new();
        graph.add_edge(source, junction, vec![edge("entrance", 0, 1)]);
        graph.add_edge(junction, retired, vec![edge("old-exit", 0, 2)]);
        graph.add_edge(junction, current, vec![edge("new-exit", 0, 3)]);
        let projection = project_junctions(&graph);
        assert!(projection.graph.contains_edge(source, retired));
        assert!(!projection.surviving_routes.contains_edge(source, retired));
        assert!(projection.surviving_routes.contains_edge(source, current));
    }

    #[test]
    fn test_shared_connection_survives_when_one_chromosome_remains_current() {
        let source = node("source", 0, 2);
        let reference = node("reference", 0, 2);
        let variant = node("variant", 0, 2);
        let mut graph = GenGraph::new();
        graph.add_edge(
            source,
            reference,
            vec![edge("old-0", 0, 1), edge("reference-1", 1, 1)],
        );
        graph.add_edge(source, variant, vec![edge("new-0", 0, 2)]);
        let projection = project_junctions(&graph);
        assert!(projection.surviving_routes.contains_edge(source, reference));
        assert!(projection.surviving_routes.contains_edge(source, variant));
    }
}
