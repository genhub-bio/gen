//! Brandes–Köpf cross-coordinate assignment for assembled windows.

use std::collections::{BTreeMap, HashMap, HashSet};

use petgraph::{
    Undirected,
    graph::NodeIndex,
    stable_graph::StableGraph,
    unionfind::UnionFind,
    visit::{EdgeRef, IntoEdgeReferences},
};

use crate::{
    compaction::{Constraint, compact_axis_with_centering},
    layout::{LayoutEdge, LayoutNode, NodeRole},
    layout_compaction::base_step,
};

/// Make the aligned node the lowest data node of its layer, so the other data nodes all lie above
/// the aligned path. [`align_layers`] pins the path to one row without reordering, so a path that
/// changes position between layers would push their other nodes to alternating sides of it. The
/// other nodes keep their relative order; the edge crossings this adds are accepted.
///
/// Routing nodes that layering put below every data node stay below the path. The edge that closes
/// a cycle usually runs there, and moving the path below it would weave it between the path and the other nodes.
///
/// The exception is an edge that only skips the aligned node (see [`is_bypass_of`]), which trades
/// places with it to run above the path like any other variation.
///
/// Run it on the ordinal y values from assembly, before bends are seated: seating puts a bend
/// beside its node, and moving the node afterwards would separate them.
pub fn move_aligned_nodes_below_data(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    aligned_nodes: &HashSet<NodeIndex>,
) {
    if aligned_nodes.is_empty() {
        return;
    }
    for mut layer in ordered_layers(graph) {
        let Some(lowest_data) = layer
            .iter()
            .position(|&node_index| !matches!(graph[node_index].role, NodeRole::Routing))
        else {
            continue;
        };
        let aligned = aligned_layer_nodes(graph, &layer, aligned_nodes);
        layer[lowest_data..].sort_by_key(|node_index| !aligned.contains(node_index));
        if lowest_data > 0 && is_bypass_of(graph, layer[lowest_data - 1], layer[lowest_data]) {
            layer.swap(lowest_data - 1, lowest_data);
        }
        for (position, node_index) in layer.into_iter().enumerate() {
            graph[node_index].pos.y = position as i64;
        }
    }
}

/// Whether `routing` carries the edge `S -> T` past `node` in the bubble `S -> node -> T`, with no
/// other branch between `S` and `T`. The two then have the same neighbors, so trading places while
/// they are adjacent in their layer changes no edge crossing. An edge `T -> S` closes a cycle
/// around `node` instead of skipping it, and does not count.
fn is_bypass_of(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    routing: NodeIndex<u32>,
    node: NodeIndex<u32>,
) -> bool {
    if !matches!(graph[routing].role, NodeRole::Routing)
        || !matches!(graph[node].role, NodeRole::Data(_))
    {
        return false;
    }
    let mut ends: Vec<_> = graph.neighbors(node).collect();
    ends.sort_by_key(|&end| graph[end].pos.x);
    let [source, target] = ends[..] else {
        return false;
    };
    let column = graph[node].pos.x;
    let branches = |end: NodeIndex<u32>| -> HashSet<NodeIndex<u32>> {
        graph
            .neighbors(end)
            .filter(|&other| graph[other].pos.x == column)
            .collect()
    };
    let bubble = HashSet::from([routing, node]);
    graph[source].pos.x < column
        && column < graph[target].pos.x
        && branches(source) == bubble
        && branches(target) == bubble
        && graph
            .edges(routing)
            .flat_map(|edge| edge.weight().bundle.iter())
            .all(|entry| graph[source].role == NodeRole::Data(entry.source))
}

/// The nodes of every layer from low to high y, layers from left to right.
fn ordered_layers(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
) -> Vec<Vec<NodeIndex<u32>>> {
    let mut layers: BTreeMap<i64, Vec<NodeIndex<u32>>> = BTreeMap::new();
    for node_index in graph.node_indices() {
        layers
            .entry(graph[node_index].pos.x)
            .or_default()
            .push(node_index);
    }
    let mut layers: Vec<_> = layers.into_values().collect();
    for layer in &mut layers {
        layer.sort_by_key(|&node_index| graph[node_index].pos.y);
    }
    layers
}

/// The nodes that carry the aligned path through `layer`: its aligned data nodes or, in a layer
/// without any, the routing nodes of edges that touch an aligned node.
fn aligned_layer_nodes(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    layer: &[NodeIndex<u32>],
    aligned_nodes: &HashSet<NodeIndex>,
) -> Vec<NodeIndex<u32>> {
    let data: Vec<_> = layer
        .iter()
        .copied()
        .filter(|&node_index| is_aligned_data(graph, node_index, aligned_nodes))
        .collect();
    if !data.is_empty() {
        return data;
    }
    layer
        .iter()
        .copied()
        .filter(|&node_index| {
            matches!(graph[node_index].role, NodeRole::Routing)
                && graph
                    .edges(node_index)
                    .flat_map(|edge| edge.weight().bundle.iter())
                    .any(|entry| {
                        aligned_nodes.contains(&entry.source)
                            || aligned_nodes.contains(&entry.target)
                    })
        })
        .collect()
}

/// Whether a data node lies on the aligned path. Copies of a window terminus share the domain
/// index of the node they replaced, so only the copy joined to an aligned neighbor counts;
/// otherwise every copy would claim the path row and the layer could not be anchored.
pub(crate) fn is_aligned_data(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    node_index: NodeIndex<u32>,
    aligned_nodes: &HashSet<NodeIndex>,
) -> bool {
    let NodeRole::Data(domain_index) = graph[node_index].role else {
        return false;
    };
    if !aligned_nodes.contains(&domain_index) {
        return false;
    }
    !graph[node_index].is_replica
        || graph
            .edges(node_index)
            .flat_map(|edge| edge.weight().bundle.iter())
            .any(|entry| {
                let other = if entry.source == domain_index {
                    entry.target
                } else {
                    entry.source
                };
                other != domain_index && aligned_nodes.contains(&other)
            })
}

/// Assign size-aware cross-axis coordinates while preserving Sugiyama's within-layer order.
pub fn assign_cross_coordinates(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    min_gap: i64,
) {
    let min_gap = min_gap.max(1);
    let node_indices: Vec<NodeIndex> = graph.node_indices().collect();
    if node_indices.is_empty() {
        return;
    }
    let dense: HashMap<NodeIndex, usize> = node_indices
        .iter()
        .enumerate()
        .map(|(dense_id, &node_index)| (node_index, dense_id))
        .collect();

    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); node_indices.len()];
    for edge in graph.edge_references() {
        let source = dense[&edge.source()];
        let target = dense[&edge.target()];
        adjacency[source].push(target);
        adjacency[target].push(source);
    }
    let cross_graph = CrossGraph {
        column: node_indices
            .iter()
            .map(|&node_index| graph[node_index].pos.x)
            .collect(),
        order: node_indices
            .iter()
            .map(|&node_index| graph[node_index].pos.y)
            .collect(),
        height: node_indices
            .iter()
            .map(|&node_index| graph[node_index].size.1 as i64)
            .collect(),
        center_offset: node_indices
            .iter()
            .map(|&node_index| {
                let node = &graph[node_index];
                node.vertical_anchor.center_offset(node.size.1)
            })
            .collect(),
        is_dummy: node_indices
            .iter()
            .map(|&node_index| matches!(graph[node_index].role, NodeRole::Routing))
            .collect(),
        adjacency,
        min_gap,
    };

    let coordinates = cross_graph.assign();
    for (dense_id, &node_index) in node_indices.iter().enumerate() {
        graph[node_index].pos.y = coordinates[dense_id];
    }
}

/// Place aligned nodes on one row using the same symmetric separation solver as compaction.
/// Routing chains that Sugiyama left straight are tied together, so pinning data nodes does not
/// introduce an avoidable bend before edge routing. An aligned edge can pin a layer with no
/// aligned data node; ambiguous layers are left without an anchor.
pub fn align_layers(
    graph: &mut StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    aligned_nodes: &HashSet<NodeIndex>,
) {
    if aligned_nodes.is_empty() {
        return;
    }
    let mut constraints = Vec::new();
    let mut anchors = Vec::new();
    for layer in ordered_layers(graph) {
        for pair in layer.windows(2) {
            constraints.push(Constraint {
                from: pair[0].index(),
                to: pair[1].index(),
                gap: graph[pair[0]].vertical_separation(&graph[pair[1]]) + 1,
            });
        }
        if let [only] = aligned_layer_nodes(graph, &layer, aligned_nodes).as_slice() {
            anchors.push(*only);
        }
    }
    if anchors.is_empty() {
        return;
    }
    let mut aligned_routing = Vec::new();
    for edge in graph.edge_references() {
        let source = edge.source();
        let target = edge.target();
        if graph[source].pos.y == graph[target].pos.y
            && ((matches!(graph[source].role, NodeRole::Routing)
                && matches!(graph[target].role, NodeRole::Routing))
                || is_terminus_attachment(graph, source, target))
        {
            aligned_routing.push((source, target));
        }
    }
    let placement = solve_aligned_layers(graph, &constraints, &anchors, &aligned_routing)
        .or_else(|| solve_aligned_layers(graph, &constraints, &anchors, &[]));
    let Some(placement) = placement else {
        log::warn!("aligned cross-coordinate constraints are infeasible");
        return;
    };
    for node_index in graph.node_indices().collect::<Vec<_>>() {
        graph[node_index].pos.y = placement[&node_index];
    }
}

/// Whether an edge joins a copy of a window terminus to the only node on its side of the
/// neighbor, such as a source copy and a neighbor with no other node to its left. Nothing else
/// pulls such a neighbor sideways, so the copy is drawn level with it; the layer-wise solve
/// would otherwise leave the copy anywhere between its lowest and highest valid row.
fn is_terminus_attachment(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    first: NodeIndex<u32>,
    second: NodeIndex<u32>,
) -> bool {
    let (replica, neighbor) = if graph[first].is_replica {
        (first, second)
    } else {
        (second, first)
    };
    if !graph[replica].is_replica
        || graph[neighbor].is_replica
        || !matches!(graph[neighbor].role, NodeRole::Data(_))
        || graph.neighbors(replica).count() != 1
    {
        return false;
    }
    let replica_is_left = graph[replica].pos.x < graph[neighbor].pos.x;
    graph
        .neighbors(neighbor)
        .filter(|&other| (graph[other].pos.x < graph[neighbor].pos.x) == replica_is_left)
        .all(|other| other == replica)
}

/// Equality groups are contracted before solving. The generic solver can handle zero-gap cycles,
/// but contraction keeps this frequent pre-routing pass on its acyclic fast path.
fn solve_aligned_layers(
    graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
    separations: &[Constraint],
    anchors: &[NodeIndex<u32>],
    aligned_routing: &[(NodeIndex<u32>, NodeIndex<u32>)],
) -> Option<HashMap<NodeIndex<u32>, i64>> {
    let node_indices: Vec<_> = graph.node_indices().collect();
    let dense: HashMap<_, _> = node_indices
        .iter()
        .enumerate()
        .map(|(index, &node_index)| (node_index, index))
        .collect();
    let mut groups = UnionFind::<usize>::new(node_indices.len());
    for &node_index in &anchors[1..] {
        groups.union(dense[&anchors[0]], dense[&node_index]);
    }
    for &(source, target) in aligned_routing {
        groups.union(dense[&source], dense[&target]);
    }

    let mut group_ids = HashMap::new();
    let group_of: HashMap<_, _> = node_indices
        .iter()
        .map(|&node_index| {
            let root = groups.find(dense[&node_index]);
            let next_id = group_ids.len();
            let group_id = *group_ids.entry(root).or_insert(next_id);
            (node_index, group_id)
        })
        .collect();
    let mut constraints = Vec::with_capacity(separations.len());
    for &constraint in separations {
        let from = group_of[&NodeIndex::new(constraint.from)];
        let to = group_of[&NodeIndex::new(constraint.to)];
        if from == to {
            return None;
        }
        constraints.push(Constraint {
            from,
            to,
            gap: constraint.gap,
        });
    }
    let placement = compact_axis_with_centering(0..group_ids.len(), &constraints).ok()?;
    let origin = placement.centered[&group_of[&anchors[0]]];
    Some(
        group_of
            .into_iter()
            .map(|(node_index, group_id)| (node_index, placement.centered[&group_id] - origin))
            .collect(),
    )
}

/// Dense representation used by the four Brandes–Köpf alignment passes.
///
/// Routing nodes, lateral bend nodes included, are dummy chain segments. Data and wormhole nodes
/// retain ordinary alignment behavior.
struct CrossGraph {
    column: Vec<i64>,
    order: Vec<i64>,
    height: Vec<i64>,
    center_offset: Vec<i64>,
    is_dummy: Vec<bool>,
    adjacency: Vec<Vec<usize>>,
    min_gap: i64,
}

/// The layered view of a [`CrossGraph`]: layers of node ids (ordered), plus reverse lookups.
struct CrossLayered {
    layers: Vec<Vec<usize>>,
    layer_of: Vec<usize>,
    position_of: Vec<usize>,
}

/// A vertical alignment: `root[v]` is the topmost node of `v`'s block, `align[v]` the next node in
/// the block after `v` (cyclic, so `align[last] == root`).
struct CrossAlignment {
    root: Vec<usize>,
    align: Vec<usize>,
}

impl CrossGraph {
    fn len(&self) -> usize {
        self.column.len()
    }

    /// Group nodes into layers by `column` (ascending) with each layer ordered by `(order, id)`,
    /// and index that structure for layer/position/neighbor lookups.
    fn layered(&self) -> CrossLayered {
        let mut columns: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (node_index, &column) in self.column.iter().enumerate() {
            columns.entry(column).or_default().push(node_index);
        }
        let mut layers: Vec<Vec<usize>> = columns.into_values().collect();
        for layer in &mut layers {
            layer.sort_by_key(|&node_index| (self.order[node_index], node_index));
        }
        let mut layer_of = vec![0usize; self.len()];
        let mut position_of = vec![0usize; self.len()];
        for (layer_index, layer) in layers.iter().enumerate() {
            for (position, &node_index) in layer.iter().enumerate() {
                layer_of[node_index] = layer_index;
                position_of[node_index] = position;
            }
        }
        CrossLayered {
            layers,
            layer_of,
            position_of,
        }
    }

    /// Minimum attachment-row distance for consecutive nodes in increasing world Y.
    fn separation(&self, lower: usize, upper: usize) -> i64 {
        // Two routing nodes may touch: their lanes are drawn on adjacent rows.
        let gap = if self.is_dummy[lower] && self.is_dummy[upper] {
            0
        } else {
            self.min_gap
        };
        base_step(self.height[lower], self.height[upper]) + self.center_offset[lower]
            - self.center_offset[upper]
            + gap
    }

    /// Run the four Brandes–Köpf passes and balance them into one coordinate per node.
    fn assign(&self) -> Vec<i64> {
        let layered = self.layered();
        let adjacent = AdjacentNeighbors::new(self, &layered);
        let marked = mark_type1_conflicts(self, &layered, &adjacent);

        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(4);
        for &align_to_previous_layer in &[true, false] {
            for &prefer_low in &[true, false] {
                let alignment = vertical_alignment(
                    self,
                    &layered,
                    &adjacent,
                    &marked,
                    align_to_previous_layer,
                    prefer_low,
                );
                candidates.push(horizontal_compaction(
                    self, &layered, &alignment, prefer_low,
                ));
            }
        }
        balance(self, candidates)
    }
}

/// Per-node adjacent-layer neighbor lists in within-layer order, computed once per solve.
/// `CrossLayered::previous_layer_neighbors`/`next_layer_neighbors` refilter and re-sort the adjacency list on
/// every call, and the passes query the same lists many times over.
struct AdjacentNeighbors {
    previous_layer: Vec<Vec<usize>>,
    next_layer: Vec<Vec<usize>>,
}

impl AdjacentNeighbors {
    fn new(graph: &CrossGraph, layered: &CrossLayered) -> AdjacentNeighbors {
        AdjacentNeighbors {
            previous_layer: (0..graph.len())
                .map(|node_index| layered.previous_layer_neighbors(graph, node_index))
                .collect(),
            next_layer: (0..graph.len())
                .map(|node_index| layered.next_layer_neighbors(graph, node_index))
                .collect(),
        }
    }
}

impl CrossLayered {
    /// Neighbors in the layer immediately to the left (`column - 1`), in within-layer order.
    fn previous_layer_neighbors(&self, graph: &CrossGraph, node_index: usize) -> Vec<usize> {
        match self.layer_of[node_index].checked_sub(1) {
            Some(layer_index) => self.neighbors_in_layer(graph, node_index, layer_index),
            None => Vec::new(),
        }
    }

    /// Neighbors in the layer immediately to the right (`column + 1`), in within-layer order.
    fn next_layer_neighbors(&self, graph: &CrossGraph, node_index: usize) -> Vec<usize> {
        self.neighbors_in_layer(graph, node_index, self.layer_of[node_index] + 1)
    }

    fn neighbors_in_layer(
        &self,
        graph: &CrossGraph,
        node_index: usize,
        layer_index: usize,
    ) -> Vec<usize> {
        let mut neighbors: Vec<usize> = graph.adjacency[node_index]
            .iter()
            .copied()
            .filter(|&neighbor| self.layer_of[neighbor] == layer_index)
            .collect();
        neighbors.sort_by_key(|&neighbor| self.position_of[neighbor]);
        neighbors
    }
}

/// Mark type-1 conflicts: non-inner segments that cross an inner (dummy–dummy) segment. Marked
/// segments are excluded from alignment so long-edge/bypass dummy chains stay straight. Returned as
/// `(upper endpoint, lower endpoint)` pairs, upper meaning the smaller layer.
fn mark_type1_conflicts(
    graph: &CrossGraph,
    layered: &CrossLayered,
    adjacent: &AdjacentNeighbors,
) -> HashSet<(usize, usize)> {
    let mut marked = HashSet::new();
    let layer_count = layered.layers.len();
    if layer_count < 2 {
        return marked;
    }

    let is_inner = |upper: usize, lower: usize| graph.is_dummy[upper] && graph.is_dummy[lower];

    for layer_index in 0..layer_count - 1 {
        let lower_layer = &layered.layers[layer_index + 1];
        let mut boundary_position = 0usize;
        let mut previous_scanned = 0usize;
        for (scan_position, &lower_node) in lower_layer.iter().enumerate() {
            let inner_upper = adjacent.previous_layer[lower_node]
                .iter()
                .copied()
                .find(|&upper| is_inner(upper, lower_node));
            let at_layer_end = scan_position == lower_layer.len() - 1;
            if inner_upper.is_none() && !at_layer_end {
                continue;
            }
            let next_boundary = match inner_upper {
                Some(upper) => layered.position_of[upper],
                None => layered.layers[layer_index].len().saturating_sub(1),
            };
            for &scanned_node in &lower_layer[previous_scanned..=scan_position] {
                for &upper in &adjacent.previous_layer[scanned_node] {
                    let upper_position = layered.position_of[upper];
                    let crosses =
                        upper_position < boundary_position || upper_position > next_boundary;
                    if crosses && !is_inner(upper, scanned_node) {
                        marked.insert((upper, scanned_node));
                    }
                }
            }
            previous_scanned = scan_position + 1;
            boundary_position = next_boundary;
        }
    }
    marked
}

/// Align each node to the median of its unmarked neighbors in the adjacent layer, keeping a
/// layer's alignment edges mutually non-crossing so blocks never cross. `align_to_previous_layer` picks which
/// adjacent layer to align against; `prefer_low` picks the lower-position median on ties (and scans
/// low-to-high), otherwise the higher-position median scanning high-to-low.
///
/// Mirrors `create_vertical_alignments` in `rust-sugiyama-bvh`'s coordinate assignment: one scan
/// per layer, trying the lower-then-upper (or reverse, per `prefer_low`) median candidate for each
/// node with no dummy/data distinction. A candidate is skipped only when its segment is a marked
/// type-1 conflict (see `mark_type1_conflicts`) or already claimed, and a claim is rejected if it
/// would cross an alignment edge already made in this layer.
fn vertical_alignment(
    graph: &CrossGraph,
    layered: &CrossLayered,
    adjacent: &AdjacentNeighbors,
    marked: &HashSet<(usize, usize)>,
    align_to_previous_layer: bool,
    prefer_low: bool,
) -> CrossAlignment {
    let node_count = graph.len();
    let mut root: Vec<usize> = (0..node_count).collect();
    let mut align: Vec<usize> = (0..node_count).collect();
    let mut claimed = vec![false; node_count];

    let layer_order: Vec<usize> = if align_to_previous_layer {
        (0..layered.layers.len()).collect()
    } else {
        (0..layered.layers.len()).rev().collect()
    };

    for layer_index in layer_order {
        let scan: Vec<usize> = if prefer_low {
            layered.layers[layer_index].clone()
        } else {
            layered.layers[layer_index].iter().rev().copied().collect()
        };
        let mut claims: Vec<(i64, i64)> = Vec::new();
        for &node_index in &scan {
            let neighbors = if align_to_previous_layer {
                &adjacent.previous_layer[node_index]
            } else {
                &adjacent.next_layer[node_index]
            };
            if neighbors.is_empty() {
                continue;
            }
            let degree = neighbors.len();
            let median_pair = [(degree - 1) / 2, degree / 2];
            let candidate_order = if prefer_low {
                median_pair
            } else {
                [median_pair[1], median_pair[0]]
            };
            for median_index in candidate_order {
                if align[node_index] != node_index {
                    break;
                }
                let medium = neighbors[median_index];
                let segment = if align_to_previous_layer {
                    (medium, node_index)
                } else {
                    (node_index, medium)
                };
                if marked.contains(&segment) || claimed[medium] {
                    continue;
                }
                let node_position = layered.position_of[node_index] as i64;
                let medium_position = layered.position_of[medium] as i64;
                let crosses = claims.iter().any(|&(claim_node, claim_medium)| {
                    (node_position - claim_node) * (medium_position - claim_medium) < 0
                });
                if crosses {
                    continue;
                }
                align[medium] = node_index;
                root[node_index] = root[medium];
                align[node_index] = root[node_index];
                claims.push((node_position, medium_position));
                claimed[medium] = true;
            }
        }
    }
    CrossAlignment { root, align }
}

/// Place every block root, then every node, so consecutive nodes in a layer keep at least
/// `graph.separation(above, below)` between them. `prefer_low` matches the alignment pass: a
/// low-preferring pass packs blocks toward low coordinates, a high-preferring one toward high
/// coordinates (compacting the mirrored order and negating).
fn horizontal_compaction(
    graph: &CrossGraph,
    layered: &CrossLayered,
    alignment: &CrossAlignment,
    prefer_low: bool,
) -> Vec<f64> {
    let node_count = graph.len();
    let mut sink: Vec<usize> = (0..node_count).collect();
    let mut shift: Vec<f64> = vec![f64::INFINITY; node_count];
    let mut inner_coordinate: Vec<Option<f64>> = vec![None; node_count];

    let predecessor_of = |node_index: usize| -> Option<usize> {
        let position = layered.position_of[node_index];
        let layer = &layered.layers[layered.layer_of[node_index]];
        if prefer_low {
            position.checked_sub(1).map(|earlier| layer[earlier])
        } else {
            layer.get(position + 1).copied()
        }
    };
    let separation_to = |node_index: usize, predecessor: usize| -> f64 {
        let gap = if prefer_low {
            graph.separation(predecessor, node_index)
        } else {
            graph.separation(node_index, predecessor)
        };
        gap as f64
    };

    fn place_block(
        root_node: usize,
        alignment: &CrossAlignment,
        sink: &mut Vec<usize>,
        shift: &mut Vec<f64>,
        inner_coordinate: &mut Vec<Option<f64>>,
        predecessor_of: &dyn Fn(usize) -> Option<usize>,
        separation_to: &dyn Fn(usize, usize) -> f64,
    ) {
        if inner_coordinate[root_node].is_some() {
            return;
        }
        inner_coordinate[root_node] = Some(0.0);
        let mut current = root_node;
        loop {
            if let Some(predecessor) = predecessor_of(current) {
                let predecessor_root = alignment.root[predecessor];
                place_block(
                    predecessor_root,
                    alignment,
                    sink,
                    shift,
                    inner_coordinate,
                    predecessor_of,
                    separation_to,
                );
                if sink[root_node] == root_node {
                    sink[root_node] = sink[predecessor_root];
                }
                let required = inner_coordinate[predecessor_root].unwrap()
                    + separation_to(current, predecessor);
                if sink[root_node] == sink[predecessor_root] {
                    let updated = inner_coordinate[root_node].unwrap().max(required);
                    inner_coordinate[root_node] = Some(updated);
                } else {
                    let candidate_shift = inner_coordinate[root_node].unwrap() - required;
                    shift[sink[predecessor_root]] =
                        shift[sink[predecessor_root]].min(candidate_shift);
                }
            }
            current = alignment.align[current];
            if current == root_node {
                break;
            }
        }
    }

    for node_index in 0..node_count {
        if alignment.root[node_index] == node_index {
            place_block(
                node_index,
                alignment,
                &mut sink,
                &mut shift,
                &mut inner_coordinate,
                &predecessor_of,
                &separation_to,
            );
        }
    }

    let mut coordinates: Vec<f64> = (0..node_count)
        .map(|node_index| {
            let root_node = alignment.root[node_index];
            let mut coordinate = inner_coordinate[root_node].unwrap();
            let sink_shift = shift[sink[root_node]];
            if sink_shift < f64::INFINITY {
                coordinate += sink_shift;
            }
            coordinate
        })
        .collect();

    if !prefer_low {
        for coordinate in &mut coordinates {
            *coordinate = -*coordinate;
        }
    }
    coordinates
}

/// Align the four candidate coordinate sets to a common minimum, take each node's median (average
/// of the two middle values), and shift so the minimum coordinate is 0.
///
/// Every candidate keeps consecutive nodes of a layer a separation apart, so their means do too,
/// but rounding two means a whole row apart can still land them on one row: half-even rounding
/// sends 3.5 and 4.5 both to 4. A pass down each layer after rounding pushes a node that fell
/// short of its separation up to it, so no two nodes of a layer share a row.
///
/// The paper aligns left-directed runs to the narrowest candidate's minimum and right-directed runs
/// to its maximum. When candidate widths differ that pins the two ends of a mirror-image pass pair
/// at different offsets, skewing the medians by half the width difference — enough to break exact
/// row co-registration of the grid fixtures. Aligning every candidate to a common minimum keeps
/// mirror pairs coincident, and the final normalization to `min = 0` makes the reference irrelevant.
fn balance(graph: &CrossGraph, mut candidates: Vec<Vec<f64>>) -> Vec<i64> {
    let node_count = graph.len();
    if node_count == 0 {
        return Vec::new();
    }

    for coordinates in candidates.iter_mut() {
        let minimum = coordinates.iter().cloned().fold(f64::INFINITY, f64::min);
        for coordinate in coordinates.iter_mut() {
            *coordinate -= minimum;
        }
    }

    let mut balanced = vec![0.0f64; node_count];
    for node_index in 0..node_count {
        let values: Vec<f64> = candidates
            .iter()
            .map(|coordinates| coordinates[node_index])
            .collect();
        balanced[node_index] = values.iter().sum::<f64>() / values.len() as f64;
    }

    let minimum = balanced.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut rows: Vec<i64> = balanced
        .iter()
        .map(|&coordinate| round_half_even(coordinate - minimum))
        .collect();
    for layer in graph.layered().layers {
        for pair in layer.windows(2) {
            let (lower, upper) = (pair[0], pair[1]);
            rows[upper] = rows[upper].max(rows[lower] + graph.separation(lower, upper));
        }
    }
    rows
}

/// Round to the nearest integer, ties to even, so a pair of half-integer values symmetric about an
/// integer center stays symmetric after rounding (unlike round-half-away-from-zero).
fn round_half_even(value: f64) -> i64 {
    let floor = value.floor();
    let fraction = value - floor;
    let floor = floor as i64;
    if fraction < 0.5 {
        floor
    } else if fraction > 0.5 {
        floor + 1
    } else if floor % 2 == 0 {
        floor
    } else {
        floor + 1
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use petgraph::{Undirected, graph::NodeIndex, stable_graph::StableGraph};

    use crate::{
        assembly::assemble_window,
        crawl::{EagerSource, GraphCursor, WindowOptions, build_window_graph, neighborhood},
        cross_coordinates::{
            CrossGraph, align_layers, assign_cross_coordinates, balance,
            move_aligned_nodes_below_data,
        },
        edge_ports::{EdgePorts, PortedEdge},
        geometry::LocalPos,
        layout::{LayoutEdge, LayoutNode, NodeRole},
        testing::mocks::MockDomainGraph,
    };

    /// A graph of one-cell data nodes, one layer per entry of `widths`, with domain indices
    /// counting up layer by layer.
    fn data_layers(widths: &[usize]) -> StableGraph<LayoutNode, LayoutEdge, Undirected, u32> {
        let mut graph = StableGraph::default();
        for (column, &width) in widths.iter().enumerate() {
            for order in 0..width {
                graph.add_node(LayoutNode::data(
                    NodeIndex::new(graph.node_count()),
                    LocalPos::new_xy(column as i64, order as i64),
                    (1, 1),
                    Some(column as i32),
                ));
            }
        }
        graph
    }

    fn rows(graph: &StableGraph<LayoutNode, LayoutEdge, Undirected, u32>) -> Vec<i64> {
        graph.node_weights().map(|node| node.pos.y).collect()
    }

    #[test]
    fn test_move_aligned_nodes_below_data_keeps_the_order_of_the_rest() {
        let mut graph = data_layers(&[1, 3, 4]);

        move_aligned_nodes_below_data(&mut graph, &HashSet::from([0, 3, 6].map(NodeIndex::new)));

        assert_eq!(rows(&graph), [0, 1, 2, 0, 1, 2, 0, 3]);
    }

    #[test]
    fn test_move_aligned_nodes_below_data_without_aligned_nodes_changes_nothing() {
        let mut graph = data_layers(&[1, 3]);

        move_aligned_nodes_below_data(&mut graph, &HashSet::new());

        assert_eq!(rows(&graph), [0, 0, 1, 2]);
    }

    /// Rows of the two data nodes and the routing node in the middle layer, after the pass. The
    /// routing node starts at `routing_row` and carries an edge from node 0 to node 3.
    fn middle_layer_rows(routing_row: i64, aligned: &[usize]) -> [i64; 3] {
        let skipping = PortedEdge::new(NodeIndex::new(0), NodeIndex::new(3), EdgePorts::default());
        let mut graph = data_layers(&[1, 2, 1]);
        let routing = graph.add_node(LayoutNode::routing(
            LocalPos::new_xy(1, routing_row),
            (1, 1),
        ));
        graph.add_edge(NodeIndex::new(0), routing, LayoutEdge::new(skipping));
        graph.add_edge(routing, NodeIndex::new(3), LayoutEdge::new(skipping));
        let aligned = aligned.iter().map(|&index| NodeIndex::new(index)).collect();
        move_aligned_nodes_below_data(&mut graph, &aligned);
        [1, 2, routing.index()].map(|index| graph[NodeIndex::new(index)].pos.y)
    }

    #[test]
    fn test_move_aligned_nodes_leaves_routing_below_the_data() {
        assert_eq!(middle_layer_rows(-1, &[0, 2, 3]), [2, 1, 0]);
    }

    #[test]
    fn test_move_aligned_nodes_passes_routing_above_the_data() {
        assert_eq!(middle_layer_rows(2, &[0, 2, 3]), [1, 0, 2]);
    }

    /// An edge between two aligned nodes carries the path through a layer with no aligned data
    /// node, so its routing node takes the place of one.
    #[test]
    fn test_move_aligned_nodes_moves_routing_without_aligned_data() {
        assert_eq!(middle_layer_rows(2, &[0, 3]), [1, 2, 0]);
    }

    #[test]
    fn test_move_aligned_nodes_in_three_layer_bubble() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let left = graph.add_node(LayoutNode::data(
            NodeIndex::new(0),
            LocalPos::new_xy(0, 0),
            (1, 1),
            Some(0),
        ));
        let alternate = graph.add_node(LayoutNode::data(
            NodeIndex::new(1),
            LocalPos::new_xy(1, 0),
            (1, 1),
            Some(1),
        ));
        let reference = graph.add_node(LayoutNode::data(
            NodeIndex::new(2),
            LocalPos::new_xy(1, 1),
            (1, 1),
            Some(1),
        ));
        let right = graph.add_node(LayoutNode::data(
            NodeIndex::new(3),
            LocalPos::new_xy(2, 0),
            (1, 1),
            Some(2),
        ));
        for middle in [alternate, reference] {
            graph.add_edge(left, middle, LayoutEdge::empty());
            graph.add_edge(middle, right, LayoutEdge::empty());
        }

        move_aligned_nodes_below_data(&mut graph, &HashSet::from([NodeIndex::new(2)]));

        assert_eq!(graph[reference].pos.y, 0);
        assert_eq!(graph[alternate].pos.y, 1);
        assert_eq!(graph[left].pos.y, 0);
        assert_eq!(graph[right].pos.y, 0);
    }

    #[test]
    fn test_move_aligned_nodes_in_every_interior_layer() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let mut nodes = Vec::new();
        for (column, order) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0)] {
            let domain_index = NodeIndex::new(nodes.len());
            nodes.push(graph.add_node(LayoutNode::data(
                domain_index,
                LocalPos::new_xy(column, order),
                (1, 1),
                Some(column as i32),
            )));
        }
        for (source, target) in [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)] {
            graph.add_edge(nodes[source], nodes[target], LayoutEdge::empty());
        }

        move_aligned_nodes_below_data(
            &mut graph,
            &HashSet::from([NodeIndex::new(2), NodeIndex::new(4)]),
        );

        assert_eq!(graph[nodes[2]].pos.y, 0);
        assert_eq!(graph[nodes[4]].pos.y, 0);
        assert_eq!(graph[nodes[1]].pos.y, 1);
        assert_eq!(graph[nodes[3]].pos.y, 1);
    }

    fn five_chain_bubble() -> (
        StableGraph<LayoutNode, LayoutEdge, Undirected, u32>,
        Vec<[NodeIndex<u32>; 2]>,
    ) {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let source = graph.add_node(LayoutNode::data(
            NodeIndex::new(0),
            LocalPos::new_xy(0, 0),
            (1, 1),
            Some(0),
        ));
        let mut chains = Vec::new();
        for order in 0..5 {
            let chain = [1, 2].map(|column| {
                graph.add_node(LayoutNode::data(
                    NodeIndex::new(10 * column + order),
                    LocalPos::new_xy(column as i64, order as i64),
                    (1, 1),
                    Some(column as i32),
                ))
            });
            graph.add_edge(source, chain[0], LayoutEdge::empty());
            graph.add_edge(chain[0], chain[1], LayoutEdge::empty());
            chains.push(chain);
        }
        let sink = graph.add_node(LayoutNode::data(
            NodeIndex::new(99),
            LocalPos::new_xy(3, 0),
            (1, 1),
            Some(3),
        ));
        for chain in &chains {
            graph.add_edge(chain[1], sink, LayoutEdge::empty());
        }
        (graph, chains)
    }

    #[test]
    fn test_move_aligned_nodes_takes_middle_chain_to_first_row() {
        let (mut graph, chains) = five_chain_bubble();

        move_aligned_nodes_below_data(
            &mut graph,
            &HashSet::from([NodeIndex::new(12), NodeIndex::new(22)]),
        );

        let rows: Vec<_> = chains
            .iter()
            .map(|chain| (graph[chain[0]].pos.y, graph[chain[1]].pos.y))
            .collect();
        assert_eq!(rows, [(1, 1), (2, 2), (0, 0), (3, 3), (4, 4)]);
    }

    #[test]
    fn test_move_aligned_nodes_moves_every_aligned_node_of_a_layer() {
        let (mut graph, chains) = five_chain_bubble();

        move_aligned_nodes_below_data(
            &mut graph,
            &HashSet::from([NodeIndex::new(12), NodeIndex::new(13)]),
        );

        let rows: Vec<_> = chains.iter().map(|chain| graph[chain[0]].pos.y).collect();
        assert_eq!(rows, [2, 3, 0, 1, 4]);
    }

    #[test]
    fn test_move_aligned_nodes_in_unconnected_layers() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let positions = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)];
        for (domain_index, (column, order)) in positions.into_iter().enumerate() {
            graph.add_node(LayoutNode::data(
                NodeIndex::new(domain_index),
                LocalPos::new_xy(column, order),
                (1, 1),
                Some(column as i32),
            ));
        }

        move_aligned_nodes_below_data(&mut graph, &HashSet::from([NodeIndex::new(2)]));

        assert_eq!(graph[NodeIndex::new(2)].pos.y, 0);
        assert_eq!(graph[NodeIndex::new(1)].pos.y, 1);
    }

    #[test]
    fn test_move_aligned_nodes_beside_dead_end_branch() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let nodes: Vec<_> = [(0, 0), (1, 0), (1, 1), (2, 0)]
            .into_iter()
            .enumerate()
            .map(|(domain_index, (column, order))| {
                graph.add_node(LayoutNode::data(
                    NodeIndex::new(domain_index),
                    LocalPos::new_xy(column, order),
                    (1, 1),
                    Some(column as i32),
                ))
            })
            .collect();
        for (source, target) in [(0, 1), (0, 2), (1, 3)] {
            graph.add_edge(nodes[source], nodes[target], LayoutEdge::empty());
        }

        move_aligned_nodes_below_data(&mut graph, &HashSet::from([NodeIndex::new(2)]));

        assert_eq!(graph[nodes[2]].pos.y, 0);
        assert_eq!(graph[nodes[1]].pos.y, 1);
    }

    #[test]
    fn test_move_aligned_nodes_stays_above_cycle_bypass() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let backward = PortedEdge::new(NodeIndex::new(3), NodeIndex::new(0), EdgePorts::default());
        let left_end = graph.add_node(LayoutNode::routing(LocalPos::new_xy(0, 0), (1, 1)));
        let source = graph.add_node(LayoutNode::data(
            NodeIndex::new(0),
            LocalPos::new_xy(0, 1),
            (1, 1),
            Some(0),
        ));
        let bypass = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 0), (1, 1)));
        let alternate = graph.add_node(LayoutNode::data(
            NodeIndex::new(1),
            LocalPos::new_xy(1, 1),
            (1, 1),
            Some(1),
        ));
        let reference = graph.add_node(LayoutNode::data(
            NodeIndex::new(2),
            LocalPos::new_xy(1, 2),
            (1, 1),
            Some(1),
        ));
        let right_end = graph.add_node(LayoutNode::routing(LocalPos::new_xy(2, 0), (1, 1)));
        let sink = graph.add_node(LayoutNode::data(
            NodeIndex::new(3),
            LocalPos::new_xy(2, 1),
            (1, 1),
            Some(2),
        ));
        for middle in [alternate, reference] {
            graph.add_edge(source, middle, LayoutEdge::empty());
            graph.add_edge(middle, sink, LayoutEdge::empty());
        }
        for (first, second) in [(left_end, source), (sink, right_end)] {
            graph.add_edge(first, second, LayoutEdge::new(backward));
        }
        for (first, second) in [(left_end, bypass), (bypass, right_end)] {
            graph.add_edge(first, second, LayoutEdge::new(backward));
        }

        move_aligned_nodes_below_data(&mut graph, &HashSet::from([NodeIndex::new(2)]));

        assert_eq!(graph[reference].pos.y, 1);
        assert_eq!(graph[alternate].pos.y, 2);
        assert_eq!(graph[bypass].pos.y, 0);
    }

    #[test]
    fn test_move_aligned_nodes_puts_simple_bypass_above_the_path() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let (source_domain, sink_domain) = (NodeIndex::new(0), NodeIndex::new(2));
        let source = graph.add_node(LayoutNode::data(
            source_domain,
            LocalPos::new_xy(0, 0),
            (1, 1),
            Some(0),
        ));
        let bypass = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 0), (1, 1)));
        let reference = graph.add_node(LayoutNode::data(
            NodeIndex::new(1),
            LocalPos::new_xy(1, 1),
            (1, 1),
            Some(1),
        ));
        let sink = graph.add_node(LayoutNode::data(
            sink_domain,
            LocalPos::new_xy(2, 0),
            (1, 1),
            Some(2),
        ));
        graph.add_edge(source, reference, LayoutEdge::empty());
        graph.add_edge(reference, sink, LayoutEdge::empty());
        let skipping = PortedEdge::new(source_domain, sink_domain, EdgePorts::default());
        graph.add_edge(source, bypass, LayoutEdge::new(skipping));
        graph.add_edge(bypass, sink, LayoutEdge::new(skipping));

        move_aligned_nodes_below_data(
            &mut graph,
            &HashSet::from([source_domain, NodeIndex::new(1), sink_domain]),
        );

        assert_eq!(graph[reference].pos.y, 0);
        assert_eq!(graph[bypass].pos.y, 1);
    }

    #[test]
    fn test_move_aligned_nodes_after_circular_sugiyama() {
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
        let subgraph = neighborhood(
            source,
            10,
            &mut GraphCursor::new(&mut domain_graph, &mut EagerSource),
            &|_| false,
        )
        .expect("should crawl circular bubble");
        let window = build_window_graph(&subgraph, &domain_graph, &WindowOptions::default())
            .expect("should build circular window")
            .window;
        let mut assembled = assemble_window(&window).expect("should assemble circular window");
        let bubble_nodes: Vec<_> = assembled
            .graph
            .node_indices()
            .filter(|&node_index| {
                matches!(assembled.graph[node_index].role, NodeRole::Data(domain_index) if domain_index == alternate || domain_index == reference)
            })
            .collect();
        assert_eq!(bubble_nodes.len(), 2);
        let (first, second) =
            if assembled.graph[bubble_nodes[0]].pos.y < assembled.graph[bubble_nodes[1]].pos.y {
                (bubble_nodes[0], bubble_nodes[1])
            } else {
                (bubble_nodes[1], bubble_nodes[0])
            };
        let aligned_domain = match assembled.graph[second].role {
            NodeRole::Data(domain_index) => domain_index,
            _ => unreachable!(),
        };
        let routing_rows: Vec<_> = assembled
            .graph
            .node_indices()
            .filter(|&node_index| {
                matches!(assembled.graph[node_index].role, NodeRole::Routing)
                    && assembled.graph[node_index].pos.x == assembled.graph[second].pos.x
            })
            .map(|node_index| (node_index, assembled.graph[node_index].pos.y))
            .collect();
        assert!(
            !routing_rows.is_empty(),
            "cycle bypass should cross the bubble layer"
        );

        move_aligned_nodes_below_data(&mut assembled.graph, &HashSet::from([aligned_domain]));

        assert!(assembled.graph[second].pos.y < assembled.graph[first].pos.y);

        assign_cross_coordinates(&mut assembled.graph, 1);
        align_layers(
            &mut assembled.graph,
            &HashSet::from([source, aligned_domain, sink]),
        );
        let bypass_rows: Vec<_> = assembled
            .graph
            .node_indices()
            .filter(|&node_index| {
                matches!(assembled.graph[node_index].role, NodeRole::Routing)
                    && assembled.graph.edges(node_index).any(|edge| {
                        edge.weight()
                            .bundle
                            .iter()
                            .any(|entry| entry.node_pair() == (sink, source))
                    })
            })
            .map(|node_index| assembled.graph[node_index].pos.y)
            .collect();
        assert_eq!(
            bypass_rows.len(),
            1,
            "the bypass crosses the bubble layer once"
        );
        assert!(bypass_rows.iter().all(|&row| row == bypass_rows[0]));
    }

    /// Rows of the aligned node and of the routing node below it, for the edge `skipping` past the
    /// middle of `0 -> 1 -> 2`. `has_alternative` adds the branch `0 -> 3 -> 2`.
    fn rows_beside_bypass(skipping: (usize, usize), has_alternative: bool) -> (i64, i64) {
        let mut graph = data_layers(&[1, 1, 1]);
        let [source, middle, target] = [0, 1, 2].map(NodeIndex::new);
        let edge = PortedEdge::new(
            NodeIndex::new(skipping.0),
            NodeIndex::new(skipping.1),
            EdgePorts::default(),
        );
        let bypass = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, -1), (1, 1)));
        for (first, second) in [(source, bypass), (bypass, target)] {
            graph.add_edge(first, second, LayoutEdge::new(edge));
        }
        let mut middles = vec![middle];
        if has_alternative {
            middles.push(graph.add_node(LayoutNode::data(
                NodeIndex::new(3),
                LocalPos::new_xy(1, 1),
                (1, 1),
                Some(1),
            )));
        }
        for other in middles {
            graph.add_edge(source, other, LayoutEdge::empty());
            graph.add_edge(other, target, LayoutEdge::empty());
        }
        move_aligned_nodes_below_data(&mut graph, &HashSet::from([source, middle, target]));
        (graph[middle].pos.y, graph[bypass].pos.y)
    }

    #[test]
    fn test_move_aligned_nodes_flips_only_simple_forward_bypasses() {
        assert_eq!(rows_beside_bypass((0, 2), false), (0, 1));
        assert_eq!(
            rows_beside_bypass((2, 0), false),
            (1, 0),
            "an edge closing a cycle should stay below the path"
        );
        assert_eq!(
            rows_beside_bypass((0, 2), true),
            (1, 0),
            "a bubble with another branch should keep its bypass where it was"
        );
    }

    #[test]
    fn test_align_layers_balances_routing_around_centered_data() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let first_routing = graph.add_node(LayoutNode::routing(LocalPos::new_xy(0, -5), (1, 1)));
        let first = graph.add_node(LayoutNode::data(
            NodeIndex::new(0),
            LocalPos::new_xy(0, 3),
            (1, 1),
            Some(0),
        ));
        let second_routing = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 0), (1, 1)));
        let second = graph.add_node(LayoutNode::data(
            NodeIndex::new(1),
            LocalPos::new_xy(1, 3),
            (1, 1),
            Some(1),
        ));

        align_layers(
            &mut graph,
            &HashSet::from([NodeIndex::new(0), NodeIndex::new(1)]),
        );

        assert_eq!(graph[first].pos.y, 0);
        assert_eq!(graph[second].pos.y, 0);
        assert_eq!(graph[first_routing].pos.y, -2);
        assert_eq!(graph[second_routing].pos.y, -2);
    }

    #[test]
    fn test_align_layers_relaxes_incompatible_routing_alignment() {
        let mut graph: StableGraph<LayoutNode, LayoutEdge, Undirected, u32> =
            StableGraph::default();
        let first_routing = graph.add_node(LayoutNode::routing(LocalPos::new_xy(0, 0), (1, 1)));
        let first_data = graph.add_node(LayoutNode::data(
            NodeIndex::new(0),
            LocalPos::new_xy(0, 2),
            (1, 1),
            Some(0),
        ));
        let second_data = graph.add_node(LayoutNode::data(
            NodeIndex::new(1),
            LocalPos::new_xy(1, -2),
            (1, 1),
            Some(1),
        ));
        let second_routing = graph.add_node(LayoutNode::routing(LocalPos::new_xy(1, 0), (1, 1)));
        graph.add_edge(first_routing, second_routing, LayoutEdge::empty());

        align_layers(
            &mut graph,
            &HashSet::from([NodeIndex::new(0), NodeIndex::new(1)]),
        );

        assert_eq!(graph[first_data].pos.y, 0);
        assert_eq!(graph[second_data].pos.y, 0);
        assert!(graph[first_routing].pos.y <= -2);
        assert!(graph[second_routing].pos.y >= 2);
    }

    /// Two routing nodes that touch in one layer sit one row apart in every candidate layout, so
    /// their means differ by a whole row. Rounding both half-integer means to even must not put
    /// them on the same row, which would leave two nodes in one cell.
    #[test]
    fn test_balance_keeps_touching_routing_nodes_on_separate_rows() {
        // Node 0 sets the common minimum in its own layer; nodes 1 and 2 are adjacent routing
        // nodes of another layer whose means are 3.5 and 4.5.
        let graph = CrossGraph {
            column: vec![0, 1, 1],
            order: vec![0, 0, 1],
            height: vec![1, 1, 1],
            center_offset: vec![0, 0, 0],
            is_dummy: vec![false, true, true],
            adjacency: vec![Vec::new(); 3],
            min_gap: 1,
        };
        let candidates = vec![
            vec![0.0, 3.0, 4.0],
            vec![0.0, 3.0, 4.0],
            vec![0.0, 5.0, 6.0],
            vec![0.0, 3.0, 4.0],
        ];
        let rows = balance(&graph, candidates);
        assert!(
            rows[2] > rows[1],
            "touching routing nodes should keep distinct rows, got {rows:?}"
        );
    }
}
