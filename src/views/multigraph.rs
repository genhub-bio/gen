use core::{
    hash::Hash,
    marker::PhantomData,
    ops::{Deref, DerefMut},
};

use petgraph::{
    Directed, Direction,
    graphmap::{DiGraphMap, NeighborsDirected},
    visit::{
        Data, EdgeRef, GraphBase, IntoEdgeReferences, IntoEdges, IntoNeighbors,
        IntoNeighborsDirected, IntoNodeIdentifiers, NodeCount, NodeIndexable, Visitable,
    },
};

/// Identifies an edge by value, so the id stays valid when a graph is rebuilt.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MultiEdgeId<N, W> {
    pub source: N,
    pub target: N,
    pub weight: W,
}

/// Supplies the copyable identity of an edge payload for petgraph traversal.
pub trait EdgeKey<W> {
    type Key: Copy + PartialEq;

    fn key(weight: &W) -> Self::Key;
}

#[derive(Clone, Copy, Debug)]
pub struct WeightKey;

impl<W: Copy + PartialEq> EdgeKey<W> for WeightKey {
    type Key = W;

    fn key(weight: &W) -> W {
        *weight
    }
}

/// A directed graph that allows parallel edges between the same source and target.
/// Each element of the stored edge vector is traversed as a separate edge.
#[derive(Clone, Debug)]
pub struct DiMultiGraphMap<N, W, K = WeightKey>
where
    N: Copy + Eq + Hash + Ord,
{
    inner: DiGraphMap<N, Vec<W>>,
    key: PhantomData<K>,
}

impl<N, W> From<DiGraphMap<N, Vec<W>>> for DiMultiGraphMap<N, W>
where
    N: Copy + Eq + Hash + Ord,
{
    fn from(inner: DiGraphMap<N, Vec<W>>) -> Self {
        Self::with_keys(inner)
    }
}

impl<N, W, K> DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
{
    pub fn with_keys(inner: DiGraphMap<N, Vec<W>>) -> Self {
        Self {
            inner,
            key: PhantomData,
        }
    }
}

impl<N, W, K> Default for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
{
    fn default() -> Self {
        Self::with_keys(DiGraphMap::new())
    }
}

impl<N, W, K> Deref for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
{
    type Target = DiGraphMap<N, Vec<W>>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<N, W, K> DerefMut for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<N, W, K> GraphBase for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type EdgeId = MultiEdgeId<N, K::Key>;
    type NodeId = N;
}

impl<N, W, K> Data for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type EdgeWeight = W;
    type NodeWeight = N;
}

impl<N, W, K> Visitable for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type Map = <DiGraphMap<N, Vec<W>> as Visitable>::Map;

    fn visit_map(&self) -> Self::Map {
        self.inner.visit_map()
    }

    fn reset_map(&self, map: &mut Self::Map) {
        self.inner.reset_map(map);
    }
}

impl<N, W, K> NodeCount for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    fn node_count(&self) -> usize {
        self.inner.node_count()
    }
}

impl<N, W, K> NodeIndexable for DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    fn node_bound(&self) -> usize {
        self.inner.node_bound()
    }

    fn to_index(&self, node: N) -> usize {
        NodeIndexable::to_index(&self.inner, node)
    }

    fn from_index(&self, index: usize) -> N {
        NodeIndexable::from_index(&self.inner, index)
    }
}

#[derive(Debug)]
pub struct MultiEdgeRef<'a, N, W, K = WeightKey> {
    source: N,
    target: N,
    weight: &'a W,
    key: PhantomData<K>,
}

impl<N: Copy, W, K> Copy for MultiEdgeRef<'_, N, W, K> {}

impl<N: Copy, W, K> Clone for MultiEdgeRef<'_, N, W, K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<N: Copy + PartialEq, W, K: EdgeKey<W>> EdgeRef for MultiEdgeRef<'_, N, W, K> {
    type EdgeId = MultiEdgeId<N, K::Key>;
    type NodeId = N;
    type Weight = W;

    fn source(&self) -> N {
        self.source
    }

    fn target(&self) -> N {
        self.target
    }

    fn weight(&self) -> &W {
        self.weight
    }

    fn id(&self) -> Self::EdgeId {
        MultiEdgeId {
            source: self.source,
            target: self.target,
            weight: K::key(self.weight),
        }
    }
}

impl<'a, N, W, K> IntoNodeIdentifiers for &'a DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type NodeIdentifiers = <&'a DiGraphMap<N, Vec<W>> as IntoNodeIdentifiers>::NodeIdentifiers;

    fn node_identifiers(self) -> Self::NodeIdentifiers {
        (&self.inner).node_identifiers()
    }
}

impl<'a, N, W, K> IntoNeighbors for &'a DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type Neighbors = <&'a DiGraphMap<N, Vec<W>> as IntoNeighbors>::Neighbors;

    fn neighbors(self, node: N) -> Self::Neighbors {
        self.inner.neighbors(node)
    }
}

impl<'a, N, W, K> IntoNeighborsDirected for &'a DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type NeighborsDirected = NeighborsDirected<'a, N, Directed>;

    fn neighbors_directed(self, node: N, direction: Direction) -> Self::NeighborsDirected {
        self.inner.neighbors_directed(node, direction)
    }
}

impl<'a, N, W, K> IntoEdgeReferences for &'a DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type EdgeRef = MultiEdgeRef<'a, N, W, K>;
    type EdgeReferences = Box<dyn Iterator<Item = MultiEdgeRef<'a, N, W, K>> + 'a>;

    fn edge_references(self) -> Self::EdgeReferences {
        Box::new(
            self.inner
                .all_edges()
                .flat_map(|(source, target, weights)| {
                    weights.iter().map(move |weight| MultiEdgeRef {
                        source,
                        target,
                        weight,
                        key: PhantomData,
                    })
                }),
        )
    }
}

impl<'a, N, W, K> IntoEdges for &'a DiMultiGraphMap<N, W, K>
where
    N: Copy + Eq + Hash + Ord,
    K: EdgeKey<W>,
{
    type Edges = Box<dyn Iterator<Item = MultiEdgeRef<'a, N, W, K>> + 'a>;

    fn edges(self, node: N) -> Self::Edges {
        Box::new(
            self.inner
                .edges(node)
                .flat_map(|(source, target, weights)| {
                    weights.iter().map(move |weight| MultiEdgeRef {
                        source,
                        target,
                        weight,
                        key: PhantomData,
                    })
                }),
        )
    }
}

#[cfg(test)]
mod tests {
    use petgraph::{
        Direction,
        algo::toposort,
        graphmap::DiGraphMap,
        visit::{EdgeRef, IntoEdgeReferences, IntoEdges, IntoNeighborsDirected, NodeCount},
    };

    use super::{DiMultiGraphMap, MultiEdgeId};

    fn two_parallel_edges() -> DiMultiGraphMap<u32, char> {
        let mut graph = DiGraphMap::<u32, Vec<char>>::new();
        graph.add_edge(1, 2, vec!['a', 'b']);
        graph.add_edge(2, 3, vec!['c']);
        DiMultiGraphMap::from(graph)
    }

    fn edge_id(source: u32, target: u32, weight: char) -> MultiEdgeId<u32, char> {
        MultiEdgeId {
            source,
            target,
            weight,
        }
    }

    #[test]
    fn test_parallel_weights_become_separate_edges() {
        let graph = two_parallel_edges();

        let ids = (&graph)
            .edge_references()
            .map(|edge| edge.id())
            .collect::<Vec<_>>();

        assert_eq!(
            ids,
            vec![edge_id(1, 2, 'a'), edge_id(1, 2, 'b'), edge_id(2, 3, 'c')]
        );
    }

    #[test]
    fn test_edges_lists_the_parallel_edges_leaving_a_node() {
        let graph = two_parallel_edges();

        let ids = (&graph).edges(1).map(|edge| edge.id()).collect::<Vec<_>>();

        assert_eq!(ids, vec![edge_id(1, 2, 'a'), edge_id(1, 2, 'b')]);
    }

    #[test]
    fn test_neighbors_stay_unique_per_node_pair() {
        let graph = two_parallel_edges();

        let outgoing = (&graph)
            .neighbors_directed(1, Direction::Outgoing)
            .collect::<Vec<_>>();

        assert_eq!(outgoing, vec![2]);
        assert_eq!(graph.node_count(), 3);
        assert!(toposort(&graph, None).is_ok());
    }
}
