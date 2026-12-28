"""Directed navigation follows the current graph without materializing junctions."""

import gen

from test_api import RepositoryTestCase


class GraphNavigationTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AACCGGTT", name="demo")
        self.bases = self.graph[:]

    def test_graph_boundaries_and_direction(self):
        graph = self.graph
        start, end = graph.source.node, graph.sink.node
        [node] = graph.successors(start)
        self.assertEqual(node.sequence, "AACCGGTT")
        self.assertEqual(node[0].graph, graph)
        self.assertEqual(graph.predecessors(start), [])
        self.assertEqual(graph.predecessors(node), [start])
        self.assertEqual(graph.neighbors(node), [end])
        self.assertEqual(graph.successors(end), [])
        self.assertEqual(graph.in_degree(start), 0)
        self.assertEqual(graph.out_degree(end), 0)
        self.assertTrue(graph.has_path(source=start, target=end))
        self.assertTrue(graph.has_path(node, node))
        self.assertFalse(graph.has_path(end, start))

    def test_adjacent_forks_match_explicit_resolution_without_writing(self):
        graph = self.import_variants((3, "CC", "TT"), (5, "GG", "AA"))
        bases = graph[:]
        [both] = graph.search("TTAA", sequence_kind="exact")
        left, right = both[1], both[2]
        before = [left.node, bases[3].node]
        after = [right.node, bases[4].node]
        count = len(self.repository.get_operations())

        def check_routes():
            for node in before:
                self.assertCountEqual(graph.successors(node), after)
                self.assertCountEqual(graph.neighbors(node), after)
                self.assertEqual(graph.out_degree(node), 2)
                for target in after:
                    self.assertTrue(graph.has_path(node, target))
            for node in after:
                self.assertCountEqual(graph.predecessors(node), before)
                self.assertEqual(graph.in_degree(node), 2)
            self.assertFalse(graph.has_path(*before))

        check_routes()
        self.assertTrue(left._is_adjacent_to_junction)
        self.assertEqual(len(self.repository.get_operations()), count)
        self.assertEqual(left._resolve_junctions(), 1)
        check_routes()

    def test_chained_junctions_count_each_neighbor_once(self):
        graph = self.graph
        graph.add_bypass((self.bases[2], self.bases[3]))
        graph.add_bypass((self.bases[4], self.bases[5]))
        first, second, third, last = graph[:].nodes
        self.assertCountEqual(graph.successors(first), [second, third, last])
        self.assertCountEqual(graph.predecessors(last), [first, second, third])
        self.assertEqual(graph.out_degree(first), 3)
        self.assertEqual(graph.in_degree(last), 3)

    def test_insertion_does_not_create_a_self_loop(self):
        graph = self.graph
        inserted = graph.add_insertion("NN", after=self.bases[3]).locus.start.node
        self.assertEqual(graph.predecessors(inserted), [self.bases[3].node])
        self.assertEqual(graph.successors(inserted), [self.bases[4].node])

    def test_replacement_drops_retired_routes_and_rejects_stale_nodes(self):
        graph = self.graph
        original = self.bases[0].node
        graph.replace((self.bases[2], self.bases[3]), "TT")
        first, replacement, last = graph[:].nodes
        self.assertEqual(graph.successors(first), [replacement])
        self.assertEqual(graph.predecessors(last), [replacement])
        self.assertTrue(graph.has_path(first, last))
        with self.assertRaises(ValueError):
            graph.successors(original)
        with self.assertRaises(ValueError):
            graph.has_path(original, original)

    def test_rejects_missing_target(self):
        other = self.repository.import_sequence("GC", name="other")
        with self.assertRaises(ValueError):
            self.graph.has_path(self.bases[0].node, other[0].node)

    def test_long_chain_uses_current_routes_during_a_transaction_and_after_rollback(
        self,
    ):
        graph = self.repository.import_library(
            "chain", [[gen.Sequence(str(i), "AC")] for i in range(32)]
        )
        other = self.repository.get_sequence_graph(graph.id)
        first, *_, penultimate, last = graph.mandatory_nodes()
        self.assertEqual(graph.predecessors(last), [penultimate])
        with self.repository.transaction("temporary edit") as transaction:
            inserted = other.insert("TT", before=last[0]).locus
            self.assertEqual(graph.predecessors(last), [inserted[0].node])
            self.assertTrue(graph.has_path(first, last))
            transaction.rollback()
        self.assertEqual(graph.successors(penultimate), [last])
        self.assertEqual(graph.predecessors(last), [penultimate])

    def test_dict_snapshot_keeps_its_topology_and_nodes_keep_their_graph(self):
        graph = self.graph
        snapshot = graph.to_dict()
        [original] = [node for node in snapshot["nodes"] if node.length]
        graph.replace((self.bases[2], self.bases[3]), "TT")
        self.assertEqual(len(snapshot["edges"]), 2)
        self.assertEqual(original.sequence, "AACCGGTT")
        self.assertEqual(original[0].node.sequence, "AA")
        snapshot["edges"].clear()
        self.assertTrue(graph.to_dict()["edges"])
