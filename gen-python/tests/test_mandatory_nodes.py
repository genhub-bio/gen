"""`SequenceGraph.mandatory_nodes`: the nodes no route between two positions can avoid."""

import gen

from test_api import RepositoryTestCase


def sequences(nodes):
    return [node.sequence for node in nodes]


class MandatoryNodesTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        columns = [
            ["TTGACA"],
            ["ATG", "CCCGGG"],
            ["GGATCC"],
            ["AAAA", "CTCT"],
            ["TTTTT"],
        ]
        self.graph = self.repository.import_library(
            "library",
            [[gen.Sequence(text, text) for text in column] for column in columns],
        )

    def position(self, part):
        [annotation] = [a for a in self.graph.annotations if a.name == part]
        return annotation.locus.start()

    def test_defaults_to_the_whole_graph(self):
        nodes = self.graph.mandatory_nodes()
        self.assertEqual(sequences(nodes), ["TTGACA", "GGATCC", "TTTTT"])
        self.assertIsInstance(nodes[0], gen.Node)
        self.assertEqual(nodes[1], self.position("GGATCC").node)

    def test_leaves_out_the_nodes_of_both_positions(self):
        nodes = self.graph.mandatory_nodes(
            start=self.position("TTGACA") + 3, end=self.position("TTTTT") + 2
        )
        self.assertEqual(sequences(nodes), ["GGATCC"])

    def test_takes_one_end_at_a_time(self):
        linker = self.position("GGATCC")
        self.assertEqual(sequences(self.graph.mandatory_nodes(start=linker)), ["TTTTT"])
        self.assertEqual(sequences(self.graph.mandatory_nodes(end=linker)), ["TTGACA"])

    def test_unreachable_target_is_empty(self):
        self.assertEqual(
            self.graph.mandatory_nodes(
                start=self.position("TTTTT"), end=self.position("TTGACA")
            ),
            [],
        )
        self.assertEqual(
            self.graph.mandatory_nodes(
                start=self.position("ATG"), end=self.position("CCCGGG")
            ),
            [],
        )

    def test_replaced_sequence_is_no_longer_a_route(self):
        graph = self.repository.import_sequence("AAAACCCCGGGG", name="replaced")
        graph.replace("replaced:4-8", "TTTT")
        self.assertEqual(sequences(graph.mandatory_nodes()), ["AAAA", "TTTT", "GGGG"])

    def test_stacked_alternative_is_a_route(self):
        graph = self.repository.import_sequence("AAAACCCCGGGG", name="stacked")
        graph.replace("stacked:4-8", "TTTT", stack=True)
        self.assertEqual(sequences(graph.mandatory_nodes()), ["AAAA", "GGGG"])

    def test_circular_graph(self):
        graph = self.repository.import_sequence(
            "AAAACCCCGGGG", name="circle", circular=True
        )
        self.assertEqual(sequences(graph.mandatory_nodes()), ["AAAACCCCGGGG"])

    def test_rejects_a_position_from_another_graph(self):
        other = self.repository.import_sequence("ACGTACGT", name="other")
        with self.assertRaisesRegex(ValueError, "invalid position"):
            self.graph.mandatory_nodes(end=other.locus(0, 4).start())

    def test_rejects_something_other_than_a_position(self):
        with self.assertRaises(TypeError):
            self.graph.mandatory_nodes(start=3)


class NodePositionTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("ACGTTGCA", name="seq")
        [self.node] = self.graph.mandatory_nodes()

    def test_indexes_bases_like_a_list(self):
        self.assertEqual(self.node[2].offset, 2)
        self.assertEqual(self.node[2].strand, "+")
        self.assertEqual(self.node[2].node, self.node)
        self.assertEqual(self.node[-1], self.node[7])
        for index in (8, -9):
            with self.assertRaises(IndexError):
                self.node[index]

    def test_slices_into_a_locus(self):
        part = self.node[2:-2]
        self.assertIsInstance(part, gen.Locus)
        self.assertEqual(part.sequence, "GTTG")
        self.assertEqual(part, self.node[:6][2:])
        self.assertEqual(part.start(), self.node[2])
        self.assertEqual(self.node[:].sequence, self.node.sequence)
        self.assertEqual(len(self.node), 8)
        with self.assertRaises(IndexError):
            self.node[3:3]
        with self.assertRaises(ValueError):
            self.node[::-1]

    def test_position_starts_a_subgraph(self):
        part = self.graph.subgraph("from-third-base", self.node[2], self.node[-1])
        self.assertEqual([str(s) for s in part.all_sequences()], ["GTTGCA"])

    def test_position_from_any_node_source_steps_and_edits(self):
        [node] = [n for n in self.graph.to_dict()["nodes"] if n.length]
        self.assertEqual(node[2].graph, self.graph)
        self.assertEqual(node[2] + 1, node[3])
        self.assertEqual(node[2].node.sequence, "ACGTTGCA")
        self.graph.insert("AAA", before=node[2])
        self.assertEqual([str(s) for s in self.graph.all_sequences()], ["ACAAAGTTGCA"])
