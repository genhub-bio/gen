"""Edits where a circular sequence closes keep the route back to its start."""

from test_api import RepositoryTestCase


class CircularOriginTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "GATTACA", name="plasmid", circular=True
        )
        self.first, self.last = self.graph[0], self.graph[-1]

    def assert_links(self, *expected):
        """Compare the links of every node with sequence, naming the graph ends."""
        graph = self.graph
        source, sink = graph.source.node, graph.sink.node
        names = {source: "source", sink: "sink"}
        links, pending, seen = set(), [source], set()
        while pending:
            node = pending.pop()
            if node in seen or node == sink:
                continue
            seen.add(node)
            for successor in graph.successors(node):
                links.add(
                    (
                        names.get(node) or str(node.sequence),
                        names.get(successor) or str(successor.sequence),
                    )
                )
                self.assertIn(node, graph.predecessors(successor))
                pending.append(successor)
        self.assertEqual(links, set(expected))

    def test_insert_after_the_last_base_leads_back_to_the_start(self):
        self.graph.insert("CCCCC", after=self.last)
        self.assert_links(
            ("source", "GATTACA"),
            ("GATTACA", "CCCCC"),
            ("CCCCC", "GATTACA"),
            ("CCCCC", "sink"),
        )
        self.assertEqual(self.graph[:].sequence, "GATTACACCCCC")

    def test_insert_before_the_first_base_is_reached_from_the_end(self):
        self.graph.insert("CCCCC", before=self.first)
        self.assert_links(
            ("source", "CCCCC"),
            ("CCCCC", "GATTACA"),
            ("GATTACA", "CCCCC"),
            ("GATTACA", "sink"),
        )
        self.assertEqual(self.graph[:].sequence, "CCCCCGATTACA")

    def test_stacked_insertion_keeps_the_original_circle(self):
        self.graph.add_insertion("CCCCC", after=self.last)
        self.assert_links(
            ("source", "GATTACA"),
            ("GATTACA", "GATTACA"),
            ("GATTACA", "sink"),
            ("GATTACA", "CCCCC"),
            ("CCCCC", "GATTACA"),
            ("CCCCC", "sink"),
        )
        self.assertEqual(self.graph[:].sequence, "GATTACA")

    def test_insert_between_the_last_and_first_base(self):
        self.graph.insert("CCCCC", after=self.last, before=self.first)
        self.assert_links(
            ("source", "GATTACA"),
            ("GATTACA", "sink"),
            ("GATTACA", "CCCCC"),
            ("CCCCC", "GATTACA"),
        )
        self.assertEqual(self.graph[:].sequence, "GATTACA")

    def test_deleting_the_insertion_restores_the_circle(self):
        inserted = self.graph.insert("CCCCC", after=self.last).locus
        self.graph.delete((inserted.start, inserted.end))
        self.assert_links(
            ("source", "GATTACA"), ("GATTACA", "GATTACA"), ("GATTACA", "sink")
        )

    def test_insert_after_a_circle_spliced_into_a_linear_graph(self):
        circle = self.graph
        self.graph = self.repository.import_sequence("AAAC", name="linear")
        self.graph.splice(circle, (self.first, self.last), after=self.graph[-1])
        self.graph.insert("CCCCC", after=self.last)
        self.assert_links(
            ("source", "AAAC"),
            ("AAAC", "GATTACA"),
            ("GATTACA", "CCCCC"),
            ("CCCCC", "GATTACA"),
            ("CCCCC", "sink"),
        )

    def test_splicing_part_of_a_circle_leaves_the_fragment_open(self):
        circle = self.graph
        self.graph = self.repository.import_sequence("AAAC", name="linear")
        self.graph.splice(circle, (circle[1], circle[-2]), after=self.graph[-1])
        self.assert_links(("source", "AAAC"), ("AAAC", "ATTAC"), ("ATTAC", "sink"))
        self.assertEqual(self.graph[:].sequence, "AAACATTAC")
        self.assertIn(circle[0], (circle[-1] + 1).positions)

    def test_translate_after_editing_the_origin_uses_the_new_boundary(self):
        graph = self.repository.import_sequence("ATGAAA", name="coding")
        graph.circularize()
        graph.insert("CCC", after=graph[-1])
        self.assertEqual(list(map(str, graph.translate().all_sequences())), ["MKP"])
        self.assertIn(graph[0], (graph[-1] + 1).positions)

    def test_replacing_the_whole_circle_removes_its_bases(self):
        self.graph.replace((self.first, self.last), "TTTTT")
        self.assert_links(("source", "TTTTT"), ("TTTTT", "sink"))

    def test_bypass_inside_a_circle_keeps_the_skipped_bases(self):
        self.graph.add_bypass((self.graph[5], self.last))
        self.assert_links(
            ("source", "GATTA"),
            ("GATTA", "CA"),
            ("GATTA", "GATTA"),
            ("GATTA", "sink"),
            ("CA", "GATTA"),
            ("CA", "sink"),
        )
        self.assertEqual(self.graph[:].sequence, "GATTACA")
