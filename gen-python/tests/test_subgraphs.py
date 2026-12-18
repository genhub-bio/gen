"""Graph boundaries and position arithmetic."""

from test_api import RepositoryTestCase


class ChunksTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGGTTTT", name="seq", sample="parent"
        )
        self.cut = self.graph.locus(4, 5).start()

    def sequences(self, pieces):
        return [sorted(map(str, piece.all_sequences())) for piece in pieces]

    def test_boundary_positions(self):
        graph = self.graph
        start, end = graph.start(), graph.end()
        self.assertTrue(start.is_start and end.is_end)
        self.assertFalse(start.is_end or end.is_start)
        self.assertEqual((start.node.sequence, end.node.sequence), ("", ""))
        locus = graph.locus(0, 16)
        self.assertFalse(locus.start().is_start or locus.end().is_end)
        self.assertEqual(start + 1, locus.start())
        self.assertEqual(end - 1, locus.end())
        self.assertEqual((start + 1) - 1, start)
        self.assertEqual((end - 1) + 1, end)
        self.assertEqual(start + 17, end)
        for point, delta in [(start, -1), (end, 1), (start, 18)]:
            with self.assertRaises(IndexError):
                point + delta
        with self.assertRaises(ValueError):
            graph.insert("A", before=start)
        with self.assertRaises(ValueError):
            graph.insert("A", after=end)

    def test_boundary_insertion_skips_internal_edges(self):
        graph = self.graph
        graph.delete("seq:0-4", stack=True)
        graph.delete("seq:12-16", stack=True)
        site = graph.locus(6, 8)
        graph.add_annotation(site, "site")
        original = self.sequences([graph])[0]
        self.assertEqual(len(original), 4)
        graph.insert("AC", after=graph.start())
        graph.insert("GT", before=graph.end())
        self.assertEqual(
            self.sequences([graph])[0], sorted("AC" + s + "GT" for s in original)
        )
        self.assertEqual([a.name for a in graph.annotations], ["site"])
        self.assertEqual(graph.annotations[0].locus.start(), site.start())
        self.assertEqual(graph.annotations[0].locus.end(), site.end())

    def test_unequal_routes_remain_distinct_at_equal_offsets(self):
        self.graph.replace("seq:6-8", "T", stack=True)
        cut = self.cut.on(self.graph)
        fork = cut + 2
        self.assertEqual(len(fork + 3), 2)
        self.assertEqual(fork + 3, cut + 5)
        with self.assertRaises(IndexError):
            fork + 10
