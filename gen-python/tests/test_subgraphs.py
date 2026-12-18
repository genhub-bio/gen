"""Top-strand cuts and overlap endpoints."""

from gen import SuperPosition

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

    def test_locus_overlaps(self):
        regions = [self.graph.locus(4, 6), self.graph.locus(8, 11)]
        pieces = self.graph.chunks(regions, new_sample=["a", "b", "c"])
        self.assertEqual(
            self.sequences(pieces), [["AAAACC"], ["CCCCGGG"], ["GGGGTTTT"]]
        )
        pieces = self.graph.chunks(
            [self.graph.locus(4, 5)], new_sample=["x", "y"], new_name=["left", "right"]
        )
        self.assertEqual(self.sequences(pieces), [["AAAAC"], ["CCCCGGGGTTTT"]])
        self.assertEqual(
            [(p.sample.name, p.name) for p in pieces], [("x", "left"), ("y", "right")]
        )

    def test_chunk_destinations(self):
        pieces = self.graph.chunks(
            [4, 8], new_sample="pieces", new_name=["left", "middle", "right"]
        )
        self.assertEqual([p.name for p in pieces], ["left", "middle", "right"])
        self.assertEqual(self.sequences(pieces), [["AAAA"], ["CCCC"], ["GGGGTTTT"]])
        named = self.graph.chunks([self.cut], new_name=["prefix", "suffix"])
        self.assertEqual(
            [(p.sample.name, p.name) for p in named],
            [("parent", "prefix"), ("parent", "suffix")],
        )
        self.assertEqual(self.sequences(named), [["AAAA"], ["CCCCGGGGTTTT"]])
        separate = self.graph.chunks([4], new_sample=["S1", "S2"])
        self.assertEqual(
            [(p.sample.name, p.name) for p in separate], [("S1", "seq"), ("S2", "seq")]
        )
        self.assertEqual(separate[1].locus(0, 4).sequence, "CCCC")

    def test_integer_cut_at_join_uses_current_path_predecessor(self):
        self.graph.replace("seq:6-8", "TT", stack=True)
        path = self.graph.locus(0, 16)
        self.assertIsInstance(path[8] - 1, SuperPosition)
        left, right = self.graph.chunks([8], new_sample=["left", "right"])
        self.assertEqual(left.locus(0, 8).sequence, path[:8].sequence)
        self.assertEqual(right.locus(0, 8).sequence, path[8:].sequence)

    def test_empty_breakpoints(self):
        for sample in ("single", ["listed"]):
            (piece,) = self.graph.chunks([], new_sample=sample)
            self.assertEqual(piece.name, "seq")
            self.assertEqual(self.sequences([piece]), self.sequences([self.graph]))

    def test_renamed_chunks_copy_clipped_annotations(self):
        self.graph.add_annotation(self.graph.locus(2, 6), "span")
        self.graph.add_annotation(self.graph.locus(1, 2), "first")
        for sample, cuts in [("integer", [4]), ("position", [self.cut])]:
            left, right = self.graph.chunks(
                cuts, new_sample=sample, new_name=["left", "right"]
            )
            self.assertEqual(
                sorted((a.name, a.locus.sequence) for a in left.annotations),
                [("first", "A"), ("span", "AA")],
            )
            self.assertEqual(
                [(a.name, a.locus.sequence) for a in right.annotations],
                [("span", "CC")],
            )
        self.graph.add_annotation(self.graph.locus(1, 2), "later")
        self.assertNotIn("later", [a.name for a in left.annotations])

    def test_invalid_destinations(self):
        for kwargs in [
            {},
            {"new_sample": "pieces"},
            {"new_sample": ["one"]},
            {"new_sample": ["same", "same"]},
            {"new_name": ["one"]},
            {"new_sample": "pieces", "new_name": ["dup", "dup"]},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.graph.chunks([4], **kwargs)
        with self.assertRaises(TypeError):
            self.graph.chunks([4], new_name="name")

    def test_existing_destination_rolls_back_named_chunks(self):
        self.repository.import_sequence("GG", name="taken", sample="pieces")
        for cuts in ([4], [self.cut]):
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.graph.chunks(cuts, new_sample="pieces", new_name=["free", "taken"])
        pieces = self.graph.chunks([4], new_sample="pieces", new_name=["free", "other"])
        self.assertEqual([piece.name for piece in pieces], ["free", "other"])

    def test_invalid_breakpoints(self):
        region = self.graph.locus(4, 6)
        for points in ([region, self.cut], [4, self.cut], [True]):
            with self.assertRaises(TypeError):
                self.graph.chunks(
                    points, new_sample=[f"p{i}" for i in range(len(points) + 1)]
                )
        for points in (
            [8, 4],
            [4, 4],
            [0],
            [16],
            [17],
            [region.reverse_complement().start()],
        ):
            with self.assertRaises(ValueError):
                self.graph.chunks(
                    points, new_sample=[f"p{i}" for i in range(len(points) + 1)]
                )
        with self.assertRaisesRegex(ValueError, "top-strand"):
            self.graph.chunks([region.reverse_complement()], new_sample=["a", "b"])
        with self.assertRaisesRegex(ValueError, "separate samples"):
            self.graph.chunks([region], new_sample="pieces", new_name=["a", "b"])
        with self.assertRaisesRegex(ValueError, "traversal order"):
            self.graph.chunks([region, region], new_sample=["a", "b", "c"])

    def test_reject_bubble_inside_overlap(self):
        region = self.graph.locus(4, 9)
        self.graph.replace("seq:6-8", "T", stack=True)
        with self.assertRaisesRegex(ValueError, "unbranched"):
            self.graph.chunks([region], new_sample=["a", "b"])

    def test_later_invalid_span_rolls_back_first_piece(self):
        before = len(self.repository.get_operations())
        with self.assertRaises(ValueError):
            self.graph.chunks(
                [self.cut, self.graph.locus(2, 3).start()], new_sample=["a", "b", "c"]
            )
        self.assertEqual(len(self.repository.get_operations()), before)
        self.graph.chunks([], new_sample="a")

    def test_unequal_routes_remain_distinct_at_equal_offsets(self):
        self.graph.replace("seq:6-8", "T", stack=True)
        cut = self.cut.on(self.graph)
        fork = cut + 2
        self.assertEqual(len(fork + 3), 2)
        self.assertEqual(fork + 3, cut + 5)
        with self.assertRaises(IndexError):
            fork + 10

    def test_unambiguous_edge_inside_overlap(self):
        self.graph.replace("seq:6-8", "TT")
        pieces = self.graph.chunks(
            [self.graph.locus(self.cut, self.cut.on(self.graph) + 4)],
            new_sample=["left", "right"],
        )
        self.assertEqual(self.sequences(pieces), [["AAAACCTTG"], ["CCTTGGGGTTTT"]])

    def test_inherited_annotations(self):
        self.graph.add_annotation(self.graph.locus(1, 3), "left")
        self.graph.add_annotation(self.graph.locus(6, 8), "right")
        left, right = self.graph.chunks([self.cut], new_sample=["left", "right"])
        self.assertEqual([a.name for a in left.annotations], ["left"])
        self.assertEqual([a.name for a in right.annotations], ["right"])
        self.graph.add_annotation(self.graph.locus(9, 11), "later")
        self.assertEqual(sorted(a.name for a in right.annotations), ["later", "right"])
        child = self.graph.subgraph("integer", 0, 4)
        self.assertEqual([a.name for a in child.annotations], ["left"])

    def test_terminal_branches(self):
        self.graph.replace("seq:0-2", "TT", stack=True)
        self.graph.replace("seq:14-16", "AA", stack=True)
        pieces = self.graph.chunks([self.cut], new_sample=["left", "right"])
        self.assertEqual(
            self.sequences(pieces),
            [["AAAA", "TTAA"], ["CCCCGGGGTTAA", "CCCCGGGGTTTT"]],
        )
        numeric = self.graph.chunks([4], new_sample=["first", "last"])
        self.assertEqual(self.sequences(numeric), self.sequences(pieces))
        start, end = self.graph.start(), self.graph.end()
        self.assertIsInstance(start + 1, SuperPosition)
        self.assertIsInstance(end - 1, SuperPosition)
        prefix = self.graph.subgraph("prefix", start, self.cut)
        suffix = self.graph.subgraph("suffix", self.cut, end)
        self.assertEqual(
            self.sequences([prefix, suffix]),
            [["AAAAC", "TTAAC"], ["CCCCGGGGTTAA", "CCCCGGGGTTTT"]],
        )
