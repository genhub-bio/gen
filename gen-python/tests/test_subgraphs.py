"""Subgraph extraction, top-strand cuts and overlap endpoints."""

from gen import SuperPosition

from test_api import RepositoryTestCase


class CircularFragmentTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGG", name="ring", circular=True
        )

    def test_chunks_stitch_back_in_path_order(self):
        pieces = self.graph.chunks([4, 8], new_sample=["left", "middle", "right"])
        self.assertEqual(
            [piece[:].sequence for piece in pieces], ["AAAA", "CCCC", "GGGG"]
        )
        for piece in pieces:
            self.assertTrue((piece[-1] + 1).is_sink)
        self.assertIn(self.graph[0], (self.graph[-1] + 1).positions)
        joined = self.repository.stitch(pieces, "rebuilt", "whole")
        self.assertEqual(list(map(str, joined.all_sequences())), ["AAAACCCCGGGG"])

    def test_stitch_subgraph_and_locus_from_circle(self):
        piece = self.graph.subgraph("piece", 2, 6)
        joined = self.repository.stitch([piece, self.graph[8:11]], "joined", "parts")
        self.assertEqual(list(map(str, joined.all_sequences())), ["AACCGGG"])

    def test_chunks_preserve_variants_across_multiple_blocks(self):
        self.graph.add_variant((self.graph[4], self.graph[7]), "TT")
        pieces = self.graph.chunks([2, 10], new_name=["left", "middle", "right"])
        self.assertCountEqual(
            map(str, pieces[1].all_sequences()), ["AACCCCGG", "AATTGG"]
        )
        joined = self.repository.stitch(pieces, "rebuilt", "whole")
        self.assertCountEqual(
            map(str, joined.all_sequences()), ["AAAACCCCGGGG", "AAAATTGGGG"]
        )


class SubgraphTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGG", name="seq", sample="parent"
        )
        self.original = self.graph[4:8]
        self.alternative = self.graph.add_variant(
            (self.original.start, self.original.end), "AT"
        ).locus
        self.starts = self.original.start | self.alternative.start
        self.ends = self.original.end | self.alternative.end

    def test_subgraph_superpositions_keep_routes_and_reference(self):
        operations = len(self.repository.get_operations())
        piece = self.graph.subgraph("arms", self.starts, self.ends)
        self.assertEqual(len(self.repository.get_operations()), operations + 1)
        self.assertCountEqual(map(str, piece.all_sequences()), ["AT", "CCCC"])
        self.assertEqual(piece[:].sequence, "CCCC")
        self.assertEqual(piece[0], self.original.start)
        self.assertEqual(piece.start, self.starts)
        self.assertEqual(piece.end, self.ends)

        # The persisted fragment should splice just like the same pair of endpoints.
        for name, donor, span in [
            ("stored", piece, None),
            ("direct", self.graph, (self.starts, self.ends)),
        ]:
            target = self.repository.import_sequence("GA", name=name)
            target.splice(donor, span, after=target[0])
            self.assertEqual(target[:].sequence, "GCCCCA")
            self.assertCountEqual(map(str, target.all_sequences()), ["GATA", "GCCCCA"])

    def test_subgraph_mixed_and_open_boundaries(self):
        for name, start, end, expected in [
            ("fork", self.graph[2], self.ends, ["AACCCC", "AAAT"]),
            ("join", self.starts, self.graph[9], ["CCCCGG", "ATGG"]),
            ("prefix", None, self.ends, ["AAAACCCC", "AAAAAT"]),
            ("suffix", self.starts, None, ["CCCCGGGG", "ATGGGG"]),
        ]:
            with self.subTest(name=name):
                piece = self.graph.subgraph(name, start, end)
                self.assertEqual(piece[:].sequence, expected[0])
                self.assertCountEqual(map(str, piece.all_sequences()), expected)

    def test_relabel_subgraph_copies_clipped_annotations_on_both_arms(self):
        self.graph.add_annotation(self.graph[2:10], "spanning", "features")
        self.graph.add_annotation(self.alternative, "other", "features")
        self.graph.add_annotation(self.graph[:2], "outside")
        piece = self.graph.subgraph("copy", self.starts, self.ends, relabel_nodes=True)
        self.assertEqual(piece[:].sequence, "CCCC")
        self.assertEqual(
            (piece[0].node._sequence_start, piece[0].node._sequence_end), (4, 8)
        )
        self.assertNotEqual(piece[0].node._id, self.original.start.node._id)
        self.assertCountEqual(
            [(a.track, a.name, a.locus.sequence) for a in piece.annotations],
            [("features", "..spanning..", "CCCC"), ("features", "other", "AT")],
        )
        for feature in piece.annotations:
            self.assertIn(feature.locus.start, piece.start.positions)
        self.graph.splice(piece, before=self.graph.sink)
        self.assertEqual(self.graph[:].sequence, "AAAACCCCGGGGCCCC")
        self.assertEqual(len(list(self.graph.all_sequences())), 4)

    def test_relabel_subgraph_with_integer_bounds_keeps_internal_routes(self):
        piece = self.graph.subgraph("integers", 3, 9, relabel_nodes=True)
        self.assertEqual(piece[:].sequence, "ACCCCG")
        self.assertCountEqual(map(str, piece.all_sequences()), ["ACCCCG", "AATG"])
        self.assertEqual(piece[0].node._id, piece[-1].node._id)
        self.assertNotEqual(piece[0].node._id, self.graph[3].node._id)

    def test_subgraph_off_reference_keeps_only_selected_routes(self):
        piece = self.graph.subgraph(
            "side", self.alternative.start, self.graph[9], relabel_nodes=True
        )
        self.assertEqual(list(map(str, piece.all_sequences())), ["ATGG"])
        with self.assertRaisesRegex(ValueError, "no current path"):
            piece[:]

    def test_subgraph_unreachable_arm_rolls_back(self):
        operations = len(self.repository.get_operations())
        with self.assertRaises(ValueError):
            self.graph.subgraph("retry", self.starts, self.original.end)
        self.assertEqual(len(self.repository.get_operations()), operations)
        piece = self.graph.subgraph("retry", self.starts, self.ends)
        self.assertEqual(piece[:].sequence, "CCCC")


class ChunksTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGGTTTT", name="seq", sample="parent"
        )
        self.cut = self.graph.locus(4, 5).start

    def sequences(self, pieces):
        return [sorted(map(str, piece.all_sequences())) for piece in pieces]

    def test_subgraph_of_nested_ends_points_to_the_sentinels(self):
        graph = self.graph
        graph.add_insertion("GG", after=graph.source)
        graph.add_insertion("CC", before=graph.sink)
        with self.assertRaisesRegex(ValueError, r"graph\.source"):
            graph.subgraph("starts", graph.start, graph[5])
        with self.assertRaisesRegex(ValueError, r"graph\.sink"):
            graph.subgraph("ends", graph[5], graph.end)
        whole = graph.subgraph("whole", graph.source, graph.sink)
        self.assertEqual(self.sequences([whole]), self.sequences([graph]))

    def test_insert_beside_start_and_end_lands_inside_the_graph(self):
        graph = self.graph
        graph.insert("G", after=graph.start)
        graph.insert("C", before=graph.end)
        self.assertEqual(self.sequences([graph]), [["AGAAACCCCGGGGTTTCT"]])

    def test_boundary_positions(self):
        graph = self.graph
        start, end = graph.source, graph.sink
        self.assertTrue(start.is_source and end.is_sink)
        self.assertFalse(start.is_sink or end.is_source)
        self.assertEqual((start.node.sequence, end.node.sequence), ("", ""))
        locus = graph.locus(0, 16)
        self.assertFalse(locus.start.is_source or locus.end.is_sink)
        self.assertEqual(start + 1, locus.start)
        self.assertEqual(end - 1, locus.end)
        self.assertEqual((start + 1) - 1, start)
        self.assertEqual((end - 1) + 1, end)
        self.assertEqual(start + 17, end)
        self.assertEqual((graph.start, graph.end), (graph[0], graph[-1]))
        self.assertIn(graph[0], graph.start)
        self.assertIn(graph[-1], graph.end)
        self.assertNotIn(graph[1], graph.start)
        self.assertNotIn(graph.source, graph.start)
        for point, delta in [(start, -1), (end, 1), (start, 18)]:
            with self.assertRaises(IndexError):
                point + delta
        with self.assertRaises(ValueError):
            graph.insert("A", before=start)
        with self.assertRaises(ValueError):
            graph.insert("A", after=end)

    def test_boundary_insertion_skips_internal_edges(self):
        graph = self.graph
        graph.add_bypass((graph[0], graph[3]))
        graph.add_bypass((graph[12], graph[15]))
        site = graph.locus(6, 8)
        graph.add_annotation(site, "site")
        original = self.sequences([graph])[0]
        self.assertEqual(len(original), 4)
        graph.insert("AC", after=graph.source)
        graph.insert("GT", before=graph.sink)
        self.assertEqual(
            self.sequences([graph])[0], sorted("AC" + s + "GT" for s in original)
        )
        self.assertEqual([a.name for a in graph.annotations], ["site"])
        self.assertEqual(graph.annotations[0].locus.start, site.start)
        self.assertEqual(graph.annotations[0].locus.end, site.end)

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
        self.graph.add_variant((self.graph[6], self.graph[7]), "TT")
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
                [("first", "A"), ("span..", "AA")],
            )
            self.assertEqual(
                [(a.name, a.locus.sequence) for a in right.annotations],
                [("..span", "CC")],
            )
        self.graph.add_annotation(self.graph.locus(1, 2), "later")
        self.assertNotIn("later", [a.name for a in left.annotations])

    def test_shared_subgraph_keeps_the_complete_inherited_feature(self):
        bridge = self.graph.add_annotation(self.graph[2:10], "bridge")
        child = self.graph.subgraph("child", 4, 8)
        (inherited,) = child.annotations
        self.assertEqual(inherited.id, bridge.id)
        self.assertEqual(inherited.name, "bridge")
        self.assertEqual(inherited.locus, bridge.locus)
        self.assertNotIn("..bridge", str(child.plot(renderer="text", detail="full")))

    def test_clipped_names_follow_feature_strand_and_persist_across_copies(self):
        region = self.graph[2:10]
        self.graph.add_annotation(region, "forward")
        self.graph.add_annotation(region.reverse_complement(), "reverse")
        self.graph.add_annotation(self.graph[4:8], "exact")
        left, middle, right = self.graph.chunks(
            [4, 8], new_name=["left", "middle", "right"]
        )
        self.assertCountEqual(
            [a.name for a in left.annotations], ["forward..", "..reverse"]
        )
        self.assertCountEqual(
            [a.name for a in right.annotations], ["..forward", "reverse.."]
        )
        self.assertCountEqual(
            [a.name for a in middle.annotations],
            ["..forward..", "..reverse..", "exact"],
        )
        rendered = str(middle.plot(renderer="text", detail="full", rows=20))
        self.assertIn("..forward..", rendered)
        self.assertIn("..reverse..", rendered)
        copied = middle.subgraph("nested", 1, 3, relabel_nodes=True)
        self.assertCountEqual(
            [a.name for a in copied.annotations],
            ["..forward..", "..reverse..", "..exact.."],
        )
        self.assertCountEqual(
            [a.name for a in self.graph.annotations], ["forward", "reverse", "exact"]
        )

    def test_whole_segments_outside_a_copy_mark_the_lost_end(self):
        self.graph.insert("TA", before=self.graph[4])
        locus = self.graph[2:8]
        self.graph.add_annotation(locus, "forward")
        self.graph.add_annotation(locus.reverse_complement(), "reverse")
        child = self.graph.subgraph("child", 4, 8, relabel_nodes=True)
        self.assertCountEqual(
            [a.name for a in child.annotations], ["..forward", "reverse.."]
        )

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
            [region.reverse_complement().start],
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
        self.graph.add_variant((self.graph[6], self.graph[7]), "T")
        with self.assertRaisesRegex(ValueError, "unbranched"):
            self.graph.chunks([region], new_sample=["a", "b"])

    def test_later_invalid_span_rolls_back_first_piece(self):
        before = len(self.repository.get_operations())
        with self.assertRaises(ValueError):
            self.graph.chunks(
                [self.cut, self.graph.locus(2, 3).start], new_sample=["a", "b", "c"]
            )
        self.assertEqual(len(self.repository.get_operations()), before)
        self.graph.chunks([], new_sample="a")

    def test_unequal_routes_remain_distinct_at_equal_offsets(self):
        self.graph.add_variant((self.graph[6], self.graph[7]), "T")
        cut = self.cut.on(self.graph)
        fork = cut + 2
        self.assertEqual(len(fork + 3), 2)
        self.assertEqual(fork + 3, cut + 5)
        with self.assertRaises(IndexError):
            fork + 10

    def test_unambiguous_edge_inside_overlap(self):
        self.graph.replace((self.graph[6], self.graph[7]), "TT")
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
        self.graph.add_variant((self.graph[0], self.graph[1]), "TT")
        self.graph.add_variant((self.graph[14], self.graph[-1]), "AA")
        pieces = self.graph.chunks([self.cut], new_sample=["left", "right"])
        self.assertEqual(
            self.sequences(pieces),
            [["AAAA", "TTAA"], ["CCCCGGGGTTAA", "CCCCGGGGTTTT"]],
        )
        numeric = self.graph.chunks([4], new_sample=["first", "last"])
        self.assertEqual(self.sequences(numeric), self.sequences(pieces))
        start, end = self.graph.source, self.graph.sink
        for bases, stepped, outermost in [
            (self.graph.start, start + 1, self.graph[0]),
            (self.graph.end, end - 1, self.graph[-1]),
        ]:
            self.assertIsInstance(bases, SuperPosition)
            self.assertEqual(bases, stepped)
            self.assertEqual(len(bases), 2)
            self.assertIn(outermost, bases)
            self.assertIn(bases, bases)
            self.assertNotIn(bases, outermost)
            self.assertNotIn(self.cut, bases)
            with self.assertRaises(TypeError):
                0 in bases
        prefix = self.graph.subgraph("prefix", start, self.cut)
        suffix = self.graph.subgraph("suffix", self.cut, end)
        self.assertEqual(
            self.sequences([prefix, suffix]),
            [["AAAAC", "TTAAC"], ["CCCCGGGGTTAA", "CCCCGGGGTTTT"]],
        )
