import gen

from test_api import FIXTURES, RepositoryTestCase


def sequences(graph):
    return sorted(map(str, graph.all_sequences()))


class SpliceTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AATT", name="target", sample="one"
        )
        self.insert = self.repository.import_sequence(
            "CCGG", name="source", sample="two"
        )

    def test_splice_routes_and_annotations(self):
        self.insert.add_annotation(self.insert.locus(1, 3), "inside", "features")
        self.insert.insert("A", after=self.insert.start(), stack=True)
        self.insert.insert("T", before=self.insert.end(), stack=True)
        original = sequences(self.insert)
        self.assertEqual(len(original), 4)
        self.graph.splice(
            self.insert,
            before=self.graph.locus(2, 3).start(),
            update_path=True,
        )
        self.assertEqual(
            sequences(self.graph), sorted("AA" + text + "TT" for text in original)
        )
        self.assertEqual(self.graph.locus(0, 8).sequence, "AACCGGTT")
        self.assertEqual(sequences(self.insert), original)
        for graph in (self.graph, self.insert):
            (feature,) = graph.annotations
            self.assertEqual(
                (feature.name, feature.track, feature.locus.sequence),
                ("inside", "features", "CG"),
            )

    def test_splice_repeated_at_boundaries(self):
        self.graph.splice(self.insert, after=self.graph.start())
        with self.assertRaisesRegex(ValueError, "seamless"):
            self.graph.splice(self.insert, before=self.graph.end())
        self.assertEqual(sequences(self.graph), ["CCGGAATT"])

    def test_rejoin_preserves_node_positions_and_inherited_annotations(self):
        self.graph.add_annotation(self.graph.locus(1, 3), "middle")
        self.graph.add_annotation(self.graph.locus(3, 4), "last")
        original = self.graph.locus(0, 4)
        left, middle, right = self.graph.chunks(
            [original[1], original[2]], new_sample=["left", "middle", "right"]
        )
        left.splice(middle, before=left.end(), update_path=True)
        left.splice(right, before=left.end(), update_path=True)
        self.assertEqual(sequences(left), ["AATT"])
        joined = left.locus(0, 4)
        self.assertEqual(joined.sequence, "AATT")
        for index in range(4):
            self.assertEqual(joined[index], original[index])
            self.assertEqual(original[index].on(left), original[index])
        self.assertEqual(
            sorted((a.name, a.locus.sequence) for a in left.annotations),
            [("last", "T"), ("middle", "AT")],
        )

    def test_prepend_seamless_slice(self):
        left, right = self.graph.chunks(
            [self.graph.locus(2, 3).start()], new_sample=["left", "right"]
        )
        right.splice(left, after=right.start())
        self.assertEqual(sequences(right), ["AATT"])

    def test_shared_node_rejects_gaps_and_overlaps(self):
        cut = self.graph.locus(2, 3).start()
        for offset in (1, 2):
            left, right = self.graph.chunks(
                [self.graph.locus(offset, offset + 1)],
                new_sample=[f"left{offset}", f"right{offset}"],
            )
            original = sequences(left)
            with self.assertRaisesRegex(ValueError, "seamless"):
                left.splice(right, before=left.end(), update_path=True)
            self.assertEqual(sequences(left), original)
        left, _, right = self.graph.chunks(
            [cut, cut + 1], new_sample=["left", "middle", "right"]
        )
        with self.assertRaisesRegex(ValueError, "seamless"):
            left.splice(right, before=left.end(), stack=True)

    def test_shared_middle_requires_both_seams(self):
        original = self.graph.locus(0, 4)
        _, middle, _ = self.graph.chunks(
            [original[1], original[3]], new_sample=["left", "middle", "right"]
        )
        for left, right in [(0, 2), (1, 3)]:
            with self.assertRaisesRegex(ValueError, "seamless"):
                self.graph.splice(middle, after=original[left], before=original[right])
        self.graph.splice(
            middle, after=original[0], before=original[3], update_path=True
        )
        self.assertEqual(sequences(self.graph), ["AATT"])
        self.assertEqual(self.graph.locus(0, 4).sequence, "AATT")

    def test_splice_library(self):
        library = self.repository.import_library(
            "lib",
            [
                [gen.Sequence(text, text) for text in column]
                for column in (["AC", "CA"], ["GG", "TT"])
            ],
        )
        self.graph.splice(library, before=self.graph.end())
        self.assertEqual(
            sequences(self.graph),
            ["AATTACGG", "AATTACTT", "AATTCAGG", "AATTCATT"],
        )
        self.assertEqual(
            sorted((a.name, a.locus.sequence) for a in self.graph.annotations),
            [(text, text) for text in ("AC", "CA", "GG", "TT")],
        )

    def test_splice_preserves_reference_coordinates(self):
        position = self.graph.locus(2, 3).start()
        self.graph.splice(self.insert, before=position)
        self.assertEqual(self.graph.locus(0, 4).sequence, "AATT")
        self.assertEqual(self.graph.locus(2, 3).start(), position)
        self.assertEqual(sequences(self.graph), ["AACCGGTT"])

    def test_splice_excludes_file_annotations(self):
        source = self.repository.import_fasta(str(FIXTURES / "simple.fa"))[0]
        self.repository.import_annotations(str(FIXTURES / "simple.gff"), name="genes")
        source.add_annotation(source.locus(0, 2), "stored")
        self.assertIn("genes", [a.track for a in source.annotations])
        self.graph.splice(source, before=self.graph.end())
        self.assertEqual([a.name for a in self.graph.annotations], ["stored"])

    def test_update_path_rejects_site_off_reference(self):
        alternative = self.graph.insert("GC", after=self.graph.start(), stack=True)
        before = sequences(self.graph)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.graph.splice(self.insert, before=alternative.end(), update_path=True)
        self.assertEqual(sequences(self.graph), before)

    def test_update_path_requires_insert_reference(self):
        alternative = self.insert.insert(
            "AGT", after=self.insert.locus(0, 1).start(), stack=True
        )
        piece = self.insert.subgraph(
            "piece", alternative.start(), self.insert.locus(3, 4).end()
        )
        with self.assertRaisesRegex(ValueError, "insert has no current path"):
            self.graph.splice(piece, before=self.graph.end(), update_path=True)
        self.assertEqual(sequences(self.graph), ["AATT"])
        self.graph.splice(piece, before=self.graph.end())
        self.assertEqual(sequences(self.graph), ["AATTAGTCGG"])

    def test_update_path_uses_reference_even_after_a_default_splice(self):
        extra = self.repository.import_sequence("AG", name="extra", sample="extra")
        self.insert.splice(extra, after=self.insert.start())
        self.graph.splice(self.insert, before=self.graph.end(), update_path=True)
        self.assertEqual(self.graph.locus(0, 8).sequence, "AATTCCGG")
        self.assertEqual(sequences(self.graph), ["AATTAGCCGG"])

    def test_splice_requires_a_keyword_site(self):
        point = self.graph.locus(1, 2).start()
        with self.assertRaises(TypeError):
            self.graph.splice(self.insert, point)
        with self.assertRaisesRegex(TypeError, "pass after= or before="):
            self.graph.splice(self.insert)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, before=point, after=point)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, before=self.graph.start())
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, after=self.graph.end())
        self.assertEqual(sequences(self.graph), ["AATT"])

    def test_stack_splice_after_keeps_original_route(self):
        self.graph.splice(self.insert, after=self.graph.locus(0, 2).end(), stack=True)
        self.assertEqual(sequences(self.graph), ["AACCGGTT", "AATT"])

    def test_splice_after_superposition(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.replace(original, "GG", stack=True)
        self.graph.splice(self.insert, after=original.end() | alternative.end())
        self.assertEqual(sequences(self.graph), ["AATCCGGT", "AGGCCGGT"])

    def test_update_path_rejects_multiple_reference_sites(self):
        points = self.graph.locus(0, 1).start() | self.graph.locus(2, 3).start()
        for side in ("before", "after"):
            with self.subTest(side=side):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    self.graph.splice(self.insert, update_path=True, **{side: points})
                self.assertEqual(sequences(self.graph), ["AATT"])
                self.assertEqual(self.graph.locus(0, 4).sequence, "AATT")

    def test_update_path_superposition_selects_reference_arm(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.replace(original, "GG", stack=True)
        self.graph.splice(
            self.insert, after=original.end() | alternative.end(), update_path=True
        )
        self.assertEqual(self.graph.locus(0, 8).sequence, "AATCCGGT")
        self.assertEqual(sequences(self.graph), ["AATCCGGT", "AGGCCGGT"])

    def test_splice_after_fork_and_before_join(self):
        left = self.graph.locus(0, 1).start()
        right = self.graph.locus(3, 4).start()
        self.graph.replace(self.graph.locus(1, 3), "GG", stack=True)
        self.graph.splice(self.insert, after=left, update_path=True)
        second = self.repository.import_sequence("CCGG", name="extra", sample="extra")
        self.graph.splice(second, before=right, update_path=True)
        self.assertEqual(self.graph.locus(0, 12).sequence, "ACCGGATCCGGT")
        self.assertEqual(
            sequences(self.graph),
            ["ACCGGATCCGGT", "ACCGGGGCCGGT"],
        )

    def test_splice_repeated_after_same_base(self):
        point = self.graph.locus(0, 2).end()
        self.graph.splice(self.insert, after=point, update_path=True)
        with self.assertRaisesRegex(ValueError, "seamless"):
            self.graph.splice(self.insert, after=point, update_path=True)
        self.assertEqual(self.graph.locus(0, 8).sequence, "AACCGGTT")
        self.assertEqual(sequences(self.graph), ["AACCGGTT"])

    def test_splice_only_before_alternative(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.replace(original, "GG", stack=True)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, before=original.start())
        self.graph.splice(self.insert, before=alternative.start())
        self.assertEqual(sequences(self.graph), ["AATT", "ACCGGGGT"])

    def test_splice_before_shared_join_preserves_unrelated_route(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        target = graph.search("IJ", sequence_kind="exact")[0]
        graph.splice(self.insert, before=target.start())
        self.assertEqual(
            sequences(graph),
            ["ABCDCCGGIJKL", "ABCDGHKL", "ABEFCCGGIJKL"],
        )

    def test_splice_targets_one_copy_of_duplicated_node(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif_split_alt.gfa"))
        predecessor = graph.search("CD", sequence_kind="exact")[0]
        target = next(
            hit
            for hit in graph.search("IJ", sequence_kind="exact")
            if hit.start() - 1 == predecessor.end()
        )
        graph.splice(self.insert, before=target.start(), update_path=True)
        self.assertEqual(graph.locus(0, 12).sequence, "ABCDCCGGIJKL")
        self.assertEqual(
            sequences(graph),
            ["ABCDCCGGIJKL", "ABCDGHKL", "ABCDxyKL", "ABEFIJKL"],
        )

    def test_substitute_inside_node_preserves_reference(self):
        self.graph.splice(
            self.insert,
            after=self.graph.locus(0, 1).end(),
            before=self.graph.locus(3, 4).start(),
        )
        self.assertEqual(sequences(self.graph), ["ACCGGT"])
        self.assertEqual(self.graph.locus(0, 4).sequence, "AATT")

    def test_stacked_substitution_keeps_both_routes(self):
        self.graph.splice(
            self.insert,
            after=self.graph.locus(0, 1).end(),
            before=self.graph.locus(3, 4).start(),
            stack=True,
            update_path=True,
        )
        self.assertEqual(sequences(self.graph), ["AATT", "ACCGGT"])
        self.assertEqual(self.graph.locus(0, 6).sequence, "ACCGGT")

    def test_substitute_across_bubble(self):
        left = self.graph.locus(0, 1).start()
        right = self.graph.locus(3, 4).start()
        self.graph.replace(self.graph.locus(1, 3), "GG", stack=True)
        self.graph.splice(self.insert, after=left, before=right, update_path=True)
        self.assertEqual(sequences(self.graph), ["ACCGGT"])
        self.assertEqual(self.graph.locus(0, 6).sequence, "ACCGGT")

    def test_substitute_whole_graph(self):
        self.graph.splice(
            self.insert,
            after=self.graph.start(),
            before=self.graph.end(),
            update_path=True,
        )
        self.assertEqual(sequences(self.graph), ["CCGG"])
        self.assertEqual(self.graph.locus(0, 4).sequence, "CCGG")

    def test_substitute_adjacent_flanks(self):
        self.graph.splice(
            self.insert,
            after=self.graph.locus(0, 2).end(),
            before=self.graph.locus(2, 4).start(),
        )
        self.assertEqual(sequences(self.graph), ["AACCGGTT"])

    def test_substitute_rejects_branch_escaping_interval(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        left = graph.search("CD", sequence_kind="exact")[0].end()
        right = graph.search("IJ", sequence_kind="exact")[0].start()
        original = sequences(graph)
        with self.assertRaises(ValueError):
            graph.splice(self.insert, after=left, before=right)
        self.assertEqual(sequences(graph), original)

    def test_splice_rejects_shared_nodes_without_a_seam(self):
        duplicate = self.graph.sample.copy("duplicate")[0]
        with self.assertRaisesRegex(ValueError, "seamless"):
            duplicate.splice(self.graph, before=duplicate.end(), update_path=True)
        with self.assertRaisesRegex(ValueError, "seamless"):
            self.graph.splice(self.graph, after=self.graph.start())
        self.assertEqual(sequences(duplicate), ["AATT"])

    def test_substitute_from_multiple_arms_updates_one_reference(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        first = graph.search("CD", sequence_kind="exact")[0]
        second = graph.search("EF", sequence_kind="exact")[0]
        right = graph.search("KL", sequence_kind="exact")[0]
        graph.splice(
            self.insert,
            after=first.end() | second.end(),
            before=right.start(),
            update_path=True,
        )
        self.assertEqual(sequences(graph), ["ABCDCCGGKL", "ABEFCCGGKL"])
        self.assertEqual(graph.locus(0, 10).sequence, "ABCDCCGGKL")

    def test_substitute_with_branched_insert_and_annotations(self):
        self.insert.add_annotation(self.insert.locus(1, 3), "inside")
        self.insert.insert("T", before=self.insert.end(), stack=True)
        self.graph.splice(
            self.insert,
            after=self.graph.start(),
            before=self.graph.locus(2, 3).start(),
            update_path=True,
        )
        self.assertEqual(sequences(self.graph), ["CCGGTT", "CCGGTTT"])
        self.assertEqual(self.graph.locus(0, 6).sequence, "CCGGTT")
        self.assertEqual(self.graph.annotations[0].locus.sequence, "CG")

    def test_seamless_join_cannot_hide_an_internal_collision(self):
        left, right = self.graph.chunks(
            [self.graph.locus(2, 3).start()], new_sample=["left", "right"]
        )
        left.splice(self.insert, after=left.start())
        right.splice(self.insert, before=right.end())
        with self.assertRaisesRegex(ValueError, "seamless"):
            left.splice(right, before=left.end())
        self.assertEqual(sequences(left), ["CCGGAA"])

    def test_one_seamless_side_and_one_unrelated_side_is_rejected(self):
        left, right = self.graph.chunks(
            [self.graph.locus(2, 3).start()], new_sample=["left", "right"]
        )
        left.splice(self.insert, before=left.end(), update_path=True)
        with self.assertRaisesRegex(ValueError, "seamless"):
            left.splice(right, before=left.locus(2, 3).start())
        self.assertEqual(sequences(left), ["AACCGG"])

    def test_update_path_after_graph_only_append(self):
        second = self.repository.import_sequence("GC", name="second", sample="three")
        self.graph.splice(self.insert, before=self.graph.end())
        self.graph.splice(second, before=self.graph.end(), update_path=True)
        self.assertEqual(self.graph.locus(0, 6).sequence, "AATTGC")
        self.assertEqual(sequences(self.graph), ["AATTCCGGGC"])

    def test_update_path_after_graph_only_insertion(self):
        second = self.repository.import_sequence("GC", name="second", sample="three")
        point = self.graph.locus(1, 2).end()
        self.graph.splice(self.insert, after=point)
        self.graph.splice(second, after=point, update_path=True)
        self.assertEqual(self.graph.locus(0, 6).sequence, "AAGCTT")
        self.assertEqual(sequences(self.graph), ["AAGCCCGGTT"])

    def test_copy_two_slices_of_one_feature_into_another_graph(self):
        self.graph.add_annotation(self.graph.locus(1, 3), "middle")
        left, right = self.graph.chunks(
            [self.graph.locus(2, 3).start()], new_sample=["left", "right"]
        )
        for piece in (left, right):
            self.insert.splice(piece, before=self.insert.end())
        self.assertEqual(sequences(self.insert), ["CCGGAATT"])
        self.assertEqual(
            sorted(a.locus.sequence for a in self.insert.annotations), ["A", "T"]
        )
