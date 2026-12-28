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

    def test_span_between_steps_on_receiver_and_in_reading_order(self):
        graph = self.graph
        parent = graph.sample.copy("copy")[0]
        self.assertEqual(graph.span_between(parent[0], parent[2]), (graph[1], graph[1]))
        reverse = parent[:].reverse_complement()
        span = graph.span_between(after=reverse[0], before=reverse[3])
        self.assertEqual(span, (reverse[1], reverse[2]))
        self.assertEqual(span[0].graph, graph)
        self.assertEqual(
            graph.span_between(graph.source, graph.sink), (graph[0], graph[-1])
        )
        with self.assertRaises(ValueError):
            graph.span_between(graph[0], graph[1])
        with self.assertRaises(ValueError):
            graph.span_between(graph[2], graph[0])
        with self.assertRaises(ValueError):
            graph.span_between(graph[0], reverse[0])

    def test_span_between_branches_and_variant_routing(self):
        graph = self.graph
        left, right = graph[0], graph[3]
        variant = graph.add_variant((graph[1], graph[2]), "GC").locus
        span = graph.span_between(left, right)
        self.assertEqual(span, (graph[1] | variant[0], graph[2] | variant[1]))
        graph.add_variant(span, "G")
        self.assertEqual(graph[:].sequence, "AATT")
        self.assertEqual(sequences(graph), ["AATT", "AGCT", "AGT"])
        graph.add_bypass(span=graph.span_between(left, right))
        self.assertEqual(sequences(graph), ["AATT", "AGCT", "AGT", "AT"])
        self.assertEqual(graph[:].sequence, "AATT")

    def test_donor_span_resolves_all_saved_positions_on_donor(self):
        donor = self.insert.sample.copy("copy")[0]
        start, end = self.insert[1], self.insert[2]
        donor.insert("A", after=start)
        self.graph.splice(donor, (start, donor[3]), before=self.graph.sink)
        self.assertEqual(self.graph[:].sequence, "AATTCAG")
        self.assertEqual(self.graph[-1], end)
        self.assertEqual(self.insert[:].sequence, "CCGG")

    def test_unresolved_member_rejects_entire_donor_span(self):
        donor = self.insert.sample.copy("copy")[0]
        other = self.insert.add_variant((self.insert[1], self.insert[2]), "AT").locus
        starts = self.insert[1] | other[0]
        count = len(self.repository.get_operations())
        with self.assertRaises(ValueError):
            starts.on(donor)
        for attach in (self.graph.splice, self.graph.add_subgraph):
            with self.assertRaises(ValueError):
                attach(
                    donor,
                    (starts, self.insert[2]),
                    after=self.graph[0],
                )
        self.assertEqual(len(self.repository.get_operations()), count)
        self.assertEqual(sequences(self.graph), ["AATT"])

    def test_unrelated_donors_share_positions_and_project_stored_annotations(self):
        original = self.insert.add_annotation(self.insert[:], "whole")
        self.graph.splice(
            self.insert, (self.insert[1], self.insert[2]), before=self.graph.sink
        )
        (clipped,) = self.graph.annotations
        self.assertNotEqual(clipped.id, original.id)
        self.assertEqual(clipped.locus.sequence, "CG")
        self.assertEqual(clipped.locus.start, self.graph[4])
        self.assertEqual(clipped.locus.start, self.insert[1])

        other = self.repository.import_sequence("GA", name="third")
        other.add_subgraph(self.graph, before=other.sink)
        (copied,) = other.annotations
        self.assertEqual(len({copied.id, clipped.id, original.id}), 3)
        self.assertEqual(copied.locus.start, clipped.locus.start)
        self.assertEqual(copied.locus.sequence, "CG")
        self.assertEqual(original.locus.sequence, "CCGG")
        self.assertEqual(
            self.repository.query(
                "SELECT count(*) FROM accessions WHERE parent_accession_id IS NOT NULL"
            ),
            [[0]],
        )

    def test_edits_preserve_reference_path_and_variants_preserve_current(self):
        graph = self.graph

        def paths():
            return self.repository.query(
                "SELECT hex(id), name, hex(edge_ids) FROM paths ORDER BY created_on, id"
            )

        original = paths()
        graph.insert("C", after=graph[0])
        graph.replace((graph[3], graph[3]), "G")
        graph.delete((graph[1], graph[1]))
        graph.splice(self.insert, before=graph.sink)
        self.assertEqual(graph[:].sequence, "AAGTCCGG")
        edited = paths()
        self.assertEqual(len(edited), len(original) + 4)
        for path in original:
            self.assertIn(path, edited)
        graph.add_insertion("N", after=graph[0], before=graph[1])
        graph.add_bypass((graph[3], graph[4]))
        graph.add_subgraph(self.insert, before=graph.sink)
        self.assertEqual(paths(), edited)
        self.assertEqual(graph[:].sequence, "AAGTCCGG")

    def test_splice_inclusive_interval_clips_annotations_in_one_operation(self):
        self.insert.add_annotation(self.insert[:], "spanning")
        self.insert.add_annotation(self.insert[:1], "outside")
        start, end = self.insert[1], self.insert[2]
        operations = len(self.repository.get_operations())
        self.graph.splice(donor=self.insert, span=(start, end), before=self.graph[2])
        self.assertEqual(len(self.repository.get_operations()), operations + 1)
        self.assertEqual(self.graph[:].sequence, "AACGTT")
        self.assertEqual(sequences(self.graph), ["AACGTT"])
        self.assertEqual(self.graph[2], start)
        self.assertEqual(self.graph[3], end)
        (feature,) = self.graph.annotations
        self.assertEqual((feature.name, feature.locus.sequence), ("spanning", "CG"))
        self.assertEqual(self.insert[:].sequence, "CCGG")

    def test_splice_single_base_interval(self):
        point = self.insert[2]
        self.graph.splice(
            self.insert, (point, point), after=self.graph[0], before=self.graph[3]
        )
        self.assertEqual(self.graph[:].sequence, "AGT")
        self.assertEqual(sequences(self.graph), ["AGT"])

    def test_splice_superposition_interval_preserves_parallel_routes(self):
        original = self.insert[1:3]
        other = self.insert.add_variant((original.start, original.end), "TA").locus
        starts = original.start | other.start
        ends = original.end | other.end
        self.graph.splice(self.insert, (starts, ends), after=self.graph[1])
        self.assertEqual(self.graph[:].sequence, "AACGTT")
        self.assertEqual(sequences(self.graph), ["AACGTT", "AATATT"])
        self.assertEqual(sequences(self.insert), ["CCGG", "CTAG"])

        # A second splice across the first cut must keep the arms separate too.
        target = self.repository.import_sequence("GA", name="third")
        target.splice(self.graph, (self.graph[1], self.graph[4]), before=target.sink)
        self.assertEqual(sequences(target), ["GAACGT", "GAATAT"])

    def test_splice_interval_uses_current_routes_and_reference(self):
        start, end = self.insert[0], self.insert[2]
        other = self.insert.add_variant((self.insert[1], self.insert[2]), "TA").locus
        self.insert.insert("G", after=start)
        self.graph.splice(self.insert, (start, end | other.end), before=self.graph.sink)
        self.assertEqual(self.graph[:].sequence, "AATTCGCG")
        self.assertEqual(sequences(self.graph), ["AATTCGCG", "AATTCGTA"])

    def test_splice_interval_off_source_path_requires_add_subgraph_on_destination_path(
        self,
    ):
        other = self.insert.add_variant((self.insert[1], self.insert[2]), "TA").locus
        interval = (other.start, other.end)
        operations = len(self.repository.get_operations())
        with self.assertRaisesRegex(ValueError, "no designated path.*add_subgraph"):
            self.graph.splice(self.insert, interval, after=self.graph.source)
        self.assertEqual(len(self.repository.get_operations()), operations)
        self.graph.add_subgraph(self.insert, interval, after=self.graph.source)
        self.assertEqual(self.graph[:].sequence, "AATT")
        self.assertEqual(sequences(self.graph), ["AATT", "TAAATT"])

    def test_splice_invalid_intervals_do_not_write(self):
        start, end = self.insert[0], self.insert[2]
        reverse = self.insert[:].reverse_complement()
        self.insert.add_variant((self.insert[1], self.insert[2]), "TA")
        operations = len(self.repository.get_operations())
        for invalid in [(), (start,), (start, end, end), [start, end], (start, 1)]:
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                self.graph.splice(self.insert, invalid, before=self.graph.sink)
        for invalid in [
            (start, self.graph[1]),
            (end, start),
            (self.insert.source, end),
            (reverse.start, reverse.end),
            (start, end),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.graph.splice(self.insert, invalid, before=self.graph.sink)
        self.assertEqual(len(self.repository.get_operations()), operations)
        self.assertEqual(sequences(self.graph), ["AATT"])

    def test_overlapping_interval_copies_coordinates_and_clipped_annotations(self):
        graph = self.graph
        graph.add_annotation(graph[:], "whole", "features")
        interval = (graph[1], graph[2])
        for _ in range(2):
            graph.splice(graph, interval, before=graph.sink)
        self.assertEqual(graph[:].sequence, "AATTATAT")
        self.assertEqual(sequences(graph), ["AATTATAT"])
        starts = [graph[index] for index in (0, 4, 6)]
        self.assertEqual(len({point.node._id for point in starts}), 3)
        for point in starts[1:]:
            self.assertEqual(
                (point.node._sequence_start, point.node._sequence_end), (1, 3)
            )
        self.assertCountEqual(
            [
                (a.name, a.track, a.locus.start, a.locus.sequence)
                for a in graph.annotations
            ],
            [("whole", "features", point, point.node.sequence) for point in starts],
        )

    def test_add_subgraph_of_independent_superposition_preserves_routes_and_features(
        self,
    ):
        original = self.insert[1:3]
        self.insert.add_annotation(original, "inside")
        other = self.insert.add_variant((original.start, original.end), "TA").locus
        piece = self.insert.subgraph(
            "independent",
            original.start | other.start,
            original.end | other.end,
            relabel_nodes=True,
        )
        self.graph.add_subgraph(piece, after=self.graph[1])
        self.assertEqual(self.graph[:].sequence, "AATT")
        self.assertEqual(sequences(self.graph), ["AACGTT", "AATATT", "AATT"])
        (feature,) = self.graph.annotations
        self.assertEqual((feature.name, feature.locus.sequence), ("inside", "CG"))
        self.assertNotEqual(feature.locus.start, original.start)
        self.assertEqual(feature.locus.start, piece[0])

    def test_append_whole_graph_keeps_each_copy_independent(self):
        graph = self.graph
        graph.add_annotation(graph[1:3], "inside")
        graph.add_variant((graph[1], graph[2]), "CG")
        graph.splice(graph, before=graph.sink)
        self.assertEqual(graph[:].sequence, "AATTAATT")
        self.assertEqual(
            sequences(graph), ["AATTAATT", "AATTACGT", "ACGTAATT", "ACGTACGT"]
        )
        self.assertEqual(graph[4].node._id, graph[7].node._id)
        self.assertNotEqual(graph[0].node._id, graph[4].node._id)
        self.assertCountEqual(
            [a.locus.start for a in graph.annotations], [graph[1], graph[5]]
        )
        graph.replace((graph[5], graph[6]), "GG")
        self.assertEqual(graph[:].sequence, "AATTAGGT")
        self.assertEqual(
            sequences(graph), ["AATTACGT", "AATTAGGT", "ACGTACGT", "ACGTAGGT"]
        )

    def test_splice_routes_and_annotations(self):
        self.insert.add_annotation(self.insert.locus(1, 3), "inside", "features")
        self.insert.add_insertion("A", after=self.insert.source)
        self.insert.add_insertion("T", before=self.insert.sink)
        original = sequences(self.insert)
        self.assertEqual(len(original), 4)
        self.graph.splice(
            self.insert,
            before=self.graph.locus(2, 3).start,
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
        self.graph.splice(self.insert, after=self.graph.source)
        self.graph.splice(self.insert, before=self.graph.sink)
        self.assertEqual(sequences(self.graph), ["CCGGAATTCCGG"])
        self.assertEqual(self.graph[0], self.insert[0])
        self.assertNotEqual(self.graph[8], self.insert[0])

    def test_rejoin_preserves_node_positions_and_inherited_annotations(self):
        self.graph.add_annotation(self.graph.locus(1, 3), "middle")
        self.graph.add_annotation(self.graph.locus(3, 4), "last")
        original = self.graph.locus(0, 4)
        left, middle, right = self.graph.chunks(
            [original[1], original[2]], new_sample=["left", "middle", "right"]
        )
        left.splice(middle, before=left.sink)
        left.splice(right, before=left.sink)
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
            [self.graph.locus(2, 3).start], new_sample=["left", "right"]
        )
        right.splice(left, after=right.source)
        self.assertEqual(sequences(right), ["AATT"])

    def test_default_splice_copies_overlapping_slices(self):
        for offset in (1, 2):
            left, right = self.graph.chunks(
                [self.graph.locus(offset, offset + 1)],
                new_sample=[f"left{offset}", f"right{offset}"],
            )
            expected = left[:].sequence + right[:].sequence
            left.splice(right, before=left.sink)
            self.assertEqual(sequences(left), [expected])
            self.assertNotEqual(left[-1], right[-1])

    def test_default_add_subgraph_reuses_disjoint_slices(self):
        cut = self.graph[2]
        left, _, right = self.graph.chunks(
            [cut, cut + 1], new_sample=["left", "middle", "right"]
        )
        left.add_subgraph(right, before=left.sink)
        self.assertEqual(sequences(left), ["AA", "AAT"])
        self.assertEqual(right[0].on(left), right[0])

    def test_shifted_replacement_copies_the_entire_donor_span(self):
        graph = self.graph
        original = graph[:]
        graph.splice(
            graph, (original[0], original[1]), after=original[0], before=original[3]
        )
        self.assertEqual(graph[:].sequence, "AAAT")
        self.assertNotEqual(graph[1], original[0])
        self.assertNotEqual(graph[2], original[1])
        self.assertEqual(sequences(graph), ["AAAT"])

    def test_add_subgraph_keeps_the_target_span_so_it_copies_shared_positions(self):
        graph = self.graph
        original = graph.add_annotation(graph[1:3], "inside")
        graph.add_subgraph(graph, (graph[1], graph[2]), after=graph[0], before=graph[3])
        self.assertEqual(graph[:].sequence, "AATT")
        self.assertEqual(len(graph.annotations), 2)
        (copy,) = [a for a in graph.annotations if a.id != original.id]
        self.assertNotEqual(copy.locus.start, original.locus.start)

    def test_default_splice_detects_overlap_on_a_retained_alternative(self):
        graph = self.graph
        graph.add_subgraph(self.insert, after=graph[0], before=graph[3])
        graph.splice(self.insert, before=graph.sink)
        self.assertNotEqual(graph[4], self.insert[0])
        self.assertEqual(sequences(graph), ["AATTCCGG", "ACCGGTCCGG"])

    def test_returning_renamed_chunk_keeps_bridge_and_new_annotations(self):
        graph = self.graph
        bridge = graph.add_annotation(graph[:], "bridge")
        left, right = graph[0], graph[3]
        _, middle, _ = graph.chunks([1, 3], new_name=["left", "middle", "right"])
        middle.add_annotation(middle[:1], "bridge")
        graph.splice(middle, after=left, before=right)
        self.assertEqual(graph[1], middle[0])
        self.assertIn(bridge, graph.annotations)
        self.assertCountEqual(
            [(a.name, a.locus.sequence) for a in graph.annotations],
            [("bridge", "AATT"), ("bridge", "A"), ("..bridge..", "AT")],
        )

    def test_splice_reuses_independent_nodes_selected_at_extraction(self):
        graph = self.graph
        original = graph.add_annotation(graph[1:3], "inside")
        piece = graph.subgraph("piece", graph[1], graph[2], relabel_nodes=True)
        self.assertNotEqual(graph[1], piece[0])
        graph.splice(piece, after=graph[0], before=graph[3])
        self.assertEqual(graph[1], piece[0])
        (copy,) = graph.annotations
        self.assertNotEqual(copy.id, original.id)
        self.assertEqual(copy.locus.sequence, "AT")

    def test_reuse_preserves_annotation_bridging_both_flanks(self):
        original = self.graph[:]
        annotation = self.graph.add_annotation(original, "bridging")
        middle = self.graph.subgraph("middle", original[1], original[2])
        self.graph.splice(middle, after=original[0], before=original[3])
        self.assertEqual(sequences(self.graph), ["AATT"])
        self.assertEqual(self.graph[:], original)
        self.assertEqual(self.graph.annotations, [annotation])
        self.assertEqual(self.graph.annotations[0].locus, original)

    def linear_library(self):
        return self.repository.import_library(
            "demo", [[gen.Sequence(base, base * 4)] for base in "ACGT"]
        )

    def test_splice_reuses_an_enclosed_node_between_seams(self):
        graph = self.linear_library()
        site = graph[3:9]
        piece = graph.subgraph("design", site.start, site.end)
        self.assertEqual(piece[:].sequence, "ACCCCG")
        left, right = site.start - 1, site.end + 1
        graph.splice(piece, after=left, before=right)
        self.assertEqual(graph[:].sequence, "AAAACCCCGGGGTTTT")
        self.assertEqual(sequences(graph), ["AAAACCCCGGGGTTTT"])
        self.assertEqual(graph[4], site[1])

    def test_splice_reuses_whole_nodes_on_all_enclosed_routes(self):
        graph = self.linear_library()
        graph.add_variant((graph[5], graph[6]), "TT")
        site = graph[4:12]
        piece = graph.subgraph("design", site.start, site.end)
        graph.splice(piece, after=site.start - 1, before=site.end + 1)
        self.assertEqual(graph[:].sequence, "AAAACCCCGGGGTTTT")
        self.assertEqual(sequences(graph), ["AAAACCCCGGGGTTTT", "AAAACTTCGGGGTTTT"])

    def test_splice_replaces_old_routes_through_reused_nodes(self):
        graph = self.linear_library()
        site = graph[3:9]
        piece = graph.subgraph("design", site.start, site.end)
        graph.add_variant((graph[5], graph[6]), "TT")
        piece.replace((piece[2], piece[3]), "AT")
        graph.splice(piece, after=site.start - 1, before=site.end + 1)
        self.assertEqual(graph[:].sequence, "AAAACATCGGGGTTTT")
        self.assertEqual(sequences(graph), ["AAAACATCGGGGTTTT"])

    def test_splice_reuses_an_interior_node_with_retained_slices(self):
        graph = self.repository.import_sequence("AAAACCCCGGGGTTTT", name="demo")
        # Both seams are on new nodes, but the original node still supplies
        # the prefix and suffix as well as the sequence between them.
        graph.replace((graph[2], graph[3]), "CC")
        graph.replace((graph[12], graph[13]), "GG")
        site = graph[3:13]
        piece = graph.subgraph("design", site.start, site.end)
        graph.splice(piece, after=site.start - 1, before=site.end + 1)
        self.assertEqual(graph[4], site[1])
        self.assertEqual(sequences(graph), ["AACCCCCCGGGGGGTT"])

    def test_splice_edited_subgraph_back_between_the_original_flanks(self):
        graph = self.repository.import_sequence("AAAACCCCGGGGTTTT", name="demo")
        site = graph[4:12]
        piece = graph.subgraph("design", site.start, site.end)
        piece.replace((piece[1], piece[2]), "AT")
        piece.add_insertion("TT", after=piece[4])
        graph.splice(piece, after=site.start - 1, before=site.end + 1)
        self.assertEqual(graph[:].sequence, "AAAACATCGGGGTTTT")
        self.assertCountEqual(
            sequences(graph), ["AAAACATCGGGGTTTT", "AAAACATCGTTGGGTTTT"]
        )

    def test_splice_fully_replaced_subgraph_keeps_retired_seams_closed(self):
        graph = self.repository.import_sequence("AAAACCCCGGGGTTTT", name="demo")
        site = graph[4:12]
        piece = graph.subgraph("design", site.start, site.end)
        piece.replace((piece[0], piece[-1]), "TT")
        graph.splice(piece, after=site.start - 1, before=site.end + 1)
        self.assertEqual(graph[:].sequence, "AAAATTTTTT")
        self.assertEqual(sequences(graph), ["AAAATTTTTT"])
        self.assertEqual(
            [node.sequence for node in graph[:].nodes], ["AAAA", "TT", "TTTT"]
        )

    def test_return_replaced_piece_after_parent_edit_and_reopening(self):
        graph = self.repository.import_sequence("AACCGGTT", name="design")
        left, right = graph[1], graph[6]
        piece = graph.subgraph("piece", 2, 6)
        piece.replace((piece[0], piece[-1]), "G")
        graph.insert("T", after=graph.source)
        reopened = gen.Repository(str(self.root / "repository"))
        parent = reopened.get_sequence_graph(graph.id)
        donor = reopened.get_sequence_graph(piece.id)
        parent.splice(donor, after=left, before=right)
        self.assertEqual(parent[:].sequence, "TAAGTT")
        self.assertEqual(parent[3], donor[0])
        self.assertEqual(donor[:].sequence, "G")

    def test_return_edited_chunks_at_graph_ends(self):
        graph = self.repository.import_sequence("AACCGGTT", name="design")
        before, after = graph[4], graph[3]
        left, right = graph.chunks([4], new_sample=["left", "right"])
        left.replace((left[0], left[1]), "GT")
        right.replace((right[2], right[3]), "CA")
        graph.splice(left, after=graph.source, before=before)
        graph.splice(right, after=after, before=graph.sink)
        self.assertEqual(sequences(graph), ["GTCCGGCA"])
        self.assertEqual(graph[3], left[-1])
        self.assertEqual(graph[4], right[0])

    def test_return_edited_piece_with_all_arms_of_a_bubble(self):
        graph = self.repository.import_sequence("AACCGGTT", name="design")
        left, right = graph[1], graph[6]
        other = graph.add_variant((graph[2], graph[5]), "TG").locus
        piece = graph.subgraph("both", graph[2] | other.start, graph[5] | other.end)
        piece.replace((piece[1], piece[2]), "A")
        graph.splice(piece, after=left, before=right)
        self.assertEqual(graph[:].sequence, "AACAGTT")
        self.assertEqual(sequences(graph), ["AACAGTT", "AATGTT"])

    def test_extract_edit_and_return_in_one_transaction(self):
        graph = self.repository.import_sequence("AACCGGTT", name="design")
        with self.repository.transaction() as transaction:
            left, right = graph[1], graph[6]
            piece = graph.subgraph("piece", 2, 6)
            piece.insert("T", after=piece[0])
            graph.splice(piece, after=left, before=right)
            self.assertEqual(sequences(graph), ["AACTCGGTT"])
            self.assertTrue(transaction.undo())
            self.assertEqual(sequences(graph), ["AACCGGTT"])
            self.assertEqual(piece[:].sequence, "CTCGG")

    def check_library_attachments(self, target, donor, expected_annotations):
        added = target.sample.copy(f"{donor.name}-added")[0]
        replaced = target.sample.copy(f"{donor.name}-replaced")[0]
        right = len(target[:]) - 2
        added.add_subgraph(donor, after=added[1], before=added[right])
        replaced.splice(donor, after=replaced[1], before=replaced[right])
        for graph in (donor, added, replaced):
            with self.subTest(graph=graph.sample.name):
                self.assertCountEqual(
                    [
                        (a.name, a.locus.strand, a.locus.sequence)
                        for a in graph.annotations
                    ],
                    expected_annotations,
                )
        return added, replaced

    def test_reverse_library_between_forward_flanks(self):
        target = self.repository.import_sequence(
            "ACGTACGT", name="vector", sample="parent"
        )
        columns = [[gen.Sequence("first", "AA")], [gen.Sequence("second", "GC")]]
        donor = self.repository.import_library(
            "reverse",
            [
                [part.reverse_complement() for part in column]
                for column in reversed(columns)
            ],
            sample="inserts",
        )
        added, replaced = self.check_library_attachments(
            target, donor, [("first", "-", "AA"), ("second", "-", "GC")]
        )
        self.assertEqual(sequences(donor), ["GCTT"])
        self.assertCountEqual(sequences(added), ["ACGTACGT", "ACGCTTGT"])
        self.assertEqual(sequences(replaced), ["ACGCTTGT"])
        self.assertEqual(added[:].sequence, "ACGTACGT")
        self.assertEqual(replaced[:].sequence, "ACGCTTGT")

    def test_mixed_part_orientations_with_shared_ends(self):
        columns = [
            [gen.Sequence("left", "G")],
            [
                gen.Sequence("part", "AATT"),
                gen.Sequence("part", "ArGTT").reverse_complement(),
            ],
            [gen.Sequence("right", "C")],
        ]
        for merge in (False, True):
            with self.subTest(merge=merge):
                donor = self.repository.import_library(
                    f"mixed-{merge}", columns, sample="inserts", merge_ends=merge
                )
                added, replaced = self.check_library_attachments(
                    self.graph,
                    donor,
                    [
                        ("left", "+", "G"),
                        ("part", "+", "AATT"),
                        ("part", "-", "ARGTT"),
                        ("right", "+", "C"),
                    ],
                )
                self.assertEqual(sequences(donor), ["GAACyTC", "GAATTC"])
                self.assertCountEqual(
                    sequences(added), ["AATT", "AAGAACyTCTT", "AAGAATTCTT"]
                )
                self.assertEqual(sequences(replaced), ["AAGAACyTCTT", "AAGAATTCTT"])
                for graph in (donor, added, replaced):
                    loci = {
                        a.locus.strand: a.locus for a in graph.get_annotations("part")
                    }
                    forward, reverse = loci["+"], loci["-"]
                    if merge:
                        self.assertEqual(
                            self.node_runs(reverse),
                            [
                                [forward[-1].node, 1],
                                [reverse[1].node, 2],
                                [forward[0].node, 2],
                            ],
                        )
                    else:
                        self.assertEqual(len(self.node_runs(reverse)), 1)

    def test_palindrome_keeps_both_annotations_and_deduplicates_each_strand(self):
        palindrome = gen.Sequence("same", "GC")
        reverse = palindrome.reverse_complement()
        columns = [
            [reverse, palindrome, reverse, palindrome],
            [gen.Sequence("end", "A")],
        ]
        for merge in (False, True):
            with self.subTest(merge=merge):
                donor = self.repository.import_library(
                    f"palindrome-{merge}", columns, sample="inserts", merge_ends=merge
                )
                added, replaced = self.check_library_attachments(
                    self.graph,
                    donor,
                    [("same", "+", "GC"), ("same", "-", "GC"), ("end", "+", "A")],
                )
                self.assertEqual(sequences(donor), ["GCA"])
                for graph in (donor, added, replaced):
                    first, second = graph.get_annotations("same")
                    self.assertEqual(first.locus.start.node, second.locus.start.node)

    def test_reverse_parts_without_annotations(self):
        donor = self.repository.import_library(
            "unannotated",
            [[gen.Sequence("part", "AA").reverse_complement()]],
            sample="inserts",
            annotate_parts=False,
        )
        added, replaced = self.check_library_attachments(self.graph, donor, [])
        self.assertEqual(sequences(donor), ["TT"])
        self.assertCountEqual(sequences(added), ["AATT", "AATTTT"])
        self.assertEqual(sequences(replaced), ["AATTTT"])

    def test_splice_library(self):
        library = self.repository.import_library(
            "lib",
            [
                [gen.Sequence(text, text) for text in column]
                for column in (["AC", "CA"], ["GG", "TT"])
            ],
        )
        self.graph.splice(library, before=self.graph.sink)
        self.assertEqual(
            sequences(self.graph),
            ["AATTACGG", "AATTACTT", "AATTCAGG", "AATTCATT"],
        )
        self.assertEqual(
            sorted((a.name, a.locus.sequence) for a in self.graph.annotations),
            [(text, text) for text in ("AC", "CA", "GG", "TT")],
        )

    def test_splice_shifts_reference_coordinates(self):
        position = self.graph.locus(2, 3).start
        self.graph.splice(self.insert, before=position)
        self.assertEqual(self.graph[:].sequence, "AACCGGTT")
        self.assertEqual(self.graph[6], position)
        self.assertEqual(sequences(self.graph), ["AACCGGTT"])

    def test_splice_excludes_file_annotations(self):
        source = self.repository.import_fasta(str(FIXTURES / "simple.fa"))[0]
        self.repository.import_annotations(str(FIXTURES / "simple.gff"), name="genes")
        source.add_annotation(source.locus(0, 2), "stored")
        self.assertIn("genes", [a.track for a in source.annotations])
        self.graph.splice(source, before=self.graph.sink)
        self.assertEqual([a.name for a in self.graph.annotations], ["stored"])

    def pathless_piece(self):
        alternative = self.insert.add_insertion(
            "AGT", after=self.insert.locus(0, 1).start
        ).locus
        return self.insert.subgraph(
            "piece", alternative.start, self.insert.locus(3, 4).end
        )

    def test_splice_off_path_accepts_insert_without_designated_path(self):
        alternative = self.graph.add_insertion("GC", after=self.graph.source).locus
        self.graph.splice(self.pathless_piece(), before=alternative.end)
        self.assertEqual(sequences(self.graph), ["AATT", "GAGTCGGCAATT"])
        self.assertEqual(self.graph[:].sequence, "AATT")

    def test_substitution_inside_an_alternative_preserves_current_path(self):
        alternative = self.graph.add_variant(
            (self.graph[1], self.graph[2]), "GCG"
        ).locus
        self.graph.splice(self.insert, after=alternative.start, before=alternative.end)
        self.assertEqual(sequences(self.graph), ["AATT", "AGCCGGGT"])
        self.assertEqual(self.graph[:].sequence, "AATT")

    def test_splice_on_path_requires_designated_path_unless_stacked(self):
        piece = self.pathless_piece()
        operations = len(self.repository.get_operations())
        with self.assertRaisesRegex(ValueError, "no designated path.*add_subgraph"):
            self.graph.splice(piece, before=self.graph.sink)
        self.assertEqual(len(self.repository.get_operations()), operations)
        self.assertEqual(sequences(self.graph), ["AATT"])
        self.assertEqual(self.graph[:].sequence, "AATT")

        self.graph.add_subgraph(piece, before=self.graph.sink)
        self.assertEqual(sequences(self.graph), ["AATT", "AATTAGTCGG"])
        self.assertEqual(self.graph[:].sequence, "AATT")

    def test_splice_into_graph_without_current_path(self):
        piece = self.pathless_piece()
        piece.splice(self.graph, before=piece.sink)
        self.assertEqual(sequences(piece), ["AGTCGGAATT"])
        with self.assertRaisesRegex(ValueError, "no current path"):
            piece[:]

    def test_splice_uses_updated_insert_path(self):
        extra = self.repository.import_sequence("AG", name="extra", sample="extra")
        self.insert.splice(extra, after=self.insert.source)
        self.graph.splice(self.insert, before=self.graph.sink)
        self.assertEqual(self.graph[:].sequence, "AATTAGCCGG")
        self.assertEqual(sequences(self.graph), ["AATTAGCCGG"])

    def test_splice_requires_a_keyword_site(self):
        point = self.graph.locus(1, 2).start
        with self.assertRaises(TypeError):
            self.graph.splice(self.insert, point)
        with self.assertRaisesRegex(TypeError, "pass after= or before="):
            self.graph.splice(self.insert)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, before=point, after=point)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, before=self.graph.source)
        with self.assertRaises(ValueError):
            self.graph.splice(self.insert, after=self.graph.sink)
        self.assertEqual(sequences(self.graph), ["AATT"])

    def test_add_subgraph_after_keeps_original_route(self):
        self.graph.add_subgraph(self.insert, after=self.graph.locus(0, 2).end)
        self.assertEqual(sequences(self.graph), ["AACCGGTT", "AATT"])
        self.assertEqual(self.graph[:].sequence, "AATT")

    def test_splice_after_superposition(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.add_variant((original.start, original.end), "GG").locus
        self.graph.splice(self.insert, after=original.end | alternative.end)
        self.assertEqual(self.graph[:].sequence, "AATCCGGT")
        self.assertEqual(sequences(self.graph), ["AATCCGGT", "AGGCCGGT"])

    def test_splice_rejects_different_sets_of_adjacent_positions(self):
        points = self.graph.locus(0, 1).start | self.graph.locus(2, 3).start
        for side in ("before", "after"):
            with self.subTest(side=side):
                with self.assertRaisesRegex(ValueError, "complete rectangle"):
                    self.graph.splice(self.insert, **{side: points})
                self.assertEqual(sequences(self.graph), ["AATT"])
                self.assertEqual(self.graph.locus(0, 4).sequence, "AATT")

    def test_splice_before_superposition_selects_reference_arm(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.add_variant((original.start, original.end), "GG").locus
        self.graph.splice(self.insert, before=original.start | alternative.start)
        self.assertEqual(self.graph[:].sequence, "ACCGGATT")
        self.assertEqual(sequences(self.graph), ["ACCGGATT", "ACCGGGGT"])

    def test_splice_after_fork_and_before_join(self):
        left = self.graph.locus(0, 1).start
        right = self.graph.locus(3, 4).start
        self.graph.add_variant((self.graph[1], self.graph[2]), "GG")
        self.graph.splice(self.insert, after=left)
        second = self.repository.import_sequence("CCGG", name="extra", sample="extra")
        self.graph.splice(second, before=right)
        self.assertEqual(self.graph.locus(0, 12).sequence, "ACCGGATCCGGT")
        self.assertEqual(
            sequences(self.graph),
            ["ACCGGATCCGGT", "ACCGGGGCCGGT"],
        )

    def test_splice_repeated_after_same_base(self):
        point = self.graph.locus(0, 2).end
        self.graph.splice(self.insert, after=point)
        self.graph.splice(self.insert, after=point)
        self.assertEqual(self.graph[:].sequence, "AACCGGCCGGTT")
        self.assertEqual(sequences(self.graph), ["AACCGGCCGGTT"])
        self.assertNotEqual(self.graph[2], self.graph[6])

    def test_splice_before_one_arm_leaves_the_other(self):
        original = self.graph.locus(1, 3)
        alternative = self.graph.add_variant((original.start, original.end), "GG").locus
        copy = self.graph.sample.copy("copy")[0]
        self.graph.splice(self.insert, before=alternative.start)
        self.assertEqual(sequences(self.graph), ["AATT", "ACCGGGGT"])
        self.assertEqual(self.graph[:].sequence, "AATT")
        copy.splice(self.insert, before=original.start.on(copy))
        self.assertEqual(sequences(copy), ["ACCGGATT", "AGGT"])
        self.assertEqual(copy[:].sequence, "ACCGGATT")

    def test_splice_before_shared_join_preserves_unrelated_route(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        target = graph.search("IJ", sequence_kind="exact")[0]
        graph.splice(self.insert, before=target.start)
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
            if hit.start - 1 == predecessor.end
        )
        graph.splice(self.insert, before=target.start)
        self.assertEqual(graph.locus(0, 12).sequence, "ABCDCCGGIJKL")
        self.assertEqual(
            sequences(graph),
            ["ABCDCCGGIJKL", "ABCDGHKL", "ABCDxyKL", "ABEFIJKL"],
        )

    def test_substitute_inside_node_updates_current_path(self):
        self.graph.splice(
            self.insert,
            after=self.graph.locus(0, 1).end,
            before=self.graph.locus(3, 4).start,
        )
        self.assertEqual(sequences(self.graph), ["ACCGGT"])
        self.assertEqual(self.graph[:].sequence, "ACCGGT")

    def test_stacked_substitution_keeps_both_routes(self):
        self.graph.add_subgraph(
            self.insert,
            after=self.graph.locus(0, 1).end,
            before=self.graph.locus(3, 4).start,
        )
        self.assertEqual(sequences(self.graph), ["AATT", "ACCGGT"])
        self.assertEqual(self.graph[:].sequence, "AATT")

    def test_substitute_across_bubble(self):
        left = self.graph.locus(0, 1).start
        right = self.graph.locus(3, 4).start
        self.graph.add_variant((self.graph[1], self.graph[2]), "GG")
        self.graph.splice(self.insert, after=left, before=right)
        self.assertEqual(sequences(self.graph), ["ACCGGT"])
        self.assertEqual(self.graph.locus(0, 6).sequence, "ACCGGT")

    def test_substitute_whole_graph(self):
        self.graph.splice(
            self.insert,
            after=self.graph.source,
            before=self.graph.sink,
        )
        self.assertEqual(sequences(self.graph), ["CCGG"])
        self.assertEqual(self.graph.locus(0, 4).sequence, "CCGG")

    def test_substitute_adjacent_flanks(self):
        self.graph.splice(
            self.insert,
            after=self.graph.locus(0, 2).end,
            before=self.graph.locus(2, 4).start,
        )
        self.assertEqual(sequences(self.graph), ["AACCGGTT"])

    def test_substitute_rejects_branch_escaping_interval(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        left = graph.search("CD", sequence_kind="exact")[0].end
        right = graph.search("IJ", sequence_kind="exact")[0].start
        original = sequences(graph)
        with self.assertRaises(ValueError):
            graph.splice(self.insert, after=left, before=right)
        self.assertEqual(sequences(graph), original)

    def test_relabel_nodes_is_only_an_extraction_option(self):
        graph = self.graph
        operations = len(self.repository.get_operations())
        for method in (graph.splice, graph.add_subgraph):
            for value in (True, False, None):
                with self.subTest(method=method.__name__, value=value):
                    with self.assertRaisesRegex(TypeError, "relabel_nodes"):
                        method(graph, before=graph.sink, relabel_nodes=value)
        self.assertEqual(len(self.repository.get_operations()), operations)
        self.assertEqual(sequences(graph), ["AATT"])

    def test_substitute_from_multiple_arms_updates_one_reference(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        first = graph.search("CD", sequence_kind="exact")[0]
        second = graph.search("EF", sequence_kind="exact")[0]
        right = graph.search("KL", sequence_kind="exact")[0]
        graph.splice(
            self.insert,
            after=first.end | second.end,
            before=right.start,
        )
        self.assertEqual(sequences(graph), ["ABCDCCGGKL", "ABEFCCGGKL"])
        self.assertEqual(graph.locus(0, 10).sequence, "ABCDCCGGKL")

    def test_substitute_with_branched_insert_and_annotations(self):
        self.insert.add_annotation(self.insert.locus(1, 3), "inside")
        self.insert.add_insertion("T", before=self.insert.sink)
        self.graph.splice(
            self.insert,
            after=self.graph.source,
            before=self.graph.locus(2, 3).start,
        )
        self.assertEqual(sequences(self.graph), ["CCGGTT", "CCGGTTT"])
        self.assertEqual(self.graph.locus(0, 6).sequence, "CCGGTT")
        self.assertEqual(self.graph.annotations[0].locus.sequence, "CG")

    def test_rejoin_with_independent_copies_of_the_same_donor(self):
        left, right = self.graph.chunks([self.graph[2]], new_sample=["left", "right"])
        left.splice(self.insert, after=left.source)
        right.splice(self.insert, before=right.sink)
        left.splice(right, before=left.sink)
        self.assertEqual(sequences(left), ["CCGGAATTCCGG"])
        self.assertNotEqual(left[0], left[8])

    def test_rejoin_between_a_shared_and_an_unrelated_node(self):
        left, right = self.graph.chunks([self.graph[2]], new_sample=["left", "right"])
        left.splice(self.insert, before=left.sink)
        left.splice(right, before=left[2])
        self.assertEqual(left[:].sequence, "AATTCCGG")
        self.assertEqual(left[2], right[0])

    def test_consecutive_splices_before_end(self):
        second = self.repository.import_sequence("GC", name="second", sample="three")
        self.graph.splice(self.insert, before=self.graph.sink)
        self.graph.splice(second, before=self.graph.sink)
        self.assertEqual(self.graph[:].sequence, "AATTCCGGGC")
        self.assertEqual(sequences(self.graph), ["AATTCCGGGC"])

    def test_consecutive_splices_after_same_position(self):
        second = self.repository.import_sequence("GC", name="second", sample="three")
        point = self.graph.locus(1, 2).end
        self.graph.splice(self.insert, after=point)
        self.graph.splice(second, after=point)
        self.assertEqual(self.graph[:].sequence, "AAGCCCGGTT")
        self.assertEqual(sequences(self.graph), ["AAGCCCGGTT"])

    def test_copy_two_slices_of_one_feature_into_another_graph(self):
        self.graph.add_annotation(self.graph.locus(1, 3), "middle")
        left, right = self.graph.chunks(
            [self.graph.locus(2, 3).start], new_sample=["left", "right"]
        )
        for piece in (left, right):
            self.insert.splice(piece, before=self.insert.sink)
        self.assertEqual(sequences(self.insert), ["CCGGAATT"])
        self.assertEqual(
            sorted(a.locus.sequence for a in self.insert.annotations), ["A", "T"]
        )
