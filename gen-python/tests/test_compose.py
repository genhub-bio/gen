"""Compose selected alleles on an explicit route or the graph's current path."""

from itertools import product

from test_api import RepositoryTestCase


class CompositionTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AAAACCGGTTAC", name="example")
        self.reference = self.graph[:]

    def test_compose_many_orders_edits_without_changing_the_graph(self):
        graph, reference = self.graph, self.reference
        right = graph.add_bypass((reference[6], reference[7]))
        left = graph.add_bypass((reference[4], reference[5]))
        variant = graph.add_variant((reference[8], reference[9]), "GA")
        insertion = graph.add_insertion("TC", before=reference[10])
        count = len(self.repository.get_operations())
        original, skipped, changed = graph.compose_many(
            combinations=[[], [right, left], [insertion, variant, right, left]]
        )
        self.assertEqual(original, reference)
        self.assertEqual(str(skipped), "AAAATTAC")
        self.assertEqual(skipped.nodes, [reference.nodes[0], *reference.nodes[3:]])
        self.assertEqual(str(changed), "AAAAGATCAC")
        self.assertEqual(changed, graph.compose([left, right, variant, insertion]))
        self.assertEqual(changed.start.graph, graph)
        self.assertEqual(changed.nodes[1], variant.locus.nodes[0])
        self.assertEqual(graph.compose_many([]), [])
        self.assertEqual(graph[:], reference)
        self.assertEqual(len(self.repository.get_operations()), count)

    def test_three_variants_and_a_bypass_at_each_of_two_adjacent_sites(self):
        graph, reference = self.graph, self.reference
        left = (reference[4], reference[5])
        right = (reference[6], reference[7])
        choices = []
        for span, alternatives in [
            (left, ("AG", "CT", "TA")),
            (right, ("GA", "TC", "AT")),
        ]:
            variants = [graph.add_variant(span, bases) for bases in alternatives]
            choices.append([None, *variants, graph.add_bypass(span)])

        prefix, left_reference, right_reference, suffix = reference.nodes
        pairs = list(product(*choices))
        selections = [[edit for edit in pair if edit is not None] for pair in pairs]
        loci = graph.compose_many(selections)
        edges = graph.to_dict()["edges"]
        self.assertEqual(len(loci), 25)
        for (first, second), locus in zip(pairs, loci, strict=True):
            with self.subTest(first=first, second=second):
                expected = [prefix]
                for edit, original in [
                    (first, left_reference),
                    (second, right_reference),
                ]:
                    if edit is None:
                        expected.append(original)
                    elif edit.locus is not None:
                        expected.extend(edit.locus.nodes)
                expected.append(suffix)
                self.assertEqual(locus.nodes, expected)
                self.assertEqual(
                    str(locus), "".join(node.sequence for node in expected)
                )
                for edge in zip(expected, expected[1:]):
                    self.assertIn(edge, edges)

    def test_bypass_superposition_uses_the_current_path_after_replacement(self):
        graph, reference = self.graph, self.reference
        middle = graph.replace((reference[4], reference[5]), "TAG").locus
        current = graph[:]
        other = graph.add_variant((middle.start, middle.end), "CC").locus
        first = graph.add_bypass((other.start | middle.start, other.end | middle.end))
        second = graph.add_bypass((reference[6], reference[7]))
        unchanged, left, both = graph.compose_many([[], [first], [second, first]])
        self.assertEqual(unchanged, current)
        self.assertEqual(str(unchanged), "AAAATAGGGTTAC")
        self.assertEqual(str(left), "AAAAGGTTAC")
        self.assertEqual(str(both), "AAAATTAC")
        off_path = graph.add_bypass(other.start)
        with self.assertRaisesRegex(ValueError, "not on the reference"):
            graph.compose([off_path, second])

    def test_compose_requires_live_alleles_and_a_live_reference(self):
        graph, reference = self.graph, self.reference
        first = graph.replace((reference[4], reference[5]), "TAG")
        self.assertEqual(graph.compose([first]), graph.current_path)
        with self.assertRaisesRegex(ValueError, "reference path.*no longer holds"):
            graph.compose([first], reference_path=reference)

        second = graph.replace((first.locus.start, first.locus.end), "GA")
        self.assertEqual(graph.compose([second]), graph.current_path)
        with self.assertRaisesRegex(
            ValueError, "allele 0 in combination 1.*no longer holds"
        ):
            graph.compose_many([[second], [first]])

    def test_saved_route_is_independent_of_set_path(self):
        graph, reference = self.graph, self.reference
        variant = graph.add_variant((reference[4], reference[5]), "TAG")
        alternative = graph.compose(alleles=[variant], reference_path=None)
        graph.set_path(alternative)
        skip = graph.add_bypass((reference[6], reference[7]))
        count = len(self.repository.get_operations())
        selections = [[], [skip]]

        original, skipped = graph.compose_many(
            combinations=selections, reference_path=reference
        )
        self.assertEqual(original, reference)
        self.assertEqual(skipped, graph.compose([skip], reference_path=reference))
        self.assertEqual(str(skipped), "AAAACCTTAC")
        self.assertEqual(str(graph.compose([skip])), "AAAATAGTTAC")
        self.assertEqual(
            graph.compose_many(selections),
            graph.compose_many(selections, reference_path=alternative),
        )
        self.assertEqual(graph.compose_many([], reference_path=reference), [])
        self.assertEqual(graph.current_path, alternative)
        self.assertEqual(len(self.repository.get_operations()), count)

    def test_compose_on_a_route_without_a_current_path(self):
        graph = self.graph
        inserted = graph.add_insertion("GG", after=graph[4]).locus
        pathless = graph.subgraph("loose", inserted.start, graph[9])
        [route] = pathless.search("GGCGGTT", sequence_kind="exact")
        variant = pathless.add_variant(route[3], "A")
        original, changed = pathless.compose_many([[], [variant]], reference_path=route)
        self.assertEqual(original, route)
        self.assertEqual(changed, pathless.compose([variant], reference_path=route))
        self.assertEqual(str(changed), "GGCAGTT")
        self.assertEqual(changed.start.graph, pathless)
        with self.assertRaisesRegex(ValueError, "no current path"):
            pathless.compose([])
        with self.assertRaisesRegex(ValueError, "no current path"):
            pathless.compose_many([[]])

    def test_compose_requires_a_complete_forward_route(self):
        reference = self.reference
        prefix = self.graph.add_variant((reference.start, reference[3]), "T")
        for route in (reference[1:], reference[4:], reference.reverse_complement()):
            with self.subTest(route=route), self.assertRaises(ValueError):
                self.graph.compose([], reference_path=route)
        with self.assertRaisesRegex(ValueError, "source to sink"):
            self.graph.compose([prefix], reference_path=reference[4:])

    def test_later_split_inside_an_introduced_node(self):
        graph = self.graph
        insertion = graph.add_insertion("GACT", before=graph[4])
        nested = graph.add_variant(insertion.locus[1], "C")
        result = graph.compose([insertion])
        self.assertEqual(str(result), "AAAAGACTCCGGTTAC")
        self.assertEqual(result[4:8], insertion.locus)
        self.assertEqual(result.nodes[1:-1], insertion.locus.nodes)
        self.assertEqual(len(insertion.locus.nodes), 3)
        changed = graph.compose([nested], reference_path=result)
        self.assertEqual(str(changed), "AAAAGCCTCCGGTTAC")
        self.assertEqual(changed[5:6], nested.locus)
        self.assertEqual(
            graph.compose_many([[], [nested]], reference_path=result), [result, changed]
        )
        self.assertEqual(graph.current_path, self.reference)
        with self.assertRaisesRegex(ValueError, "not on the reference"):
            graph.compose([insertion, nested])

    def test_imported_junctions_allow_only_zero_width_steps(self):
        graph = self.import_variants((3, "CC", "TT"), (5, "GG", "AA"))
        reference = graph[:]
        self.assertTrue(reference[3]._is_adjacent_to_junction)
        self.assertEqual(graph.compose([]), reference)
        self.assertTrue(reference[3]._is_adjacent_to_junction)

    def test_choice_preserves_node_identity_even_with_identical_bases(self):
        graph, reference = self.graph, self.reference
        allele = graph.add_variant((reference[4], reference[5]), "CC")
        original, changed = graph.compose_many([[], [allele]])
        self.assertEqual(str(original), str(changed))
        self.assertNotEqual(original, changed)
        self.assertEqual(changed[4:6], allele.locus)

    def test_reverse_targets_follow_the_forward_path(self):
        graph, reference = self.graph, self.reference
        reverse = reference.reverse_complement()
        variant = graph.add_variant((reverse[2], reverse[3]), "AG")
        insert = graph.add_insertion("GT", after=reverse[7], before=reverse[8])
        skip = graph.add_bypass((reverse[4], reverse[5]))
        selection = [insert, variant, skip]
        forward = graph.compose(selection)
        self.assertEqual(str(forward), "AAAAACCCCTAC")
        reverse_result = forward.reverse_complement()
        self.assertEqual(reverse_result[2:4], variant.locus)
        self.assertEqual(reverse_result[6:8], insert.locus)

    def test_terminal_insertions_and_complete_bypass(self):
        graph, reference = self.graph, self.reference
        prefix = graph.add_insertion("TC", after=graph.source)
        suffix = graph.add_insertion("GA", before=graph.sink)
        self.assertEqual(str(graph.compose([suffix, prefix])), "TCAAAACCGGTTACGA")
        skip = graph.add_bypass((reference.start, reference.end))
        empty = graph.compose([skip])
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.nodes, [])
        self.assertEqual(str(graph.compose([prefix, skip, suffix])), "TCGA")

    def test_insertions_at_one_site_require_a_connected_order_without_repeats(self):
        graph, reference = self.graph, self.reference
        left = graph.add_insertion("TT", before=reference[9])
        with self.assertRaisesRegex(ValueError, "more than once"):
            graph.compose([left, left])
        right = graph.add_insertion("CC", before=reference[9])
        self.assertEqual(str(graph.compose([left, right])), "AAAACCGGTTTCCTAC")
        with self.assertRaisesRegex(ValueError, "walk"):
            graph.compose([right, left])

    def test_variant_becomes_an_insertion_when_its_target_is_deleted(self):
        graph, reference = self.graph, self.reference
        variant = graph.add_variant(reference[4], "T")
        before = graph.compose([variant])
        graph.delete(reference[4])
        self.assertEqual(str(graph[:]), "AAAACGGTTAC")
        self.assertEqual(graph.compose([variant]), before)
        self.assertEqual(before[4:5], variant.locus)
        graph.delete(variant.locus.start)
        with self.assertRaisesRegex(ValueError, "no longer holds all bases"):
            graph.compose([variant])

    def test_whole_alternative_has_its_own_connections_to_the_current_path(self):
        graph, reference = self.graph, self.reference
        first = graph.add_variant((reference[4], reference[5]), "TT")
        second = graph.add_variant((first.locus.start, first.locus.end), "GA")
        result = graph.compose([second])
        self.assertEqual(str(result), "AAAAGAGGTTAC")
        self.assertEqual(result[4:6], second.locus)
        with self.assertRaisesRegex(ValueError, "overlap"):
            graph.compose_many([[first], [first, second]])

    def test_nearest_flanks_retain_unselected_bases_on_both_sides(self):
        graph, reference = self.graph, self.reference
        variant = graph.add_variant((reference[4], reference[5]), "TT")
        left = graph.add_bypass((reference[2], reference[3]))
        right = graph.add_bypass((reference[6], reference[7]))
        [node] = variant.locus.nodes
        prefix, left_arm, _, right_arm, suffix = reference.nodes
        self.assertCountEqual(graph.predecessors(node), [prefix, left_arm])
        self.assertCountEqual(graph.successors(node), [right_arm, suffix])
        walks = graph.compose_many(
            [[variant], [variant, left], [right, variant], [left, variant, right]]
        )
        self.assertEqual(
            [walk.nodes for walk in walks],
            [
                [prefix, left_arm, node, right_arm, suffix],
                [prefix, node, right_arm, suffix],
                [prefix, left_arm, node, suffix],
                [prefix, node, suffix],
            ],
        )

    def test_sparse_selection_in_exponential_graph(self):
        graph = self.repository.import_sequence("AC" * 36, name="many")
        reference = graph[:]
        edits = [graph.add_variant(reference[2 * index], "G") for index in range(36)]
        first, last, repeated = graph.compose_many(
            [[edits[0]], [edits[-1]], [edits[0]]]
        )
        self.assertEqual(first, repeated)
        self.assertEqual(str(first), "GC" + "AC" * 35)
        self.assertEqual(str(last), "AC" * 35 + "GC")
