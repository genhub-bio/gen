"""Edit results preserve the identity of an individual change."""

import gen

from test_api import RepositoryTestCase


class AlleleTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AACCGGTT", name="example")

    def test_single_position_matches_inclusive_pair(self):
        for method, args, expected in (
            ("replace", ("T",), {"AATCGGTT"}),
            ("add_variant", ("T",), {"AACCGGTT", "AATCGGTT"}),
            ("delete", (), {"AACGGTT"}),
            ("add_bypass", (), {"AACCGGTT", "AACGGTT"}),
        ):
            with self.subTest(method=method):
                single = self.graph.sample.copy(method)[0]
                pair = self.graph.sample.copy(f"{method}_pair")[0]
                position = single[2]
                result = getattr(single, method)(position, *args)
                other = getattr(pair, method)((pair[2], pair[2]), *args)
                self.assertIsInstance(result, gen.Allele)
                self.assertEqual(set(map(str, single.all_sequences())), expected)
                self.assertEqual({result: method}[other], method)
                if args:
                    self.assertIsNone(result.span)
                    self.assertIsInstance(result.locus, gen.Locus)
                    self.assertEqual(str(result.locus), "T")
                    self.assertEqual(result.locus.start.graph, single)
                else:
                    self.assertIsNone(result.locus)
                    self.assertEqual(result.span, (position, position))

    def test_adjacent_deletions_keep_the_requested_endpoints(self):
        graph = self.graph
        isolated = graph.sample.copy("isolated")[0]
        combined = graph.sample.copy("combined")[0]
        bases = graph[:]
        first = graph.delete(bases[1])
        second = graph.delete((bases[2], bases[3]))
        alone = isolated.delete((isolated[2], isolated[3]))
        together = combined.delete((combined[1], combined[3]))
        self.assertEqual(str(graph[:]), str(combined[:]))
        self.assertEqual(first.span, (bases[1], bases[1]))
        self.assertEqual(second.span, (bases[2], bases[3]))
        self.assertEqual(second, alone)
        self.assertEqual(len({first, second, alone, together}), 3)

    def test_insertions_and_replacements_can_be_annotated_through_their_locus(self):
        graph = self.graph
        for allele in (
            graph.insert("AT", before=graph[1]),
            graph.add_insertion("CT", after=graph[5]),
            graph.replace(graph[0], "TC"),
            graph.add_variant(graph[-1], "TG"),
        ):
            self.assertIsInstance(allele, gen.Allele)
            self.assertIsNone(allele.span)
            annotation = graph.add_annotation(allele.locus, str(allele.locus))
            self.assertEqual(annotation.locus, allele.locus)
            self.assertIn(annotation, graph.annotations)

    def test_alleles_are_not_annotation_targets(self):
        graph = self.graph
        variant = graph.add_variant(graph[1], "T")
        deletion = graph.delete(graph[5])
        for target, message in (
            (variant, "pass allele.locus"),
            (deletion, "deletions have no bases"),
            (deletion.locus, "not None; deletions have no bases"),
            ("example:1-2", "must be a Locus$"),
        ):
            with self.subTest(target=target):
                with self.assertRaisesRegex(TypeError, message):
                    graph.add_annotation(target, "edit")
        self.assertEqual(len(graph.annotations), 0)

    def test_reverse_bypass_keeps_reading_order(self):
        reverse = self.graph[:].reverse_complement()
        span = reverse[1], reverse[3]
        result = self.graph.add_bypass(span)
        self.assertEqual(result.span, span)
        self.assertEqual(
            set(map(str, self.graph.all_sequences())), {"AACCGGTT", "AACCT"}
        )

    def test_empty_sequence_errors_name_the_add_method(self):
        with self.assertRaisesRegex(ValueError, "add_variant.*add_bypass"):
            self.graph.add_variant(self.graph[2], "")
        with self.assertRaisesRegex(ValueError, "add_insertion"):
            self.graph.add_insertion("", after=self.graph[2])

    def test_history_names_the_add_method(self):
        graph = self.graph
        donor = self.repository.import_sequence("AG", name="donor", sample="other")
        for method, args, keywords in (
            ("add_variant", (graph[1], "T"), {}),
            ("add_insertion", ("G",), {"after": graph[3]}),
            ("add_bypass", (graph[5],), {}),
            ("add_subgraph", (donor,), {"before": graph.sink}),
        ):
            with self.subTest(method=method):
                getattr(graph, method)(*args, **keywords)
                message = self.repository.get_operations()[0].message
                self.assertIn(method, message)
                self.assertNotIn("stack", message)
