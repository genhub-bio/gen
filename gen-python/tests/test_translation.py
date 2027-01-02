"""Translation from the graph boundary or a single oriented base."""

import gen

from test_api import FIXTURES, RepositoryTestCase


class TranslationTests(RepositoryTestCase):
    def graph(self, sequence):
        return self.repository.import_sequence(sequence, name="chr", sample="dna")

    def assert_proteins(self, graph, *sequences):
        self.assertEqual(set(map(str, graph.all_sequences())), set(sequences))

    def test_circular_genbank_reverse_gene(self):
        plasmid = FIXTURES.parent / "gen-python" / "examples" / "puc19.gbk"
        graph = self.repository.import_genbank(str(plasmid), sample="wt")[0]
        self.assertIn(graph[0], (graph[-1] + 1).positions)
        with self.assertRaisesRegex(ValueError, "made no changes"):
            graph.circularize()
        gene = graph.get_annotation("bla", kind="gene")
        protein = graph.translate(start=gene.locus.start)
        [sequence] = map(str, protein.all_sequences())
        self.assertEqual(len(sequence), 287)
        self.assertTrue(sequence.startswith("MSIQHFRVAL"))
        self.assertTrue(sequence.endswith("EIGASLIKHW*"))

    def test_circular_graph_without_stop_ends_at_boundary(self):
        graph = self.repository.import_sequence("ATGAAACC", name="ring", circular=True)
        self.assert_proteins(graph.translate(), "MK")
        self.assert_proteins(graph.translate(start=graph[3], name="suffix"), "K")
        self.assert_proteins(graph.translate(strand="reverse", name="reverse"), "GF")

    def test_whole_graph_and_single_start_select_different_routes(self):
        graph = self.graph("ATGAAATAA")
        reference = graph[0]
        alternative = graph.add_variant(reference, "C").locus.start
        self.assertIsInstance(graph.start, gen.SuperPosition)
        protein = graph.translate()
        self.assertEqual(protein.name, "chr (protein)")
        self.assertEqual(protein.sample.name, graph.sample.name)
        self.assert_proteins(protein, "MK*", "LK*")
        self.assert_proteins(graph.translate(start=reference, name="reference"), "MK*")
        self.assert_proteins(graph.translate(start=alternative, name="other"), "LK*")

    def test_position_follows_downstream_variants_past_feature_end(self):
        graph = self.graph("CCATGAAATAACCC")
        feature = graph.add_annotation(graph[2:5], "start")
        graph.add_variant(graph[5], "T")
        self.assert_proteins(graph.translate(start=feature.locus.start), "MK*", "M*")

    def test_frameshift_bypassing_feature_end_reaches_its_own_stop(self):
        graph = self.graph("ATGAAATAACTAA")
        feature = graph.add_annotation(graph[:9], "coding")
        graph.add_bypass(feature.locus.end)
        self.assert_proteins(graph.translate(start=feature.locus.start), "MK*", "MKY*")

    def test_reverse_position_includes_start_and_excludes_trailing_context(self):
        graph = self.graph("TTATTTCATGGG")
        start = graph[:9].reverse_complement().start
        self.assert_proteins(graph.translate(start=start), "MK*")
        self.assert_proteins(graph.translate(strand="reverse", name="whole"), "PMK*")

    def test_imported_features_supply_positions(self):
        graph = self.graph("CCATGAAATAATTATTTCATGG")
        gff = self.root / "features.gff3"
        gff.write_text(
            "##gff-version 3\n"
            "chr\tx\tgene\t1\t11\t.\t+\t.\tID=g1;Name=abc\n"
            "chr\tx\tCDS\t3\t11\t.\t+\t0\tID=c1;Name=abc\n"
        )
        bed = self.root / "features.bed"
        bed.write_text("chr\t11\t20\tabc\t0\t-\n")
        self.repository.import_annotations(str(gff), name="genes")
        self.repository.import_annotations(str(bed), name="sites")
        with self.assertRaisesRegex(ValueError, "3 annotations"):
            graph.get_annotation("abc")
        coding = graph.get_annotation("abc", kind="CDS")
        site = graph.get_annotation("abc", track="sites")
        self.assert_proteins(
            graph.translate(start=coding.locus.start, name="gff"), "MK*"
        )
        self.assert_proteins(graph.translate(start=site.locus.start, name="bed"), "MK*")

    def test_frame_and_codon_table(self):
        graph = self.graph("CCATGTGATAA")
        protein = graph.translate(start=graph[0], frame=1, codon_table=4)
        self.assert_proteins(protein, "MW*")

    def test_invalid_starts_do_not_write(self):
        graph = self.graph("ATGAAATAA")
        operations = len(self.repository.get_operations())
        for start in (graph[0] | graph[1], 0, "abc", graph[:3]):
            with self.subTest(start=start), self.assertRaises(TypeError):
                graph.translate(start=start)
        for start in (graph.source, graph.sink):
            with self.subTest(start=start), self.assertRaises(ValueError):
                graph.translate(start=start)
        with self.assertRaisesRegex(ValueError, "strand"):
            graph.translate(start=graph[0], strand="forward")
        self.assertEqual(len(self.repository.get_operations()), operations)
