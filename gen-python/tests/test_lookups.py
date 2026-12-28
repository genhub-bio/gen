"""Finding one sample, sequence graph or annotation by name."""

import gen

from test_api import FIXTURES, RepositoryTestCase


class SampleLookupTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        for name in ("chr1", "chr2"):
            self.repository.import_sequence("ACGTACGT", name=name, sample="strain")
        self.sample = self.repository.get_sample("strain")

    def test_graphs_are_found_by_name_and_by_position(self):
        self.assertEqual(self.sample["chr2"].name, "chr2")
        self.assertEqual(self.sample["chr2"].sample.name, "strain")
        self.assertEqual(self.sample[-1], list(self.sample)[-1])

    def test_unknown_graph_name_lists_the_available_ones(self):
        with self.assertRaisesRegex(KeyError, "'chr3'.*'chr1', 'chr2'"):
            self.sample["chr3"]
        with self.assertRaisesRegex(KeyError, "has no sequence graphs"):
            self.repository.new_sample("empty")["chr1"]

    def test_new_sample_returns_live_views_without_reserving_the_name(self):
        repo = self.repository
        head = repo.current_branch.head
        first = repo.new_sample("design")
        second = repo.new_sample("design")
        self.assertEqual(len(first), 0)
        self.assertEqual([sample.name for sample in repo.samples], ["strain"])
        self.assertEqual(repo.current_branch.head, head)
        self.assertFalse(repo.current_branch.dirty)
        with self.assertRaises(ValueError):
            repo.get_sample("design")

        repo.import_sequence("ACGT", name="one", sample=first)
        self.assertIn("one", second)
        with self.assertRaisesRegex(ValueError, "design.*already.*get_sample"):
            repo.new_sample("design")
        repo.import_sequence("TGCA", name="two", sample=second)
        for sample in (first, second, repo.get_sample("design")):
            self.assertCountEqual([graph.name for graph in sample], ["one", "two"])

    def test_new_sample_checks_only_the_requested_collection(self):
        with self.assertRaisesRegex(ValueError, "strain.*default"):
            self.repository.new_sample("strain")
        other = self.repository.new_sample("strain", collection="other")
        self.assertEqual(other.collection, "other")
        self.repository.import_sequence("ACGT", name="extra", sample=other)
        self.assertNotIn("extra", self.sample)
        self.assertIn("extra", self.repository.get_sample("strain", collection="other"))
        with self.assertRaisesRegex(ValueError, "strain.*other"):
            self.repository.new_sample("strain", collection="other")

    def test_new_sample_rejects_an_empty_name(self):
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            self.repository.new_sample("")

    def test_sample_lookups_follow_transaction_rollback(self):
        repo = self.repository
        sample = repo.new_sample("trial")
        with repo.transaction("Try an import") as transaction:
            repo.import_sequence("ACGT", name="one", sample=sample)
            self.assertIn("one", repo.get_sample("trial"))
            with self.assertRaises(ValueError):
                repo.new_sample("trial")
            transaction.rollback()
        self.assertEqual(len(sample), 0)
        self.assertEqual(len(repo.new_sample("trial")), 0)
        with self.assertRaises(ValueError):
            repo.get_sample("trial")

    def test_other_keys_keep_their_list_errors(self):
        with self.assertRaises(IndexError):
            self.sample[2]
        with self.assertRaises(TypeError):
            self.sample[1.5]

    def test_membership_accepts_names_and_graphs(self):
        copy = self.sample.copy("copy")
        self.assertIn("chr1", self.sample)
        self.assertNotIn("chr3", self.sample)
        self.assertIn(self.sample[0], self.sample)
        self.assertNotIn(copy[0], self.sample)
        self.assertNotIn(1, self.sample)

    def test_get_sample_names_the_collection_that_has_the_sample(self):
        self.repository.import_sequence(
            "ACGT", name="p", sample="elsewhere", collection="plasmids"
        )
        with self.assertRaisesRegex(ValueError, "collection=.*'plasmids'"):
            self.repository.get_sample("elsewhere")
        found = self.repository.get_sample("elsewhere", collection="plasmids")
        self.assertIn("p", found)
        with self.assertRaises(ValueError) as raised:
            self.repository.get_sample("absent")
        self.assertNotIn("collection=", str(raised.exception))


class AnnotationLookupTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        puc19 = FIXTURES.parent / "gen-python" / "examples" / "puc19.gbk"
        self.graph = self.repository.import_genbank(str(puc19), sample="plasmid")[0]

    def test_unique_name_is_enough(self):
        site = self.graph.get_annotation("MCS")
        self.assertIn(site, self.graph.annotations)
        self.assertEqual(site.name, "MCS")

    def test_repeated_name_lists_the_candidates(self):
        with self.assertRaises(ValueError) as raised:
            self.graph.get_annotation("bla")
        message = str(raised.exception)
        for part in (
            "2 annotations",
            "sig_peptide",
            "69 bp",
            "gene",
            "861 bp",
            "kind=",
        ):
            self.assertIn(part, message)

    def test_kind_and_track_narrow_a_repeated_name(self):
        gene = self.graph.get_annotation("bla", kind="gene")
        self.assertEqual((gene.kind, len(gene)), ("gene", 861))
        signal = self.graph.get_annotation("bla", kind="sig_peptide", track=gene.track)
        self.assertEqual(len(signal), 69)

    def test_missing_annotation_says_what_exists(self):
        with self.assertRaisesRegex(ValueError, "no annotation named 'blah'.*'MCS'"):
            self.graph.get_annotation("blah")
        with self.assertRaisesRegex(ValueError, "kind 'CDS'.*that name has.*861 bp"):
            self.graph.get_annotation("bla", kind="CDS")
        bare = self.repository.import_sequence("ACGT", name="bare", sample="bare")
        with self.assertRaisesRegex(ValueError, "has no annotations"):
            bare.get_annotation("bla")

    def test_get_annotations_filters(self):
        everything = self.graph.annotations
        self.assertEqual(self.graph.get_annotations(), everything)
        self.assertEqual(len(self.graph.get_annotations("bla")), 2)
        genes = self.graph.get_annotations(kind="gene")
        self.assertEqual(genes, [item for item in everything if item.kind == "gene"])
        self.assertTrue(genes)
        self.assertEqual(self.graph.get_annotations("bla", kind="CDS"), [])
        self.assertEqual(self.graph.get_annotations(track="absent"), [])

    def test_long_lists_of_names_are_cut_off(self):
        graph = self.repository.import_sequence("ACGT" * 10, name="g", sample="many")
        for index in range(22):
            graph.add_annotation(graph.locus(index, index + 1), f"site{index:02}")
        with self.assertRaisesRegex(ValueError, "'site19' and 2 more$"):
            graph.get_annotation("site99")

    def test_annotations_without_a_feature_type_have_no_kind(self):
        stored = self.graph.add_annotation(self.graph.locus(0, 5), "mine", track="mine")
        self.assertIsNone(stored.kind)
        self.assertIsNone(gen.Annotation(self.graph.locus(0, 5), "memory").kind)
        self.assertEqual(self.graph.get_annotations(track="mine"), [stored])

    def test_file_features_are_found_by_name_and_track(self):
        graph = self.repository.import_fasta(str(FIXTURES / "simple.fa"))[0]
        self.repository.import_annotations(str(FIXTURES / "simple.gff"), name="genes")
        [feature, *_] = graph.get_annotations(track="genes")
        self.assertIn(feature, graph.get_annotations(feature.name, track="genes"))

    def import_features(self, filename, *lines):
        graph = self.repository.import_sequence("ACGT" * 10, name="chr", sample="s")
        path = self.root / filename
        path.write_text("\n".join(lines) + "\n")
        self.repository.import_annotations(str(path), name="features")
        return graph

    def test_gff_features_have_a_kind(self):
        graph = self.import_features(
            "features.gff3",
            "##gff-version 3",
            "chr\tx\tgene\t1\t30\t.\t+\t.\tID=g1;Name=abc",
            "chr\tx\tCDS\t1\t9\t.\t+\t0\tID=c1;Name=abc",
            "chr\tx\tCDS\t19\t27\t.\t+\t0\tID=c1;Name=abc",
        )
        with self.assertRaisesRegex(ValueError, "2 annotations named 'abc'"):
            graph.get_annotation("abc")
        gene = graph.get_annotation("abc", kind="gene")
        self.assertEqual((gene.kind, gene.track, len(gene)), ("gene", "features", 30))
        coding = graph.get_annotation("abc", kind="CDS")
        self.assertEqual(len(coding), 18)
        self.assertNotEqual(gene.id, coding.id)
        self.assertEqual(graph.get_annotations(kind="CDS"), [coding])

    def test_bed_features_have_no_kind(self):
        graph = self.import_features("features.bed", "chr\t0\t9\tabc\t0\t+")
        self.assertIsNone(graph.get_annotation("abc").kind)
