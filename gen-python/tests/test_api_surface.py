"""The public names, types and hash handling that make the API predictable for agents."""

import gzip
import os

import gen

from test_api import FIXTURES, RepositoryTestCase


class PublicNamespaceTests(RepositoryTestCase):
    def test_dir_lists_only_the_public_names(self):
        self.assertEqual(set(dir(gen)), set(gen.__all__))

    def test_internal_classes_and_leaked_helpers_are_not_public(self):
        for name in (
            "NodeSlice",
            "SequencePart",
            "GraphWidget",
            "TextGraphWidget",
            "version",
            "PackageNotFoundError",
        ):
            with self.subTest(name=name):
                self.assertNotIn(name, gen.__all__)
                self.assertNotIn(name, dir(gen))

    def test_library_construction_is_only_on_the_repository(self):
        for method in ("add_library", "add_library_files"):
            with self.subTest(method=method):
                self.assertFalse(hasattr(gen.SequenceGraph, method))

    def test_junction_helpers_are_internal(self):
        self.assertFalse(hasattr(gen.Position, "is_adjacent_to_junction"))
        for owner in (gen.Position, gen.SequenceGraph):
            with self.subTest(owner=owner):
                self.assertFalse(hasattr(owner, "resolve_junctions"))

    def test_removed_and_hidden_repository_methods_are_not_listed(self):
        public = {name for name in dir(self.repository) if not name.startswith("_")}
        for name in (
            "plot",
            "make_stitch",
            "update_with_sequence",
            "update_with_library",
            "update_with_library_files",
            "get_sequence_graphs_by_collection",
            "get_sequence_graph_by_id",
            "get_node_sequence",
            "get_remotes",
            "db_path",
            "export_fasta",
            "export_gfa",
            "export_genbank",
            "derive_chunks",
            "derive_subgraph",
        ):
            with self.subTest(name=name):
                self.assertNotIn(name, public)


class HashHandlingTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_fasta(str(FIXTURES / "simple.fa"))[0]

    def test_sequence_graph_ids_are_hashable_and_round_trip(self):
        self.assertIsInstance(self.graph.id, gen.HashId)
        self.assertEqual(self.repository.get_sequence_graph(self.graph.id), self.graph)
        self.assertEqual(
            self.repository.get_sequence_graph(str(self.graph.id)), self.graph
        )
        self.assertEqual({self.graph.id: "graph"}[self.graph.id], "graph")

    def test_exported_edge_ids_are_hash_ids_with_value_equality(self):
        def edge_ids():
            return [
                weight["edge_id"]
                for weights in self.graph.to_dict()["edges"].values()
                for weight in weights
            ]

        original = edge_ids()
        self.assertTrue(original)
        self.assertTrue(all(isinstance(edge, gen.HashId) for edge in original))
        lookup = {edge: edge.to_bytes() for edge in original}
        for edge in edge_ids():
            self.assertEqual(lookup[edge], edge.to_bytes())

    def test_operation_ids_and_branch_heads_are_hash_ids(self):
        [operation, *_] = self.repository.get_operations()
        self.assertIsInstance(operation.id, gen.HashId)
        self.assertEqual(len(operation.id.to_bytes()), 20)
        self.assertEqual(self.repository.current_branch.head, operation.id)
        self.assertEqual(hash(self.repository.current_branch.head), hash(operation.id))
        self.assertEqual(
            {operation: "head"}[self.repository.get_operations()[0]], "head"
        )
        self.assertEqual(str(operation), str(operation.id))

    def test_operation_hash_ids_are_accepted_as_references(self):
        base = self.repository.get_operations()[0]
        branch = self.repository.create_branch("from_hash", base.id)
        self.assertEqual(branch.head, base.id)

    def test_annotation_ids_are_hash_ids_with_value_equality(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        annotation = self.graph.add_annotation(locus, "site", track="sites")
        [stored] = [item for item in self.graph.annotations if item.name == "site"]
        self.assertIsInstance(stored.id, gen.HashId)
        self.assertEqual(stored, annotation)
        self.assertEqual(hash(stored), hash(annotation))
        self.assertEqual(len({stored, annotation}), 1)
        self.assertNotEqual(stored, gen.Annotation(locus[1:4], "site"))

    def test_annotation_exposes_track_but_not_group_or_segments(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.graph.add_annotation(locus, "site", track="sites")
        [stored] = [item for item in self.graph.annotations if item.name == "site"]
        self.assertEqual(stored.track, "sites")
        self.assertFalse(hasattr(stored, "group"))
        self.assertFalse(hasattr(stored, "segments"))

    def test_asset_ids_are_hash_ids(self):
        assets = self.repository.get_assets()
        self.assertIsInstance(assets[0].id, gen.HashId)
        by_asset = {asset: 1 for asset in assets}
        for asset in self.repository.get_assets():
            self.assertEqual(by_asset[asset], 1)


class SampleAndGraphNamingTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.graph = self.sample[0]

    def test_sample_and_graph_report_collection_and_sample(self):
        self.assertEqual(self.graph.collection, self.sample.collection)
        self.assertIsInstance(self.graph.sample, gen.Sample)
        self.assertEqual(self.graph.sample.name, self.sample.name)
        self.assertEqual(list(self.graph.sample), list(self.sample))

    def test_get_sequence_graphs_filters(self):
        self.sample.copy("other")
        self.assertEqual(len(self.repository.get_sequence_graphs()), 2)
        by_name = self.repository.get_sequence_graphs(name=self.graph.name)
        self.assertEqual(len(by_name), 2)
        [only] = self.repository.get_sequence_graphs(sample="other")
        self.assertEqual(only.sample.name, "other")
        self.assertEqual(
            self.repository.get_sequence_graphs(sample=self.sample), [self.graph]
        )
        self.assertEqual(
            len(self.repository.get_sequence_graphs(collection=self.sample.collection)),
            2,
        )
        self.assertEqual(self.repository.get_sequence_graphs(collection="absent"), [])

    def test_remotes_is_a_property(self):
        self.assertEqual(self.repository.remotes, [])
        self.repository.add_remote("origin", "https://example.com/r")
        self.assertEqual(
            [remote.name for remote in self.repository.remotes], ["origin"]
        )


class NodeAndPositionTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_fasta(str(FIXTURES / "simple.fa"))[0]
        [self.locus] = self.graph.search("GGAACACA", sequence_kind="exact")

    def test_node_reads_its_own_sequence(self):
        node = self.locus.start.node
        self.assertEqual(len(node.sequence), node.length)
        self.assertIn("GGAACACA", node.sequence)
        for graph_node in self.graph.to_dict()["nodes"]:
            self.assertEqual(len(graph_node.sequence), graph_node.length)

    def test_position_and_superposition_report_their_graph(self):
        position = self.locus.start
        self.assertEqual(position.graph, self.graph)
        self.assertEqual((position | self.locus.end).graph, self.graph)
        self.assertFalse(hasattr(position, "sequence_graph"))

    def test_on_takes_a_graph(self):
        other = self.graph.sample.copy("other")[0]
        self.assertEqual(self.locus.start.on(graph=other).graph, other)

    def test_locus_has_no_slices(self):
        self.assertFalse(hasattr(self.locus, "slices"))


class SequenceTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("ACGTACGT", name="seq", sample="s")

    def test_all_sequences_yield_sequence_objects_that_read_like_strings(self):
        [sequence] = list(self.graph.all_sequences())
        self.assertIsInstance(sequence, gen.Sequence)
        self.assertEqual(str(sequence), "ACGTACGT")
        self.assertEqual(sequence, "ACGTACGT")
        self.assertEqual(len(sequence), 8)
        self.assertEqual(sequence[1], "C")
        self.assertEqual(str(sequence[2:5]), "GTA")
        self.assertIn("GTAC", sequence)
        self.assertEqual({sequence: 1}["ACGTACGT"], 1)
        self.assertIsNone(sequence.name)
        self.assertLess(gen.Sequence("a", "AAA"), sequence)
        self.assertEqual(
            [str(item) for item in sorted([sequence, gen.Sequence(None, "AAA"), "CC"])],
            ["AAA", "ACGTACGT", "CC"],
        )
        with self.assertRaises(TypeError):
            sequence < 3

    def test_reverse_complement_preserves_name_and_toggles_strand(self):
        part = gen.Sequence("part", "AaCGt")
        reverse = part.reverse_complement()
        self.assertIsNot(reverse, part)
        self.assertEqual(
            (part.name, part.sequence, part.strand), ("part", "AaCGt", "+")
        )
        self.assertEqual(
            (reverse.name, reverse.sequence, reverse.strand), ("part", "aCGtT", "-")
        )
        restored = reverse.reverse_complement()
        self.assertEqual(
            (restored.name, restored.sequence, restored.strand),
            (part.name, part.sequence, part.strand),
        )
        for field in ("name", "sequence", "strand"):
            with self.subTest(field=field), self.assertRaises(AttributeError):
                setattr(reverse, field, "changed")
        piece = reverse[1:4]
        self.assertEqual((piece.name, piece.sequence, piece.strand), (None, "CGt", "-"))
        self.assertEqual(piece.reverse_complement().strand, "+")

    def test_reverse_complement_compares_and_hashes_by_bases(self):
        reverse = gen.Sequence("part", "AG").reverse_complement()
        forward = gen.Sequence("other", "CT")
        self.assertEqual(reverse, "CT")
        self.assertEqual(reverse, forward)
        self.assertEqual(len({"CT", forward, reverse}), 1)
        self.assertEqual({reverse: 1}["CT"], 1)
        self.assertLess("CC", reverse)
        self.assertLess(reverse, gen.Sequence(None, "G"))

    def test_reverse_complement_accepts_only_iupac_dna(self):
        for bases, expected in (
            ("ACGTRYSWKMBDHVN", "NBDHVKMWSRYACGT"),
            ("acgtryswkmbdhvn", "nbdhvkmwsryacgt"),
            ("", ""),
        ):
            with self.subTest(bases=bases):
                reverse = gen.Sequence(None, bases).reverse_complement()
                self.assertEqual(reverse, expected)
                self.assertEqual(reverse.reverse_complement(), bases)
        for bases in ("AU", "u", "PEPTIDE", "A-C", "A C", "Å"):
            with (
                self.subTest(bases=bases),
                self.assertRaisesRegex(ValueError, "IUPAC DNA"),
            ):
                gen.Sequence(None, bases).reverse_complement()

    def test_reverse_option_preserves_forward_node_identity(self):
        part = gen.Sequence("palindrome", "GC")
        reverse = part.reverse_complement()
        forward = self.repository.import_library("lib", [[part]] * 3, sample="forward")
        mixed = self.repository.import_library(
            "lib", [[reverse, part], [reverse], [part]], sample="mixed"
        )
        self.assertCountEqual(
            [(a.locus.start.node, a.locus.strand) for a in mixed.annotations],
            [
                (forward[0].node, "+"),
                (forward[0].node, "-"),
                (forward[2].node, "-"),
                (forward[4].node, "+"),
            ],
        )

    def test_named_sequences_build_libraries(self):
        part = gen.Sequence
        graph = self.repository.import_library(
            "lib", [[part("a", "AAAA")], [part("b", "CC"), part("c", "GG")]]
        )
        self.assertEqual(
            sorted(str(sequence) for sequence in graph.all_sequences()),
            ["AAAACC", "AAAAGG"],
        )

    def test_add_subgraph_preserves_library_end_sharing(self):
        parts = self.root / "parts.fa"
        layout = self.root / "layout.csv"
        parts.write_text(">a\nATT\n>b\nCTT\n>c\nAAC\n>d\nAAG\n")
        layout.write_text("a,c\nb,d\n")
        columns = [
            [gen.Sequence("a", "ATT"), gen.Sequence("b", "CTT")],
            [gen.Sequence("c", "AAC"), gen.Sequence("d", "AAG")],
        ]
        plain = self.graph.sample.copy("plain")[0]
        merged = self.graph.sample.copy("merged")[0]
        files = self.graph.sample.copy("files")[0]
        donors = [
            self.repository.import_library("plain", columns, sample="inserts"),
            self.repository.import_library(
                "merged", columns, sample="inserts", merge_ends=True
            ),
            self.repository.import_library_files(
                "files", str(parts), str(layout), sample="inserts", merge_ends=True
            ),
        ]
        for graph, donor in zip((plain, merged, files), donors, strict=True):
            graph.add_subgraph(donor, after=graph[1], before=graph[6])
            self.assertEqual(graph[:].sequence, "ACGTACGT")
            self.assertEqual(len(graph.sample), 1)
        expected = ["ACGTACGT"] + [
            f"AC{left}{right}GT" for left in ("ATT", "CTT") for right in ("AAC", "AAG")
        ]
        self.assertCountEqual(map(str, plain.all_sequences()), expected)
        plain_loci = {a.name: a.locus for a in plain.annotations}
        self.assertNotEqual(plain_loci["b"][1].node, plain_loci["a"][1].node)
        for graph in (merged, files):
            self.assertCountEqual(map(str, graph.all_sequences()), expected)
            loci = {a.name: a.locus for a in graph.annotations}
            self.assertEqual(loci["b"][1].node, loci["a"][1].node)
            self.assertEqual(loci["c"][0].node, loci["d"][0].node)
            self.assertEqual(str(loci["b"].sequence), "CTT")

    def test_library_designs_share_only_the_span_boundaries(self):
        graph = self.graph
        first = self.repository.import_library(
            "first_design",
            [
                [gen.Sequence("left", "AA")],
                [gen.Sequence("middle", "TT")],
                [gen.Sequence("right", "CC")],
            ],
            sample="inserts",
        )
        parts = self.root / "parts.fa"
        layout = self.root / "layout.csv"
        parts.write_text(">first\nGG\n>middle\nTT\n>last\nAA\n")
        layout.write_text("first,middle,last\n")
        second = self.repository.import_library_files(
            "second_design", str(parts), str(layout), sample="inserts"
        )
        for donor in (first, second):
            graph.add_subgraph(donor, after=graph[1], before=graph[6])
        assets = {asset.name for asset in self.repository.get_assets()}
        self.assertTrue({parts.name, layout.name} <= assets)

        self.assertEqual(str(graph[:]), "ACGTACGT")
        self.assertCountEqual(
            map(str, graph.all_sequences()), ["ACGTACGT", "ACAATTCCGT", "ACGGTTAAGT"]
        )
        left, right = graph[1].node, graph[6].node
        branches = graph.successors(left)
        self.assertEqual(len(branches), 3)
        seen = set()
        for node in branches:
            previous = left
            while node != right:
                self.assertNotIn(node, seen)
                seen.add(node)
                self.assertEqual(graph.predecessors(node), [previous])
                previous = node
                [node] = graph.successors(node)
        self.assertEqual(len(seen), 7)
        self.assertEqual(len(graph.predecessors(right)), 3)
        self.assertEqual(len([a for a in graph.annotations if a.name == "middle"]), 2)

    def test_imported_library_can_target_an_alternative(self):
        graph = self.graph
        library = self.repository.import_library(
            "insert", [[gen.Sequence("part", "CT")]], sample="inserts"
        )
        arm = graph.add_variant((graph[2], graph[5]), "AAAA").locus
        graph.add_subgraph(library, after=arm[0], before=arm[3])
        self.assertCountEqual(
            map(str, graph.all_sequences()), ["ACGTACGT", "ACAAAAGT", "ACACTAGT"]
        )

    def test_splice_library_replaces_or_inserts_without_a_bypass(self):
        library = self.repository.import_library(
            "insert",
            [[gen.Sequence("first", "AA"), gen.Sequence("second", "TT")]],
            sample="inserts",
        )
        for mode, suffix in (("replace", "GT"), ("insert", "GTACGT")):
            with self.subTest(mode=mode):
                graph = self.graph.sample.copy(mode)[0]
                if mode == "replace":
                    graph.splice(library, after=graph[1], before=graph[6])
                else:
                    graph.splice(library, before=graph[2])
                self.assertCountEqual(
                    map(str, graph.all_sequences()), ["ACAA" + suffix, "ACTT" + suffix]
                )
                self.assertEqual(graph[:].sequence, "AC" + library[:].sequence + suffix)
                self.assertEqual(len(graph.sample), 1)
        self.assertEqual(self.graph[:].sequence, "ACGTACGT")

    def test_library_files_merge_ends(self):
        parts = self.root / "parts.fa"
        layout = self.root / "layout.csv"
        parts.write_text(">a\nATT\n>b\nCTT\n>c\nAAC\n>d\nAAG\n")
        layout.write_text("a,c\nb,d\n")
        graph = self.repository.import_library_files(
            "merged", str(parts), str(layout), merge_ends=True
        )
        loci = {a.name: a.locus for a in graph.annotations}
        self.assertEqual(loci["b"][1].node, loci["a"][1].node)
        self.assertEqual(loci["c"][0].node, loci["d"][0].node)
        self.assertEqual(str(loci["b"].sequence), "CTT")

    def test_library_merged_ends_preserve_all_nine_combinations(self):
        left = ["ATT", "CTT", "GTT"]
        right = ["AAC", "AAG", "AAT"]
        columns = [
            [gen.Sequence(text, text) for text in column] for column in (left, right)
        ]
        graph = self.repository.import_library("merge_ends", columns, merge_ends=True)
        self.assertCountEqual(
            map(str, graph.all_sequences()), [a + b for a in left for b in right]
        )
        self.assertCountEqual(
            [str(node.sequence) for node in graph.to_dict()["nodes"] if node.length],
            ["A", "C", "G", "TT", "AA", "C", "G", "T"],
        )

        annotations = {a.name: a.locus for a in graph.annotations}
        self.assertCountEqual(annotations.keys(), left + right)
        for name, locus in annotations.items():
            self.assertEqual(str(locus.sequence), name)
        self.assertEqual(
            self.node_runs(annotations["CTT"]),
            [[annotations["CTT"][0].node, 1], [annotations["ATT"][1].node, 2]],
        )
        self.assertEqual(
            self.node_runs(annotations["AAG"]),
            [[annotations["AAC"][0].node, 2], [annotations["AAG"][2].node, 1]],
        )

    def test_library_annotation_follows_both_shared_ends(self):
        part = gen.Sequence
        graph = self.repository.import_library(
            "both",
            [
                [part("left", "G")],
                [part("first", "ACT"), part("second", "AGGT")],
                [part("right", "C")],
            ],
            merge_ends=True,
        )
        annotations = {a.name: a.locus for a in graph.annotations}
        first, second = annotations["first"], annotations["second"]
        self.assertEqual(str(second.sequence), "AGGT")
        self.assertEqual(
            self.node_runs(second),
            [[first[0].node, 1], [second[1].node, 2], [first[2].node, 1]],
        )

    def test_library_can_skip_part_annotations(self):
        part = gen.Sequence
        columns = [[part("one", "ACT"), part("two", "GCT")], [part("fixed", "A")]]
        for merge_ends in (False, True):
            with self.subTest(merge_ends=merge_ends):
                graph = self.repository.import_library(
                    f"unannotated-{merge_ends}",
                    columns,
                    merge_ends=merge_ends,
                    annotate_parts=False,
                )
                self.assertEqual(graph.annotations, [])
                self.assertCountEqual(map(str, graph.all_sequences()), ["ACTA", "GCTA"])

    def test_library_merged_ends_keep_reused_fixed_parts_intact(self):
        shared = gen.Sequence("shared", "ACT")
        columns = [[shared], [shared, gen.Sequence("other", "AGT")], [shared]]
        graph = self.repository.import_library("reused", columns, merge_ends=True)
        self.assertCountEqual(
            map(str, graph.all_sequences()), ["ACTACTACT", "ACTAGTACT"]
        )

    def test_library_merged_ends_reject_empty_middles_before_import(self):
        columns = [
            [gen.Sequence("short", "TT"), gen.Sequence("long", "ATT")],
            [gen.Sequence("fixed", "G")],
        ]
        with self.assertRaisesRegex(ValueError, "column 1"):
            self.repository.import_library("lib", columns, merge_ends=True)
        graph = self.repository.import_library("lib", columns)
        self.assertCountEqual(map(str, graph.all_sequences()), ["TTG", "ATTG"])

    def test_unnamed_sequences_cannot_be_library_parts(self):
        [sequence] = list(self.graph.all_sequences())
        with self.assertRaises(ValueError):
            self.repository.import_library("lib", [[sequence]])


class AssetTests(RepositoryTestCase):
    def test_add_file_keeps_a_file_without_importing_sequence(self):
        readme = self.root / "README.txt"
        readme.write_text("notes for the design")
        asset = self.repository.add_file(readme, message="add readme")
        self.assertIsInstance(asset, gen.Asset)
        self.assertEqual(asset.name, "README.txt")
        self.assertEqual(self.repository.get_operations()[0].message, "add readme")
        self.assertEqual(self.repository.get_sequence_graphs(), [])
        self.assertIn(asset, self.repository.get_assets())

    def test_asset_path_is_the_hashed_stored_copy(self):
        readme = self.root / "README.txt"
        readme.write_text("notes for the design")
        asset = self.repository.add_file(str(readme))
        self.assertTrue(asset.path.is_file())
        self.assertNotEqual(asset.path.name, "README.txt")
        self.assertEqual(
            gzip.decompress(asset.path.read_bytes()), b"notes for the design"
        )
        # samefile ignores how the platform spells the path (Windows short names, \\?\ prefixes).
        self.assertTrue(
            any(
                os.path.samefile(parent, self.repository.gen_dir)
                for parent in asset.path.parents
            )
        )

    def test_save_as_copies_under_a_chosen_name(self):
        readme = self.root / "README.txt"
        readme.write_text("notes for the design")
        asset = self.repository.add_file(readme)
        copy = asset.save_as(self.root / "renamed.md")
        self.assertEqual(copy.read_text(), "notes for the design")
        folder = self.root / "out"
        folder.mkdir()
        inside = asset.save_as(folder)
        self.assertEqual(inside.name, "README.txt")
        with self.assertRaises(FileExistsError):
            asset.save_as(self.root / "renamed.md")
        readme.unlink()
        self.assertEqual(asset.save_as(self.root / "renamed.md", overwrite=True), copy)

    def test_add_file_rejects_duplicates_and_missing_files(self):
        readme = self.root / "README.txt"
        readme.write_text("notes")
        self.repository.add_file(readme)
        with self.assertRaises(RuntimeError):
            self.repository.add_file(readme)
        with self.assertRaises(FileNotFoundError):
            self.repository.add_file(self.root / "absent.txt")

    def test_imported_files_are_assets_too(self):
        self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        [asset] = [
            asset for asset in self.repository.get_assets() if asset.name == "simple.fa"
        ]
        self.assertIn(b">", gzip.decompress(asset.path.read_bytes()))


class StitchTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.left = self.repository.import_sequence(
            "AAAACCCCGGGGTTTT", name="left", sample="s"
        )
        self.right = self.repository.import_sequence(
            "ACGTACGTAC", name="right", sample="s"
        )

    def sequences(self, graph):
        return sorted(str(sequence) for sequence in graph.all_sequences())

    def test_stitching_graphs_concatenates_them(self):
        stitched = self.repository.stitch([self.left, self.right], "joined", "both")
        self.assertEqual(self.sequences(stitched), ["AAAACCCCGGGGTTTTACGTACGTAC"])
        self.assertEqual(stitched.sample.name, "joined")

    def test_stitching_loci_does_not_need_subgraphs(self):
        before = len(self.repository.get_sequence_graphs())
        stitched = self.repository.stitch(
            [self.left.region("left:4-8"), self.right.region("right:2-6")],
            "joined",
            "pieces",
        )
        self.assertEqual(self.sequences(stitched), ["CCCCGTAC"])
        self.assertEqual(len(self.repository.get_sequence_graphs()), before + 1)

    def test_restitch_locus_starting_at_out_of_order_junction_block(self):
        product = self.repository.stitch(
            [self.left.locus(8, 12), self.left.locus(1, 5)], "joined", "product"
        )
        copied = self.repository.stitch([product.locus(0, 8)], "copy", "copied")
        self.assertEqual(self.sequences(copied), ["GGGGAAAC"])

    def test_a_graph_and_a_locus_can_be_mixed(self):
        stitched = self.repository.stitch(
            [self.left.region("left:0-4"), self.right], "joined", "mixed"
        )
        self.assertEqual(self.sequences(stitched), ["AAAAACGTACGTAC"])

    def test_stitched_locus_keeps_every_variant_inside_it(self):
        variant = self.left.sample.copy("variant")[0]
        variant.add_variant((variant[6], variant[7]), "TT")
        stitched = self.repository.stitch(
            [variant.region("left:4-12"), self.right.region("right:0-2")],
            "joined",
            "variants",
        )
        self.assertEqual(self.sequences(stitched), ["CCCCGGGGAC", "CCTTGGGGAC"])

    def test_stitching_a_multi_node_locus_keeps_a_current_path(self):
        edited = self.left.sample.copy("edited")[0]
        edited.replace((edited[6], edited[7]), "TT")
        stitched = self.repository.stitch(
            [edited.region("left:4-12"), self.right.region("right:0-2")],
            "joined",
            "edited",
        )
        self.assertEqual(self.sequences(stitched), ["CCTTGGGGAC"])
        path = self.root / "stitched.fa"
        stitched.export_fasta(str(path))
        self.assertIn("CCTTGGGGAC", path.read_text())

    def test_stitch_copies_annotations_clipped_to_each_part(self):
        self.left.add_annotation(self.left.locus(2, 6), "partial")
        self.left.add_annotation(self.left.locus(9, 12), "outside")
        self.right.add_annotation(
            self.right.locus(1, 4).reverse_complement(), "reverse"
        )
        joined = self.repository.stitch(
            [self.left.region("left:4-8"), self.right], "joined", "mixed"
        )
        self.assertEqual(
            sorted((a.name, a.locus.sequence) for a in joined.annotations),
            [("partial", "CC"), ("reverse", "ACG")],
        )

    def test_stitch_copies_inherited_annotations_of_derived_parts(self):
        self.left.add_annotation(self.left.locus(0, 3), "inherited", "shared")
        first, second = self.left.chunks([8], new_sample=["first", "second"])
        second.add_annotation(second.locus(5, 8), "own", "tags")
        joined = self.repository.stitch([first, second], "joined", "both")
        self.assertEqual(
            sorted((a.name, a.track, a.locus.sequence) for a in joined.annotations),
            [("inherited", "shared", "AAA"), ("own", "tags", "TTT")],
        )

    def test_stitch_keeps_a_feature_split_across_parts_as_separate_pieces(self):
        self.left.add_annotation(self.left.locus(6, 10), "across")
        joined = self.repository.stitch(
            [self.left.region("left:4-8"), self.left.region("left:8-12")],
            "joined",
            "halves",
        )
        self.assertEqual(
            sorted((a.name, a.locus.sequence) for a in joined.annotations),
            [("across", "CC"), ("across", "GG")],
        )

    def test_stitched_locus_keeps_annotations_on_its_variants(self):
        variant = self.left.sample.copy("variant")[0]
        variant.replace((variant[6], variant[7]), "TT")
        variant.add_annotation(variant.locus(5, 9), "edited")
        stitched = self.repository.stitch(
            [variant.region("left:4-12")], "joined", "variants"
        )
        self.assertEqual(
            [(a.name, a.locus.sequence) for a in stitched.annotations],
            [("edited", "CTTG")],
        )

    def test_stitching_rejects_bad_parts(self):
        with self.assertRaises(ValueError):
            self.repository.stitch([], "joined", "none")
        with self.assertRaises(TypeError):
            self.repository.stitch([self.left, "right"], "joined", "bad")
        with self.assertRaises(ValueError):
            self.repository.stitch(
                [self.left.region("left:0-4").reverse_complement(), self.right],
                "joined",
                "reversed",
            )
        with self.assertRaises(RuntimeError):
            self.repository.stitch([self.left, self.left], "joined", "twice")


class SubgraphAndCoordinateTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGGTTTT", name="seq", sample="s"
        )
        self.copy = self.graph.sample.copy("copy")[0]

    def test_graph_indexes_and_slices_follow_the_current_path(self):
        graph = self.copy
        original = graph.current_path
        self.assertIsInstance(original, gen.Locus)
        self.assertEqual(original, graph[:])
        graph.insert("TT", before=graph[4])
        graph.add_insertion("G", after=graph[0])
        self.assertEqual(graph.current_path, graph[:])
        self.assertEqual(graph.current_path.sequence, "AAAATTCCCCGGGGTTTT")
        self.assertEqual(original.sequence, "AAAACCCCGGGGTTTT")
        with self.assertRaises(AttributeError):
            graph.current_path = original
        self.assertIsInstance(graph[4], gen.Position)
        self.assertEqual(graph[4].graph, graph)
        self.assertEqual(graph[4] + 1, graph[5])
        self.assertEqual(graph[-1], original[-1])
        self.assertIsInstance(graph[3:7], gen.Locus)
        self.assertEqual(graph[3:7], graph.locus(3, 7))
        self.assertEqual(graph[3:7].sequence, "ATTC")
        self.assertEqual(graph[3:7][1].graph, graph)
        self.assertEqual(graph[-100:100], graph[:])
        self.assertEqual(graph[-4:], graph.locus(14, 18))
        graph.delete((graph[4], graph[5]))
        self.assertEqual(graph[:], original)

    def test_graph_indexing_errors(self):
        for key in (16, -17, 10**100, slice(3, 3), slice(5, 2)):
            with self.subTest(key=key), self.assertRaises(IndexError):
                self.graph[key]
        for step in (0, 2, -1):
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.graph[::step]
        with self.assertRaises(TypeError):
            self.graph["seq:1-3"]
        pathless = self.pathless_subgraph("loose")
        with self.assertRaisesRegex(ValueError, "no current path"):
            _ = pathless.current_path
        with self.assertRaisesRegex(ValueError, "no current path"):
            pathless[:]

    def test_project_reference_position_after_an_edit(self):
        self.copy.insert("TT", before=self.copy[4])
        projected = self.graph[4].on(self.copy)
        self.assertEqual(projected, self.copy[6])
        self.assertEqual(projected.graph, self.copy)
        self.assertEqual(projected - 1, self.copy[5])
        self.copy.delete((self.copy[6], self.copy[6]))
        with self.assertRaisesRegex(ValueError, "copy.*deleted"):
            self.graph[4].on(self.copy)

    def test_projection_explains_unrelated_samples(self):
        other = self.repository.import_sequence("AGTC", name="seq", sample="other")
        for point in (self.graph[0], self.graph[0] | self.graph[1]):
            with (
                self.subTest(point=point),
                self.assertRaisesRegex(ValueError, "seq.*other.*unrelated"),
            ):
                point.on(other)

    def test_graph_locus_matches_the_region_string(self):
        self.assertEqual(self.graph.locus(4, 8), self.graph.region("seq:4-8"))
        self.assertEqual(self.graph.locus(4, 8).sequence, "CCCC")
        for start, end in ((-1, 3), (5, 5), (8, 4)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    self.graph.locus(start, end)
        with self.assertRaises(ValueError):
            self.graph.locus(10, 99)

    def sequences(self, graph):
        return sorted(str(sequence) for sequence in graph.all_sequences())

    def test_subgraph_from_locus_positions_uses_its_start_and_end(self):
        locus = self.graph.locus(4, 12)
        child = self.graph.subgraph("sub", locus.start, locus.end)
        self.assertEqual(self.sequences(child), ["CCCCGGGG"])
        self.assertEqual(child.sample.name, "sub")

    def test_subgraph_from_a_locus_of_another_graph(self):
        locus = self.graph.locus(2, 10)
        self.copy.replace((self.copy[5], self.copy[6]), "TTT")
        child = self.copy.subgraph("sub", locus.start, locus.end)
        self.assertEqual(self.sequences(child), ["AACTTTCGG"])

    def test_subgraph_from_positions_keeps_every_variant(self):
        locus = self.graph.locus(2, 14)
        variant = self.copy
        variant.add_variant((variant[6], variant[7]), "TT")
        child = variant.subgraph("sub", locus.start, locus.end)
        self.assertEqual(self.sequences(child), ["AACCCCGGGGTT", "AACCTTGGGGTT"])

    def test_subgraph_by_coordinates_still_works(self):
        self.assertEqual(self.sequences(self.graph.subgraph("sub", 4, 8)), ["CCCC"])

    def test_subgraph_rejects_reverse_strand_locus_positions(self):
        locus = self.graph.locus(4, 12).reverse_complement()
        with self.assertRaises(ValueError):
            self.graph.subgraph("sub", locus.start, locus.end)

    def test_subgraph_fails_when_a_position_is_gone(self):
        locus = self.graph.locus(2, 10)
        self.copy.delete((self.copy[8], self.copy[11]))
        with self.assertRaises(ValueError):
            self.copy.subgraph("sub", locus.start, locus.end)

    def test_subgraph_fails_when_the_end_cannot_be_reached(self):
        locus = self.graph.locus(2, 10)
        with self.assertRaises(ValueError):
            self.graph.subgraph("sub", locus.end, locus.start)
        other = self.repository.import_sequence("TTTTTTTT", name="other", sample="o")
        with self.assertRaises(ValueError):
            other.subgraph("sub", locus.start, locus.end)

    def test_subgraph_rejects_other_argument_shapes(self):
        locus = self.graph.locus(2, 10)
        with self.assertRaises(TypeError):
            self.graph.subgraph("sub", locus)
        with self.assertRaises(TypeError):
            self.graph.subgraph("sub", "seq:2-10")

    def test_chunks_come_back_in_order_along_the_graph(self):
        chunks = self.graph.chunks(
            range(1, 16), new_sample="pieces", new_name=[f"part.{i}" for i in range(16)]
        )

        self.assertEqual(len(chunks), 16)
        self.assertEqual(
            "".join(self.sequences(chunk)[0] for chunk in chunks), "AAAACCCCGGGGTTTT"
        )
        stitched = self.repository.stitch(chunks, "rebuilt", "whole")
        self.assertEqual(self.sequences(stitched), ["AAAACCCCGGGGTTTT"])

    def test_locus_has_no_on_method(self):
        self.assertFalse(hasattr(self.graph.locus(2, 10), "on"))

    def pathless_subgraph(self, new_sample):
        """A subgraph from a position off the current path, so it has no path of its own."""
        variant = self.graph.sample.copy(new_sample + "_source")[0]
        inserted = variant.add_insertion("GG", after=variant.locus(4, 6).start).locus
        return variant.subgraph(new_sample, inserted.start, variant.locus(8, 10).end)

    def test_a_graph_without_a_current_path_cannot_be_stitched(self):
        pathless = self.pathless_subgraph("loose")
        self.assertEqual(self.sequences(pathless), ["GGCCCGG"])
        self.assertIsNone(self.export_path(pathless))
        locus = self.graph.locus(12, 16)
        last = self.graph.subgraph("last", locus.start, locus.end)
        for parts in ([pathless], [last, pathless], [pathless, last]):
            with self.subTest(order=[part.sample.name for part in parts]):
                with self.assertRaises(RuntimeError) as raised:
                    self.repository.stitch(parts, "joined", "none")
                self.assertIn("no current path", str(raised.exception))

    def test_a_locus_of_a_pathless_graph_can_still_be_stitched(self):
        pathless = self.pathless_subgraph("loose")
        [piece] = pathless.search("GGCC", sequence_kind="exact")
        stitched = self.repository.stitch(
            [piece, self.graph.locus(12, 16)], "joined", "locus"
        )
        self.assertEqual(self.sequences(stitched), ["GGCCTTTT"])

    def export_path(self, graph):
        """The exported FASTA sequence, or None when the graph has no current path."""
        out = self.root / (graph.sample.name + ".fa")
        try:
            graph.export_fasta(str(out))
        except RuntimeError as error:
            self.assertIn("No current path", str(error))
            return None
        return "".join(
            line for line in out.read_text().splitlines() if not line.startswith(">")
        )
