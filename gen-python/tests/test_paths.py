import gen
from test_api import RepositoryTestCase


class PathTests(RepositoryTestCase):
    def library(self, synonymous="AAG"):
        file = self.root / "library.gfa"
        segments = ["ATG", "AAA", synonymous, "GAA", "GCT", "TTT", "TAA"]
        links = [(1, i) for i in (2, 3, 4)]
        links += [(i, j) for i in (2, 3, 4) for j in (5, 6)]
        links += [(5, 7), (6, 7)]
        file.write_text(
            "H\tVN:Z:1.0\n"
            + "".join(f"S\t{i}\t{s}\n" for i, s in enumerate(segments, 1))
            + "".join(f"L\t{i}\t+\t{j}\t+\t0M\n" for i, j in links)
            + "P\treference\t1+,2+,5+,7+\t*\n"
        )
        return self.repository.import_gfa(str(file), sample="source")

    def selection(self):
        paths = gen.PathSet(self.library())
        paths.add("a", sequence="ATGAAAGCTTAA")
        paths.add("b", sequence="ATGAAGGCTTAA")
        paths.add("c", sequence="ATGGAATTTTAA")
        return paths

    def test_local(self):
        graph = self.library()
        before = len(self.repository.get_operations())
        paths = gen.PathSet(graph)
        self.assertEqual(paths.sequences(), [])
        reference = gen.Path.reference(graph)
        paths.add("a", nodes=reference.nodes)
        paths.add("c", sequence="ATGGAATTTTAA")
        self.assertEqual(
            paths.filter(lambda p: reference.nodes[1] in p.nodes).sequences(),
            [reference.sequence],
        )
        with self.assertRaises(gen.PathNotFoundError):
            paths.add("bad", nodes=reference.nodes[::-1])
        with self.assertRaises(gen.PathNotFoundError):
            paths.add("bad", sequence="ATG")
        file = self.root / "selected.fa"
        paths.export_fasta(file)
        self.assertEqual(file.read_text(), ">a\nATGAAAGCTTAA\n>c\nATGGAATTTTAA\n")
        self.assertEqual(len(self.repository.get_operations()), before)

    def test_ambiguity(self):
        graph = self.library("AAA")
        with self.assertRaises(gen.AmbiguousPathError):
            gen.Path(graph, sequence="ATGAAAGCTTAA")
        reference = gen.Path.reference(graph)
        self.assertEqual(gen.Path(graph, nodes=reference.nodes).edges, reference.edges)

    def test_synonymous_routes_with_different_node_boundaries(self):
        # One branch encodes KA in one node, the other in two nodes.
        file = self.root / "split.gfa"
        file.write_text(
            "H\tVN:Z:1.0\n"
            "S\t1\tATG\nS\t2\tAAAGCT\nS\t3\tAAG\nS\t4\tGCC\nS\t5\tTAA\n"
            "L\t1\t+\t2\t+\t0M\nL\t2\t+\t5\t+\t0M\n"
            "L\t1\t+\t3\t+\t0M\nL\t3\t+\t4\t+\t0M\nL\t4\t+\t5\t+\t0M\n"
            "P\treference\t1+,2+,5+\t*\n"
        )
        paths = gen.PathSet(self.repository.import_gfa(str(file), sample="source"))
        paths.add("split", sequence="ATGAAGGCCTAA")
        paths.add("whole", sequence="ATGAAAGCTTAA")
        proteins = paths.translate()
        self.assertEqual(proteins.sequences(), ["MKA*"])
        self.assertEqual(proteins.provenance, {"split": ["split", "whole"]})
        with self.assertRaises(gen.AmbiguousPathError):
            gen.Path(proteins.graph, sequence="MKA*")
        again = paths.translate_to(proteins.graph)
        self.assertEqual(again["split"].edges, proteins["split"].edges)

    def test_translation(self):
        paths = self.selection()
        self.assertEqual(len(paths.graph.all_sequences()), 6)
        proteins = paths.translate()
        self.assertEqual(proteins.sequences(), ["MKA*", "MEF*"])
        self.assertEqual(proteins.provenance, {"a": ["a", "b"], "c": ["c"]})
        self.assertEqual(
            paths.translate_to(proteins.graph).sequences(), proteins.sequences()
        )
        proteins.add("alias", proteins["a"])
        self.assertEqual(proteins["alias"].sequence, proteins["a"].sequence)

    def test_materialize(self):
        paths = self.selection()
        before = len(self.repository.get_operations())
        reference = gen.Path.reference(paths.graph)
        samples = paths.materialize()
        self.assertEqual(len(self.repository.get_operations()), before + 1)
        for sample, path in zip(samples, paths, strict=True):
            self.assertEqual(sample.name, path.name)
            self.assertEqual(gen.Path.reference(sample[0]).sequence, reference.sequence)
            self.assertEqual(sample[0].locus(3, 6).sequence, "AAA")
            self.assertEqual(
                [str(s) for s in sample[0].all_sequences()], [path.sequence]
            )
        self.assertEqual(
            list(gen.PathSet.from_samples(paths.graph, samples)), list(paths)
        )
        self.assertEqual(gen.Path.reference(paths.graph), reference)

    def test_collision_rolls_back(self):
        paths = self.selection()
        paths.add("source", paths["a"])
        before = len(self.repository.get_operations())
        with self.assertRaises(ValueError):
            paths.materialize()
        self.assertEqual(len(self.repository.get_operations()), before)
        self.assertEqual(len(paths.filter(lambda p: p.name == "a").materialize()), 1)

    def test_materialize_protein_keeps_protein_reference(self):
        proteins = self.selection().translate()
        child = proteins.filter(lambda path: path.name == "c").materialize()[0][0]
        self.assertEqual(gen.Path.reference(child).sequence, "MKA*")
        self.assertEqual([str(s) for s in child.all_sequences()], ["MEF*"])

    def test_materialize_internal_cut_preserves_wildtype(self):
        graph = self.repository.import_sequence("AAAACCCCGGGG", name="v", sample="p")
        graph.replace("v:4-8", "TT", stack=True)
        paths = gen.PathSet(graph)
        paths.add("short", sequence="AAAATTGGGG")
        sample = paths.materialize()[0]
        child = sample[0]
        self.assertEqual(child.locus(4, 8).sequence, "CCCC")
        with self.assertRaises(gen.PathNotFoundError):
            gen.Path(child, sequence="AAAACCCCGGGG")
        explicit = gen.PathSet(child)
        explicit.add("wildtype", gen.Path.reference(child))
        self.assertEqual(explicit.sequences(), ["AAAACCCCGGGG"])
        self.assertEqual(gen.Path.reference(child).sequence, "AAAACCCCGGGG")
        self.assertEqual([str(s) for s in child.all_sequences()], paths.sequences())
        self.assertEqual(
            gen.PathSet.from_samples(graph, [sample]).sequences(), paths.sequences()
        )
        markers = [
            edge
            for weights in child.to_dict()["edges"].values()
            for edge in weights
            if edge["chromosome_index"] == -2
        ]
        self.assertTrue(markers)
        for history in (False, True):
            widget = child.plot(show_history=history, detail="full", rows=18, cols=80)
            text = "".join(cell["text"] for cell in widget.frame["cells"]).upper()
            self.assertIn("TT", text)
            self.assertEqual("CCCC" in text, history)
        child.delete("v:8-10")
        self.assertEqual(gen.Path.reference(child).sequence, "AAAACCCCGGGG")
        self.assertEqual([str(s) for s in child.all_sequences()], ["AAAATTGG"])

    def test_explicit_backbone_and_shared_edges(self):
        paths = self.selection()
        child = paths.filter(lambda path: path.name == "a").materialize(
            reference=paths["c"]
        )[0][0]
        self.assertEqual(gen.Path.reference(child).sequence, paths["c"].sequence)
        self.assertEqual([str(s) for s in child.all_sequences()], [paths["a"].sequence])
        for weights in child.to_dict()["edges"].values():
            for edge in weights:
                if edge["edge_id"] in paths["a"].edges:
                    self.assertEqual(edge["chromosome_index"], 0)
                else:
                    self.assertEqual(edge["chromosome_index"], -2)

    def test_fasta_exports_distinguish_selection_reference_and_active_routes(self):
        graph = self.repository.import_sequence("AAAACCCC", name="v", sample="source")
        graph.replace("v:4-8", "TT", stack=True)
        graph.replace("v:0-2", "GG")
        selected = gen.PathSet(graph)
        selected.add("first", sequence="GGAATT")
        selected.add("alias", selected["first"])
        output = self.root / "records.fa"

        graph.export_reference_fasta(str(output))
        self.assertEqual(output.read_text().splitlines()[1:], ["AAAACCCC"])
        graph.export_fasta(str(output))
        self.assertEqual(
            output.read_text().splitlines(), [">v.1", "GGAACCCC", ">v.2", "GGAATT"]
        )
        selected.export_fasta(output)
        self.assertEqual(
            output.read_text().splitlines(), [">first", "GGAATT", ">alias", "GGAATT"]
        )

    def test_graph_fasta_deduplicates_distinct_traversals(self):
        graph = self.library("AAA")
        output = self.root / "all.fa"
        graph.export_fasta(str(output))
        self.assertEqual(
            output.read_text().splitlines()[1::2],
            [str(s) for s in graph.all_sequences()],
        )
