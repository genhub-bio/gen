"""Repository properties and widget display controls without sequence editing."""

import gc
import gzip
import tempfile
import unittest
from pathlib import Path

import gen

try:
    from gen.jupyter_widget import GraphWidget
except ImportError:
    GraphWidget = None

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


class RepositoryTestCase(unittest.TestCase):
    def setUp(self):
        self.root = self.temporary_root()
        self.repository = gen.Repository(str(self.root / "repository"))

    def temporary_root(self, prefix=None):
        """Release repositories before Windows tries to delete their open database files."""
        directory = tempfile.TemporaryDirectory(prefix=prefix)
        # Cleanups run in reverse order. Preserve attributes pytest set before setup.
        self.addCleanup(directory.cleanup)
        self.addCleanup(gc.collect)
        self.addCleanup(self.release_attributes, set(vars(self)))
        return Path(directory.name)

    def release_attributes(self, kept):
        for name in set(vars(self)) - kept:
            delattr(self, name)

    def import_variants(
        self, *records, sequence="AACCGGTT", sample="called", genotype="0/1"
    ):
        """Import VCF calls against a shared reference to exercise imported junctions."""
        if "wild type" not in [item.name for item in self.repository.samples]:
            self.repository.import_sequence(sequence, name="calls", sample="wild type")
        lines = [
            "##fileformat=VCFv4.2",
            f"##contig=<ID=calls,length={len(sequence)}>",
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}",
        ]
        for position, reference, alternative, *override in records:
            call = override[0] if override else genotype
            lines.append(
                f"calls\t{position}\t.\t{reference}\t{alternative}\t.\tPASS\t.\tGT\t{call}"
            )
        path = self.root / f"{sample}.vcf"
        path.write_text("\n".join(lines) + "\n")
        [result] = self.repository.update_with_vcf(str(path), reference="wild type")
        return result[0]

    def graph_widget(self, controller):
        # Closing the comm alone can leave the database-backed controller alive.
        widget = GraphWidget(controller)
        self.addCleanup(delattr, widget, "_controller")
        self.addCleanup(widget.close)
        return widget

    def contains(self, sequence_graph, query):
        return bool(sequence_graph.search(query, sequence_kind="exact"))

    def node_runs(self, locus):
        """The `(node, length)` stretches of a locus in reading order."""
        runs = []
        for index in range(len(locus)):
            node = locus[index].node
            if runs and runs[-1][0] == node:
                runs[-1][1] += 1
            else:
                runs.append([node, 1])
        return runs


class GeneralApiTests(RepositoryTestCase):
    def test_repository_records_the_given_committer(self):
        repository = gen.Repository(
            str(self.root / "identified"),
            committer="Ada Lovelace",
            email="ada@example.com",
        )
        repository.import_fasta(str(FIXTURES / "simple.fa"))
        operation = repository.get_operations()[0]
        self.assertEqual(operation.committer, "Ada Lovelace")
        self.assertEqual(operation.email, "ada@example.com")

    def test_repository_committer_defaults_without_arguments(self):
        self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        operation = self.repository.get_operations()[0]
        self.assertEqual(operation.committer, "gen")
        self.assertEqual(operation.email, "gen@genhub.bio")

    def test_import_annotations_detects_format_and_rebuilds_csi_index(self):
        self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        annotation = self.root / "genes.gff"
        fixture_lines = (FIXTURES / "simple.gff").read_text().splitlines()
        fixture_records = [line for line in fixture_lines if not line.startswith("#")]
        expected_positions = sorted(
            int(line.split("\t")[3]) for line in fixture_records
        )
        fixture_headers = [line for line in fixture_lines if line.startswith("#")]
        annotation.write_text(
            "\n".join([*fixture_headers, *reversed(fixture_records)]) + "\n"
        )
        stale_index = self.root / "genes.gff.tbi"
        stale_index.write_bytes(b"stale index for the original source")
        commit_hash = self.repository.import_annotations(
            str(annotation), name="genes", message="Add genes"
        )
        self.assertEqual(self.repository.get_operations()[0].id, commit_hash)
        self.assertEqual(self.repository.get_operations()[0].message, "Add genes")
        assets = self.repository.get_assets()
        asset_names = {asset.name for asset in assets}
        self.assertIn("genes", asset_names)
        self.assertIn("genes.gff.csi", asset_names)
        self.assertNotIn(stale_index.name, asset_names)

        coordinate_index = next(
            asset for asset in assets if asset.name == "genes.gff.csi"
        )
        saved_index = coordinate_index.save_as(self.root / "generated-index.csi")
        self.assertTrue(
            gzip.decompress(saved_index.read_bytes()).startswith(b"CSI\x01"),
            "local annotation imports should retain a real CSI index",
        )

        annotation_asset = next(asset for asset in assets if asset.name == "genes")
        saved_annotation = annotation_asset.save_as(self.root / "retained.gff")
        indexed_positions = [
            int(line.split("\t")[3])
            for line in saved_annotation.read_text().splitlines()
            if not line.startswith("#")
        ]
        self.assertEqual(indexed_positions, expected_positions)

    def test_import_annotations_accepts_explicit_format(self):
        annotation = self.root / "genes"
        annotation.write_bytes((FIXTURES / "simple.gff").read_bytes())
        commit_hash = self.repository.import_annotations(str(annotation), format="gff3")
        self.assertEqual(self.repository.get_operations()[0].id, commit_hash)

    def test_repository_rejects_empty_committer(self):
        with self.assertRaises(ValueError):
            gen.Repository(str(self.root / "empty-name"), committer="")
        with self.assertRaises(ValueError):
            gen.Repository(str(self.root / "empty-email"), email="")

    def test_sample_properties_keep_indexing_and_iteration(self):
        sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.assertEqual([item.name for item in self.repository.samples], [sample.name])
        self.assertEqual(
            [graph.name for graph in sample.sequence_graphs],
            [graph.name for graph in sample],
        )
        self.assertEqual(sample[-1].name, sample.sequence_graphs[-1].name)

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_annotation_tracks_and_temporary_highlight_controls(self):
        graph = self.repository.import_genbank(str(FIXTURES / "puc19.gb"))[0]
        annotation = graph.annotations[0]
        widget = self.graph_widget(graph.plot(renderer="text")._controller)
        names = widget.tracks
        self.assertTrue(names)
        widget.hide_all_tracks()
        self.assertEqual(widget.tracks, names)
        widget.show_track(names[0])
        widget.show(annotation)
        widget.show_path()
        widget.clear_highlights()
        widget.hide_path()
        widget.hide_track(names[0])
        self.assertEqual(widget.tracks, names)
