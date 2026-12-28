"""Import an alignment as a graph and one exact locus per input row."""

import unittest
from io import StringIO

import gen
from test_api import RepositoryTestCase

try:
    import numpy as np
    from Bio import Align, AlignIO
except ImportError:
    Align = None

# Biopython is optional: the notebook CI job runs these tests without it.
requires_biopython = unittest.skipIf(Align is None, "Biopython is not installed")


class AlignmentTests(RepositoryTestCase):
    def test_default_and_explicit_sequence_types(self):
        cases = [
            ("default", "ACGT", {}, "DNA"),
            ("unspecified", "CGTA", {"sequence_type": None}, "DNA"),
            ("dna", "GATT", {"sequence_type": "DNA"}, "DNA"),
            ("protein", "ACGT", {"sequence_type": "AA"}, "AA"),
            ("rna", "ACGU", {"sequence_type": "RNA"}, "RNA"),
            ("custom", "ACGT", {"sequence_type": "custom"}, "custom"),
        ]
        for name, text, options, expected in cases:
            with self.subTest(name=name):
                graph, (member,) = self.repository.import_alignment(
                    name, [text], **options
                )
                self.assertEqual(member, graph[:])
                self.assertEqual(member.sequence, text)
                self.assertIn(
                    [text, expected],
                    self.repository.query(
                        "SELECT sequence, sequence_type FROM sequences"
                    ),
                )

    def test_compaction_preserves_endpoints_and_reference(self):
        rows = ["MA-CD-EF", "-A-CD---", "MA-CD-EF", "MA----EF"]
        before = len(self.repository.get_operations())
        protein, members = self.repository.import_alignment(
            "library", iter(rows), sequence_type="AA"
        )
        self.assertEqual(len(self.repository.get_operations()), before + 1)
        self.assertEqual(
            [m.sequence for m in members], ["MACDEF", "ACD", "MACDEF", "MAEF"]
        )
        self.assertEqual(protein.locus(0, 6), members[0])
        self.assertEqual(members[0], members[2])
        self.assertEqual(members[0][1:4], members[1])
        self.assertEqual(members[0][4:], members[3][2:])
        self.assertEqual(
            [n.sequence for n, _ in self.node_runs(members[0])], ["M", "A", "CD", "EF"]
        )
        self.assertEqual(self.repository.query("SELECT COUNT(*) FROM paths"), [[1]])
        self.assertEqual(
            self.repository.query("SELECT COUNT(*) FROM block_group_edges"), [[8]]
        )
        self.assertIsInstance(protein, gen.SequenceGraph)
        self.assertIsInstance(members, list)
        for member in members:
            self.assertIsInstance(member, gen.Locus)
            self.assertEqual(member[0].graph, protein)

    @requires_biopython
    def test_clustal_equal_spellings_keep_distinct_routes(self):
        alignment = Align.read(
            StringIO("CLUSTAL W\n\nfirst     A-CA\nsecond    AC-A\nthird     A-CA\n\n"),
            "clustal",
        )
        protein, members = self.repository.import_alignment(
            "library", alignment, sequence_type="AA"
        )
        self.assertEqual([m.sequence for m in members], ["ACA"] * 3)
        first, second, third = members
        self.assertEqual(first, third)
        self.assertEqual(first[:1], second[:1])
        self.assertNotEqual(first[1].node, second[1].node)
        self.assertEqual(first[-1:], second[-1:])

    @requires_biopython
    def test_fasta_alignment_readers_preserve_gaps(self):
        fasta = ">first\nM-KT\n>second\nMK-T\n>third\nM-RT\n"
        for reader in (Align, AlignIO):
            with self.subTest(reader=reader.__name__):
                alignment = reader.read(StringIO(fasta), "fasta")
                graph, members = self.repository.import_alignment(
                    reader.__name__, alignment, sequence_type="AA"
                )
                self.assertEqual([m.sequence for m in members], ["MKT", "MKT", "MRT"])
                first, second, third = members
                self.assertEqual(graph[:], first)
                self.assertNotEqual(first[1].node, second[1].node)
                self.assertEqual(first[-1:], third[-1:])

    def test_returns_only_input_rows(self):
        protein, members = self.repository.import_alignment(
            "library", ["MAK", "FAC"], sequence_type="AA"
        )
        self.assertEqual(len(protein.all_sequences()), 4)
        self.assertEqual([member.sequence for member in members], ["MAK", "FAC"])

    @requires_biopython
    def test_invalid_rows_and_collisions_leave_no_changes(self):
        before = len(self.repository.get_operations())
        records = AlignIO.read(StringIO(">first\nAA\n>second\nA?\n"), "fasta")
        with self.assertRaisesRegex(ValueError, "index 1"):
            self.repository.import_alignment("library", records)
        with self.assertRaisesRegex(TypeError, "index 1"):
            self.repository.import_alignment("library", ["AA", None])
        for rows in [[], ["---"], ["AA", "--"], ["AA", "A"], ["A?"]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.repository.import_alignment("library", rows)
        for invalid_type in ["", "  "]:
            with (
                self.subTest(sequence_type=invalid_type),
                self.assertRaisesRegex(ValueError, "sequence_type"),
            ):
                self.repository.import_alignment(
                    "library", ["AC"], sequence_type=invalid_type
                )
        self.assertEqual(len(self.repository.get_operations()), before)
        graph, _ = self.repository.import_alignment("library", ["AC"])
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            self.repository.import_alignment("library", ["MK"])
        self.assertEqual(graph.locus(0, 2).sequence, "AC")
        self.assertEqual(len(self.repository.get_operations()), before + 1)

    @requires_biopython
    def test_reverse_alignment_row_is_rejected(self):
        alignment = Align.Alignment(["ACA", "ACA"], np.array([[0, 3], [3, 0]]))
        with self.assertRaisesRegex(ValueError, "index 1"):
            self.repository.import_alignment("library", alignment)
        with self.assertRaises(TypeError):
            self.repository.import_alignment("library", "ACA")
