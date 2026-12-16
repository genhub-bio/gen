"""DNA Chisel backtranslation, coverage reporting, and repository history."""

import subprocess
import sys
from unittest.mock import patch

from test_api import RepositoryTestCase


MISSING_DNACHISEL = (
    r'Codon optimization requires DNA Chisel.*pip install "gen\[protein\]"'
)
USAGE = "AUG 22(100) AAA 10(50) AAG 30(150) UAA 2(10) UAG 0(0)"


def sequences(graph):
    return {str(sequence) for sequence in graph.all_sequences()}


class ReverseTranslationGraphTests(RepositoryTestCase):
    def test_import_gen_does_not_import_dnachisel(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import gen, sys; assert 'dnachisel' not in sys.modules",
            ],
            check=True,
        )

    def gfa_protein(self, segments, links, reference):
        path = self.root / "variants.gfa"
        path.write_text(
            "H\tVN:Z:1.0\n"
            + "".join(f"S\t{node}\t{sequence}\n" for node, sequence in segments.items())
            + "".join(f"L\t{source}\t+\t{target}\t+\t0M\n" for source, target in links)
            + f"P\treference\t{','.join(node + '+' for node in reference)}\t*\n"
        )
        dna = self.repository.import_gfa(str(path), sample="sample")
        return dna.translate_annotation(name="protein")

    def protein_graph(self, sequence="ATGAAATAA"):
        dna = self.repository.import_sequence(sequence, name="gene", sample="sample")
        return dna.translate_annotation(name="protein")

    def test_graph_round_trip_and_reporting(self):
        from gen.codon_optimization import AvoidPattern, EnforceGCContent

        protein = self.protein_graph()
        dna, report = protein.reverse_translate(
            kazusa=USAGE,
            constraints=[AvoidPattern("GGGG"), EnforceGCContent(mini=0.1)],
        )
        self.assertEqual(sequences(dna), {"ATGAAGTAA"})
        self.assertEqual(sequences(protein), {"MK*"})
        translated = dna.translate_annotation(name="round trip")
        self.assertEqual(sequences(translated), sequences(protein))
        self.assertEqual(len(report["graph_wide"]), 1)
        self.assertEqual(len(report["representative_paths"]), 1)
        self.assertEqual(report["representative_path_count"], 1)

    def test_native_custom_codon_usage(self):
        from gen.codon_optimization import CodonOptimize

        protein = self.protein_graph()
        objective = CodonOptimize(
            codon_usage_table={
                "M": {"ATG": 1.0},
                "K": {"AAA": 0.1, "AAG": 0.9},
                "*": {"TAA": 0.1, "TAG": 0.1, "TGA": 0.8},
            }
        )
        dna, _ = protein.reverse_translate(objectives=[objective])
        self.assertEqual(sequences(dna), {"ATGAAGTGA"})

    def test_native_constraint_changes_seed_codon(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.protein_graph()
        dna, _ = protein.reverse_translate(
            constraints=[AvoidPattern("ATGAAA", strand=1)]
        )
        self.assertEqual(sequences(dna), {"ATGAAGTAA"})

    def phenylalanine_mutant_graph(self):
        # The reference encodes MKA*. The longer graph route encodes MFA*
        # and spells the same two middle positions using separate nodes.
        return self.gfa_protein(
            {
                "start": "ATG",
                "wild": "AAAGCT",
                "mutant": "TTT",
                "alanine": "GCT",
                "stop": "TAA",
            },
            [
                ("start", "wild"),
                ("wild", "stop"),
                ("start", "mutant"),
                ("mutant", "alanine"),
                ("alanine", "stop"),
            ],
            ["start", "wild", "stop"],
        )

    def test_forbidden_site_changes_preferred_mutant_codon(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.phenylalanine_mutant_graph()
        self.assertEqual(sequences(protein), {"MKA*", "MFA*"})
        usage = USAGE + " GCU 1(10) UUU 30(150) UUC 10(50)"
        baseline, _ = protein.reverse_translate(kazusa=usage, name="unrestricted")
        designed, report = protein.reverse_translate(
            kazusa=usage,
            constraints=[AvoidPattern("ATGTTT", strand=1)],
            name="site-free",
        )
        self.assertEqual(sequences(baseline), {"ATGAAGGCTTAA", "ATGTTTGCTTAA"})
        self.assertEqual(sequences(designed), {"ATGAAGGCTTAA", "ATGTTCGCTTAA"})
        self.assertEqual(report["representative_path_count"], 2)
        self.assertEqual(len(report["graph_wide"]), 1)

    def test_unsatisfiable_mutant_constraint_leaves_no_graph_or_operation(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.phenylalanine_mutant_graph()
        operation_count = len(self.repository.get_operations())
        usage = USAGE + " GCU 1(10) UUU 30(150) UUC 0(0)"
        with self.assertRaisesRegex(
            NoSolutionError, "DNA Chisel failed on the representative path"
        ):
            protein.reverse_translate(
                kazusa=usage,
                constraints=[AvoidPattern("ATGTTT", strand=1)],
                name="impossible mutant",
            )
        self.assertEqual(len(self.repository.get_operations()), operation_count)
        self.assertEqual(
            self.repository.get_sequence_graphs(
                name="impossible mutant", sample="sample"
            ),
            [],
        )

    def test_graph_reverse_translation_is_undoable(self):
        protein = self.protein_graph()
        operation_count = len(self.repository.get_operations())
        with self.repository.transaction() as transaction:
            dna, _ = protein.reverse_translate(kazusa=USAGE, name="trial")
            self.assertEqual(sequences(dna), {"ATGAAGTAA"})
            self.assertEqual(len(self.repository.get_operations()), operation_count)
            self.assertTrue(transaction.undo())
            self.assertEqual(
                self.repository.get_sequence_graphs(name="trial", sample="sample"), []
            )

    def test_failed_checks_leave_no_graph_or_operation(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.protein_graph()
        protein.reverse_translate(kazusa=USAGE, name="designed")
        operation_count = len(self.repository.get_operations())
        with self.repository.transaction():
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                protein.reverse_translate(kazusa=USAGE, name="designed")
            with self.assertRaisesRegex(ValueError, "positive-frequency"):
                protein.reverse_translate(kazusa="AUG 1(1)", name="incomplete")
            with self.assertRaisesRegex(NoSolutionError, "reference"):
                protein.reverse_translate(
                    kazusa=USAGE,
                    constraints=[AvoidPattern("TAA", strand=1)],
                    name="forbidden",
                )
        self.assertEqual(len(self.repository.get_operations()), operation_count)
        for name in ("incomplete", "forbidden"):
            self.assertEqual(
                self.repository.get_sequence_graphs(name=name, sample="sample"), []
            )
        self.assertEqual(sequences(protein), {"MK*"})

    def test_graph_requires_protein_sequence_type(self):
        dna = self.repository.import_sequence("ATG", name="dna", sample="sample")
        with self.assertRaisesRegex(RuntimeError, "expected AA"):
            dna.reverse_translate()

    def test_codon_optimization_requires_dnachisel(self):
        with patch.dict(sys.modules, {"dnachisel": None}):
            sys.modules.pop("gen.codon_optimization", None)
            with self.assertRaisesRegex(ImportError, MISSING_DNACHISEL):
                __import__("gen.codon_optimization")

    def test_missing_dnachisel(self):
        protein = self.protein_graph()
        with patch.dict(sys.modules, {"dnachisel": None}):
            with self.assertRaisesRegex(ImportError, MISSING_DNACHISEL) as caught:
                protein.reverse_translate()
        self.assertIsInstance(caught.exception.__cause__, ImportError)

    def test_deletion_checked_on_representative_path(self):
        from gen.codon_optimization import SequenceLengthBounds

        protein = self.gfa_protein(
            {"start": "ATG", "deleted": "AAA", "end": "CCCTAA"},
            [("start", "deleted"), ("deleted", "end"), ("start", "end")],
            ["start", "deleted", "end"],
        )
        self.assertEqual(sequences(protein), {"MKP*", "MP*"})
        designed, report = protein.reverse_translate(
            kazusa=USAGE + " CCC 1(10)",
            constraints=[SequenceLengthBounds(min_length=9)],
        )
        self.assertEqual(sequences(designed), {"ATGAAGCCCTAA", "ATGCCCTAA"})
        self.assertEqual(report["representative_path_count"], 2)
        with self.assertRaisesRegex(ValueError, "representative path"):
            protein.reverse_translate(
                name="too long", constraints=[SequenceLengthBounds(max_length=9)]
            )

    def test_representative_prefers_fewer_edits_then_fewer_edges(self):
        from gen._reverse_translation import _representative_routes

        links = [
            ("start", "shortcut", True, []),
            ("shortcut", "junction", False, []),
            ("start", "long1", False, []),
            ("long1", "long2", False, []),
            ("long2", "long3", False, []),
            ("long3", "junction", False, []),
            ("start", "short1", False, []),
            ("short1", "short2", False, []),
            ("short2", "junction", False, []),
            ("junction", "end", True, ["deletion"]),
        ]
        routes, _, _ = _representative_routes(links, "start", "end")
        self.assertEqual(
            list(routes), [("start", "short1", "short2", "junction", "end")]
        )

    def test_graph_wide_pattern_checks_combined_variant_junction(self):
        from gen.codon_optimization import AvoidPattern, SpecEvaluation, Specification

        class RecordPath(Specification):
            def evaluate(self, problem):
                checked.add(problem.sequence)
                return SpecEvaluation(self, problem, 0)

        protein = self.gfa_protein(
            {
                "start": "ATG",
                "lys": "AAA",
                "phe": "TTT",
                "middle": "GCT",
                "pro": "CCC",
                "gly": "GGG",
                "end": "TAA",
            },
            [("start", left) for left in ("lys", "phe")]
            + [(left, "middle") for left in ("lys", "phe")]
            + [("middle", right) for right in ("pro", "gly")]
            + [(right, "end") for right in ("pro", "gly")],
            ["start", "lys", "middle", "pro", "end"],
        )
        usage = USAGE + " CCC 1(10) UUU 1(10) GGG 1(10) GCU 1(10)"
        checked = set()
        designed, report = protein.reverse_translate(
            kazusa=usage, constraints=[RecordPath()], name="unrestricted"
        )
        self.assertEqual(len(sequences(designed)), 4)
        self.assertEqual(report["representative_path_count"], 3)
        (unchecked,) = sequences(designed) - checked
        # The motif spans both junctions of the common middle node.
        with self.assertRaisesRegex(
            ValueError, "Forbidden pattern across the DNA graph"
        ):
            protein.reverse_translate(
                kazusa=usage,
                constraints=[AvoidPattern(unchecked[3:-3], strand=1)],
                name="forbidden",
            )
        self.assertEqual(
            self.repository.get_sequence_graphs(name="forbidden", sample="sample"), []
        )

    def test_outer_transaction_rolls_back_derived_graph(self):
        protein = self.protein_graph()
        operation_count = len(self.repository.get_operations())
        with self.assertRaisesRegex(ValueError, "abort the transaction"):
            with self.repository.transaction():
                protein.reverse_translate(kazusa=USAGE, name="rolled back")
                raise ValueError("abort the transaction")
        self.assertEqual(
            self.repository.get_sequence_graphs(name="rolled back", sample="sample"), []
        )
        self.assertEqual(len(self.repository.get_operations()), operation_count)
