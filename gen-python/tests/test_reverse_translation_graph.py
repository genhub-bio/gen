"""DNA Chisel backtranslation, path projection, and repository history."""

import subprocess
import sys
from importlib.util import find_spec
from unittest import skipUnless
from unittest.mock import patch

import gen
from test_api import RepositoryTestCase


MISSING_DNACHISEL = (
    r'Codon optimization requires DNA Chisel.*pip install "gen\[codon\]"'
)


def sequences(graph):
    return {str(sequence) for sequence in graph.all_sequences()}


class ProteinGraphTestCase(RepositoryTestCase):
    def protein_graph(self, sequence="ATGAAATAA"):
        dna = self.repository.import_sequence(sequence, name="gene", sample="sample")
        return dna.translate(name="protein")

    def protein_with_reference(self):
        return self.repository.import_sequence(
            "MKK*", name="example", sequence_type="AA"
        )


class ReverseTranslationInputTests(ProteinGraphTestCase):
    def test_import_gen_does_not_import_dnachisel(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import gen, sys; assert 'dnachisel' not in sys.modules",
            ],
            check=True,
        )

    def test_import_sequence_stores_type_and_checks_explicit_type_on_reuse(self):
        protein = self.repository.import_sequence(
            "ACGT", name="protein", sequence_type="AA"
        )
        self.repository.import_sequence("ACGT", name="default")
        self.assertEqual(
            self.repository.query(
                "SELECT sequence_type FROM sequences WHERE sequence = 'ACGT' ORDER BY sequence_type"
            ),
            [["AA"], ["DNA"]],
        )
        count = len(self.repository.get_operations())
        for kind in (None, "AA"):
            reused = self.repository.import_sequence(
                "ACGT", name="protein", sequence_type=kind, exist_ok=True
            )
            self.assertEqual(reused.id, protein.id)
        with self.assertRaisesRegex(RuntimeError, "different sequence type"):
            self.repository.import_sequence(
                "ACGT", name="protein", sequence_type="DNA", exist_ok=True
            )
        with self.assertRaisesRegex(ValueError, "sequence_type"):
            self.repository.import_sequence("ACGT", name="empty", sequence_type="")
        self.assertEqual(len(self.repository.get_operations()), count)

    def test_codon_optimization_requires_dnachisel(self):
        with patch.dict(sys.modules, {"dnachisel": None}):
            sys.modules.pop("gen.codon_optimization", None)
            with self.assertRaisesRegex(ImportError, MISSING_DNACHISEL):
                __import__("gen.codon_optimization")

    def test_missing_dnachisel(self):
        protein = self.protein_with_reference()
        count = len(self.repository.get_operations())
        with patch.dict(sys.modules, {"dnachisel": None}):
            sys.modules.pop("gen._reverse_translation", None)
            sys.modules.pop("gen.codon_optimization", None)
            with self.assertRaisesRegex(ImportError, MISSING_DNACHISEL) as caught:
                protein.reverse_translate()
            with self.assertRaisesRegex(ImportError, MISSING_DNACHISEL) as paths_error:
                protein.reverse_translate_with_paths([protein[:]])
        for error in (caught.exception, paths_error.exception):
            self.assertIsInstance(error.__cause__, ModuleNotFoundError)
            self.assertEqual(error.__cause__.name, "dnachisel")
        self.assertEqual(len(self.repository.get_operations()), count)

    def test_foreign_and_invalid_paths_do_not_write(self):
        protein = self.protein_graph()
        [path] = protein.search("MK*", sequence_kind="protein")
        other = gen.Repository(str(self.root / "other"))
        foreign = other.import_sequence("ATGAAATAA", name="gene", sample="sample")
        [same_ids] = foreign.translate(name="protein").search(
            "MK*", sequence_kind="protein"
        )
        self.assertEqual(path, same_ids)
        unrelated = self.repository.stitch([path], "copy", "example")
        count = len(self.repository.get_operations())
        for invalid in [same_ids, unrelated[:], path.reverse_complement()]:
            with (
                self.subTest(path=invalid),
                self.assertRaisesRegex(ValueError, "index 1"),
            ):
                protein.reverse_translate_with_paths([path, invalid], name="invalid")
        with self.assertRaisesRegex(TypeError, "index 1"):
            protein.reverse_translate_with_paths([path, "MK*"])
        self.assertEqual(self.repository.get_sequence_graphs(name="invalid"), [])
        self.assertEqual(len(self.repository.get_operations()), count)


@skipUnless(find_spec("dnachisel"), "requires the gen[codon] extra")
class ReverseTranslationGraphTests(ProteinGraphTestCase):
    def test_reverse_translate_uses_residues_regardless_of_stored_type(self):
        protein = self.repository.import_sequence("MKKW", name="untyped")
        dna = protein.reverse_translate()
        self.assertRegex(dna[:].sequence, r"^ATG(AA[AG]){2}TGG$")
        ambiguous = self.repository.import_sequence("ATG", name="overlap")
        self.assertEqual(len(ambiguous.reverse_translate()[:]), 9)

    def test_reverse_translate_point_mutations_with_codon_preferences(self):
        from Bio.Seq import Seq
        from gen.codon_optimization import AvoidPattern, CodonOptimize

        with self.repository.transaction("Reverse translate point mutations"):
            protein = self.repository.import_sequence(
                "MKKW", name="toy", sequence_type="AA"
            )
            reference = protein[:]
            first = protein.add_variant(reference[1], "F")
            second = protein.add_variant(reference[2], "N")
            paths = protein.compose_many([[], [first], [second], [first, second]])
            usage = {
                "M": {"ATG": 1.0},
                "K": {"AAA": 0.1, "AAG": 0.9},
                "F": {"TTT": 0.8, "TTC": 0.2},
                "N": {"AAT": 0.3, "AAC": 0.7},
                "W": {"TGG": 1.0},
            }
            dna, designs = protein.reverse_translate_with_paths(
                paths,
                constraints=[AvoidPattern("ATGTTT", strand=1)],
                objectives=[CodonOptimize(codon_usage_table=usage)],
                seed=42,
            )
        self.assertEqual(
            [path.sequence for path in paths], ["MKKW", "MFKW", "MKNW", "MFNW"]
        )
        self.assertEqual(designs[0], dna[:])
        self.assertEqual(
            [path.sequence for path in designs],
            ["ATGAAGAAGTGG", "ATGTTCAAGTGG", "ATGAAGAACTGG", "ATGTTCAACTGG"],
        )
        self.assertEqual(designs[1][3:6], designs[3][3:6])
        self.assertEqual(designs[2][6:9], designs[3][6:9])
        for path, design in zip(paths, designs, strict=True):
            self.assertIsInstance(design, gen.Locus)
            self.assertEqual(str(Seq(design.sequence).translate()), path.sequence)

    def test_combined_selection_can_change_a_codon_before_it_is_frozen(self):
        from gen.codon_optimization import AvoidPattern, CodonOptimize, NoSolutionError

        protein = self.repository.import_sequence(
            "KWK", name="joint", sequence_type="AA"
        )
        first = protein.add_variant(protein[0], "F")
        last = protein.add_variant(protein[2], "N")
        single, combined = protein.compose_many([[first], [first, last]])
        usage = {
            "K": {"AAA": 0.1, "AAG": 0.9},
            "F": {"TTT": 0.8, "TTC": 0.2},
            "N": {"AAT": 0.3, "AAC": 0.7},
            "W": {"TGG": 1.0},
        }

        def design(paths):
            return protein.reverse_translate_with_paths(
                paths,
                constraints=[AvoidPattern("TTTTGGAAY", strand=1)],
                objectives=[CodonOptimize(codon_usage_table=usage)],
                seed=42,
            )

        # Only the first position can repair the later combination.
        with self.assertRaisesRegex(NoSolutionError, "supplied path at index 1"):
            design([single, combined])
        _, (joint, alone) = design([combined, single])
        self.assertEqual(joint.sequence, "TTCTGGAAC")
        self.assertEqual(alone[:3], joint[:3])

    def test_seeded_starts_replay_and_restore_numpy_state(self):
        import numpy as np
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.repository.import_sequence(
            "M" + "K" * 96, name="random", sequence_type="AA"
        )
        before = np.random.get_state()
        first = protein.reverse_translate(name="first", seed=0)[:].sequence
        replay, paths = protein.reverse_translate_with_paths(
            [protein[:]], name="replay", seed=0
        )
        self.assertEqual(first, replay[:].sequence)
        self.assertEqual(first, paths[0].sequence)
        np.testing.assert_equal(np.random.get_state(), before)
        with self.assertRaises(NoSolutionError):
            protein.reverse_translate(
                seed=1, constraints=[AvoidPattern("ATG", strand=1)]
            )
        np.testing.assert_equal(np.random.get_state(), before)

        # The default uses fresh entropy even though the caller's stream is restored.
        unseeded = protein.reverse_translate(name="unseeded")[:].sequence
        fresh = protein.reverse_translate(name="fresh", seed=None)[:].sequence
        self.assertNotEqual(unseeded, fresh)
        np.testing.assert_equal(np.random.get_state(), before)

    def test_seed_replays_codon_usage_search(self):
        from gen.codon_optimization import CodonOptimize

        protein = self.repository.import_sequence(
            "K" * 16, name="repeat", sequence_type="AA"
        )
        # Replay must include the search. Replaying only the starting sequence
        # would also give identical results for identical seeds.
        initial = protein.reverse_translate(name="initial", seed=8)[:].sequence
        results = []
        for name, seed in [("first", 8), ("another", 9), ("replay", 8)]:
            objective = CodonOptimize(
                method="match_codon_usage",
                codon_usage_table={"K": {"AAA": 0.5, "AAG": 0.5}},
            )
            dna = protein.reverse_translate(
                name=name, objectives=[objective], seed=seed
            )
            results.append(dna[:].sequence)
        self.assertNotEqual(results[0], initial)
        self.assertEqual(results[0], results[2])
        self.assertNotEqual(results[0], results[1])

    def test_variant_cannot_reassign_shared_synonymous_codon(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.repository.import_sequence(
            "MKK", name="shared", sequence_type="AA"
        )
        protein.add_variant(protein[2], "W")
        baseline = protein.reverse_translate(name="baseline", seed=1)
        junction = baseline[3:6].sequence + "TGG"
        # Only changing the already assigned middle lysine could repair this junction.
        with self.assertRaisesRegex(NoSolutionError, "representative path"):
            protein.reverse_translate(
                seed=1, constraints=[AvoidPattern(junction, strand=1)]
            )

    def test_reverse_translation_uses_selected_genetic_code(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.repository.import_sequence(
            "W", name="tryptophan", sequence_type="AA"
        )
        with self.assertRaisesRegex(ValueError, "Unknown NCBI codon table"):
            protein.reverse_translate(codon_table=99)
        with self.assertRaises(NoSolutionError):
            protein.reverse_translate(
                codon_table=1, constraints=[AvoidPattern("TGG", strand=1)]
            )
        mitochondrial = protein.reverse_translate(
            codon_table=2, constraints=[AvoidPattern("TGG", strand=1)]
        )
        self.assertEqual(mitochondrial[:].sequence, "TGA")

    def test_composed_alleles_preserve_distinct_routes_with_the_same_sequence(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.protein_with_reference()
        reference = protein[:]
        first = protein.add_bypass(reference[1])
        second = protein.add_bypass(reference[2])
        paths = protein.compose_many([[], [first], [second], [first, second], [first]])
        self.assertEqual(
            [str(path) for path in paths], ["MKK*", "MK*", "MK*", "M*", "MK*"]
        )
        before = len(self.repository.get_operations())
        # Both lysines must use the same codon for the two DNA strings to coincide.
        dna, projected = protein.reverse_translate_with_paths(
            paths=iter(paths),
            constraints=[AvoidPattern("AAA", strand=1)],
            name="coding",
            output_collection="designs",
        )
        self.assertEqual(len(self.repository.get_operations()), before + 1)
        self.assertEqual((dna.name, dna.collection), ("coding", "designs"))
        full, left, right, both, duplicate = projected
        self.assertEqual(full, dna[:])
        self.assertEqual(str(left), str(right))
        self.assertNotEqual(left, right)
        self.assertEqual(left[3:6], full[6:9])
        self.assertEqual(right[3:6], full[3:6])
        self.assertEqual(both.sequence, full[:3].sequence + full[-3:].sequence)
        self.assertEqual(duplicate, left)
        self.assertEqual(left.start.graph, dna)
        self.assertEqual(protein[:], reference)

    def test_saved_locus_cannot_skip_a_later_insertion(self):
        protein = self.protein_with_reference()
        saved = protein[:]
        protein.insert("W", after=saved[1])
        self.assertEqual(len(saved.nodes), 2)
        with self.assertRaisesRegex(ValueError, "index 1"):
            protein.reverse_translate_with_paths([protein[:], saved])

    def test_stale_path_and_surviving_slice_after_serial_edits(self):
        protein = self.protein_with_reference()
        reference = protein[:]
        protein.delete(reference[1])
        before = len(self.repository.get_operations())
        with self.assertRaisesRegex(ValueError, "index 1"):
            protein.reverse_translate_with_paths([reference[:1], reference])
        self.assertEqual(len(self.repository.get_operations()), before)
        dna, (last,) = protein.reverse_translate_with_paths([reference[2:]])
        self.assertEqual(last, dna[3:])
        self.assertEqual(last[0].node._sequence_start, 6)
        dna.replace((last.start, last.end), "TTT")
        self.assertEqual(str(dna[:]), "ATGTTT")

    def gfa_protein(self, segments, links, reference):
        path = self.root / "variants.gfa"
        path.write_text(
            "H\tVN:Z:1.0\n"
            + "".join(f"S\t{node}\t{sequence}\n" for node, sequence in segments.items())
            + "".join(f"L\t{source}\t+\t{target}\t+\t0M\n" for source, target in links)
            + f"P\treference\t{','.join(node + '+' for node in reference)}\t*\n"
        )
        dna = self.repository.import_gfa(str(path), sample="sample")
        return dna.translate(name="protein")

    def test_graph_round_trip(self):
        protein = self.protein_graph()
        dna = protein.reverse_translate()
        self.assertEqual(sequences(dna), {dna.locus(0, 9).sequence})
        self.assertEqual(sequences(protein), {"MK*"})
        translated = dna.translate(name="round trip")
        self.assertEqual(sequences(translated), sequences(protein))

    def test_reverse_translate_with_paths_from_protein_search(self):
        protein = self.protein_graph()
        [path] = protein.search("MK*", sequence_kind="protein")
        dna, paths = protein.reverse_translate_with_paths([path, path[1:], path])
        self.assertEqual(paths, [dna.locus(0, 9), dna.locus(3, 9), dna.locus(0, 9)])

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

    def test_inferred_reference_and_selected_alternative_truncation(self):
        from Bio.Seq import Seq

        protein = self.phenylalanine_mutant_graph()
        [alternative] = protein.search("MFA*", sequence_kind="protein")
        dna, (partial, full) = protein.reverse_translate_with_paths(
            [alternative[1:2], alternative]
        )
        self.assertEqual(str(Seq(full.sequence).translate()), alternative.sequence)
        self.assertEqual(str(Seq(dna[:].sequence).translate()), "MKA*")
        self.assertEqual(partial, full[3:6])

    def test_forbidden_site_changes_seed_mutant_codon(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.phenylalanine_mutant_graph()
        self.assertEqual(sequences(protein), {"MKA*", "MFA*"})
        baseline = protein.reverse_translate(name="unrestricted", seed=7)
        original = baseline[:].sequence
        (mutant,) = sequences(baseline) - {original}
        designed = protein.reverse_translate(
            constraints=[AvoidPattern(mutant[:6], strand=1)],
            name="site-free",
            seed=7,
        )
        other_codon = "TTC" if mutant[3:6] == "TTT" else "TTT"
        self.assertEqual(
            sequences(designed), {original, mutant[:3] + other_codon + mutant[6:]}
        )

    def test_unsatisfiable_mutant_constraint_leaves_no_graph_or_operation(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.phenylalanine_mutant_graph()
        operation_count = len(self.repository.get_operations())
        with self.assertRaisesRegex(
            NoSolutionError, "DNA Chisel failed on the representative path"
        ):
            protein.reverse_translate(
                constraints=[AvoidPattern("ATGTTY", strand=1)],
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
            dna = protein.reverse_translate(name="trial")
            self.assertRegex(dna[:].sequence, r"^ATGAA[AG]T(AA|AG|GA)$")
            self.assertEqual(len(self.repository.get_operations()), operation_count)
            self.assertTrue(transaction.undo())
            self.assertEqual(
                self.repository.get_sequence_graphs(name="trial", sample="sample"), []
            )

    def test_failed_checks_leave_no_graph_or_operation(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein = self.protein_graph()
        protein.reverse_translate(name="designed")
        operation_count = len(self.repository.get_operations())
        with self.repository.transaction():
            constraints = iter([AvoidPattern("ATG", strand=1)])
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                protein.reverse_translate(name="designed", constraints=constraints)
            self.assertEqual(len(list(constraints)), 1)
            with self.assertRaisesRegex(NoSolutionError, "reference"):
                protein.reverse_translate(
                    constraints=[AvoidPattern("ATG", strand=1)],
                    name="forbidden",
                )
        self.assertEqual(len(self.repository.get_operations()), operation_count)
        self.assertEqual(
            self.repository.get_sequence_graphs(name="forbidden", sample="sample"), []
        )
        self.assertEqual(sequences(protein), {"MK*"})

    def test_constraint_iterator_cannot_claim_the_destination(self):
        protein = self.protein_with_reference()

        def constraints():
            protein.reverse_translate(name="collision")
            yield from ()

        with self.assertRaisesRegex(RuntimeError, "already exists"):
            protein.reverse_translate(name="collision", constraints=constraints())
        self.assertEqual(self.repository.get_sequence_graphs(name="collision"), [])

    def test_unsupported_residue_reports_position(self):
        protein = self.protein_graph("ATGNNNTAA")
        with self.assertRaisesRegex(
            ValueError, "No codon for residue 'X' at position 1"
        ):
            protein.reverse_translate()

    def test_deletion_checked_on_representative_path(self):
        from gen.codon_optimization import SequenceLengthBounds

        protein = self.gfa_protein(
            {"start": "ATG", "deleted": "AAA", "end": "CCCTAA"},
            [("start", "deleted"), ("deleted", "end"), ("start", "end")],
            ["start", "deleted", "end"],
        )
        self.assertEqual(sequences(protein), {"MKP*", "MP*"})
        designed = protein.reverse_translate(
            constraints=[SequenceLengthBounds(min_length=9)],
        )
        deleted, full = sorted(sequences(designed), key=len)
        self.assertEqual(len(full), 12)
        self.assertEqual(deleted, full[:3] + full[6:])
        with self.assertRaisesRegex(ValueError, "representative path"):
            protein.reverse_translate(
                name="too long", constraints=[SequenceLengthBounds(max_length=9)]
            )

    def recording_constraint(self, checked):
        from gen.codon_optimization import SpecEvaluation, Specification

        class RecordPath(Specification):
            def evaluate(self, problem):
                checked[id(problem)] = problem
                return SpecEvaluation(self, problem, 0)

        return RecordPath()

    def test_selected_combinations_precede_uncovered_fallback(self):
        from Bio.Seq import Seq

        protein = self.repository.import_sequence(
            "KKKKKK", name="choices", sequence_type="AA"
        )
        reference = protein[:]
        first, second, third, _ = [
            protein.add_variant(reference[position], residue)
            for position, residue in [(0, "W"), (1, "M"), (3, "F"), (5, "P")]
        ]
        paths = protein.compose_many(
            [[first, second], [second, third], [first, third], [], [first, second]]
        )
        checked = {}
        dna, projected = protein.reverse_translate_with_paths(
            iter(paths), constraints=[self.recording_constraint(checked)], seed=2
        )
        self.assertEqual(
            [str(Seq(problem.sequence).translate()) for problem in checked.values()],
            ["KKKKKK", "WMKKKK", "KMKFKK", "WKKFKK", "KKKKKP"],
        )
        self.assertEqual(
            [str(Seq(path.sequence).translate()) for path in projected],
            [path.sequence for path in paths],
        )
        self.assertEqual(projected[3], dna[:])
        self.assertEqual(projected[0], projected[4])
        self.assertEqual(projected[1][9:12], projected[2][9:12])

    def junction_graph(self):
        protein = self.repository.import_sequence(
            "KKKK", name="junction", sequence_type="AA"
        )
        reference = protein[:]
        left = protein.add_variant(reference[1], "W")
        right = protein.add_variant(reference[2], "M")
        return protein, protein.compose_many([[left], [right], [left, right]])

    def test_fixed_combination_is_validated_without_repair(self):
        from gen.codon_optimization import AvoidPattern, NoSolutionError

        protein, (left, right, both) = self.junction_graph()
        with self.assertRaisesRegex(
            NoSolutionError, "supplied path at index 3"
        ) as caught:
            protein.reverse_translate_with_paths(
                [left, right, left, both],
                constraints=[AvoidPattern("GGATG", strand=1)],
            )
        error = caught.exception
        self.assertIn("GGATG", error.problem.sequence)
        self.assertIsInstance(error.constraint, AvoidPattern)
        self.assertEqual(error.location.start, 4)
        self.assertEqual(self.repository.get_sequence_graphs(name="junction (DNA)"), [])

    def test_fixed_combination_cannot_be_repaired_during_initialization(self):
        from gen.codon_optimization import EnforceSequence, NoSolutionError

        protein = self.protein_with_reference()
        reference = protein[:]
        deleted = protein.compose([protein.add_bypass(reference[1])])
        # Shift the stop into the position previously occupied by a lysine.
        with self.assertRaisesRegex(
            NoSolutionError, "supplied path at index 0"
        ) as caught:
            protein.reverse_translate_with_paths(
                [deleted], constraints=[EnforceSequence("AAR", location=(6, 9))]
            )
        self.assertRegex(caught.exception.problem.sequence, r"T(AA|AG|GA)$")

    def test_truncations_use_complete_coordinates_and_preserve_alternatives(self):
        from Bio.Seq import Seq
        from gen.codon_optimization import AvoidPattern, SequenceLengthBounds

        protein = self.repository.import_sequence(
            "MKKKKW", name="clips", sequence_type="AA"
        )
        reference = protein[:]
        variant = protein.add_variant(reference[2], "FFF")
        selected = protein.compose([variant])
        dna, (middle, clipped, tail) = protein.reverse_translate_with_paths(
            [reference[2:4], selected[3:7], reference[4:5]],
            constraints=[
                SequenceLengthBounds(min_length=18),
                AvoidPattern("CCC", location=(15, 18)),
            ],
        )
        self.assertEqual(middle, dna[6:12])
        self.assertEqual(tail, dna[12:15])
        self.assertEqual(str(Seq(clipped.sequence).translate()), "FFKK")
        self.assertEqual(clipped[-6:], dna[9:15])

    def test_terminal_bypass_wins_over_ambiguous_truncation(self):
        from gen.codon_optimization import SequenceLengthBounds

        protein = self.protein_with_reference()
        reference = protein[:]
        deletion = protein.add_bypass(reference[0])
        self.assertEqual(reference[1:], protein.compose([deletion]))
        with self.assertRaisesRegex(ValueError, "supplied path at index 1"):
            protein.reverse_translate_with_paths(
                [reference[2:], reference[1:]],
                constraints=[SequenceLengthBounds(min_length=12)],
            )

    def test_deletion_coverage_uses_bypass_with_variant_flank(self):
        from gen.codon_optimization import SequenceLengthBounds

        protein = self.protein_with_reference()
        reference = protein[:]
        first = protein.add_variant(reference[1], "F")
        deletion = protein.add_bypass(reference[2])
        selected = protein.compose([first, deletion])
        _, (projected,) = protein.reverse_translate_with_paths([selected])
        self.assertEqual(len(projected), 9)
        with self.assertRaisesRegex(ValueError, "fallback path at index 0"):
            protein.reverse_translate_with_paths(
                [first.locus],
                name="missing",
                constraints=[SequenceLengthBounds(min_length=12)],
            )

    def test_complete_bypass_checked_even_without_residues(self):
        from gen.codon_optimization import SequenceLengthBounds

        protein = self.protein_with_reference()
        protein.add_bypass((protein[0], protein[-1]))
        with self.assertRaisesRegex(ValueError, "fallback path at index 0"):
            protein.reverse_translate_with_paths(
                [protein[:]], constraints=[SequenceLengthBounds(min_length=1)]
            )

    def test_no_selections_keep_edge_representatives(self):
        protein, _ = self.junction_graph()
        first = protein.reverse_translate(name="first", seed=3)
        second, paths = protein.reverse_translate_with_paths([], name="second", seed=3)
        self.assertEqual(paths, [])
        self.assertEqual(sequences(first), sequences(second))
        self.assertEqual(first[:].sequence, second[:].sequence)

    def test_graph_wide_site_check_without_any_projected_paths(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.repository.import_sequence(
            "MFDK", name="separated", sequence_type="AA"
        )
        protein.add_variant(protein[1], "W")
        protein.add_variant(protein[3], "G")
        # Only the combination spans the site across both sides of D.
        checked = {}
        dna = protein.reverse_translate(
            name="plain",
            seed=5,
            constraints=[
                self.recording_constraint(checked),
                AvoidPattern("GAC", strand=1),
                AvoidPattern("GGATG", strand=1),
            ],
        )
        self.assertTrue(any("GGATG" in sequence for sequence in sequences(dna)))
        self.assertFalse(
            any("GGATG" in problem.sequence for problem in checked.values())
        )
        with self.assertRaisesRegex(ValueError, "FokI.*GGATG"):
            protein.reverse_translate(
                name="enzyme",
                seed=5,
                constraints=[
                    AvoidPattern("GAC", strand=1),
                    AvoidPattern("FokI_site", strand=1),
                ],
            )

    def test_graph_wide_pattern_checks_combined_variant_junction(self):
        from gen.codon_optimization import (
            AvoidPattern,
            EnzymeSitePattern,
            SpecificationSet,
        )

        protein, (left, right, _) = self.junction_graph()
        for name, constraint in [
            ("plain", AvoidPattern("GGATG")),
            ("local", AvoidPattern("FokI_site", location=(0, 12))),
            ("reverse", AvoidPattern("FokI_site", strand=-1)),
            ("absent", AvoidPattern("EcoRI_site")),
        ]:
            with self.subTest(name=name):
                dna, _ = protein.reverse_translate_with_paths(
                    [left, right], name=name, constraints=[constraint]
                )
                self.assertTrue(any("GGATG" in sequence for sequence in sequences(dna)))

        count = len(self.repository.get_operations())
        group = SpecificationSet()
        group.register_specifications(
            {"site": AvoidPattern(EnzymeSitePattern("FokI"), strand=1)}
        )
        for constraint in [group, AvoidPattern("FokI_site")]:
            with self.assertRaisesRegex(ValueError, "FokI.*GGATG"):
                protein.reverse_translate_with_paths(
                    [left, right], name="forbidden", constraints=iter([constraint])
                )
            self.assertEqual(self.repository.get_sequence_graphs(name="forbidden"), [])
            self.assertEqual(len(self.repository.get_operations()), count)
        protein.reverse_translate_with_paths([left, right], name="forbidden")

    def test_reverse_only_site_on_unselected_combination(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.repository.import_sequence(
            "KKKK", name="reverse", sequence_type="AA"
        )
        left = protein.add_variant(protein[1], "H")
        right = protein.add_variant(protein[2], "P")
        paths = protein.compose_many([[left], [right]])
        with self.assertRaisesRegex(ValueError, "FokI.*GGATG"):
            protein.reverse_translate_with_paths(
                paths,
                constraints=[
                    AvoidPattern("CAC", strand=1),
                    AvoidPattern("FokI_site", strand=-1),
                ],
            )

    def test_caught_site_failure_rolls_back_only_derived_graph(self):
        from gen.codon_optimization import AvoidPattern

        protein, (left, right, _) = self.junction_graph()
        count = len(self.repository.get_operations())
        with self.repository.transaction("Keep unrelated work"):
            self.repository.import_sequence("ATG", name="keep")
            with self.assertRaisesRegex(ValueError, "FokI"):
                protein.reverse_translate_with_paths(
                    [left, right], name="trial", constraints=[AvoidPattern("FokI_site")]
                )
            self.assertEqual(self.repository.get_sequence_graphs(name="trial"), [])
        self.assertEqual(len(self.repository.get_operations()), count + 1)
        self.assertEqual(len(self.repository.get_sequence_graphs(name="keep")), 1)
        self.assertEqual(self.repository.get_sequence_graphs(name="trial"), [])
        protein.reverse_translate_with_paths([left, right], name="trial")

    def test_site_requiring_repeated_insertion_is_not_a_complete_route(self):
        from gen.codon_optimization import AvoidPattern

        protein = self.repository.import_sequence(
            "MM", name="cycle", sequence_type="AA"
        )
        insertion = protein.add_insertion("P", after=protein[0])
        dna, (inserted,) = protein.reverse_translate_with_paths(
            [protein.compose([insertion])],
            constraints=[
                AvoidPattern("CCV", strand=1),
                AvoidPattern("MnlI_site", strand=1),
            ],
        )
        self.assertEqual(inserted.sequence, "ATGCCTATG")
        # MnlI's CCTC can occur locally only by entering the insertion twice.
        self.assertEqual(sequences(dna), {"ATGATG", "ATGCCTATG"})

    def test_outer_transaction_rolls_back_derived_graph(self):
        protein = self.protein_graph()
        operation_count = len(self.repository.get_operations())
        with self.assertRaisesRegex(ValueError, "abort the transaction"):
            with self.repository.transaction():
                protein.reverse_translate(name="rolled back")
                raise ValueError("abort the transaction")
        self.assertEqual(
            self.repository.get_sequence_graphs(name="rolled back", sample="sample"), []
        )
        self.assertEqual(len(self.repository.get_operations()), operation_count)
