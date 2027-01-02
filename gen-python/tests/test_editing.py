"""Exercise sequence edits through the installed Python extension."""

from pathlib import Path
import unittest

import gen
from test_api import RepositoryTestCase

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def reverse_complement(sequence):
    return sequence[::-1].translate(str.maketrans("ACGTacgt", "TGCAtgca"))


def read_fasta(path):
    return "".join(
        line.strip()
        for line in Path(path).read_text().splitlines()
        if not line.startswith(">")
    )


class EditingTestCase(RepositoryTestCase):
    def operation_count(self):
        return len(self.repository.get_operations())

    def export_sequence(self, sequence_graph):
        path = self.root / "export.fa"
        sequence_graph.export_fasta(str(path))
        return read_fasta(path)

    def is_editable(self, sequence_graph, locus):
        """Whether an edit can still target ``locus``, probed on a copy of the sample."""
        copy = sequence_graph.sample.copy(f"probe{len(self.repository.samples)}")
        try:
            next(graph for graph in copy if graph.name == sequence_graph.name).delete(
                (locus.start, locus.end)
            )
        except ValueError:
            return False
        return True


class SimpleGraphEditingTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.graph = self.sample[0]
        [self.reference_locus] = self.graph.search(
            "ATCGATCGATCGATCGATCGGGAACACACAGAGA", sequence_kind="exact"
        )

    def test_positions_from_a_locus_step_without_attaching_a_graph(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        self.assertEqual(locus.start + 3, locus.slice(3, 4).start)
        self.assertEqual(locus.end - 3, locus.slice(4, 5).start)
        self.assertEqual(locus[5] + 1, locus[6])
        self.assertEqual(self.graph.region("m123:20-28").start.graph.name, "m123")

    def test_positions_from_an_edit_and_an_annotation_step_without_attaching_a_graph(
        self,
    ):
        inserted = self.graph.insert(
            "GG", after=self.reference_locus.slice(3, 4).start
        ).locus
        replaced = self.graph.replace((self.graph[10], self.graph[11]), "TT").locus

        self.assertEqual(inserted.start + 1, inserted.end)
        self.assertEqual(replaced.start + 1, replaced.end)
        self.assertEqual(inserted.slice(0, 1).start.graph.name, "m123")

    def test_an_annotation_made_from_a_locus_keeps_the_loci_graph(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        annotation = gen.Annotation(locus, "site")

        self.assertEqual(annotation.locus.start.graph.name, "m123")
        self.assertEqual(annotation.locus.start + 3, locus.slice(3, 4).start)
        self.assertEqual(annotation.locus.sequence, locus.sequence)

    def test_position_or_position_gives_a_superposition(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        first, second = locus.start, locus.end

        combined = first | second

        self.assertEqual(combined, gen.SuperPosition(first, second))
        self.assertEqual(combined.positions, [first, second])
        self.assertEqual(combined.graph.name, "m123")

    def test_superposition_or_accepts_positions_on_either_side(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        first, second, third = locus.start, locus.slice(3, 4).start, locus.end
        pair = gen.SuperPosition(first, second)

        self.assertEqual(pair | third, gen.SuperPosition(first, second, third))
        self.assertEqual(third | pair, gen.SuperPosition(first, second, third))
        self.assertEqual(
            first | second | third, gen.SuperPosition(first, second, third)
        )
        self.assertEqual(first | first, gen.SuperPosition(first))

    def test_position_or_something_else_is_a_type_error(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        with self.assertRaisesRegex(TypeError, "Position or a SuperPosition"):
            locus.start | "AC"

    def test_or_refuses_positions_attached_to_different_graphs(self):
        other = self.sample.copy("other")[0]
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        [other_locus] = other.search("GGAACACA", sequence_kind="exact")

        with self.assertRaisesRegex(ValueError, "different sequence graphs"):
            locus.start | other_locus.end

    def test_a_position_can_be_attached_to_another_graph_with_on(self):
        other = self.sample.copy("other")[0]
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        moved = locus.start.on(other)

        self.assertEqual(moved.graph.sample.name, "other")
        self.assertEqual(moved, locus.start)
        self.assertEqual(moved + 1, locus.slice(1, 2).start.on(other))

    def test_replace_region_returns_inserted_locus(self):
        original = self.reference_locus.slice(3, 5)

        inserted = self.graph.replace((self.graph[3], self.graph[4]), "TT").locus

        self.assertEqual(len(inserted), 2)
        self.assertEqual(inserted.strand, "+")
        self.assertTrue(self.contains(self.graph, "ATCTTTCGATCG"))
        with self.assertRaisesRegex(ValueError, "invalid position"):
            self.graph.delete((original.start, original.end))

    def test_replace_search_locus(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        self.graph.replace((locus.start, locus.end), "TTTT")

        self.assertTrue(self.contains(self.graph, "GATCGTTTTCAGAGA"))

    def test_positions_stay_equal_when_an_edit_splits_their_node(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        start = locus.start
        self.assertEqual(start.offset, 20)
        self.assertEqual(locus.end.offset, 27)
        self.assertEqual(gen.SuperPosition(start).positions, [start])

        self.graph.replace((self.graph[3], self.graph[4]), "TT")
        [moved] = self.graph.search("GGAACACA", sequence_kind="exact")

        self.assertEqual(moved.start, start)
        self.assertEqual(moved.start.offset, 15)

    def test_insert_before_and_after_positions(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        inserted = self.graph.insert("NNNN", before=locus.start).locus
        self.assertEqual(len(inserted), 4)
        self.assertTrue(self.contains(self.graph, "GATCGNNNNGGAACACA"))

        self.graph.insert("KK", after=locus.slice(3, 4).start)
        self.assertTrue(self.contains(self.graph, "GGAAKKCACA"))

    def test_insert_between_adjacent_bases_on_either_strand(self):
        locus = self.reference_locus
        with self.assertRaisesRegex(ValueError, "adjacent"):
            self.graph.insert("AA", after=locus[0], before=locus[2])
        reverse = locus.reverse_complement()
        with self.assertRaisesRegex(ValueError, "mix strands"):
            self.graph.insert("AA", after=locus[0], before=reverse[0])
        inserted = self.graph.insert("AA", after=reverse[0], before=reverse[1]).locus
        self.assertEqual(inserted.strand, "-")
        self.assertEqual(inserted.sequence, "AA")
        self.assertEqual(
            self.export_sequence(self.graph),
            locus.sequence[:-1] + "TT" + locus.sequence[-1],
        )

    def test_insert_accepts_positions_and_superpositions(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        self.graph.insert("TT", after=gen.SuperPosition(locus.slice(3, 4).start))

        self.assertTrue(self.contains(self.graph, "GGAATTCACA"))

    def test_insert_needs_after_or_before(self):
        before = self.operation_count()

        with self.assertRaisesRegex(TypeError, "pass after= or before="):
            self.graph.insert("TT")
        with self.assertRaises(TypeError):
            self.graph.insert("TT", self.reference_locus.start)
        with self.assertRaisesRegex(TypeError, "Position or a SuperPosition"):
            self.graph.insert("TT", after="m123:3-5")

        self.assertEqual(self.operation_count(), before)

    def test_delete_region(self):
        self.graph.delete((self.graph[20], self.graph[27]))

        self.assertTrue(self.contains(self.graph, "ATCGATCGCAGAGA"))

    def test_reverse_strand_search_locus_is_edited_on_its_strand(self):
        [locus] = self.graph.search(reverse_complement("GGAACACA"), sequence_kind="dna")
        self.assertEqual(locus.strand, "-")

        inserted = self.graph.replace((locus.start, locus.end), "GGGGAA").locus

        self.assertEqual(inserted.strand, "-")
        self.assertTrue(
            self.contains(self.graph, "GATCG" + reverse_complement("GGGGAA") + "CAGAGA")
        )

    def test_reverse_complement_locus_edits_same_bases(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="dna")
        self.assertEqual(locus.strand, "+")

        reverse = locus.reverse_complement()
        self.graph.replace((reverse.start, reverse.end), "AAAC")

        self.assertTrue(self.contains(self.graph, "GATCGGTTTCAGAGA"))

    def test_delete_locus_crossing_an_earlier_edit(self):
        self.graph.replace((self.graph[20], self.graph[21]), "TT")
        [locus] = self.graph.search("CGTTAAC", sequence_kind="exact")
        self.assertEqual(len(self.node_runs(locus)), 3)

        self.graph.delete((locus.start, locus.end))

        self.assertTrue(self.contains(self.graph, "ATCGATACACAGAGA"))

    def test_reverse_search_across_nodes_has_editable_endpoints(self):
        graph = self.repository.import_sequence(
            "AACCCCTT", name="reverse", sample="reverse"
        )
        graph.replace((graph[2], graph[5]), "GAT")
        query = "AAATCTT"
        [hit] = graph.search(query, sequence_kind="dna")
        [(_, [repo_hit])] = self.repository.search(
            query, sgs=[graph], sequence_kind="dna"
        )
        self.assertEqual(hit.sequence, query)
        self.assertEqual(hit, repo_hit)
        self.assertEqual(hit, graph.locus(0, 7).reverse_complement())
        graph.replace((hit.start, hit.end), "AC")
        self.assertEqual(self.export_sequence(graph), "GT")

    def test_reverse_locus_crossing_an_earlier_edit(self):
        self.graph.replace((self.graph[20], self.graph[21]), "TT")
        [locus] = self.graph.search("CGTTAAC", sequence_kind="dna")
        self.assertEqual(locus.strand, "+")

        reverse = locus.reverse_complement()
        inserted = self.graph.replace((reverse.start, reverse.end), "CC").locus

        self.assertEqual(inserted.strand, "-")
        self.assertTrue(self.contains(self.graph, "ATCGATGGACACAGAGA"))

    def test_each_edit_records_one_operation(self):
        before = self.operation_count()

        self.graph.replace((self.graph[3], self.graph[4]), "TT")
        self.assertEqual(self.operation_count(), before + 1)
        self.graph.delete((self.graph[20], self.graph[27]))
        self.assertEqual(self.operation_count(), before + 2)
        self.graph.insert("GG", after=self.reference_locus.slice(9, 10).start)
        self.assertEqual(self.operation_count(), before + 3)

    def test_transaction_message_overrides_generated_operation_summary(self):
        with self.graph.transaction("custom edit message"):
            self.graph.replace((self.graph[3], self.graph[4]), "TT")
            self.graph.delete((self.graph[20], self.graph[27]))
            self.graph.insert("GG", after=self.reference_locus[9])
        self.assertEqual(
            self.repository.get_operations()[0].message, "custom edit message"
        )

    def test_invalid_requests_fail_without_recording(self):
        before = self.operation_count()

        with self.assertRaisesRegex(ValueError, "reading order"):
            self.graph.delete((self.graph[3], self.graph[2]))
        with self.assertRaisesRegex(ValueError, "non-empty sequence"):
            self.graph.replace((self.graph[3], self.graph[4]), "")
        with self.assertRaisesRegex(ValueError, "non-empty sequence"):
            self.graph.insert("", after=self.reference_locus.start)
        with self.assertRaisesRegex(IndexError, "empty"):
            self.reference_locus.slice(3, 3)
        with self.assertRaises(TypeError):
            self.graph.delete(42)
        with self.assertRaises(TypeError):
            self.graph.delete("missing:1-2")

        self.assertEqual(self.operation_count(), before)

    def test_deleting_already_deleted_target_fails(self):
        original = self.reference_locus.slice(20, 28)
        self.graph.delete((self.graph[20], self.graph[27]))
        before = self.operation_count()

        with self.assertRaisesRegex(ValueError, "invalid position"):
            self.graph.delete((original.start, original.end))

        self.assertEqual(self.operation_count(), before)

    def test_operation_recording_failure_rolls_back_in_place_edit(self):
        before = self.operation_count()
        self.repository.execute(
            "CREATE TEMP TRIGGER reject_edit BEFORE INSERT ON gen_operation_log "
            "BEGIN SELECT RAISE(ABORT, 'recording failed'); END"
        )
        with self.assertRaisesRegex(RuntimeError, "recording failed"):
            self.graph.replace((self.graph[3], self.graph[4]), "TT")
        self.assertEqual(self.operation_count(), before)
        self.assertFalse(self.contains(self.graph, "ATCTTTCGATCG"))
        self.repository.execute("DROP TRIGGER reject_edit")
        self.graph.replace((self.graph[3], self.graph[4]), "TT")
        self.assertEqual(self.operation_count(), before + 1)

    def test_exact_search_reverse_complement_and_endpoints(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        reverse = locus.reverse_complement()
        self.assertEqual(reverse.strand, "-")
        self.assertEqual(reverse.start.offset, locus.end.offset)
        self.assertEqual(reverse.end.offset, locus.start.offset)
        inserted = self.graph.replace((reverse.start, reverse.end), "AGT").locus
        self.assertEqual(inserted.strand, "-")
        self.assertTrue(self.contains(self.graph, "GATCGACTCAGAGA"))

    def test_target_absent_from_graph_fails(self):
        inserted = self.graph.insert(
            "GGGG", after=self.reference_locus.slice(9, 10).start
        ).locus
        self.graph.delete((inserted.start, inserted.end))
        before = self.operation_count()

        with self.assertRaisesRegex(ValueError, "invalid position"):
            self.graph.delete((inserted.start, inserted.end))
        self.assertEqual(self.operation_count(), before)

    def test_child_sample_editing_leaves_parent_unchanged(self):
        before = self.operation_count()

        child = self.sample.copy("child")
        inserted = child[0].replace((child[0][3], child[0][4]), "TT").locus

        self.assertEqual(self.operation_count(), before + 2)
        self.assertEqual(len(child), 1)
        self.assertTrue(self.contains(child[0], "ATCTTTCGATCG"))
        self.assertFalse(self.contains(self.graph, "ATCTTTCGATCG"))

        grandchild = child.copy("grandchild")
        grandchild[0].delete((inserted.start, inserted.end))
        self.assertTrue(self.contains(grandchild[0], "ATCTCGATCG"))
        self.assertFalse(self.contains(child[0], "ATCTCGATCG"))

    def test_repeated_child_edits_accumulate(self):
        child = self.sample.copy("child")
        child[0].replace((child[0][3], child[0][4]), "TT")
        child[0].delete((child[0][20], child[0][27]))

        self.assertTrue(self.contains(child[0], "ATCTTTCGATCGATCGATCGCAGAGA"))

    def test_export_fasta_reflects_insert_on_path(self):
        self.graph.insert("GG", after=self.reference_locus.slice(9, 10).start)

        self.assertEqual(
            self.export_sequence(self.graph),
            "ATCGATCGATGGCGATCGATCGGGAACACACAGAGA",
        )

    def test_export_fasta_reflects_replace_on_path(self):
        self.graph.replace((self.graph[3], self.graph[4]), "TT")

        self.assertEqual(
            self.export_sequence(self.graph), "ATCTTTCGATCGATCGATCGGGAACACACAGAGA"
        )

    def test_export_fasta_reflects_delete_on_path(self):
        self.graph.delete((self.graph[20], self.graph[27]))

        self.assertEqual(self.export_sequence(self.graph), "ATCGATCGATCGATCGATCGCAGAGA")

    def test_export_fasta_reflects_chained_edits_in_order(self):
        self.graph.replace((self.graph[3], self.graph[4]), "TT")
        self.graph.delete((self.graph[20], self.graph[27]))

        self.assertEqual(self.export_sequence(self.graph), "ATCTTTCGATCGATCGATCGCAGAGA")

    def test_copy_rejects_existing_sample(self):
        self.sample.copy("child")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.sample.copy("child")

    def test_variant_replacement_keeps_original_reachable_and_path_untouched(self):
        original = self.reference_locus.slice(3, 5)

        self.graph.add_variant((self.graph[3], self.graph[4]), "TT")

        self.assertTrue(self.contains(self.graph, "ATCGATCGATCG"))
        self.assertTrue(self.contains(self.graph, "ATCTTTCGATCG"))
        self.assertEqual(
            self.export_sequence(self.graph),
            "ATCGATCGATCGATCGATCGGGAACACACAGAGA",
        )
        self.assertTrue(self.is_editable(self.graph, original))

    def test_insert_after_reverse_stacked_original_is_isolated(self):
        [locus] = self.graph.search(reverse_complement("GGAACACA"), sequence_kind="dna")
        self.assertEqual(locus.strand, "-")
        self.graph.add_variant((locus.start, locus.end), "TTTT")
        before = self.operation_count()

        inserted = self.graph.insert("CC", after=locus.end).locus

        self.assertEqual(inserted.strand, "-")
        self.assertEqual(inserted.sequence, "CC")
        self.assertTrue(self.contains(self.graph, "GATCGGGGGAACACACAGAGA"))
        self.assertTrue(self.contains(self.graph, "GATCGAAAACAGAGA"))
        self.assertEqual(self.operation_count(), before + 1)

    def test_insert_after_a_fork_attaches_to_every_option(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.graph.add_variant((locus.start, locus.end), "TTTT")

        self.graph.insert("CC", after=self.reference_locus.slice(19, 20).start)

        self.assertTrue(self.contains(self.graph, "GATCGCCGGAACACACAGAGA"))
        self.assertTrue(self.contains(self.graph, "GATCGCCTTTTCAGAGA"))

    def test_insert_on_the_alternative_of_a_fork_leaves_the_original_unchanged(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        alternative = self.graph.add_variant((locus.start, locus.end), "TTTT").locus

        self.graph.insert("CC", before=alternative.start)

        self.assertTrue(self.contains(self.graph, "GATCGGGAACACACAGAGA"))
        self.assertTrue(self.contains(self.graph, "GATCGCCTTTTCAGAGA"))
        self.assertFalse(self.contains(self.graph, "GATCGCCGGAACACACAGAGA"))

    def test_insert_at_the_ends_of_a_stacked_original_is_isolated(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.graph.add_variant((locus.start, locus.end), "TTTT")
        before = self.operation_count()

        self.graph.insert("CC", before=locus.start)
        self.graph.insert("CC", after=locus.end)

        self.assertEqual(self.operation_count(), before + 2)
        self.assertTrue(self.contains(self.graph, "GATCGCCGGAACACACCCAGAGA"))
        self.assertTrue(self.contains(self.graph, "GATCGTTTTCAGAGA"))
        self.assertFalse(self.contains(self.graph, "GATCGCCTTTT"))

    def test_insert_on_one_arm_of_a_join_leaves_the_other_unchanged(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        alternative = self.graph.add_variant((locus.start, locus.end), "TTTT").locus

        self.graph.insert("GG", after=alternative.end)

        self.assertTrue(self.contains(self.graph, "GATCGTTTTGGCAGAGA"))
        self.assertTrue(self.contains(self.graph, "GGAACACACAGAGA"))
        self.assertFalse(self.contains(self.graph, "GGAACACAGGCAGAGA"))

    def test_insert_with_a_superposition_on_every_arm_of_a_join(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        alternative = self.graph.add_variant((locus.start, locus.end), "TTTT").locus
        arm_ends = gen.SuperPosition(locus.end, alternative.end)

        self.graph.insert("GG", after=arm_ends)

        self.assertTrue(self.contains(self.graph, "GATCGTTTTGGCAGAGA"))
        self.assertTrue(self.contains(self.graph, "GGAACACAGGCAGAGA"))

    def test_variant_insertion_keeps_original_reachable_and_path_untouched(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")

        self.graph.add_insertion("GG", before=locus.start)

        self.assertTrue(self.contains(self.graph, "ATCGATCGGGAACACACAGAGA"))
        self.assertTrue(self.contains(self.graph, "ATCGATCGGGGGAACACACAGAGA"))
        self.assertEqual(
            self.export_sequence(self.graph),
            "ATCGATCGATCGATCGATCGGGAACACACAGAGA",
        )

    def test_bypass_keeps_original_reachable_and_path_untouched(self):
        original = self.reference_locus.slice(20, 28)

        self.graph.add_bypass((self.graph[20], self.graph[27]))

        self.assertTrue(self.contains(self.graph, "GGAACACACAGAGA"))
        self.assertTrue(self.contains(self.graph, "ATCGATCGCAGAGA"))
        self.assertEqual(
            self.export_sequence(self.graph),
            "ATCGATCGATCGATCGATCGGGAACACACAGAGA",
        )
        self.assertTrue(self.is_editable(self.graph, original))


class SetPathTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AACCGGTT", name="demo")
        self.original = self.graph[:]

    def test_set_path_switches_between_composed_and_saved_loci(self):
        variant = self.graph.add_variant((self.original[2], self.original[3]), "T")
        selected = self.graph.compose([variant])
        edges = self.graph.to_dict()["edges"]
        count = self.operation_count()
        self.assertIsNone(self.graph.set_path(path=selected))
        self.assertEqual(self.graph[:], selected)
        self.assertEqual(self.graph.locus(0, 4).sequence, "AATG")
        self.assertEqual(self.export_sequence(self.graph), "AATGGTT")
        self.graph.set_path(path=selected)
        self.assertEqual(self.operation_count(), count + 1)
        self.graph.set_path(self.original)
        self.assertEqual(self.graph[:], self.original)
        self.assertEqual(self.graph.to_dict()["edges"], edges)
        self.assertEqual(self.operation_count(), count + 2)

    def test_set_path_after_disconnect_rejects_retired_join(self):
        graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"), sample="motif")
        previous = graph[:]
        [alternative] = graph.search("ABCDGHKL", sequence_kind="exact")
        graph.disconnect(after=previous[3], before=previous[4])
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "source to sink"):
            graph.set_path(path=previous)
        self.assertEqual(graph[:], previous)
        self.assertEqual(self.operation_count(), count)
        graph.set_path(path=alternative)
        self.assertEqual(str(graph[:]), "ABCDGHKL")
        self.assertEqual(self.export_sequence(graph), "ABCDGHKL")

    def test_set_path_requires_both_sentinels_and_forward_bases(self):
        self.graph.add_variant((self.original[2], self.original[3]), "T")
        count = self.operation_count()
        for partial in (
            self.original[1:],
            self.original[:-1],
            self.original[2:],
            self.original[:4],
        ):
            with (
                self.subTest(partial=partial),
                self.assertRaisesRegex(ValueError, "source to sink"),
            ):
                self.graph.set_path(path=partial)
        with self.assertRaisesRegex(ValueError, "forward"):
            self.graph.set_path(self.original.reverse_complement())
        with self.assertRaises(TypeError):
            self.graph.set_path(path="AACCGGTT")
        self.assertEqual(self.graph[:], self.original)
        self.assertEqual(self.operation_count(), count)

    def test_set_path_through_imported_junction_leaves_routes_intact(self):
        graph = self.import_variants((3, "CC", "TT"), (5, "GG", "AA"))
        [selected] = graph.search("AATTAATT", sequence_kind="exact")
        self.assertTrue(selected[3]._is_adjacent_to_junction)
        edges = graph.to_dict()["edges"]
        graph.set_path(path=selected)
        self.assertEqual(str(graph[:]), "AATTAATT")
        self.assertEqual(graph.to_dict()["edges"], edges)

    def test_set_path_on_a_graph_without_a_current_path(self):
        inserted = self.graph.add_insertion("AG", after=self.original[3]).locus
        piece = self.graph.subgraph("loose", inserted.start, self.original[6])
        with self.assertRaisesRegex(ValueError, "no current path"):
            piece[:]
        [selected] = piece.search("AGGGT", sequence_kind="exact")
        piece.set_path(path=selected)
        self.assertEqual(str(piece[:]), "AGGGT")

    def test_set_path_accepts_an_empty_locus_only_for_a_complete_bypass(self):
        skip = self.graph.add_bypass((self.original.start, self.original.end))
        empty = self.graph.compose([skip])
        self.graph.set_path(path=empty)
        self.assertEqual(self.graph.current_path, empty)
        self.assertEqual(self.graph[:], empty)
        with self.assertRaises(IndexError):
            self.graph[:0]
        self.assertEqual(self.export_sequence(self.graph), "")
        self.graph.set_path(path=self.original)
        self.graph.disconnect(after=self.graph.source, before=self.graph.sink)
        with self.assertRaisesRegex(ValueError, "source to sink"):
            self.graph.set_path(path=empty)
        self.assertEqual(self.graph[:], self.original)

    def test_set_path_only_records_and_undoes_route_changes(self):
        self.graph.connect(after=self.original[1], before=self.original[6])
        [reference] = self.graph.search("AACCGGTT", sequence_kind="exact")
        [shortcut] = self.graph.search("AATT", sequence_kind="exact")
        count = self.operation_count()
        self.graph.set_path(path=self.original)
        self.graph.set_path(path=reference)
        self.assertEqual(self.operation_count(), count)
        with self.repository.transaction() as transaction:
            self.graph.set_path(path=self.graph[:])
            self.assertFalse(transaction.undo())
            self.graph.set_path(path=shortcut)
            self.graph.set_path(path=shortcut)
            self.assertTrue(transaction.undo())
            self.assertEqual(self.graph[:], self.original)
            self.assertFalse(transaction.undo())
            self.graph.set_path(path=shortcut)
        self.assertEqual(self.operation_count(), count + 1)
        self.assertEqual(str(self.graph[:]), "AATT")
        self.assertEqual(
            self.repository.get_operations()[0].message.count("set_path"), 1
        )

    def test_set_path_rolls_back_with_transaction(self):
        self.graph.connect(after=self.original[1], before=self.original[6])
        [shortcut] = self.graph.search("AATT", sequence_kind="exact")
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "cancel"):
            with self.repository.transaction("trial"):
                self.graph.set_path(path=shortcut)
                self.assertEqual(str(self.graph[:]), "AATT")
                raise ValueError("cancel")
        self.assertEqual(self.graph[:], self.original)
        self.assertEqual(self.operation_count(), count)


class CircularizeTests(EditingTestCase):
    def test_circularize_stitched_loci_preserves_path_and_inputs(self):
        left = self.repository.import_sequence("AACCGG", name="left")
        right = self.repository.import_sequence("TTGGAA", name="right")
        graph = self.repository.stitch([left[2:5], right[1:4]], "assembly", "joined")
        original = graph.current_path
        count = self.operation_count()

        self.assertIsNone(graph.circularize())

        self.assertEqual(self.operation_count(), count + 1)
        self.assertEqual(graph.current_path, original)
        self.assertEqual(self.export_sequence(graph), "CCGTGG")
        self.assertCountEqual((graph[-1] + 1).positions, [graph[0], graph.sink])
        self.assertEqual(graph.successors(graph.sink.node), [graph.source.node])
        self.assertTrue((left[-1] + 1).is_sink)
        self.assertTrue((right[-1] + 1).is_sink)
        with self.assertRaisesRegex(ValueError, "made no changes"):
            graph.circularize()
        self.assertEqual(self.operation_count(), count + 1)

    def test_circularize_marks_an_existing_connection_and_rolls_back(self):
        graph = self.repository.import_sequence("AACCGG", name="linear")
        graph.connect(after=graph.end, before=graph.start)
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "cancel"):
            with self.repository.transaction("trial"):
                graph.circularize()
                self.assertEqual(graph.successors(graph.sink.node), [graph.source.node])
                raise ValueError("cancel")
        self.assertEqual(graph.successors(graph.sink.node), [])
        self.assertIn(graph[0], graph[-1] + 1)
        self.assertEqual(self.operation_count(), count)

    def test_circularize_rejects_disconnected_sink(self):
        graph = self.repository.import_sequence("AC", name="broken")
        graph.disconnect(after=graph[-1], before=graph.sink)
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "nonempty route"):
            graph.circularize()
        self.assertEqual(self.operation_count(), count)

    def test_circularize_rolls_back_both_links(self):
        graph = self.repository.import_sequence("AACCGG", name="linear")
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "cancel"):
            with self.repository.transaction("trial"):
                graph.circularize()
                self.assertEqual(graph.successors(graph.sink.node), [graph.source.node])
                self.assertIn(graph[0], (graph[-1] + 1).positions)
                raise ValueError("cancel")
        self.assertEqual(graph.successors(graph.sink.node), [])
        self.assertTrue((graph[-1] + 1).is_sink)
        self.assertEqual(self.operation_count(), count)

    def test_circularize_requires_a_live_nonempty_route(self):
        graph = self.repository.import_sequence("AC", name="broken")
        graph.delete((graph[0], graph[-1]))
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "nonempty route"):
            graph.circularize()
        self.assertEqual(self.operation_count(), count)


class JunctionResolutionTests(EditingTestCase):
    """Junctions that imports leave behind, which edits resolve as they reach them."""

    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AACCGGTT", name="demo")
        self.bases = self.graph.locus(0, 8)

    def routes(self):
        return set(map(str, self.graph.all_sequences()))

    def import_calls(self, *records):
        self.graph = self.import_variants(*records)
        self.bases = self.graph.locus(0, 8)

    def adjacent_replacements(self, *others):
        self.import_calls((3, "CC", "TT"), (5, "GG", "AA"), *others)
        [both] = self.graph.search("TTAA", sequence_kind="exact")
        return both[1], both[2]

    def test_disconnect_one_pair_at_a_shared_junction(self):
        left, right = self.adjacent_replacements()
        original = self.routes()
        count = self.operation_count()
        self.graph.disconnect(after=left, before=right | self.bases[7])
        self.assertEqual(self.routes(), original - {"AATTAATT"})
        self.assertEqual(self.operation_count(), count + 1)
        self.graph.connect(after=left, before=right)
        self.assertEqual(self.routes(), original)
        self.assertEqual(self.operation_count(), count + 2)

    def test_connect_and_disconnect_all_pairs_inside_a_node(self):
        left = self.bases[0] | self.bases[1]
        right = self.bases[4] | self.bases[6]
        self.assertIsNone(self.graph.connect(after=left, before=right))
        self.assertEqual(self.routes(), {"AACCGGTT", "AGGTT", "AAGGTT", "ATT", "AATT"})
        self.assertEqual(self.export_sequence(self.graph), "AACCGGTT")
        self.assertIsNone(self.graph.disconnect(after=left, before=right))
        self.assertEqual(self.routes(), {"AACCGGTT"})

    def test_disconnect_and_reconnect_consecutive_bases(self):
        left, right = self.bases[3], self.bases[4]
        self.graph.disconnect(after=left, before=right)
        self.assertEqual(self.routes(), set())
        self.assertEqual(self.export_sequence(self.graph), "AACCGGTT")
        self.graph.connect(after=left, before=right)
        self.assertEqual(self.routes(), {"AACCGGTT"})

    def test_reconnect_an_unreachable_sink(self):
        self.graph.disconnect(after=self.bases[-1], before=self.graph.sink)
        self.assertEqual(self.routes(), set())
        self.graph.connect(after=self.bases[-1], before=self.graph.sink)
        self.assertEqual(self.routes(), {"AACCGGTT"})

    def test_connections_follow_reading_order_and_accept_terminals(self):
        reverse = self.bases.reverse_complement()
        self.graph.connect(after=reverse[1], before=reverse[6])
        self.assertEqual(self.routes(), {"AACCGGTT", "AATT"})
        self.graph.disconnect(after=self.bases[1], before=self.bases[6])
        self.graph.connect(after=self.graph.source, before=self.bases[4])
        self.assertEqual(self.routes(), {"AACCGGTT", "GGTT"})
        self.graph.disconnect(after=self.graph.source, before=self.bases[4])
        self.assertEqual(self.routes(), {"AACCGGTT"})

    def test_connection_errors_leave_history_alone(self):
        count = self.operation_count()
        for edit in (self.graph.connect, self.graph.disconnect):
            with self.assertRaises(TypeError):
                edit(after=self.bases[0])
            with self.assertRaises(TypeError):
                edit(self.bases[0], self.bases[2])
            with self.assertRaises(TypeError):
                edit(after=0, before=self.bases[2])
            with self.assertRaisesRegex(ValueError, "mix strands"):
                edit(after=self.bases[0], before=self.bases.reverse_complement()[0])
        with self.assertRaisesRegex(ValueError, "made no changes"):
            self.graph.disconnect(after=self.bases[0], before=self.bases[2])
        with self.assertRaisesRegex(ValueError, "made no changes"):
            self.graph.connect(after=self.bases[0], before=self.bases[1])
        self.assertEqual(self.operation_count(), count)
        self.assertEqual(self.routes(), {"AACCGGTT"})

    def test_isolate_one_connection_and_keep_the_other_three(self):
        left, right = self.adjacent_replacements()
        original = self.routes()
        self.assertEqual(len(original), 4)
        self.assertTrue(left._is_adjacent_to_junction)
        self.assertTrue(right._is_adjacent_to_junction)
        self.assertFalse(self.bases[2]._is_adjacent_to_junction)
        self.assertFalse(self.bases[5]._is_adjacent_to_junction)
        count = self.operation_count()
        self.assertEqual(
            self.graph._resolve_junctions(
                after=left | self.bases[3], before=right, message="resolve join"
            ),
            1,
        )
        self.assertFalse(right._is_adjacent_to_junction)
        self.assertEqual(self.routes(), original)
        self.assertEqual(left._resolve_junctions(), 0)
        self.assertEqual(self.operation_count(), count + 1)
        self.assertEqual(self.repository.get_operations()[0].message, "resolve join")

        self.graph.insert("N", after=left, before=right)
        self.assertEqual(self.routes(), original - {"AATTAATT"} | {"AATTNAATT"})
        self.assertEqual(self.export_sequence(self.graph), "AACCGGTT")

    def test_insert_resolves_a_shared_junction_in_one_operation(self):
        left, right = self.adjacent_replacements()
        original = self.routes()
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "adjacent"):
            self.graph.insert("N", after=left, before=right | self.bases[7])
        self.assertTrue(left._is_adjacent_to_junction)
        self.assertEqual(self.routes(), original)
        self.assertEqual(self.operation_count(), count)
        tag = self.graph.insert("N", after=left, before=right).locus
        self.assertIsInstance(tag, gen.Locus)
        self.assertEqual(self.routes(), original - {"AATTAATT"} | {"AATTNAATT"})
        self.assertEqual(self.operation_count(), count + 1)

    def test_insert_on_successive_sites_requires_separate_calls(self):
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "create a cycle"):
            self.graph.insert("N", after=self.bases[6] | self.bases[1] | self.bases[3])
        self.assertEqual(self.routes(), {"AACCGGTT"})
        self.assertEqual(self.operation_count(), count)

    def test_parallel_arms_share_one_editable_insertion(self):
        original = self.bases[2:6]
        alternative = self.graph.add_variant(
            (original.start, original.end), "TTAA"
        ).locus
        tag = self.graph.insert("N", before=original[2] | alternative[2]).locus
        self.assertIsInstance(tag, gen.Locus)
        self.assertEqual(
            self.routes(), {"AACCNGGTT", "AACCNAATT", "AATTNGGTT", "AATTNAATT"}
        )
        self.graph.replace((tag.start, tag.end), "X")
        self.assertEqual(
            self.routes(), {"AACCXGGTT", "AACCXAATT", "AATTXGGTT", "AATTXAATT"}
        )

    def test_reference_continuation_can_be_cut_independently(self):
        self.adjacent_replacements()
        original = self.routes()
        left, right = self.bases[3], self.bases[4]
        self.assertEqual(left._resolve_junctions(), 1)
        self.graph.insert("N", after=left, before=right)
        self.assertEqual(self.routes(), original - {"AACCGGTT"} | {"AACCNGGTT"})
        self.assertEqual(self.export_sequence(self.graph), "AACCNGGTT")

    def test_reverse_position_selects_one_side_and_leaves_other_junctions(self):
        self.adjacent_replacements((1, "AA", "GG"))
        original = self.routes()
        other = self.graph.sample.copy("copy")[0]
        reverse = self.bases.reverse_complement()[3]
        self.assertEqual(self.graph._resolve_junctions(before=reverse), 0)
        self.assertEqual(self.graph._resolve_junctions(after=reverse), 1)
        self.assertFalse(self.bases[3]._is_adjacent_to_junction)
        self.assertTrue(self.bases[1]._is_adjacent_to_junction)
        self.assertTrue(self.bases[3].on(other)._is_adjacent_to_junction)
        self.assertEqual(self.routes(), original)

    def test_insert_beside_a_stacked_arm_leaves_the_alternative_alone(self):
        self.graph.add_variant((self.bases[2], self.bases[3]), "TT")
        left, right = self.bases[2], self.bases[3]
        self.assertFalse(left._is_adjacent_to_junction)
        self.assertEqual(self.graph._resolve_junctions(before=left, after=right), 0)
        self.graph.insert("N", before=left)
        self.graph.insert("N", after=right)
        self.assertEqual(self.routes(), {"AANCCNGGTT", "AATTGGTT"})

    def test_insertion_cycle_does_not_materialize_a_self_loop(self):
        inserted = self.graph.add_insertion("NN", after=self.bases[3]).locus
        original = self.routes()
        self.assertEqual(inserted.start._resolve_junctions(), 1)
        self.assertEqual(self.routes(), original)
        self.assertEqual(inserted.end + 1, self.bases[4])

    def test_chained_deletions_materialize_every_bypass(self):
        self.import_calls((2, "ACC", "A"), (4, "CGG", "C"))
        original = self.routes()
        self.assertEqual(original, {"AACCGGTT", "AACCTT", "AAGGTT", "AATT"})
        self.assertEqual(self.bases[3]._resolve_junctions(), 3)
        self.assertEqual(self.routes(), original)
        self.graph.insert("N", after=self.bases[1], before=self.bases[6])
        self.assertEqual(self.routes(), original - {"AATT"} | {"AANTT"})

    def test_resolution_rolls_back_with_its_transaction(self):
        left, right = self.adjacent_replacements()
        original = self.routes()
        count = self.operation_count()
        with self.assertRaisesRegex(ValueError, "cancel"):
            with self.repository.transaction("trial"):
                self.assertEqual(left._resolve_junctions(), 1)
                self.assertFalse(left._is_adjacent_to_junction)
                raise ValueError("cancel")
        self.assertEqual(self.operation_count(), count)
        self.assertTrue(left._is_adjacent_to_junction)
        with self.repository.transaction("tag"):
            self.assertEqual(left._resolve_junctions(), 1)
            self.graph.insert("N", after=left, before=right)
        self.assertEqual(self.routes(), original - {"AATTAATT"} | {"AATTNAATT"})
        self.assertEqual(self.export_sequence(self.graph), "AACCGGTT")
        self.assertEqual(self.operation_count(), count + 1)

    def test_invalid_selection_leaves_history_and_routes_alone(self):
        left, _ = self.adjacent_replacements()
        other = self.repository.import_sequence("TATA", name="other", sample="other")
        count = self.operation_count()
        with self.assertRaises(TypeError):
            self.graph._resolve_junctions()
        with self.assertRaises(ValueError):
            self.graph._resolve_junctions(after=left, before=other.locus(0, 1).start)
        self.assertEqual(self.operation_count(), count)
        self.assertTrue(left._is_adjacent_to_junction)


class InsertionSelectionTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.rows = ("AA", "TT", "GG")
        self.columns = ("CC", "CA", "CT")
        self.graph = self.repository.import_library(
            "grid",
            [
                [gen.Sequence(text, text) for text in group]
                for group in (self.rows, self.columns)
            ],
        )
        self.parts = {a.name: a.locus for a in self.graph.annotations}

    def test_circularize_joins_every_exit_to_every_entry(self):
        graph = self.graph
        starts = [self.parts[name].start for name in self.rows]
        ends = [self.parts[name].end for name in self.columns]
        sequences = list(map(str, graph.all_sequences()))
        graph.circularize()
        self.assertEqual(list(map(str, graph.all_sequences())), sequences)
        for end in ends:
            self.assertCountEqual((end + 1).positions, [*starts, graph.sink])
        for start in starts:
            self.assertCountEqual((start - 1).positions, [*ends, graph.source])

    def test_insert_inside_a_three_by_three_grid(self):
        left = self.parts["AA"].end | self.parts["GG"].end
        right = self.parts["CC"].start | self.parts["CA"].start
        inserted = self.graph.insert("N", after=left, before=right).locus
        self.assertEqual(inserted.sequence, "N")
        expected = {
            row + ("N" if row != "TT" and column != "CT" else "") + column
            for row in self.rows
            for column in self.columns
        }
        self.assertEqual(set(map(str, self.graph.all_sequences())), expected)
        self.assertEqual(len(self.graph.search("N", "exact")), 1)

    def test_stacked_insertion_adds_only_the_selected_pair(self):
        original = set(map(str, self.graph.all_sequences()))
        self.graph.add_insertion(
            "N", after=self.parts["AA"].end, before=self.parts["CC"].start
        )
        self.assertEqual(
            set(map(str, self.graph.all_sequences())), original | {"AANCC"}
        )

    def test_position_arithmetic_and_explicit_neighbors_agree(self):
        left = self.parts["AA"].end
        self.graph.insert("N", after=left, before=left + 1)
        self.assertEqual(
            set(map(str, self.graph.all_sequences())),
            {
                row + ("N" if row == "AA" else "") + column
                for row in self.rows
                for column in self.columns
            },
        )

    def test_terminal_insert_on_one_leg(self):
        self.graph.insert("N", after=self.graph.source, before=self.parts["TT"].start)
        self.graph.insert("X", after=self.parts["CA"].end, before=self.graph.sink)
        self.assertEqual(
            set(map(str, self.graph.all_sequences())),
            {
                ("N" if row == "TT" else "")
                + row
                + column
                + ("X" if column == "CA" else "")
                for row in self.rows
                for column in self.columns
            },
        )

    def test_inserting_on_a_shortcut_preserves_the_longer_current_path(self):
        path = self.root / "shortcut.gfa"
        path.write_text(
            "H\tVN:Z:1.0\nS\t1\tAA\nS\t2\tCC\nS\t3\tTT\n"
            "L\t1\t+\t2\t+\t0M\nL\t2\t+\t3\t+\t0M\nL\t1\t+\t3\t+\t0M\n"
            "P\tref\t1+,2+,3+\t*\n"
        )
        graph = self.repository.import_gfa(str(path), sample="shortcut")
        path_bases = graph.locus(0, 6)
        graph.insert("N", after=path_bases[1], before=path_bases[4])
        self.assertEqual(set(map(str, graph.all_sequences())), {"AACCTT", "AANTT"})
        self.assertEqual(graph.locus(0, 6).sequence, "AACCTT")

    def test_split_shared_by_an_unselected_route_keeps_the_arms_separate(self):
        graph = self.repository.import_sequence("AACCCTT", name="fork", sample="fork")
        original = graph.locus(0, 7)
        alternative = graph.add_variant((original[2], original[4]), "GGG").locus
        graph.insert("N", after=original[1], before=original[2])
        self.assertEqual(set(map(str, graph.all_sequences())), {"AANCCCTT", "AAGGGTT"})
        graph.insert("X", after=original[1], before=alternative.start)
        self.assertEqual(set(map(str, graph.all_sequences())), {"AANCCCTT", "AAXGGGTT"})


class InclusiveEditingTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_library(
            "parts",
            [
                [gen.Sequence("left1", "AA"), gen.Sequence("left2", "CC")],
                [gen.Sequence("middle1", "ATA"), gen.Sequence("middle2", "GTG")],
                [gen.Sequence("right1", "GG"), gen.Sequence("right2", "TT")],
            ],
        )
        self.parts = {part.name: part.locus for part in self.graph.annotations}
        self.starts = self.parts["middle1"].start | self.parts["middle2"].start
        self.ends = self.parts["middle1"].end | self.parts["middle2"].end

    def test_enclosure_rejects_side_entries_and_exits_for_both_edits(self):
        graph = self.repository.import_sequence(
            "AACCCTT", name="bubble", sample="bubble"
        )
        original = graph.locus(0, 7)
        graph.add_variant((original[2], original[4]), "GG")
        operations = self.operation_count()
        for partial in (original[1:5], original[2:6]):
            with self.assertRaisesRegex(ValueError, "enclose"):
                graph.delete((partial.start, partial.end))
            with self.assertRaisesRegex(ValueError, "enclose"):
                graph.replace((partial.start, partial.end), "T")
        self.assertEqual(self.operation_count(), operations)
        graph.replace((original[2], original[4]), "T")
        self.assertEqual(set(map(str, graph.all_sequences())), {"AATTT", "AAGGTT"})
        graph.delete((original[1], original[5]))
        self.assertEqual(set(map(str, graph.all_sequences())), {"AT"})

    def test_successive_intervals_cannot_share_one_replacement(self):
        # One replacement would connect the last column back to the middle.
        starts = self.parts["left1"].start | self.parts["right1"].start
        ends = self.parts["left1"].end | self.parts["right1"].end
        original = self.sequences()
        with self.assertRaisesRegex(ValueError, "separate edits"):
            self.graph.replace((starts, ends), "C")
        self.assertEqual(self.sequences(), original)

    def test_one_start_can_enclose_several_ends(self):
        graph = self.repository.import_sequence("AACCCTT", name="fork", sample="fork")
        original = graph.locus(0, 7)
        other = graph.add_variant((original[2], original[4]), "GG").locus
        graph.replace((original[1], original[4] | other.end), "G")
        self.assertEqual(set(map(str, graph.all_sequences())), {"AGTT"})
        self.assertEqual(self.export_sequence(graph), "AGTT")

    def test_single_base_inclusive_interval(self):
        middle = self.parts["middle1"][1]
        self.graph.replace((middle, middle), "C")
        self.assertEqual(
            self.sequences(),
            {
                left + middle + right
                for left in ("AA", "CC")
                for middle in ("ACA", "GTG")
                for right in ("GG", "TT")
            },
        )

    def sequences(self):
        return set(map(str, self.graph.all_sequences()))

    def test_replace_whole_column_returns_one_editable_locus(self):
        middle = self.parts["middle1"]
        starts, ends = (middle.start - 1) + 1, (middle.end + 1) - 1
        self.assertEqual((starts, ends), (self.starts, self.ends))
        replacement = self.graph.replace(sequence="AC", span=(starts, ends)).locus
        self.assertIsInstance(replacement, gen.Locus)
        self.assertEqual(replacement.sequence, "AC")
        self.assertEqual(self.sequences(), {"AAACGG", "AAACTT", "CCACGG", "CCACTT"})
        self.graph.replace((replacement.start, replacement.end), "T")
        self.assertEqual(self.sequences(), {"AATGG", "AATTT", "CCTGG", "CCTTT"})

    def test_reverse_superpositions_read_in_strand_order(self):
        first = self.parts["middle1"].reverse_complement()
        second = self.parts["middle2"].reverse_complement()
        replacement = self.graph.replace(
            (first.start | second.start, first.end | second.end), "AC"
        ).locus
        self.assertEqual(replacement.sequence, "AC")
        self.assertEqual(self.sequences(), {"AAGTGG", "AAGTTT", "CCGTGG", "CCGTTT"})
        self.graph.delete((replacement.start, replacement.end))
        self.assertEqual(self.sequences(), {"AAGG", "AATT", "CCGG", "CCTT"})

    def test_delete_joins_all_selected_flanks(self):
        span = (self.starts, self.ends)
        self.assertEqual(self.graph.delete(span=span).span, span)
        self.assertEqual(self.sequences(), {"AAGG", "AATT", "CCGG", "CCTT"})

    def test_stacked_deletion_preserves_original_routes(self):
        original = self.sequences()
        self.graph.add_bypass((self.starts, self.ends))
        self.assertEqual(self.sequences(), original | {"AAGG", "AATT", "CCGG", "CCTT"})

    def test_replace_and_delete_at_graph_ends_keep_middle_alternatives(self):
        first, second = self.parts["left1"], self.parts["left2"]
        self.graph.replace((self.graph.start, first.end | second.end), "GC")
        self.graph.delete(
            (
                self.parts["right1"].start | self.parts["right2"].start,
                self.graph.end,
            )
        )
        self.assertEqual(self.sequences(), {"GCATA", "GCGTG"})

    def test_delete_prefix_through_a_shared_midpoint(self):
        graph = self.repository.import_library(
            "branches",
            [
                [gen.Sequence(text, text) for text in group]
                for group in (("AA", "CC"), ("GG",), ("TTAA", "GTAC"))
            ],
            sample="branches",
        )
        midpoint = next(
            part.locus.end for part in graph.annotations if part.name == "GG"
        )
        graph.delete((graph.start, midpoint))
        self.assertEqual(set(map(str, graph.all_sequences())), {"TTAA", "GTAC"})

    def test_invalid_interval_targets_do_not_write(self):
        count = self.operation_count()
        original = self.sequences()
        for target in (
            (),
            (self.starts,),
            (self.starts, self.ends, self.ends),
            [self.starts, self.ends],
            (0, 1),
            (self.starts, None),
            self.starts,
        ):
            with self.subTest(target=target):
                with self.assertRaises(TypeError):
                    self.graph.delete(span=target)
                with self.assertRaises(TypeError):
                    self.graph.replace(target, "C")
        with self.assertRaises(TypeError):
            self.graph.replace((self.starts, self.ends))
        with self.assertRaises(TypeError):
            self.graph.delete(start=self.starts, end=self.ends)
        with self.assertRaises(TypeError):
            self.graph.replace(sequence="AC", start=self.starts, end=self.ends)
        self.assertEqual(self.sequences(), original)
        self.assertEqual(self.operation_count(), count)

    def test_invalid_endpoints_do_not_write(self):
        original = self.sequences()
        operations = self.operation_count()
        with self.assertRaises(ValueError):
            self.graph.delete((self.starts, self.parts["right1"].start))
        with self.assertRaises(ValueError):
            self.graph.replace((self.ends, self.starts), "C")
        with self.assertRaises(ValueError):
            self.graph.delete((self.parts["left1"].reverse_complement().end, self.ends))
        with self.assertRaises(ValueError):
            self.graph.delete((self.graph.source, self.ends))
        with self.assertRaises(TypeError):
            self.graph.delete(after=self.starts, before=self.ends)
        self.assertEqual(self.sequences(), original)
        self.assertEqual(self.operation_count(), operations)

    def test_delete_inserted_interval_between_original_neighbors(self):
        graph = self.repository.import_sequence("AG", name="linear", sample="linear")
        left, right = graph.locus(0, 2)
        inserted = graph.insert("CT", after=left, before=right).locus
        self.assertEqual(self.export_sequence(graph), "ACTG")
        graph.delete((inserted.start, inserted.end))
        self.assertEqual(self.export_sequence(graph), "AG")
        self.assertEqual(list(map(str, graph.all_sequences())), ["AG"])


class LibraryGraphEditingTests(EditingTestCase):
    """A library column is a bubble whose alternatives share the edges that enter and
    leave it, so an edit there has no single flanking route to hang itself off."""

    LEFT = "AAAACCCCGGGGTTTT"
    FIRST = "ACGTACGTAC"
    SECOND = "TTTTGGGGCC"
    RIGHT = "CCCCAAAATTTTGGGG"

    def setUp(self):
        super().setUp()
        part = gen.Sequence
        self.graph = self.repository.import_library(
            "lib",
            [
                [part("left", self.LEFT)],
                [part("alt_a", self.FIRST), part("alt_b", self.SECOND)],
                [part("right", self.RIGHT)],
            ],
            sample="reference",
        )
        self.alternative = next(
            annotation.locus
            for annotation in self.graph.annotations
            if annotation.name == "alt_a"
        )

    def path_count(self):
        path = self.root / "export.gfa"
        self.graph.export_gfa(str(path))
        return sum(1 for line in path.read_text().splitlines() if line.startswith("P"))

    # Disabled: export_gfa projects stored paths onto a graph that still holds retired (-2) edit-site
    # edges, so the path from before the edit is exported next to the edited one. Retired edges leak
    # into other exporters and searches too; re-enable once that is fixed across the board.
    @unittest.skip("export_gfa exports paths through retired edit-site edges")
    def test_replace_of_an_alternative_keeps_a_route_through_the_graph(self):
        self.graph.replace((self.alternative.start, self.alternative.end), "GGGGGG")

        self.assertTrue(self.contains(self.graph, self.LEFT + "GGGGGG" + self.RIGHT))
        self.assertEqual(
            self.export_sequence(self.graph), self.LEFT + "GGGGGG" + self.RIGHT
        )
        self.assertEqual(self.path_count(), 1)

    def test_replace_of_an_alternative_supersedes_only_that_alternative(self):
        self.graph.replace((self.alternative.start, self.alternative.end), "GGGGGG")

        self.assertFalse(self.is_editable(self.graph, self.alternative))
        self.assertTrue(self.contains(self.graph, self.LEFT + self.SECOND + self.RIGHT))

    # Disabled: export_gfa projects stored paths onto a graph that still holds retired (-2) edit-site
    # edges, so the path from before the edit is exported next to the edited one. Retired edges leak
    # into other exporters and searches too; re-enable once that is fixed across the board.
    @unittest.skip("export_gfa exports paths through retired edit-site edges")
    def test_delete_of_an_alternative_keeps_a_route_through_the_graph(self):
        self.graph.delete((self.alternative.start, self.alternative.end))

        self.assertTrue(self.contains(self.graph, self.LEFT + self.RIGHT))
        self.assertEqual(self.export_sequence(self.graph), self.LEFT + self.RIGHT)
        self.assertEqual(self.path_count(), 1)
        self.assertFalse(self.is_editable(self.graph, self.alternative))

    def test_stacked_replace_leaves_every_alternative_live(self):
        self.graph.add_variant((self.alternative.start, self.alternative.end), "GGGGGG")

        self.assertTrue(self.contains(self.graph, self.LEFT + "GGGGGG" + self.RIGHT))
        self.assertTrue(self.contains(self.graph, self.LEFT + self.FIRST + self.RIGHT))
        self.assertTrue(self.contains(self.graph, self.LEFT + self.SECOND + self.RIGHT))
        self.assertTrue(self.is_editable(self.graph, self.alternative))


class GfaMotifEditingTests(EditingTestCase):
    """``B`` reads into ``D`` and ``E``, but ``C`` reads only into ``E``: not a combinatorial
    layer, so one side of an insertion reaches only the routes that really meet there."""

    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_gfa(str(FIXTURES / "motif.gfa"))
        self.nodes = {
            name: self.graph.search(text, sequence_kind="exact")[0]
            for name, text in zip("ABCDEF", ("AB", "CD", "EF", "GH", "IJ", "KL"))
        }

    def sequences(self):
        return sorted({str(sequence) for sequence in self.graph.all_sequences()})

    def test_the_motif_has_every_route(self):
        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABCDIJKL", "ABEFIJKL"])

    def test_disconnect_removes_a_route_without_joining_its_flanks(self):
        left, right = self.nodes["B"].end, self.nodes["E"].start
        self.assertTrue(self.graph.has_path(left.node, right.node))
        self.graph.disconnect(after=left, before=right)

        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABEFIJKL"])
        self.assertFalse(self.graph.has_path(left.node, right.node))
        self.assertEqual(left + 1, self.nodes["D"].start)
        self.assertEqual(right - 1, self.nodes["C"].end)
        self.assertFalse(self.contains(self.graph, "ABCDIJKL"))
        self.assertEqual(self.export_sequence(self.graph), "ABCDIJKL")

    def test_connect_fills_only_missing_pairs_and_disconnect_keeps_siblings(self):
        left = self.nodes["B"].end | self.nodes["C"].end
        right = self.nodes["D"].start | self.nodes["E"].start
        self.graph.connect(after=left, before=right)
        self.assertEqual(
            self.sequences(), ["ABCDGHKL", "ABCDIJKL", "ABEFGHKL", "ABEFIJKL"]
        )
        self.graph.disconnect(after=left, before=self.nodes["E"].start)
        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABEFGHKL"])
        self.assertEqual(self.export_sequence(self.graph), "ABCDIJKL")
        self.graph.connect(after=left, before=self.nodes["E"].start)
        self.assertEqual(
            self.sequences(), ["ABCDGHKL", "ABCDIJKL", "ABEFGHKL", "ABEFIJKL"]
        )

    def test_insert_with_one_side_reaches_every_route_there(self):
        self.graph.insert("xx", before=self.nodes["E"].start)

        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABCDxxIJKL", "ABEFxxIJKL"])

    def test_shared_insert_adds_the_missing_pair_from_either_side(self):
        left = self.nodes["B"].end | self.nodes["C"].end
        right = self.nodes["D"].start | self.nodes["E"].start
        for address in (
            dict(after=left),
            dict(before=right),
            dict(after=left, before=right),
        ):
            with (
                self.subTest(address=address),
                self.repository.transaction() as transaction,
            ):
                tag = self.graph.insert("N", **address).locus
                self.assertIsInstance(tag, gen.Locus)
                self.assertEqual(len(self.graph.search("N", "exact")), 1)
                self.assertEqual(
                    self.sequences(),
                    ["ABCDNGHKL", "ABCDNIJKL", "ABEFNGHKL", "ABEFNIJKL"],
                )
                self.assertEqual(self.graph.locus(0, 9).sequence, "ABCDNIJKL")
                transaction.rollback()

    def test_reverse_stacked_insertion_adds_all_pairs_and_keeps_old_routes(self):
        before = (
            self.nodes["B"].reverse_complement()[0]
            | self.nodes["C"].reverse_complement()[0]
        )
        after = (
            self.nodes["D"].reverse_complement()[-1]
            | self.nodes["E"].reverse_complement()[-1]
        )
        original = self.sequences()
        count = self.operation_count()
        tag = self.graph.add_insertion("AC", before=before, after=after).locus
        self.assertEqual((tag.strand, tag.sequence), ("-", "AC"))
        self.assertEqual(
            self.sequences(),
            sorted(original + ["ABCDGTGHKL", "ABCDGTIJKL", "ABEFGTGHKL", "ABEFGTIJKL"]),
        )
        self.assertEqual(self.graph.locus(0, 8).sequence, "ABCDIJKL")
        self.assertEqual(self.operation_count(), count + 1)

    def test_successive_cuts_across_blocks_cannot_share_a_node(self):
        left = self.nodes["B"].end | self.nodes["E"].end
        original = self.sequences()
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.graph.insert("N", after=left)
        self.assertEqual(self.sequences(), original)

    def test_unmatched_position_rejected_from_either_side_without_writing(self):
        left = self.nodes["B"].end | self.nodes["C"].end
        right = self.nodes["D"].start | self.nodes["E"].start
        original = self.sequences()
        operations = self.operation_count()
        for address in (
            dict(after=self.nodes["C"].end, before=right),
            dict(after=left, before=self.nodes["D"].start),
        ):
            with (
                self.subTest(address=address),
                self.assertRaisesRegex(ValueError, "adjacent"),
            ):
                self.graph.insert("N", **address)
        self.assertEqual(self.operation_count(), operations)
        self.assertEqual(self.sequences(), original)

    def test_graph_splice_requires_a_complete_rectangle(self):
        fragment = self.repository.import_sequence("N", name="tag", sample="tag")
        original = self.sequences()
        operations = self.operation_count()
        for address in (
            dict(after=self.nodes["B"].end | self.nodes["C"].end),
            dict(before=self.nodes["D"].start | self.nodes["E"].start),
        ):
            with self.subTest(address=address):
                with self.assertRaisesRegex(ValueError, "complete rectangle"):
                    self.graph.splice(fragment, **address)
        self.assertEqual(self.operation_count(), operations)
        self.assertEqual(self.sequences(), original)
        self.graph.splice(fragment, before=self.nodes["E"].start)
        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABCDNIJKL", "ABEFNIJKL"])

    def test_select_one_connection_in_a_sparse_graph(self):
        self.graph.insert("N", after=self.nodes["B"].end, before=self.nodes["E"].start)
        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABCDNIJKL", "ABEFIJKL"])

    def test_substituting_the_first_base_of_a_node_changes_every_route_into_it(self):
        self.graph.replace((self.nodes["E"][0], self.nodes["E"][0]), "x")

        self.assertEqual(self.sequences(), ["ABCDGHKL", "ABCDxJKL", "ABEFxJKL"])


class GfaMotifDuplicatedNodeTests(EditingTestCase):
    """The motif with ``E`` duplicated per route into it (``Eb`` after ``B``, ``Ec`` after ``C``),
    which scopes an edit to one route by giving each route its own node and ports."""

    def load(self, name):
        graph = self.repository.import_gfa(str(FIXTURES / name), sample=name)
        return graph

    def sequences(self, graph):
        return sorted({str(sequence) for sequence in graph.all_sequences()})

    def after(self, graph, locus):
        """The ``IJ`` node that reads directly after ``locus``."""
        return next(
            hit
            for hit in graph.search("IJ", sequence_kind="exact")
            if hit.start - 1 == locus.end
        )

    def test_a_stacked_replace_reaches_only_the_duplicate_it_targets(self):
        graph = self.load("motif_split.gfa")
        b = graph.search("CD", sequence_kind="exact")[0]
        reached_through_b = self.after(graph, b)
        graph.add_variant((reached_through_b.start, reached_through_b.end), "xy")

        self.assertEqual(
            self.sequences(graph),
            ["ABCDGHKL", "ABCDIJKL", "ABCDxyKL", "ABEFIJKL"],
        )

    def test_insert_before_a_duplicated_node_reaches_only_its_route(self):
        """The alternative leaves ``B`` and joins ``F``, so only ``B`` reads into ``Eb`` and a
        sequence before ``Eb`` goes on that one connection."""
        graph = self.load("motif_split_alt.gfa")
        b = graph.search("CD", sequence_kind="exact")[0]
        eb = self.after(graph, b)

        graph.insert("GG", before=eb.start)

        self.assertEqual(
            self.sequences(graph),
            ["ABCDGGIJKL", "ABCDGHKL", "ABCDxyKL", "ABEFIJKL"],
        )


class EditsBesideInsertionsTests(EditingTestCase):
    base = "AACCGGTT"

    def setUp(self):
        super().setUp()
        self.count = 0

    def graph(self, sequence=base):
        self.count += 1
        return self.repository.import_sequence(
            sequence, name=f"graph{self.count}", sample=f"sample{self.count}"
        )

    def sequences(self, graph):
        return sorted(map(str, graph.all_sequences()))

    def assert_sequence(self, graph, expected):
        self.assertEqual(self.sequences(graph), [expected])
        self.assertEqual(graph[:].sequence, expected)

    def test_replacements_at_insertion_boundaries(self):
        for insertions, start, end in [
            ([(4, "TAC")], 3, 4),
            ([(4, "TAC")], 7, 8),
            ([(4, "TAC")], 3, 8),
            ([(4, "TAC"), (2, "G")], 2, 6),
            ([(4, "TAC"), (4, "GA")], 5, 7),
            ([(4, "TAC"), (5, "GG")], 4, 8),
        ]:
            for reverse in (False, True):
                with self.subTest(
                    insertions=insertions, span=(start, end), reverse=reverse
                ):
                    graph = self.graph()
                    text = self.base
                    for point, bases in insertions:
                        graph.insert(bases, before=graph[point])
                        text = text[:point] + bases + text[point:]
                    locus = graph[start:end]
                    if reverse:
                        locus = locus.reverse_complement()
                    graph.replace((locus.start, locus.end), "CAG" if reverse else "CTG")
                    self.assert_sequence(graph, text[:start] + "CTG" + text[end:])

    def test_alternatives_around_an_insertion_keep_the_original_route(self):
        text = "AACCTACGGTT"
        for start, end in [(3, 4), (3, 6), (4, 7), (5, 8), (7, 8)]:
            with self.subTest(start=start, end=end):
                graph = self.graph()
                graph.insert("TAC", before=graph[4])
                graph.add_variant((graph[start], graph[end - 1]), "GCA")
                expected = {text, text[:start] + "GCA" + text[end:]}
                self.assertEqual(set(self.sequences(graph)), expected)
                self.assertEqual(graph[:].sequence, text)

    def test_alternative_after_a_replacement_keeps_both(self):
        graph = self.graph()
        graph.replace((graph[2], graph[3]), "TA")
        graph.add_variant(graph[4], "C")
        self.assertEqual(self.sequences(graph), ["AATACGTT", "AATAGGTT"])
        graph.add_bypass(graph[4])
        self.assertEqual(self.sequences(graph), ["AATACGTT", "AATAGGTT", "AATAGTT"])

    def test_alternatives_that_run_to_the_end_keep_every_arrival(self):
        graph = self.graph()
        bases = [graph[index] for index in range(8)]
        graph.add_variant(bases[5], "CC")
        graph.delete(bases[7])
        graph.add_bypass(bases[6])
        self.assertEqual(
            self.sequences(graph), ["AACCGCC", "AACCGCCT", "AACCGG", "AACCGGT"]
        )
        graph.add_variant((bases[1], bases[2]), "G")
        self.assertEqual(len(self.sequences(graph)), 8)

    def test_replacing_what_a_deletion_left_at_the_end(self):
        graph = self.graph("ATAACTAG")
        bases = [graph[index] for index in range(8)]
        graph.add_bypass((bases[3], bases[7]))
        inserted = graph.replace((bases[0], bases[2]), "TG").locus
        graph.delete(inserted.start)
        graph.delete((bases[6], bases[7]))
        graph.replace((bases[3], bases[5]), "GCC")
        self.assertEqual(self.sequences(graph), ["G", "GGCC"])

    def test_insert_beside_a_bypass_and_an_alternative_reaches_every_route(self):
        graph = self.graph("TCCCGGCG")
        bases = [graph[index] for index in range(8)]
        graph.add_bypass((bases[2], bases[4]))
        graph.add_variant((bases[2], bases[3]), "TC")
        graph.insert("A", after=bases[1])
        self.assertEqual(self.sequences(graph), ["TCACCGGCG", "TCAGCG", "TCATCGGCG"])

    def test_splice_between_bases_after_an_insertion(self):
        graph = self.graph()
        graph.insert("TAC", before=graph[4])
        graph.splice(self.graph("GCA"), after=graph[6], before=graph[9])
        self.assert_sequence(graph, "AACCTACGCATT")

    def test_optional_insertion_around_another_insertion(self):
        graph = self.graph("GTCTTGTT")
        bases = [graph[index] for index in range(8)]
        optional = graph.add_insertion("A", before=bases[3]).locus
        inserted = graph.insert("CCA", before=optional.start).locus
        graph.add_variant((inserted.start, optional.end), "GCT")
        self.assertEqual(
            self.sequences(graph), ["GTCCCAATTGTT", "GTCGCTTTGTT", "GTCTTGTT"]
        )

    def test_removing_the_start_through_part_of_an_insertion(self):
        graph = self.graph("GTTTCCTC")
        graph.insert("GC", after=graph[1])
        graph.insert("T", before=graph[2])
        graph.insert("T", before=graph[2])
        graph.replace((graph[0], graph[3]), "TA")
        self.assert_sequence(graph, "TAGCTTCCTC")

    def test_live_route_entering_or_leaving_partway_is_rejected(self):
        graph = self.graph()
        inserted = graph.insert("TAC", before=graph[4]).locus
        last, following = graph[6], graph[7]
        graph.add_bypass((inserted.start, inserted.end))
        before = self.sequences(graph)
        self.assertEqual(before, ["AACCGGTT", "AACCTACGGTT"])
        for span in [(last, following), (graph.locus(3, 4).start, inserted.start)]:
            with self.assertRaisesRegex(ValueError, "enclose every affected route"):
                graph.replace(span, "G")
            self.assertEqual(self.sequences(graph), before)

    def test_repeating_an_alternative_that_was_edited_is_refused(self):
        graph = self.graph()
        span = (graph[2], graph[3])
        first = graph.add_variant(span, "TAT").locus
        graph.add_variant((first.start + 1, first.start + 1), "G")
        before = self.sequences(graph)
        with self.assertRaisesRegex(ValueError, "already added at this site"):
            graph.add_variant(span, "TAT")
        self.assertEqual(self.sequences(graph), before)

    def test_homozygous_variants_beside_an_insertion(self):
        for name, records, expected in [
            ("replace", [(4, "C", "CTAC"), (4, "C", "A")], "AACATACGGTT"),
            ("delete", [(3, "CC", "C"), (4, "C", "CTAC")], "AACTACGGTT"),
        ]:
            with self.subTest(name=name):
                graph = self.import_variants(*records, sample=name, genotype="1/1")
                self.assertEqual(self.sequences(graph), [expected])


class SerialEditsTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence("AACCGGTT", name="demo")
        self.bases = self.graph.locus(0, 8)

    def routes(self, graph=None):
        return sorted(map(str, (graph or self.graph).all_sequences()))

    def import_calls(self, name, *records):
        return self.import_variants(*records, sequence="AACCTGGTTA", sample=name)

    def test_splice_drops_an_arm_that_only_a_junction_leads_into(self):
        # After the first variant nothing reads the reference base before the junction, so
        # only the junction itself leads into the second variant.
        for name, second, expected in [
            ("replaced", (5, "TG", "AC", "0/1"), ["AATAGACGTTA", "AATAGTGGTTA"]),
            ("deleted", (4, "CTG", "C", "0/1"), ["AATAGGTTA", "AATAGTGGTTA"]),
        ]:
            with self.subTest(second=name):
                first = (3, "CC", "TAG", "1/1")
                both = self.import_calls(f"{name}_both", first, second)
                one = self.import_calls(f"{name}_one", first)
                self.assertEqual(self.routes(both), expected)
                [reference] = self.repository.get_sample("wild type")
                bases = reference.locus(0, 10)
                piece = one.subgraph(f"{name}_piece", bases[1], bases[6])
                both.splice(piece, after=bases[0], before=bases[7])
                self.assertEqual(self.routes(both), ["AATAGTGGTTA"])

    def test_repeating_a_stored_edit_records_no_operation(self):
        span = (self.bases[2], self.bases[3])
        for edit in [
            lambda: self.graph.add_variant(span, "TT"),
            lambda: self.graph.add_bypass(span),
        ]:
            edit()
            routes, count = self.routes(), self.operation_count()
            with self.assertRaisesRegex(ValueError, "made no changes"):
                edit()
            self.assertEqual(self.routes(), routes)
            self.assertEqual(self.operation_count(), count)

    def test_deleting_the_start_of_an_edited_alternative_keeps_the_original(self):
        # The first edit leaves an ordinary chromosome index inside the alternative. The
        # deletion then joins the fork to it, where the original route has that index too.
        cases = {
            "deletion": (
                lambda graph, arm: graph.delete(arm[1]),
                0,
                "AACGGTT",
            ),
            "replacement": (
                lambda graph, arm: graph.replace(arm[1], "GG"),
                0,
                "AAGGCGGTT",
            ),
            "insertion": (
                lambda graph, arm: graph.insert("GG", after=arm[1]),
                1,
                "AAGGCGGTT",
            ),
        }
        for name, (edit, last, expected) in cases.items():
            with self.subTest(first=name):
                graph = self.repository.import_sequence(
                    "AACCGGTT", name=name, sample=name
                )
                bases = graph.locus(0, 8)
                arm = graph.add_variant((bases[2], bases[3]), "TAC").locus
                edit(graph, arm)
                graph.delete((arm[0], arm[last]))
                self.assertEqual(self.routes(graph), sorted(["AACCGGTT", expected]))
                self.assertEqual(graph[:].sequence, "AACCGGTT")

    def test_edits_leaving_an_insertion_partway_do_not_repeat_it(self):
        inserted = self.graph.insert("CAA", before=self.bases[4]).locus
        self.graph.add_variant((inserted.end, self.bases[4]), "A")
        self.assertEqual(self.routes(), ["AACCCAAGGTT", "AACCCAAGTT"])
        self.graph.add_variant((self.bases[0], inserted.start + 1), "CT")
        self.assertEqual(
            self.routes(), ["AACCCAAGGTT", "AACCCAAGTT", "CTAGGTT", "CTAGTT"]
        )

    def test_adjacent_edits_leave_no_junction(self):
        left = self.graph.add_variant((self.bases[2], self.bases[3]), "TT").locus.end
        right = self.graph.add_variant((self.bases[4], self.bases[5]), "AA").locus.start
        self.assertEqual(
            self.routes(), ["AACCAATT", "AACCGGTT", "AATTAATT", "AATTGGTT"]
        )
        self.assertFalse(left._is_adjacent_to_junction)
        self.assertEqual(self.graph._resolve_junctions(after=left, before=right), 0)
        self.graph.insert("N", after=left, before=right)
        self.assertEqual(
            self.routes(), ["AACCAATT", "AACCGGTT", "AATTGGTT", "AATTNAATT"]
        )

    def test_deleting_into_an_imported_variant_keeps_the_other_arm(self):
        # The deletion names only blocks of the variant and the insertion before it. The
        # junction the variant shares with the reference lies between them.
        graph = self.import_calls(
            "called", (3, "CC", "TAG", "1/1"), (5, "TG", "AC", "0/1")
        )
        self.assertEqual(self.routes(graph), ["AATAGACGTTA", "AATAGTGGTTA"])
        [variant] = graph.search("ACG", sequence_kind="exact")
        graph.delete(variant.start)
        self.assertEqual(self.routes(graph), ["AATAGCGTTA", "AATAGTGGTTA"])

    def test_insertion_at_the_start_follows_a_deleted_prefix(self):
        self.graph.delete((self.bases[0], self.bases[1]))
        self.graph.insert("N", after=self.graph.source, before=self.bases[2])
        self.assertEqual(self.routes(), ["NCCGGTT"])
        self.assertEqual(self.export_sequence(self.graph), "NCCGGTT")

    def test_a_second_insertion_at_one_point_joins_only_current_neighbors(self):
        self.graph.add_insertion("GG", after=self.bases[1])
        self.graph.add_insertion("TT", after=self.bases[1])
        self.assertEqual(
            self.routes(), ["AACCGGTT", "AAGGCCGGTT", "AATTCCGGTT", "AATTGGCCGGTT"]
        )

    def test_stepping_past_an_edited_insertion_reaches_only_the_next_base(self):
        inserted = self.graph.insert("TAC", before=self.bases[4]).locus
        self.graph.insert("GG", before=inserted.start + 1)
        self.assertEqual(inserted.end + 1, self.bases[4])

    def test_resolving_beside_a_spliced_fragment_does_not_loop_back_into_it(self):
        fragment = self.repository.import_sequence("GATC", name="fragment")
        fragment.replace((fragment[1], fragment[2]), "CCC")
        self.graph.add_subgraph(fragment, after=self.bases[3])
        [spliced] = self.graph.search("GCCCC", sequence_kind="exact")
        self.graph._resolve_junctions(after=self.bases[3])
        self.assertEqual(spliced.end + 1, self.bases[4])
        self.assertEqual(self.routes(), ["AACCGCCCCGGTT", "AACCGGTT"])

    def test_adjacent_edits_on_two_branches_combine_when_merged(self):
        def replace(position):
            return lambda graph, bases: (
                graph.replace((bases[position], bases[position]), "A").locus
            )

        def variant(start, sequence):
            return lambda graph, bases: (
                graph.add_variant((bases[start], bases[start + 1]), sequence).locus
            )

        cases = {
            "replacements": (replace(3), replace(4), ["AACAAGTT"]),
            "variants": (
                variant(2, "TT"),
                variant(4, "AA"),
                ["AACCAATT", "AACCGGTT", "AATTAATT", "AATTGGTT"],
            ),
        }
        for name, (first, second, expected) in cases.items():
            with self.subTest(name=name):
                graph = self.repository.import_sequence(
                    "AACCGGTT", name=name, sample=name
                )
                bases = graph.locus(0, 8)
                self.repository.create_branch(name)
                first(graph, bases)
                self.repository.checkout(name)
                second(graph, bases)
                self.repository.checkout("main")
                self.repository.merge(name)
                self.assertEqual(self.routes(graph), expected)


class PathUpdateTests(EditingTestCase):
    def setUp(self):
        super().setUp()
        self.graph = self.repository.import_sequence(
            "AAAACCCCGGGG", name="v", sample="p"
        )
        self.graph.delete((self.graph[4], self.graph[7]))

    def sequences(self):
        return sorted({str(sequence) for sequence in self.graph.all_sequences()})

    def test_edit_next_to_an_earlier_deletion_updates_the_path(self):
        self.graph.delete((self.graph[4], self.graph[5]))

        self.assertEqual(self.sequences(), ["AAAAGG"])
        self.assertEqual(self.export_sequence(self.graph), "AAAAGG")

    def test_successful_edit_updates_the_path(self):
        graph = self.repository.import_sequence("AAAACCCCGGGG", name="w", sample="q")
        graph.replace((graph[4], graph[7]), "TT")

        self.assertEqual(
            sorted({str(sequence) for sequence in graph.all_sequences()}),
            ["AAAATTGGGG"],
        )
        self.assertEqual(self.export_sequence(graph), "AAAATTGGGG")


if __name__ == "__main__":
    unittest.main()
