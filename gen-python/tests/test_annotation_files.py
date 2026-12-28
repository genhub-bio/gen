"""Annotation files recorded with import_annotations read like database annotations."""

import json
import shutil
import subprocess
import unittest

from test_api import FIXTURES, RepositoryTestCase

try:
    from gen.jupyter_widget import GraphWidget
except ImportError:
    GraphWidget = None

LABELLED_FEATURE = "foobar"
# Fills its whole node, so the widget labels it at the default detail level.
DRAWN_FEATURE = "m123_region"


def frame_text(widget):
    frame = json.loads(widget._controller.render_frame(200, 50))
    return "".join(cell["text"] for cell in frame["cells"])


class AnnotationFileTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.graph = self.sample[0]
        self.repository.import_annotations(str(FIXTURES / "simple.gff"), name="genes")

    def plot_widget(self):
        return self.graph_widget(
            self.graph.plot(renderer="text").show_labels()._controller
        )

    def test_annotations_list_file_features_by_name(self):
        by_name = {annotation.name: annotation for annotation in self.graph.annotations}

        self.assertIn(LABELLED_FEATURE, by_name)
        self.assertEqual(by_name[LABELLED_FEATURE].track, "genes")

    def test_file_annotations_can_be_edited_like_database_ones(self):
        [annotation] = [
            annotation
            for annotation in self.graph.annotations
            if annotation.name == LABELLED_FEATURE
        ]

        self.assertTrue(len(annotation.locus.sequence) > 0)

    def file_region(self, region, filename="genes"):
        return self.graph.region(region, annotation_files=[filename])

    def test_region_finds_a_feature_in_a_named_file(self):
        locus = self.file_region(LABELLED_FEATURE)

        self.assertEqual(locus.sequence, self.graph.region("m123:4-20").sequence)

    def test_region_counts_coordinates_from_the_feature_start(self):
        locus = self.file_region(f"{LABELLED_FEATURE}:2-6")

        self.assertEqual(locus.sequence, self.graph.region("m123:6-10").sequence)

    def test_region_ignores_files_that_were_not_named(self):
        with self.assertRaisesRegex(ValueError, "cannot resolve region"):
            self.graph.region(LABELLED_FEATURE)

    def test_region_rejects_an_unknown_annotation_file(self):
        with self.assertRaisesRegex(ValueError, "no annotation file named 'missing'"):
            self.file_region(LABELLED_FEATURE, "missing")

    def test_region_needs_the_whole_file_feature_name(self):
        with self.assertRaisesRegex(ValueError, "cannot resolve region 'foo'"):
            self.file_region("foo")

    def test_region_prefers_a_database_annotation_over_a_file_feature(self):
        [motif] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.graph.add_annotation(motif, LABELLED_FEATURE)

        self.assertEqual(self.file_region(LABELLED_FEATURE).sequence, motif.sequence)

    def test_edits_take_a_locus_found_in_a_file(self):
        reference = self.graph.region("m123:0-34").sequence

        locus = self.file_region(LABELLED_FEATURE)
        self.graph.replace((locus.start, locus.end), "TT")

        [edited] = self.graph.all_sequences()
        self.assertEqual(str(edited), reference[:4] + "TT" + reference[20:])

    def test_region_joins_the_parts_of_a_file_feature(self):
        self.import_features(
            "parts.gff3",
            ["5\t8\t.\t+\t.\tName=split", "13\t16\t.\t+\t.\tName=split"],
        )

        self.assertEqual(
            self.file_region("split", "parts.gff3").sequence,
            self.graph.region("m123:4-8").sequence
            + self.graph.region("m123:12-16").sequence,
        )

    def test_region_counts_records_on_the_same_bases_once(self):
        self.import_features(
            "twice.gff3",
            ["5\t8\t.\t+\t.\tID=gene;gene=dnaA", "5\t8\t.\t+\t.\tID=cds;gene=dnaA"],
        )

        self.assertEqual(len(self.file_region("dnaA", "twice.gff3").sequence), 4)

    def test_region_rejects_a_name_on_overlapping_records(self):
        self.import_features(
            "overlap.gff3",
            ["5\t12\t.\t+\t.\tName=twin", "9\t16\t.\t+\t.\tName=twin"],
        )

        with self.assertRaisesRegex(ValueError, "overlapping records"):
            self.file_region("twin", "overlap.gff3")

    def import_features(self, filename, columns):
        path = self.root / filename
        records = "".join(f"m123\ttest\tgene\t{record}\n" for record in columns)
        path.write_text(f"##gff-version 3\n{records}")
        self.repository.import_annotations(str(path), name=filename)

    def test_annotations_keep_database_ones_beside_file_features(self):
        [locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.graph.add_annotation(locus, "motif", track="motifs")

        names = {annotation.name for annotation in self.graph.annotations}

        self.assertLessEqual({"motif", LABELLED_FEATURE}, names)

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_widget_draws_a_file_track_only_once_asked(self):
        widget = self.plot_widget()

        self.assertIn("genes", widget.tracks)
        self.assertNotIn(DRAWN_FEATURE, frame_text(widget))

        widget.show_track("genes")
        self.assertIn(DRAWN_FEATURE, frame_text(widget))

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_hide_and_show_track_work_on_file_tracks(self):
        widget = self.plot_widget()
        widget.show_track("genes")

        widget.hide_track("genes")
        self.assertNotIn(DRAWN_FEATURE, frame_text(widget))

        widget.show_track("genes")
        self.assertIn(DRAWN_FEATURE, frame_text(widget))

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_hide_all_tracks_keeps_file_tracks_hidden_across_renders(self):
        widget = self.plot_widget()
        widget.show_track("genes")

        widget.hide_all_tracks()

        self.assertNotIn(DRAWN_FEATURE, frame_text(widget))
        self.assertNotIn(DRAWN_FEATURE, frame_text(widget))

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_show_track_rejects_unknown_names(self):
        widget = self.plot_widget()

        with self.assertRaises(RuntimeError):
            widget.show_track("no-such-track")


@unittest.skipIf(
    shutil.which("bgzip") is None or shutil.which("tabix") is None,
    "requires bgzip and tabix",
)
class IndexedAnnotationFileTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.graph = self.sample[0]
        compressed = self.root / "genes.gff.gz"
        compressed.write_bytes(
            subprocess.run(
                ["bgzip", "-c", str(FIXTURES / "simple.gff")],
                check=True,
                capture_output=True,
            ).stdout
        )
        subprocess.run(["tabix", "-p", "gff", str(compressed)], check=True)
        self.repository.import_annotations(str(compressed), name="genes")

    def test_annotations_read_the_whole_indexed_file(self):
        names = {annotation.name for annotation in self.graph.annotations}

        self.assertIn(LABELLED_FEATURE, names)

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_widget_loads_indexed_file_for_the_viewport(self):
        widget = self.graph_widget(
            self.graph.plot(renderer="text").show_labels()._controller
        )
        widget.show_track("genes")

        self.assertIn(DRAWN_FEATURE, frame_text(widget))

    @unittest.skipIf(GraphWidget is None, "requires gen[jupyter]")
    def test_hidden_indexed_track_is_not_reloaded_by_rendering(self):
        widget = self.graph_widget(
            self.graph.plot(renderer="text").show_labels()._controller
        )
        widget.show_track("genes")

        widget.hide_track("genes")

        self.assertNotIn(DRAWN_FEATURE, frame_text(widget))
