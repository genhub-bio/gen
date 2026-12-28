"""Widget navigation to alternatives created by sequence edits."""

import gen

from test_api import FIXTURES, RepositoryTestCase


class WidgetEditingTests(RepositoryTestCase):
    def setUp(self):
        super().setUp()
        self.sample = self.repository.import_fasta(str(FIXTURES / "simple.fa"))
        self.graph = self.sample[0]
        [self.locus] = self.graph.search("GGAACACA", sequence_kind="exact")
        self.widget = self.graph.plot(renderer="text")

    def test_repository_plot_diff(self):
        self.repository.create_branch("baseline")
        self.graph.replace((self.locus.start, self.locus.end), "TTTT")
        operation = self.repository.get_operations(limit=1)[0]
        widget = self.repository.plot_diff(operation, renderer="text")
        self.assertIn("added", repr(widget))
        self.repository.checkout("baseline")
        historical = self.repository.plot_diff(operation, cols=140, renderer="text")
        self.assertNotIn("?", repr(historical))
        image = self.repository.plot_diff(operation, "baseline", renderer="image")
        self.assertTrue(image.data.startswith(b"\x89PNG"))

    def test_plot_diff_keeps_sample_colors_after_zoom_and_exports_png(self):
        self.sample.copy("base")
        self.graph.replace((self.locus.start, self.locus.end), "TTTT")
        widget = self.graph.plot_diff("base", rows=18, cols=100, renderer="text")
        for _ in range(2):
            cells = widget.frame["cells"]
            self.assertIn(
                "onlyinbase", "".join(cell["text"] for cell in cells).replace(" ", "")
            )
            colors = {cell.get("fg") for cell in cells if cell["y"] < 17}
            accents = {
                cell["fg"] for cell in cells if cell["y"] == 17 and cell["text"] in "+-"
            }
            self.assertEqual(len(accents), 2)
            self.assertTrue(accents <= colors, colors)
            widget.zoom_in()
        image = self.graph.plot_diff("base", renderer="image", scale=1)
        self.assertTrue(image.data.startswith(b"\x89PNG"))

    def test_go_to_accepts_a_superposition(self):
        alternative = self.graph.add_variant(
            (self.locus.start, self.locus.end), "TTTT"
        ).locus
        arm_ends = gen.SuperPosition(self.locus.end, alternative.end)

        self.widget.go_to(arm_ends)
        self.widget.go_to(arm_ends, center=True)

    def test_show_accepts_a_superposition(self):
        alternative = self.graph.add_variant(
            (self.locus.start, self.locus.end), "TTTT"
        ).locus
        positions = gen.SuperPosition(alternative.end, self.locus.start)
        self.widget = self.graph.plot(
            renderer="text", rows=16, cols=90, detail="full"
        ).hide_cursor()

        self.widget.show(positions, color="cyan", center=True)
        highlighted = [
            cell
            for cell in self.widget.frame["cells"]
            if cell.get("bg") == "#00cccc" and cell["text"] in "ACGT"
        ]
        self.assertEqual(len(highlighted), 2)
        self.assertEqual({cell["text"] for cell in highlighted}, {"G", "T"})
        leftmost_column = min(cell["x"] for cell in highlighted)

        self.widget.clear_highlights()
        self.widget.show(self.locus.start, color="cyan", center=True)
        [start_cell] = [
            cell
            for cell in self.widget.frame["cells"]
            if cell.get("bg") == "#00cccc" and cell["text"] == "G"
        ]
        self.assertEqual(leftmost_column, start_cell["x"])
