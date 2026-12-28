"""Test the renderers of `plot()`: the text drawing, the PNG image and the Jupyter widget."""

import base64
import contextlib
import gc
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
import weakref
from types import ModuleType, SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

import gen
from gen import _renderers, text_widget
from gen.png_image import PngImage


class FakeController:
    """Supply the minimal native-controller API required by TextGraphWidget."""

    annotations_loaded = True
    page_count = 1
    page_index = 0

    def render_png(self, cols, rows, scale=1):
        return b"\x89PNG" + f"{cols}x{rows}{self._scale_suffix(scale)}".encode()

    def render_png_viewport(self, cols, rows, scale=1):
        return (
            b"\x89PNG viewport " + f"{cols}x{rows}{self._scale_suffix(scale)}".encode()
        )

    @staticmethod
    def _scale_suffix(scale):
        return "" if scale == 1 else f"@{scale}"

    def png_cell_size(self):
        return (12, 22)

    def png_background_color(self):
        return "#1e1e2e"

    def render_hit_regions(self, cols, rows):
        return json.dumps([{"x": 1, "y": 1, "kind": "node"}])

    def render_frame(self, cols, rows):
        return json.dumps(
            {
                "cols": cols,
                "rows": rows,
                "cells": [{"x": 0, "y": 0, "text": "A"}],
            }
        )


class TextGraphWidgetTests(unittest.TestCase):
    def temporary_repository(self):
        # Windows cannot delete an open database, so remove the directory in a cleanup, which
        # runs after the test's locals are released. Cleanups run last-in, first-out.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(gc.collect)
        return gen.Repository(directory.name)

    def test_color_mapping_reads_sequence_graph_annotations_for_each_page(self):
        from gen import jupyter_widget

        class ColorController(FakeController):
            annotations_loaded = False
            page_count = 2

            def __init__(self):
                self.page_index = 0
                self.color_maps = []

            def load_annotation_groups_with_colors(self, color_map):
                self.color_maps.append(color_map)
                self.annotations_loaded = True

            def next_page(self):
                self.page_index = 1
                self.annotations_loaded = False

        graphs = [
            SimpleNamespace(annotations=[SimpleNamespace(id="first", name="one")]),
            SimpleNamespace(annotations=[SimpleNamespace(id="second", name="two")]),
        ]
        for widget_type in (text_widget.TextGraphWidget, jupyter_widget.GraphWidget):
            with self.subTest(widget_type=widget_type.__name__):
                controller = ColorController()
                widget = widget_type(
                    controller,
                    colors={"one": "#ff0000", "two": "#0000ff"},
                    sequence_graphs=graphs,
                )
                try:
                    widget.next_page()
                    self.assertEqual(
                        controller.color_maps,
                        [{"first": "#ff0000"}, {"second": "#0000ff"}],
                    )
                finally:
                    if isinstance(widget, jupyter_widget.GraphWidget):
                        widget.close()

    def test_save_png_writes_controller_bytes_and_returns_none(self):
        widget = text_widget.TextGraphWidget(FakeController(), cols=7, rows=3, scale=1)
        with tempfile.TemporaryDirectory() as directory:
            target = pathlib.Path(directory) / "plot.png"
            self.assertIsNone(widget.save_png(target))
            self.assertEqual(target.read_bytes(), b"\x89PNG7x3")
            widget.save_png(target, rows=4)
            self.assertEqual(target.read_bytes(), b"\x89PNG7x4")
            widget.save_png(target, cols=9)
            self.assertEqual(target.read_bytes(), b"\x89PNG9x3")
            widget.save_png(target, cols=9, rows=4)
            self.assertEqual(target.read_bytes(), b"\x89PNG9x4")

    def test_jupyter_save_png_uses_widget_size_and_independent_overrides(self):
        from gen import jupyter_widget

        widget = jupyter_widget.GraphWidget(FakeController(), cols=7, rows=3, scale=1)
        try:
            with tempfile.TemporaryDirectory() as directory:
                target = pathlib.Path(directory) / "plot.png"
                self.assertIsNone(widget.save_png(target))
                self.assertEqual(target.read_bytes(), b"\x89PNG7x3")
                widget.save_png(target, rows=4)
                self.assertEqual(target.read_bytes(), b"\x89PNG7x4")
                widget.save_png(target, cols=9)
                self.assertEqual(target.read_bytes(), b"\x89PNG9x3")
        finally:
            widget.close()

    def test_jupyter_auto_size_updates_only_default_viewports(self):
        from gen import jupyter_widget

        automatic = jupyter_widget.GraphWidget(FakeController())
        fixed = jupyter_widget.GraphWidget(FakeController(), cols=40)
        try:
            self.assertTrue(automatic.auto_size)
            self.assertFalse(fixed.auto_size)
            automatic._on_frontend_msg(
                automatic, {"type": "resize", "cols": 80, "rows": 24}, []
            )
            fixed._on_frontend_msg(
                fixed, {"type": "resize", "cols": 80, "rows": 24}, []
            )
            self.assertEqual((automatic.cols, automatic.rows), (80, 24))
            self.assertEqual(automatic.frame["cols"], 80)
            self.assertEqual((fixed.cols, fixed.rows), (40, 12))
        finally:
            automatic.close()
            fixed.close()

    def test_save_png_scale_defaults_to_the_widget_scale_and_can_be_overridden(self):
        from gen import jupyter_widget

        for widget_type in (text_widget.TextGraphWidget, jupyter_widget.GraphWidget):
            with self.subTest(widget_type=widget_type.__name__):
                widget = widget_type(FakeController(), cols=7, rows=3, scale=2)
                try:
                    with tempfile.TemporaryDirectory() as directory:
                        target = pathlib.Path(directory) / "plot.png"
                        widget.save_png(target)
                        self.assertEqual(target.read_bytes(), b"\x89PNG7x3@2")
                        widget.save_png(target, scale=3)
                        self.assertEqual(target.read_bytes(), b"\x89PNG7x3@3")
                        widget.save_png(target, scale=1)
                        self.assertEqual(target.read_bytes(), b"\x89PNG7x3")
                finally:
                    if isinstance(widget, jupyter_widget.GraphWidget):
                        widget.close()

    def test_widgets_default_to_a_scale_of_two(self):
        from gen import jupyter_widget

        text = text_widget.TextGraphWidget(FakeController(), cols=7, rows=3)
        self.assertEqual(text.scale, 2)
        widget = jupyter_widget.GraphWidget(FakeController(), cols=7, rows=3)
        try:
            self.assertEqual(widget.scale, 2)
            self.assertEqual(widget.viewport_png, b"\x89PNG viewport 7x3@2")
            self.assertEqual((widget.cell_width, widget.cell_height), (24, 44))
        finally:
            widget.close()

    def test_jupyter_widget_scale_syncs_physical_cell_size_and_rerenders(self):
        from gen import jupyter_widget

        widget = jupyter_widget.GraphWidget(FakeController(), cols=7, rows=3, scale=2)
        try:
            self.assertEqual(widget.scale, 2)
            self.assertEqual(widget.viewport_png, b"\x89PNG viewport 7x3@2")
            self.assertEqual((widget.cell_width, widget.cell_height), (24, 44))
            widget.scale = 1
            self.assertEqual(widget.viewport_png, b"\x89PNG viewport 7x3")
            self.assertEqual((widget.cell_width, widget.cell_height), (12, 22))
        finally:
            widget.close()

    def test_png_image_reports_the_logical_size_of_a_scaled_png(self):
        header = (
            b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 88, 44)
        )
        self.assertEqual(PngImage(header)._repr_png_(), header)
        self.assertEqual(
            PngImage(header, scale=2)._repr_png_(),
            (header, {"width": 44, "height": 22}),
        )

    def test_image_scale_doubles_the_pixels_and_validates_the_range(self):
        repository = self.temporary_repository()
        graph = repository.import_sequence("ACGT" * 40, name="chain", sample="s")

        def size(image):
            return struct.unpack(">II", image.data[16:24])

        single = graph.plot(renderer="image", rows=8, cols=40, scale=1)
        double = graph.plot(renderer="image", rows=8, cols=40, scale=2)
        self.assertEqual(graph.plot(renderer="image", rows=8, cols=40).scale, 2)
        self.assertEqual(double.scale, 2)
        self.assertEqual(size(double), tuple(2 * value for value in size(single)))
        image, metadata = double._repr_png_()
        self.assertEqual(image, double.data)
        self.assertEqual((metadata["width"], metadata["height"]), size(single))
        for scale in (0, 9):
            with self.assertRaises(ValueError):
                graph.plot(renderer="image", scale=scale)

    def test_jupyter_widget_syncs_native_png_as_bytes_with_rust_cell_geometry(self):
        from gen import jupyter_widget

        widget = jupyter_widget.GraphWidget(FakeController(), cols=7, rows=3, scale=1)
        try:
            self.assertEqual(widget.viewport_png, b"\x89PNG viewport 7x3")
            self.assertIsInstance(widget.viewport_png, bytes)
            self.assertEqual((widget.cell_width, widget.cell_height), (12, 22))
            self.assertEqual(widget.background_color, "#1e1e2e")
            self.assertEqual(widget.hit_regions, [{"x": 1, "y": 1, "kind": "node"}])
            self.assertEqual((widget.frame["cols"], widget.frame["rows"]), (7, 3))
        finally:
            widget.close()

    def test_image_returns_displayable_png(self):
        from IPython.core.formatters import PNGFormatter

        repository = self.temporary_repository()
        graph = repository.import_sequence("ACGT" * 40, name="chain", sample="s")
        image = graph.plot(renderer="image", rows=8, cols=40, scale=1)
        self.assertIsInstance(image, PngImage)
        self.assertTrue(image.data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(image._repr_png_(), image.data)
        self.assertEqual(PNGFormatter()(image), image.data)
        sample_image = repository.samples[0].plot(renderer="image")
        self.assertIsInstance(sample_image, PngImage)
        self.assertTrue(sample_image.data.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_plot_go_to_matches_widget_navigation_for_all_target_types(self):
        repository = self.temporary_repository()
        graph = repository.import_sequence("ACGT" * 400, name="chain", sample="s")
        locus = graph.region("chain:900-920")
        annotation = gen.Annotation(locus, "target")
        targets = [locus, locus.start, locus.start | locus.end, annotation]
        for plot_source in [graph, repository.samples[0]]:
            for target in targets:
                with self.subTest(source=type(plot_source), target=type(target)):
                    expected = plot_source.plot(
                        renderer="text", rows=12, cols=60
                    ).go_to(target)
                    widget = plot_source.plot(
                        renderer="text", rows=12, cols=60, go_to=target
                    )
                    self.assertEqual(widget.frame, expected.frame)
                    image = plot_source.plot(
                        rows=12, cols=60, renderer="image", go_to=target
                    )
                    self.assertEqual(image.data, expected._render_png().data)

    def test_text_frames_hold_only_the_drawing(self):
        widget = text_widget.TextGraphWidget(FakeController())
        self.assertEqual(repr(widget).splitlines()[0], "a")
        self.assertEqual(repr(widget), repr(widget))

    def test_both_widgets_expose_the_same_graph_api(self):
        from gen import jupyter_widget

        for name in _GRAPH_WIDGET_API:
            with self.subTest(name=name):
                self.assertTrue(hasattr(jupyter_widget.GraphWidget, name))
                self.assertTrue(hasattr(text_widget.TextGraphWidget, name))

    def test_both_widgets_expose_the_same_state_attributes(self):
        from gen import jupyter_widget

        widget = text_widget.TextGraphWidget(FakeController())
        for name in ("cols", "rows", "page_count", "page_index", "frame"):
            with self.subTest(name=name):
                self.assertTrue(hasattr(widget, name))
                self.assertTrue(hasattr(jupyter_widget.GraphWidget, name))

    def test_widgets_are_not_part_of_the_public_namespace(self):
        self.assertNotIn("GraphWidget", dir(gen))
        self.assertNotIn("TextGraphWidget", dir(gen))

    def test_navigation_methods_return_the_widget_for_chaining(self):
        repository = gen.Repository(tempfile.mkdtemp())
        graph = repository.import_sequence("ACGT" * 40, name="chain", sample="s")
        widget = graph.plot(renderer="text", rows=8, cols=40)
        locus = graph.region("chain:10-20")
        chained = (
            widget.zoom_in()
            .zoom_out()
            .show_labels()
            .hide_labels()
            .scroll_right()
            .scroll_left()
            .scroll_down()
            .scroll_up()
            .next_page()
            .prev_page()
            .go_to(locus.start)
            .show(locus)
            .clear_highlights()
            .refresh()
        )
        self.assertIs(chained, widget)
        self.assertIsInstance(repr(widget), str)

    def test_left_aligned_show_frames_a_graph_that_fits_like_a_plain_plot(self):
        repository = gen.Repository(tempfile.mkdtemp())
        graph = repository.import_sequence("ACGTACGTAC", name="small", sample="s")
        graph.add_variant((graph[4], graph[5]), "TT")
        rows, cols = 12, 60
        plain = graph.plot(renderer="text", rows=rows, cols=cols)
        hit = graph.search("TAC")[-1]
        shown = graph.plot(renderer="text", rows=rows, cols=cols).show(
            hit, center=False
        )

        def first_column(widget):
            lines = text_widget.frame_text(widget.frame, 1, 0).split("\n")[1:]
            return min(len(line) - len(line.lstrip()) for line in lines if line.strip())

        self.assertEqual(first_column(shown), first_column(plain))


class RendererTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(gc.collect)
        repository = gen.Repository(directory.name)
        graph = repository.import_sequence("ACGT" * 10, name="chain", sample="s")
        self.sources = [graph, repository.samples[0]]
        self.addCleanup(self.sources.clear)

    def in_kernel(self):
        return mock.patch.object(_renderers, "in_jupyter_kernel", return_value=True)

    def test_widget_outside_a_kernel_names_the_other_renderers(self):
        for source in self.sources:
            with self.subTest(source=type(source)):
                with self.assertRaises(RuntimeError) as raised:
                    source.plot(renderer="widget")
                message = str(raised.exception)
                self.assertIn('print(graph.plot(renderer="text"))', message)
                self.assertIn(
                    'graph.plot(renderer="image").save_png("graph.png")', message
                )

    def test_plot_without_a_renderer_draws_text_outside_a_kernel(self):
        for source in self.sources:
            self.assertIsInstance(source.plot(), text_widget.TextGraphWidget)

    def test_the_renderer_argument_decides_the_result_in_and_out_of_a_kernel(self):
        from gen import jupyter_widget

        for source in self.sources:
            with self.subTest(source=type(source)):
                for context in (contextlib.nullcontext(), self.in_kernel()):
                    with context:
                        text = source.plot(renderer="text")
                        image = source.plot(renderer="image")
                    self.assertIsInstance(text, text_widget.TextGraphWidget)
                    self.assertIsInstance(image, PngImage)
                with self.in_kernel():
                    widget = source.plot()
                self.addCleanup(widget.close)
                self.assertIsInstance(widget, jupyter_widget.GraphWidget)

    def test_unknown_renderers_are_rejected(self):
        for source in self.sources:
            with self.assertRaisesRegex(ValueError, '"text", "image" or "widget"'):
                source.plot(renderer="ascii")

    def test_environment_sets_the_renderer_only_of_calls_that_do_not_name_one(self):
        for source in self.sources:
            with (
                self.in_kernel(),
                mock.patch.dict(os.environ, {"GEN_PLOT_RENDERER": "text"}),
            ):
                self.assertIsInstance(source.plot(), text_widget.TextGraphWidget)
                self.assertIsInstance(source.plot(renderer="image"), PngImage)
            with mock.patch.dict(os.environ, {"GEN_PLOT_RENDERER": "ascii"}):
                with self.assertRaisesRegex(ValueError, "GEN_PLOT_RENDERER must be"):
                    source.plot()

    def test_widget_without_the_jupyter_extra_says_how_to_install_it(self):
        with (
            self.in_kernel(),
            mock.patch.dict(sys.modules, {"gen.jupyter_widget": None}),
            self.assertRaisesRegex(ImportError, r"gen\[jupyter\]"),
        ):
            self.sources[0].plot()

    def test_kernel_detection_accepts_subclasses_of_the_kernel_shell(self):
        kernel_shell = type("ZMQInteractiveShell", (), {})
        for shell, expected in (
            (kernel_shell(), True),
            (type("Shell", (kernel_shell,), {})(), True),
            (type("TerminalInteractiveShell", (), {})(), False),
            (None, False),
        ):
            with self.subTest(shell=type(shell).__name__):
                with mock.patch("IPython.get_ipython", return_value=shell):
                    self.assertIs(_renderers.in_jupyter_kernel(), expected)

    def test_ending_a_terminal_prompt_with_a_graph_shows_its_text(self):
        for source in self.sources:
            with mock.patch("IPython.display.display") as display:
                source._ipython_display_()
            [drawing] = display.call_args.args
            self.assertIsInstance(drawing, text_widget.TextGraphWidget)

    def test_pictures_are_not_also_drawn_as_text(self):
        from gen import jupyter_widget

        class TextlessController(FakeController):
            def render_frame(self, cols, rows):
                raise AssertionError("should not draw the view as text")

        widget = jupyter_widget.GraphWidget(TextlessController(), cols=7, rows=3)
        self.addCleanup(widget.close)
        widget.refresh()
        image = text_widget.draw_image(TextlessController(), cols=7, rows=3, scale=1)
        self.assertEqual(image.data, b"\x89PNG7x3")

    def test_widget_output_stores_the_picture_and_no_text_drawing(self):
        from gen import jupyter_widget

        with self.in_kernel():
            widget = self.sources[0].plot()
        # Displaying a widget opens a second one for the cell's output.
        self.addCleanup(widget.close_all)
        with mock.patch("IPython.display.display") as display:
            widget._ipython_display_()
        data = display.call_args.args[0]
        size = display.call_args.kwargs["metadata"]["image/png"]
        self.assertIn("application/vnd.jupyter.widget-view+json", data)
        self.assertEqual(base64.b64decode(data["image/png"]), widget.viewport_png)
        self.assertEqual(size["width"], widget.cols * widget.cell_width // widget.scale)
        self.assertEqual(data["text/plain"], jupyter_widget._WIDGET_TEXT)
        self.assertIn('plot(renderer="text")', data["text/plain"])

    def test_closed_widgets_release_their_repository(self):
        with self.in_kernel():
            widget = self.sources[0].plot()
        widget.close()
        released = weakref.ref(widget)
        del widget
        gc.collect()
        self.assertIsNone(released())

    def test_image_saves_its_bytes(self):
        image = self.sources[0].plot(renderer="image")
        with tempfile.TemporaryDirectory() as directory:
            target = pathlib.Path(directory) / "graph.png"
            image.save_png(target)
            self.assertEqual(target.read_bytes(), image.data)


_GRAPH_WIDGET_API = {
    "handle_click",
    "zoom_in",
    "zoom_out",
    "show_labels",
    "hide_labels",
    "scroll_left",
    "scroll_right",
    "scroll_up",
    "scroll_down",
    "next_page",
    "prev_page",
    "go_to",
    "show",
    "refresh",
    "clear_highlights",
    "show_path",
    "hide_path",
    "show_track",
    "hide_track",
    "tracks",
    "hide_all_tracks",
    "save_png",
}


class PyodideKernelTests(unittest.TestCase):
    def test_pyodide_kernel_with_comm_support_is_interactive(self):
        shell = type("Interpreter", (), {"send_comm": lambda self, *args: None})()
        ipython = ModuleType("IPython")
        ipython.get_ipython = Mock(return_value=shell)
        with (
            patch.dict(sys.modules, {"IPython": ipython}),
            patch.object(_renderers.sys, "platform", "emscripten"),
        ):
            self.assertTrue(_renderers.in_jupyter_kernel())

    def test_comm_support_outside_pyodide_does_not_claim_a_jupyter_display(self):
        shell = type("Interpreter", (), {"send_comm": lambda self, *args: None})()
        ipython = ModuleType("IPython")
        ipython.get_ipython = Mock(return_value=shell)
        with (
            patch.dict(sys.modules, {"IPython": ipython}),
            patch.object(_renderers.sys, "platform", "linux"),
        ):
            self.assertFalse(_renderers.in_jupyter_kernel())

    def test_zmq_jupyter_kernel_remains_interactive(self):
        shell = type("ZMQInteractiveShell", (), {})()
        ipython = ModuleType("IPython")
        ipython.get_ipython = Mock(return_value=shell)
        with (
            patch.dict(sys.modules, {"IPython": ipython}),
            patch.object(_renderers.sys, "platform", "linux"),
        ):
            self.assertTrue(_renderers.in_jupyter_kernel())
