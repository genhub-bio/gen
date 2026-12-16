"""Dependency-free textual fallback for the Gen graph viewer."""

from __future__ import annotations

import json
import os
import sys
from typing import Self

from .ascii_render import frame_text
from .png_image import PngImage


def _in_jupyter_kernel() -> bool:
    """Return whether this process is running inside a live Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ipython = get_ipython()
    if ipython is None:
        return False
    if ipython.__class__.__name__ == "ZMQInteractiveShell":
        return True
    return sys.platform == "emscripten" and callable(
        getattr(ipython, "send_comm", None)
    )


# Shown to a notebook user who has a live kernel but installed gen without the
# jupyter extra: the fix is one command, so the hint stays short.
_INSTALL_HINT = (
    "# Gen graph textual output (the optional Jupyter widget is not installed).\n"
    "# To include the notebook widget, please reinstall as gen[jupyter].\n"
)

# Shown everywhere outside a live Jupyter kernel (plain scripts, terminals, AI
# agent tool calls). The Jupyter extra may be installed, but no browser canvas
# can be displayed in this session, so orient a reader to the ASCII grid.
_TEXT_FALLBACK_HINT = (
    "# AI agents: Gen SequenceGraph textual output below. It represents a population or\n"
    "# library of sequences: read it left to right, where nodes are sequence fragments\n"
    "# and solid edges are the ways fragments can be joined into full paths. A node\n"
    "# shows its complete sequence, a truncated one with an ellipsis where sequence is\n"
    "# omitted, or (most minimal view) just a filled circle. For an image file instead\n"
    '# of text, call widget.save_png("plot.png"). Omit these # lines when showing the\n'
    "# graph to a user; paste the frame in a code fence.\n"
)

# Text fallback output can occur many times in one notebook or agent session.
# Show the orientation once, when the first frame is actually displayed, then
# keep later frames compact. A module global naturally lasts for the current
# Python process (and therefore the current Jupyter kernel).
_text_fallback_hint_shown = False


def _text_fallback_hint() -> str:
    """Return the one-time explanation for the first displayed text frame."""
    global _text_fallback_hint_shown

    # A notebook frozen with text plots chose text on purpose, so a hint to install the
    # widget would only mislead its readers.
    if os.environ.get("GEN_NOTEBOOK_TEXT_OUTPUT") == "1" or _text_fallback_hint_shown:
        return ""
    _text_fallback_hint_shown = True
    return _INSTALL_HINT if _in_jupyter_kernel() else _TEXT_FALLBACK_HINT


class TextGraphWidget:
    """A drawing of a sequence graph as text, returned by `SequenceGraph.plot` outside Jupyter.

    It is what ``plot()`` returns in a terminal, a script or an AI agent's Python session, and in
    Jupyter without the ``jupyter`` extra. Printing it, or ending a notebook cell with it, shows
    the current view. Its methods change the view and return the widget, so calls can be chained,
    and `save_png` writes the view as an image. The interactive Jupyter widget has the same
    methods.

    Examples
    --------
    >>> widget = graph.plot()
    >>> print(widget.go_to(graph.search("GAATTC")[0]).zoom_in())
    """

    def __init__(self, controller, *, colors=None, sequence_graphs=(), **kwargs):
        self._controller = controller
        self._sequence_graphs = sequence_graphs
        self._colors = colors
        self.cols = kwargs.get("cols", 60)
        self.rows = kwargs.get("rows", 12)
        # Image pixels per logical pixel in the PNGs this widget writes.
        self.scale = kwargs.get("scale", 2)
        self.page_count = controller.page_count
        self.page_index = 0
        self.frame = {}
        self._load_initial_annotations()
        self._render()

    def __repr__(self) -> str:
        """Return the current native render frame as readable plain text."""
        return _text_fallback_hint() + frame_text(
            self.frame, self.page_count, self.page_index
        )

    def _load_initial_annotations(self) -> None:
        """Apply the same annotation loading policy as the interactive widget."""
        if self._controller.annotations_loaded:
            return
        if self._colors is None:
            self._controller.trigger_auto_load()
            return

        if callable(self._colors):
            color_fn = self._colors
        elif isinstance(self._colors, dict):

            def color_fn(annotation):
                return self._colors.get(annotation.name)

        elif isinstance(self._colors, list):
            if not self._colors:
                raise ValueError("colors list must not be empty")
            assigned = {}

            def color_fn(annotation):
                key = str(annotation.id)
                if key not in assigned:
                    assigned[key] = self._colors[len(assigned) % len(self._colors)]
                return assigned[key]
        else:
            raise TypeError(
                f"colors must be a callable, dict, or list; got {type(self._colors).__name__}"
            )

        color_map = {
            str(annotation.id): color_fn(annotation)
            for annotation in self._sequence_graphs[
                self._controller.page_index
            ].annotations
        }
        self._controller.load_annotation_groups_with_colors(color_map)

    def _render(self) -> None:
        """Refresh the text frame from the native controller."""
        self.frame = json.loads(self._controller.render_frame(self.cols, self.rows))
        self.page_index = self._controller.page_index

    def zoom_in(self) -> Self:
        """Show more detail: from minimal, to compact, to normal, to every base."""
        self._controller.zoom_in()
        self._render()
        return self

    def zoom_out(self) -> Self:
        """Show less detail: from every base, to normal, to compact, to minimal."""
        self._controller.zoom_out()
        self._render()
        return self

    def show_labels(self) -> Self:
        """Show annotation names in the normal view.

        Plots open with names shown, and the view of every base always shows them.
        """
        self._controller.set_labels_shown(True)
        self._render()
        return self

    def hide_labels(self) -> Self:
        """Hide annotation names in the normal view, leaving only the annotation bars."""
        self._controller.set_labels_shown(False)
        self._render()
        return self

    def scroll_right(self) -> Self:
        """Scroll right by one screen."""
        self._controller.move_by(-self.cols, 0)
        self._render()
        return self

    def scroll_left(self) -> Self:
        """Scroll left by one screen."""
        self._controller.move_by(self.cols, 0)
        self._render()
        return self

    def scroll_down(self) -> Self:
        """Scroll down by one screen."""
        self._controller.move_by(0, -self.rows)
        self._render()
        return self

    def scroll_up(self) -> Self:
        """Scroll up by one screen."""
        self._controller.move_by(0, self.rows)
        self._render()
        return self

    def go_to(self, target, *, center: bool = True) -> Self:
        """Move the view to a position, locus or annotation.

        The cursor is drawn on the target; call `hide_cursor` to leave it out of saved images.

        Parameters
        ----------
        target : Position or SuperPosition or Locus or Annotation
            A `Position`, a `SuperPosition` (its first position is used), a `Locus` such as a
            search hit, or an `Annotation`.
        center : bool, default True
            Center the target in the view, taking the middle of a locus or annotation. When
            ``False``, place its start at the left edge.

        Returns
        -------
        TextGraphWidget
            This widget.

        Examples
        --------
        >>> hits = graph.search("GAATTC")
        >>> widget.go_to(hits[0])
        >>> widget.go_to(hits[0].start(), center=False)
        >>> widget.go_to(graph.annotations[0])
        """
        from gen import Annotation, Locus, SuperPosition  # noqa: PLC0415

        if isinstance(target, Annotation):
            self._controller.go_to_annotation_obj(target, center)
        elif isinstance(target, Locus):
            self._controller.go_to_locus(target, center)
        elif isinstance(target, SuperPosition):
            self._controller.go_to_pos(target.positions[0], center)
        else:
            self._controller.go_to_pos(target, center)
        self._render()
        return self

    def show(self, target, color: str | None = None, *, center: bool = True) -> Self:
        """Move the view to a target and highlight it.

        Parameters
        ----------
        target : Position or SuperPosition or Locus or Annotation
            A `Position`, a `SuperPosition` (its first position is used), a `Locus` such as a
            search hit, or an `Annotation`. For positions, each base is highlighted and the view
            moves to the leftmost one.
        color : str, optional
            Highlight color, as a name such as ``"yellow"`` or ``"cyan"``, or a CSS hex string such
            as ``"#ff8800"``. Defaults to the theme's highlight color.
        center : bool, default True
            Center the target in the view. When ``False``, place its start at the left edge.

        Returns
        -------
        TextGraphWidget
            This widget.

        Examples
        --------
        >>> widget.show(graph.search("GAATTC")[0], color="cyan")
        """
        from gen import Annotation, Position, SuperPosition  # noqa: PLC0415

        if isinstance(target, Annotation):
            self._controller.go_to_annotation_obj(target, center)
            self._controller.highlight_annotation_obj(target, color)
        elif isinstance(target, SuperPosition):
            self._controller.show_positions(target.positions, color, center)
        elif isinstance(target, Position):
            self._controller.show_positions([target], color, center)
        else:
            self._controller.go_to_locus(target, center)
            self._controller.highlight_match(target, color)
        self._controller.set_cursor_hidden(True)
        self._render()
        return self

    def next_page(self) -> Self:
        """Show the next sequence graph of a sample plotted with `Sample.plot`."""
        self._controller.next_page()
        self._load_initial_annotations()
        self._render()
        return self

    def prev_page(self) -> Self:
        """Show the previous sequence graph of a sample plotted with `Sample.plot`."""
        self._controller.prev_page()
        self._load_initial_annotations()
        self._render()
        return self

    def _render_png(
        self,
        *,
        cols: int | None = None,
        rows: int | None = None,
        scale: int | None = None,
    ) -> PngImage:
        scale = self.scale if scale is None else scale
        data = self._controller.render_png(
            self.cols if cols is None else cols,
            self.rows if rows is None else rows,
            scale,
        )
        return PngImage(data, scale)

    def save_png(
        self,
        path: str | os.PathLike,
        *,
        cols: int | None = None,
        rows: int | None = None,
        scale: int | None = None,
    ) -> None:
        """Write the current view to a PNG file.

        Needs no Jupyter packages. Each text cell becomes 10 by 22 pixels, times ``scale``, and
        blank space around the graph is trimmed to a one-cell margin.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.
        cols : int, optional
            Width to draw, in text cells, before trimming. Defaults to the widget's width; give a
            larger value to capture more of the graph.
        rows : int, optional
            Height to draw, in text cells, before trimming. Defaults to the widget's height.
        scale : int, optional
            Image pixels per screen pixel, from 1 to 8. Defaults to the ``scale`` given to
            ``plot``.

        Examples
        --------
        >>> graph.plot(detail="full").save_png("graph.png", cols=200, scale=3)
        """
        image = self._render_png(cols=cols, rows=rows, scale=scale)
        with open(path, "wb") as handle:
            handle.write(image.data)

    def refresh(self) -> Self:
        """Draw the view again, for example after the graph was edited."""
        self._render()
        return self

    def handle_click(self, col: int, row: int) -> bool:
        """Click the text cell at ``(col, row)`` and re-render. Returns True if a node was hit."""
        hit = self._controller.handle_click(col, row)
        self._render()
        return hit

    def clear_highlights(self) -> Self:
        """Remove the highlights added by `show`."""
        self._controller.clear_highlights()
        self._render()
        return self

    def hide_cursor(self) -> Self:
        """Leave the cursor out of the view, for a clean image, until `show_cursor`."""
        self._controller.set_cursor_hidden(True)
        self._render()
        return self

    def show_cursor(self) -> Self:
        """Draw the cursor again after `hide_cursor`."""
        self._controller.set_cursor_hidden(False)
        self._render()
        return self

    def show_path(self, color: str | None = None) -> Self:
        """Highlight the current path of the sequence graph.

        Parameters
        ----------
        color : str, optional
            Highlight color, as a name or a CSS hex string.

        Raises
        ------
        RuntimeError
            If the path cannot be traced through the plotted graph. A path made before later edits
            can run through sequence the default view leaves out; plot with ``show_history=True``
            to keep it.
        """
        self._controller.show_path(color)
        self._render()
        return self

    def hide_path(self) -> Self:
        """Remove the path highlight added by `show_path`."""
        self._controller.hide_path()
        self._render()
        return self

    def show_track(self, name: str) -> Self:
        """Show a group of annotations or an annotation file by name.

        Annotation files are only shown once asked for here.

        Parameters
        ----------
        name : str
            One of `tracks`, such as the name given to `Repository.import_annotations`.
        """
        self._controller.add_track_group(name)
        self._render()
        return self

    def hide_track(self, name: str) -> Self:
        """Hide a group of annotations by name.

        Parameters
        ----------
        name : str
            One of `tracks`.
        """
        self._controller.remove_track(name)
        self._render()
        return self

    @property
    def tracks(self) -> list:
        """The names of the annotation groups and files that `show_track` and `hide_track` accept."""
        return self._controller.track_names

    def hide_all_tracks(self) -> Self:
        """Hide every group of annotations, including those shown when the plot opened."""
        self._controller.clear_all_annotations()
        self._render()
        return self
