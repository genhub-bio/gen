"""Dependency-free text drawing of a graph, behind ``plot(renderer="text")``."""

from __future__ import annotations

import json
import os
from typing import Self

from .ascii_render import frame_text
from .png_image import PngImage


class TextGraphWidget:
    """A drawing of a sequence graph as text, returned by ``plot(renderer="text")``.

    Print the widget or end a notebook cell with it to see the current view.
    Navigation methods return the widget so you can chain them. Use `save_png`
    last to write the view to disk. The interactive Jupyter widget supports
    the same controls.

    Examples
    --------
    >>> widget = graph.plot(renderer="text")
    >>> print(widget.go_to(graph[0], center=False).zoom_in())
    """

    def __init__(
        self, controller, *, colors=None, sequence_graphs=(), draw=True, **kwargs
    ):
        self._controller = controller
        self._sequence_graphs = sequence_graphs
        self._colors = colors
        self.cols = kwargs.get("cols", 60)
        self.rows = kwargs.get("rows", 24)
        self.page_count = controller.page_count
        self.page_index = 0
        self.frame = {}
        self._load_initial_annotations()
        if draw:
            self._render()

    def __repr__(self) -> str:
        """Return the current native render frame as readable plain text."""
        return frame_text(self.frame, self.page_count, self.page_index)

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

        Normal zoom shows names by default. Compact zoom hides them to save
        space. The full sequence view always shows them.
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

        The cursor moves to the target. Use `hide_cursor` to leave it out of
        saved images or `show_cursor` to restore it after highlighting.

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
        >>> widget.go_to(hits[0].start, center=False)
        >>> widget.go_to(graph.annotations[0])
        """
        self._move_to(target, center)
        self._render()
        return self

    def _move_to(self, target, center: bool) -> None:
        """Move the view without drawing it."""
        from gen import Annotation, Locus, SuperPosition  # noqa: PLC0415

        if isinstance(target, Annotation):
            self._controller.go_to_annotation_obj(target, center)
        elif isinstance(target, Locus):
            self._controller.go_to_locus(target, center)
        elif isinstance(target, SuperPosition):
            self._controller.go_to_pos(target.positions[0], center)
        else:
            self._controller.go_to_pos(target, center)

    def show(self, target, color: str | None = None, *, center: bool = True) -> Self:
        """Move the view to a target and highlight it.

        This hides the cursor and adds a temporary highlight. Use
        `clear_highlights` to remove it and `show_cursor` to restore the
        cursor. To store a feature, use `SequenceGraph.add_annotation`.

        Parameters
        ----------
        target : Position or SuperPosition or Locus or Annotation
            Highlight a base, a stretch of sequence or an annotation. For a
            `SuperPosition`, highlight all selected bases and move to the
            leftmost one. `go_to` moves to the first member instead.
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
        self, *, cols: int | None = None, rows: int | None = None
    ) -> PngImage:
        data = self._controller.render_png(
            self.cols if cols is None else cols,
            self.rows if rows is None else rows,
        )
        return PngImage(data, self._controller.png_scale())

    def save_png(
        self,
        path: str | os.PathLike,
        *,
        cols: int | None = None,
        rows: int | None = None,
    ) -> None:
        """Write the current view to a PNG file.

        This saves the current page with its zoom, highlights and visible tracks.
        Blank margins are trimmed to one cell. To capture more of the graph,
        use ``plot(renderer="image")`` with a larger canvas. This method returns
        ``None`` and needs no Jupyter packages.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write.
        cols : int, optional
            Width to draw, in text cells, before cropping. Defaults to the widget's width.
        rows : int, optional
            Height to draw, in text cells, before cropping. Defaults to the widget's height.

        Examples
        --------
        >>> graph.plot().show(graph.search("GAATTC")[0]).save_png("ecori.png")
        """
        with open(path, "wb") as handle:
            handle.write(self._render_png(cols=cols, rows=rows).data)

    def refresh(self) -> Self:
        """Redraw the loaded view with its current settings.

        After editing a sequence, call `SequenceGraph.plot` or `Sample.plot`
        again to load the changed graph.
        """
        self._render()
        return self

    def handle_click(self, col: int, row: int) -> bool:
        """Click the text cell at ``(col, row)`` and re-render. Returns True if a node was hit."""
        hit = self._controller.handle_click(col, row)
        self._render()
        return hit

    def clear_highlights(self) -> Self:
        """Remove highlights added by `show`, keeping tracks and the path highlight."""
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
        """Show a group of annotations by name.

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
        """The names of the annotation groups that `show_track` and `hide_track` accept."""
        return self._controller.track_names

    def hide_all_tracks(self) -> Self:
        """Hide every group of annotations, including those shown when the plot opened."""
        self._controller.clear_all_annotations()
        self._render()
        return self


def draw_image(controller, *, go_to=None, **options) -> PngImage:
    """Draw a graph as an image, for ``plot(renderer="image")``, without also drawing it as text."""
    widget = TextGraphWidget(controller, draw=False, **options)
    if go_to is not None:
        # Navigation works from a drawn layout, so there has to be one first.
        widget._render()
        widget._move_to(go_to, center=True)
    return widget._render_png()
