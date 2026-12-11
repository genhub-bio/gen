"""Anywidget-based Jupyter frontend for the Gen graph viewer.

Architecture
------------
- Native Rust (GraphController) owns all state, performs layout, and renders
  the viewport to a PNG plus hit regions.
- Python (GraphWidget) holds the Rust controller and syncs its PNG and cell
  geometry to the frontend.
- The frontend displays that PNG and sends mouse events back as custom messages.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import warnings
from typing import Self

import anywidget
import ipywidgets
import traitlets

from .ascii_render import frame_text

# Default viewport dimensions (terminal columns × rows).
DEFAULT_COLS = 60
DEFAULT_ROWS = 12


_ESM = pathlib.Path(__file__).parent / "static" / "jupyter_widget.js"

# Prefixed onto the text/plain fallback of a frozen widget only (not the live
# widget's __repr__): a frozen output has no kernel or JS behind it, so unlike
# an interactive display, there is nothing to inspect except this text. It
# orients a reader (human or LLM) skimming the raw notebook JSON who has never
# seen a Gen graph widget before.
_FREEZE_TEXT_HINT = (
    "# Gen graph widget, frozen to a static image for GitHub viewing.\n"
    "# The text below is an ASCII rendering of the same frame: each character is one\n"
    "# terminal cell from the Rust layout engine; UPPERCASE marks a highlighted\n"
    "# annotation region, lowercase is unhighlighted sequence/graph structure.\n"
    "# To interact with this graph instead of reading the ASCII, rerun the notebook's\n"
    "# own cell (e.g. `sg.plot()` or `sample.plot()`) in a live Jupyter kernel; the\n"
    "# returned GraphWidget supports .zoom_in()/.zoom_out(), .scroll_left()/.scroll_right()/\n"
    "# .scroll_up()/.scroll_down(), and .next_page()/.prev_page() for multi-page samples.\n"
)


class GraphWidget(anywidget.AnyWidget):
    """Jupyter widget that displays a Gen graph using the native Rust renderer.

    A widget obtained from a single ``SequenceGraph`` (via ``sg.plot()``) shows
    just that graph. A widget obtained from a ``Sample``
    (via ``sample.plot()``) pages through every sequence graph it contains,
    showing a header row with the sequence graph name plus a floating
    ``<index/count>`` pager indicator next to the zoom buttons.

    Usage
    -----
    ::

        repo   = gen.Repository()
        sg     = repo.get_sequence_graphs()[0]
        widget = sg.plot()

        # Configure before displaying: each display below clones the
        # controller's *current* state, so commands compose into whatever
        # is shown next.
        widget.scroll_left()
        widget.zoom_in()
        widget  # display in Jupyter cell

        # A cell's displayed output is an independent snapshot from this
        # point on. Calling commands on `widget` again will not change what
        # that cell already shows -- it only affects a later display of
        # `widget`, e.g. if it is shown again in a subsequent cell.

        sample = repo.import_fasta(...)
        sample_widget = sample.plot()
        sample_widget.next_page()
        sample_widget  # display in Jupyter cell
    """

    _esm = _ESM

    # ── Traitlets synced with the frontend ────────────────────────────────────

    # Keep the text fallback in Python; the Jupyter browser receives the PNG.
    frame: dict = traitlets.Dict({})

    # Native PNG bytes preserve the renderer's cell geometry and graph details.
    # Anywidget sends synced bytes as a Jupyter binary buffer, not base64 JSON.
    viewport_png: bytes = traitlets.Bytes(b"").tag(sync=True)
    # Cell size in PNG pixels: the logical cell size times ``scale``.
    cell_width: int = traitlets.Int(12).tag(sync=True)
    cell_height: int = traitlets.Int(22).tag(sync=True)
    # Image pixels per logical pixel. The frontend shows the PNG at its natural size divided
    # by this, so a scale of 2 stays the same size and is sharper on high-density screens.
    scale: int = traitlets.Int(2).tag(sync=True)
    background_color: str = traitlets.Unicode("#000000").tag(sync=True)
    hit_regions: list[dict] = traitlets.List(trait=traitlets.Dict()).tag(sync=True)

    # Viewport size in terminal cells.  The frontend can resize these.
    cols: int = traitlets.Int(DEFAULT_COLS).tag(sync=True)
    rows: int = traitlets.Int(DEFAULT_ROWS).tag(sync=True)
    auto_size: bool = traitlets.Bool(True).tag(sync=True)

    # Number of pages available. The frontend only shows pager arrows when
    # this is greater than 1 (plain GraphWidgets have exactly one page).
    page_count: int = traitlets.Int(1).tag(sync=True)

    # Index of the currently active page, for the frontend's <index/count>
    # pager indicator.
    page_index: int = traitlets.Int(0).tag(sync=True)

    def __init__(self, controller, *, colors=None, sequence_graphs=(), **kwargs):
        """
        Parameters
        ----------
        controller:
            A ``gen.PyGraphController`` instance.  Normally obtained via
            ``sg.plot()``, ``sg.plot()``, or ``sample.plot()``.
        colors : callable | dict | list, optional
            Controls annotation colours loaded from the repository.

            - **callable** ``(ann: Annotation) -> str | None`` — called once per
              annotation; return a CSS hex colour to paint it, or ``None`` to hide it.
            - **dict** ``{name: color}`` — maps ``ann.name`` to a colour; annotations
              absent from the dict are hidden.
            - **list** ``[color, ...]`` — assigns colours from the list cyclically.

            When omitted the theme accent palette is used automatically.
        """
        kwargs.setdefault("page_count", controller.page_count)
        kwargs.setdefault("auto_size", "cols" not in kwargs and "rows" not in kwargs)
        super().__init__(**kwargs)
        self._controller = controller
        self._sequence_graphs = sequence_graphs
        self._colors = colors
        self._frozen = False
        self._display_handle = None
        self._resizing = False

        # Re-render when the viewport size changes.
        self.observe(self._on_resize, names=["cols", "rows", "scale"])

        # Handle custom messages from the frontend (keyboard / mouse).
        self.on_msg(self._on_frontend_msg)

        # Load annotation groups (skipped if controller is a clone with groups already loaded).
        self._load_initial_annotations()

        # Initial render.
        self._render()

    # ── Display ───────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        """Render the current frame as plain ASCII/Unicode text.

        This is what shows up as the `text/plain` fallback wherever the
        widget JS can't run (nbconvert text/markdown export, `print()`, a
        plain terminal). The frame is already a full character grid computed
        server-side by the Rust renderer, so no separate rendering path is
        needed.
        """
        return frame_text(self.frame, self.page_count, self.page_index)

    def _ipython_display_(self, **kwargs):
        """Clone the controller and display an independent widget in this cell.

        Each cell gets its own copy of the graph and computed layouts so that
        programmatic changes to the original widget (in another cell) do not
        affect previously displayed outputs.  Mouse interaction and canvas
        buttons work on the per-cell clone.
        """
        from IPython.display import display

        cloned_ctrl = self._controller.clone_controller()
        snapshot = type(self)(
            cloned_ctrl,
            cols=self.cols,
            rows=self.rows,
            auto_size=self.auto_size,
            colors=self._colors,
            sequence_graphs=self._sequence_graphs,
        )
        data = {
            "text/plain": repr(snapshot),
            "application/vnd.jupyter.widget-view+json": {
                "version_major": 2,
                "version_minor": 0,
                "model_id": snapshot._model_id,
            },
        }
        snapshot._display_handle = display(data, raw=True, display_id=True)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_initial_annotations(self) -> None:
        """Load annotation groups from the repository, applying the colors mapping.

        Skips if the controller already has groups loaded (e.g. it is a clone).
        """
        if self._controller.annotations_loaded:
            return

        if self._colors is None:
            self._controller.trigger_auto_load()
            return

        color_fn = self._build_color_fn(self._colors)
        annotations = self._sequence_graphs[self._controller.page_index].annotations
        color_map = {str(ann.id): color_fn(ann) for ann in annotations}
        self._controller.load_annotation_groups_with_colors(color_map)

    @staticmethod
    def _build_color_fn(colors):
        """Return a callable ``(Annotation) -> str | None`` from any supported colors value."""
        if callable(colors):
            return colors
        if isinstance(colors, dict):
            return lambda ann: colors.get(ann.name)
        if isinstance(colors, list):
            palette = list(colors)
            n = len(palette)
            if n == 0:
                raise ValueError("colors list must not be empty")
            assigned: dict = {}
            counter = [0]

            def _cyclic(ann):
                if ann.id not in assigned:
                    assigned[ann.id] = palette[counter[0] % n]
                    counter[0] += 1
                return assigned[ann.id]

            return _cyclic
        raise TypeError(
            f"colors must be a callable, dict, or list; got {type(colors).__name__}"
        )

    def _render(self) -> None:
        """Ask Rust for the browser frame and its pixel-aligned PNG fallback."""
        frame_json = self._controller.render_frame(self.cols, self.rows)
        self.frame = json.loads(frame_json)
        logical_width, logical_height = self._controller.png_cell_size()
        self.cell_width = logical_width * self.scale
        self.cell_height = logical_height * self.scale
        self.background_color = self._controller.png_background_color()
        self.viewport_png = self._controller.render_png_viewport(
            self.cols, self.rows, self.scale
        )
        self.hit_regions = json.loads(
            self._controller.render_hit_regions(self.cols, self.rows)
        )
        self.page_index = self._controller.page_index

    def save_png(
        self,
        path: str | os.PathLike,
        *,
        cols: int | None = None,
        rows: int | None = None,
        scale: int | None = None,
    ) -> None:
        """Write the current view of the graph to a PNG file.

        Needs no Jupyter dependencies. Each terminal cell becomes 10x22 pixels times
        ``scale``, and blank rows and columns around the graph are trimmed, leaving a
        one-cell margin.

        Parameters
        ----------
        path:
            Destination file.
        cols, rows:
            Size of the render canvas in terminal cells before trimming. Each omitted
            dimension uses the widget's current viewport size. Specify larger values
            to capture more of the graph; blank space is trimmed afterward.
        scale:
            Image pixels per logical pixel, from 1 to 8. A scale of 2 writes the same
            picture twice as wide and tall. The PNG is labeled 96 dpi times the scale:
            1 is 96 dpi, 2 is 192 dpi, 3 is 288 dpi (close to a 300 dpi print) and 4 is
            384 dpi. Defaults to the widget's scale.
        """
        data = self._controller.render_png(
            self.cols if cols is None else cols,
            self.rows if rows is None else rows,
            self.scale if scale is None else scale,
        )
        with open(path, "wb") as handle:
            handle.write(data)

    def _on_resize(self, change) -> None:
        # change is required by the traitlets observe protocol but we only need
        # to re-render; the new cols/rows values are read directly from self.
        if not self._resizing:
            self._render()

    def _freeze(self) -> None:
        """Ask the frontend to replace the live image with a static PNG.

        Only meaningful on the actual displayed clone (``_display_handle is
        not None``): unlike the zoom/pan/page commands, which mutate the
        controller state a future display will clone, freezing has nothing
        to compose into for an object that hasn't been displayed yet — the
        object a user's own variable holds is never that clone (see
        ``_ipython_display_``), so this is kept internal and reached only
        through ``freeze_all_widgets()``, which already holds the actual
        displayed instances. Once the frontend confirms, the canvas is
        retained as a plain ``<img>`` and the widget is closed, since a
        frozen widget can no longer be interacted with anyway.
        """
        if self._frozen:
            return
        self.send({"type": "freeze"})

    def _on_frontend_msg(self, widget, msg: dict, buffers) -> None:
        """Dispatch a message from the frontend to the Rust controller."""
        # widget and buffers are required by the anywidget on_msg protocol;
        # all the information we need is in msg.
        msg_type = msg.get("type")

        if msg_type == "resize" and self.auto_size and not self._frozen:
            cols = int(msg.get("cols", 0))
            rows = int(msg.get("rows", 0))
            if cols > 0 and rows > 0 and (cols, rows) != (self.cols, self.rows):
                self._resizing = True
                try:
                    self.cols = cols
                    self.rows = rows
                finally:
                    self._resizing = False
                self._render()
            return

        if msg_type == "freeze":
            png = self.viewport_png
            data_url = self._png_data_url(png)
            ascii_repr = repr(self)
            self._frozen = True
            if self._display_handle is not None and data_url:
                # The frozen image keeps its logical width, however many pixels draw it,
                # and shrinks with its aspect ratio in a narrower output cell.
                width = self.cell_width * self.cols // self.scale
                self._display_handle.update(
                    {
                        "text/html": (
                            f'<img src="{data_url}" '
                            f'style="display:block;font-family:monospace;'
                            f'width:{width}px;max-width:100%;height:auto" />'
                        ),
                        "text/plain": _FREEZE_TEXT_HINT + ascii_repr,
                    },
                    raw=True,
                )
            # A frozen widget is inert (every mutating method below early-returns
            # on self._frozen), so nothing is lost by releasing the controller
            # and comm now instead of waiting for the kernel to shut down.
            self.close()
            return

        if msg_type == "mouse_click":
            self.handle_click(int(msg.get("col", 0)), int(msg.get("row", 0)))
            return

        if msg_type == "zoom":
            if msg.get("direction") == "in":
                self.zoom_in()
            else:
                self.zoom_out()
            return

        if msg_type == "pan":
            # Always acknowledge, even on failure, so the frontend ends its pan
            # preview instead of waiting forever on a render that raised.
            try:
                self._move_by(int(msg.get("dx", 0)), int(msg.get("dy", 0)))
            finally:
                self.send({"type": "pan_done"})
            return

        if msg_type == "page":
            if msg.get("direction") == "next":
                self.next_page()
            else:
                self.prev_page()
            return

    @staticmethod
    def _png_data_url(png: bytes) -> str:
        """Encode an existing Rust viewport PNG for static notebook output."""
        if not png:
            return ""
        return "data:image/png;base64," + base64.b64encode(png).decode("ascii")

    # ── Public command API ────────────────────────────────────────────────────

    def handle_click(self, col: int, row: int) -> bool:
        """Send a mouse click to the controller and re-render. Returns True if a node was hit."""
        if self._frozen:
            return False
        hit = self._controller.handle_click(col, row)
        self._render()
        return hit

    def zoom_in(self) -> Self:
        """Step one zoom level in."""
        if self._frozen:
            return self
        self._controller.zoom_in()
        self._render()
        return self

    def zoom_out(self) -> Self:
        """Step one zoom level out."""
        if self._frozen:
            return self
        self._controller.zoom_out()
        self._render()
        return self

    def show_labels(self) -> Self:
        """Show annotation names in the normal-zoom view.

        Plots open with names hidden, so annotations draw as bars and long names don't
        stretch the nodes. Zooming in once also shows them, and the view with the full
        sequence always names every annotation."""
        if self._frozen:
            return self
        self._controller.set_labels_shown(True)
        self._render()
        return self

    def hide_labels(self) -> Self:
        """Hide annotation names in the normal-zoom view, leaving only the bars."""
        if self._frozen:
            return self
        self._controller.set_labels_shown(False)
        self._render()
        return self

    def _move_by(self, dx: int, dy: int) -> Self:
        """Move the viewport like a mouse drag of (dx, dy) terminal cells.

        ``dx``/``dy`` follow drag semantics, not camera-direction semantics:
        the Rust controller negates dx internally (dragging right pulls
        upstream/earlier content into view, like dragging a map), so a
        *negative* dx here is what moves the camera rightward/downstream.
        """
        if self._frozen:
            return self
        self._controller.move_by(dx, dy)
        self._render()
        return self

    def scroll_right(self) -> Self:
        """Scroll the view right by one page, to show further-downstream sequence."""
        self._move_by(
            -self.cols, 0
        )  # negative dx -> camera moves downstream (see _move_by)
        return self

    def scroll_left(self) -> Self:
        """Scroll the view left by one page, back toward earlier/upstream sequence."""
        self._move_by(
            self.cols, 0
        )  # positive dx -> camera moves upstream (see _move_by)
        return self

    def scroll_down(self) -> Self:
        """Scroll the view down by one page, to show content below the current view."""
        self._move_by(0, -self.rows)
        return self

    def scroll_up(self) -> Self:
        """Scroll the view up by one page, to show content above the current view."""
        self._move_by(0, self.rows)
        return self

    def next_page(self) -> Self:
        """Advance to the next sequence graph (only meaningful for a ``Sample``-backed widget)."""
        if self._frozen:
            return self
        self._controller.next_page()
        self._load_initial_annotations()
        self._render()
        return self

    def prev_page(self) -> Self:
        """Go back to the previous sequence graph (only meaningful for a ``Sample``-backed widget)."""
        if self._frozen:
            return self
        self._controller.prev_page()
        self._load_initial_annotations()
        self._render()
        return self

    def go_to(self, target, *, center: bool = True) -> Self:
        """Instantly move the camera to a graph position, locus, or annotation.

        The cursor is drawn on the target; call :meth:`hide_cursor` to leave it out of
        saved images.

        Parameters
        ----------
        target:
            A ``Position`` (from ``locus.start()`` / ``locus.end()``), a
            ``SuperPosition`` (centers on its first position), a ``Locus``
            (from ``repo.search()``), or an ``Annotation`` object (e.g. from
            ``sequence_graph.annotations``).
        center:
            When ``True`` (the default), center the target in the viewport, taking
            the middle of a ``Locus`` or ``Annotation``. When ``False``, place its
            start against the left edge.

        Example
        -------
        ::

            matches = repo.search(bg, "ACGT...")
            widget.go_to(matches[0].start())
            widget.go_to(matches[0])
            widget.go_to(matches[0], center=False)

            records = sequence_graph.annotations
            widget.go_to(records[0])
        """
        if self._frozen:
            return self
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
        """Navigate to and highlight a graph locus or annotation in one call.

        Parameters
        ----------
        target:
            A ``Locus`` returned by ``repo.search()``, an ``Annotation``
            object (e.g. from ``sequence_graph.annotations``), or a
            ``Position``/``SuperPosition`` (highlights each named base and
            navigates to the leftmost position).
        color:
            Optional highlight colour.  Accepts named colours
            (``"yellow"``, ``"cyan"``, ``"red"``, …) or a CSS hex string
            (``"#ff8800"``).  When omitted the theme's highlight accent
            is used, the same colour on every call.
        center:
            When ``True`` (the default), center the target in the viewport, taking
            the middle of a ``Locus`` or ``Annotation``. When ``False``, place its
            start against the left edge.

        Example
        -------
        ::

            matches = repo.search(bg, "ACGT...")
            widget.show(matches[0])

            records = sequence_graph.annotations
            widget.show(records[0])

            widget.show(matches[0].start())
        """
        if self._frozen:
            return self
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

    def clear_highlights(self) -> Self:
        """Remove the ephemeral highlights added via :meth:`show`.

        Persistent tracks (from :meth:`show_track`) and
        the path highlight from :meth:`show_path` are left untouched.
        """
        if self._frozen:
            return self
        self._controller.clear_highlights()
        self._render()
        return self

    def hide_cursor(self) -> Self:
        """Keep the cursor out of the view, for a clean image, until :meth:`show_cursor`.

        ``show`` hides the cursor automatically; ``go_to`` leaves it on its target.
        """
        if self._frozen:
            return self
        self._controller.set_cursor_hidden(True)
        self._render()
        return self

    def show_cursor(self) -> Self:
        """Draw the cursor again after :meth:`hide_cursor`."""
        if self._frozen:
            return self
        self._controller.set_cursor_hidden(False)
        self._render()
        return self

    def show_path(self, color: str | None = None) -> Self:
        """Highlight the most recent path for this block group.

        Parameters
        ----------
        color:
            Optional colour for the highlight.  Accepts named colours
            (``"yellow"``, ``"cyan"``, ``"red"``, …) or a CSS hex string
            (``"#ff4444"``).  When omitted the next unused theme accent
            colour is chosen automatically.

        Raises
        ------
        RuntimeError
            If the path cannot be traced through the plotted graph.  A path
            copied before later edits runs through nodes that the default
            view prunes; plot with ``show_history=True`` to keep them.
        """
        self._controller.show_path(color)
        self._render()
        return self

    def hide_path(self) -> Self:
        """Remove path highlighting applied by :meth:`show_path`."""
        self._controller.hide_path()
        self._render()
        return self

    def refresh(self) -> Self:
        """Force a re-render from the current controller state."""
        if self._frozen:
            return self
        self._render()
        return self

    # ── Track API ─────────────────────────────────────────────────────────

    def show_track(self, name: str) -> Self:
        """Load and display an annotation group or annotation file by name.

        Annotation groups stored in the database are shown when a graph is plotted.
        Annotation files are not, because a file does not record which sample it was
        written against; this switches one on. See :attr:`tracks` for the names.
        """
        if self._frozen:
            return self
        self._controller.add_track_group(name)
        self._render()
        return self

    def hide_track(self, name: str) -> Self:
        """Remove a displayed annotation track."""
        if self._frozen:
            return self
        self._controller.remove_track(name)
        self._render()
        return self

    @property
    def tracks(self) -> list:
        """Every annotation group and annotation file name this widget can show.

        This is the full menu of names that can be passed to
        :meth:`show_track` — the graph's own group, any inherited from ancestor
        samples, and the repository's annotation files — independent of which
        tracks are currently displayed.
        """
        return self._controller.track_names

    def hide_all_tracks(self) -> Self:
        """Suppress every displayed track.

        This also suppresses annotations that auto-load from the database
        on first plot, giving a blank canvas to build tracks up from.
        """
        if self._frozen:
            return self
        self._controller.clear_all_annotations()
        self._render()
        return self


async def freeze_all_widgets(timeout: float = 10.0, quiet: float = 1.0) -> None:
    """Freeze every constructed, not-yet-frozen ``GraphWidget`` that has a live view.

    ``ipywidgets`` already keeps a strong reference to every widget it has
    ever constructed (``Widget.widgets``), including any per-cell clones
    ``_ipython_display_`` creates for classic Jupyter — so no separate
    bookkeeping is needed to find them. Not every host renders through that
    clone-and-display path, though: marimo, for example, dispatches on
    ``isinstance(obj, anywidget.AnyWidget)`` directly rather than calling
    ``_ipython_display_``, so under marimo the object a user's own variable
    holds *is* the one with a live view, and no clone ever exists. This
    freezes every widget with an open comm rather than trying to detect
    "was actually displayed" per host.

    That means some widgets in the set (a Jupyter clone's own now-orphaned
    original, something constructed but never shown at all) may never
    confirm ``_frozen``, since they have no browser view to respond from.
    Rather than wait the full ``timeout`` for those every time, this stops
    ``quiet`` seconds after the last widget confirms — so a mixed batch
    still returns quickly once the real work is done, and only pays the
    full ``timeout`` when nothing responds at all (e.g. a headless kernel
    with no real browser view).

    Safe to call more than once, or repeatedly as new widgets get displayed
    across a session — each call only acts on the widgets not already frozen.

    Must be awaited from a cell (``await gen.freeze_all_widgets()``); a
    synchronous wrapper cannot work here because it would block the same
    event loop the frontend's response needs to be delivered on.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        widgets = [
            widget
            for widget in ipywidgets.Widget.widgets.values()
            if isinstance(widget, GraphWidget)
            and widget.comm is not None
            and not widget._frozen
        ]
    for widget in widgets:
        widget._freeze()

    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    last_progress = loop.time()
    remaining = [widget for widget in widgets if not widget._frozen]
    while remaining:
        now = loop.time()
        if now > deadline or now - last_progress > quiet:
            break
        await asyncio.sleep(0.05)
        still_remaining = [widget for widget in remaining if not widget._frozen]
        if len(still_remaining) < len(remaining):
            last_progress = loop.time()
        remaining = still_remaining
