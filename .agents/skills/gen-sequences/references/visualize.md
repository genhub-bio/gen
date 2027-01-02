# Visualizing graphs: plot, navigate, show to a user

## Plotting

```text
graph.plot(rows=None, cols=None, detail=None, colors=None, show_history=False, align_path=True, *, renderer=None, go_to=None, font_size=13)
sample.plot(rows=None, cols=None, colors=None, show_history=False, align_path=True, *, renderer=None, go_to=None, font_size=13)
```

Use `go_to=` to move to a target before rendering. Only graph plots take `detail`.

```python
graph.plot()                                  # widget in a notebook cell: no rows or cols
graph.plot(renderer="image").save_png("plot.png")
widget = graph.plot(renderer="text", rows=20, cols=100)   # characters
widget.show(locus, color="cyan")    # each returns the widget
widget.go_to(locus.start)
widget.refresh()
pages = sample.plot(renderer="text")
pages.next_page().prev_page()
widget.zoom_in().zoom_out()
widget.hide_labels().show_labels()   # annotation names at normal zoom
widget.scroll_left().scroll_right().scroll_up().scroll_down()
print(widget)   # text rendering
```

Do not pass `rows` or `cols` for the notebook widget. It fills the width of the cell, with its
controls in view. Use these instead:

- To show more of the graph, use `graph.plot(detail="compact")` or `"minimal"`; `sample.plot()` has
  no `detail`, so call `.zoom_out()` on its widget instead. After that, use a smaller `font_size` (8
  to 24 pixels, default 13).
- To show a particular place, use `go_to=target`.

`rows` and `cols` are for text, where they are its size in characters (default 24 by 60), and for
images, where they are the canvas before blank space is cropped (default 400 by 400). Raise `cols`
for an image only when a large graph is cut off at the right. `font_size` has no effect on either.

`align_path` (default `True`) lays the current path
out as one straight row with variants above it and loopback edges below it. The current path is the one
the viewer follows and need not be the reference. `align_path=False` restores the centered
layout. `show_history` (default `False`) adds retired/pruned alternates dimmed and dashed edges;
without it they are not drawn. It is not an operation diff. `detail` accepts `"full"` (complete sequence in each node), `"normal"` (truncated, with
annotation names; the default), `"compact"` (truncated, with
ellipses and no annotation names) and `"minimal"` (filled circles). Printing a graph or sample
alone shows a summary. Use `.plot(renderer="text")` to get the picture.

## Choosing a renderer

Both plot methods take `renderer`. Without it you get the widget in a live Jupyter kernel and text
elsewhere. Name one when it matters:

- `renderer="text"` returns a `TextGraphWidget` to print. Use it to read a graph yourself.
- `renderer="image"` returns an in-memory `PngImage`; `save_png(path)` writes it, and it displays
  as the last expression in a notebook cell. For a sample it shows the first graph.
- `renderer="widget"` returns the interactive `GraphWidget`. It needs a live
  Jupyter kernel and the `jupyter` extra, and raises an error elsewhere. Use it in notebook cells
  written for a person. Its text output does not contain the graph, so to inspect a graph while
  working in a notebook, plot it with `renderer="text"` and leave that call out of the final notebook.

Both widgets support the graph controls below. Navigation methods return the
widget, so calls can chain, as in `print(widget.show(locus).zoom_in().scroll_right())`.
Inspect the returned object with `help(type(widget))`. The widget classes are outside
the top-level `gen` namespace.

## Navigating

- `show(target, color=None, *, center=True)` navigates and highlights loci, annotations,
  positions and superpositions.
- `go_to(target, *, center=True)` moves the cursor. For a superposition it uses the
  first member, while `show` highlights all selected bases. Use `hide_cursor()` and
  `show_cursor()` to control the cursor.
- Both center the target, taking the middle of a locus or annotation. `center=False` places
  its start against the left edge.
- `refresh()` redraws after graph edits.
- Paging (`next_page`/`prev_page`) switches graphs in a sample; scrolling
  (`scroll_*`) moves within a graph. Do not confuse them.
- `zoom_in()`/`zoom_out()` step the detail level: minimal, normal with annotation names
  hidden, normal with names shown, full sequence.
- By default plots open at normal zoom with annotation names shown. Call `hide_labels()` or zoom out once
  to draw annotations as bars only, which keeps long names from stretching the nodes and gives
  a good overview (`show_labels()` brings the names back). The full-sequence view always names
  every annotation. `show(locus_or_annotation)` highlights the cells of that annotation even
  while names are hidden, so you can find a feature by its highlight.
- Also on both widgets: `clear_highlights()`, `show_path(color=None)`, `hide_path()`,
  `show_track(name)`, `hide_track(name)`, `.tracks`, `hide_all_tracks()`,
  and `save_png(path, *, cols=None, rows=None)` to write the view to a PNG
  (no Jupyter needed; `gen view <graph> --sample <s> --png out.png` does the same from the CLI).
  `handle_click(col, row)` returns a boolean indicating whether a node was hit.
  Persist annotations through the graph API
  (`graph.add_annotation`, see `design.md`); highlights are ephemeral.

## Showing a plot to a user

When asked to show, plot, or compare graphs outside a live
Jupyter kernel, plot with `renderer="text"`, `print(widget)` and paste the output in a fenced code
block. The graph is a population or library of sequences read left to right: nodes are sequence
fragments and solid edges are the ways they can be joined into paths. Print one widget per graph
when comparing, and label each block with the sample or graph name. Add one or two sentences of
your own interpreting what the graph shows.

### As an image

Use `graph.plot(renderer="image").save_png("plot.png")` when the user wants a file (a figure for
a document, slide or README), or when you can view or attach images. It takes the same options as
any plot, such as `detail`, `go_to` and `show_history=True` for dimmed alternates and dashed edges.
It needs no Jupyter packages, crops blank space and is sharp on high-density screens.
From the shell, `gen view <graph> --sample <s> --png out.png` does the same. To keep highlights from
`show()`, finish navigating and call `widget.save_png("view.png")`, which writes just the current view
and returns `None`. Keep the text frame for answers in chat.

## Mistakes to avoid

- Asking for `renderer="widget"` outside a live Jupyter kernel; it raises an error there.
- Calling `print(widget)` before `refresh()` after graph edits and showing a stale frame.
- Describing `print(graph)` or `print(sample)` as "the plot".
- Pasting a text frame when the user asked for an image or file; use `save_png`.
- Passing `rows` or `cols` to fit more of the graph in the widget. It already fills the cell; change
  `detail` (`zoom_out()` for a sample), `font_size` or `go_to`.
