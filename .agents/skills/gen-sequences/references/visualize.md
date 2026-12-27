# Visualizing graphs: plot, navigate, show to a user

## Plotting

```text
graph.plot(rows=None, cols=None, detail=None, colors=None, show_history=False, align_path=True, *, renderer=None, go_to=None, scale=2)
sample.plot(rows=None, cols=None, colors=None, show_history=False, align_path=True, *, renderer=None, go_to=None, scale=2)
```

Use `go_to=` to move to a target before rendering. For PNG output, `scale` accepts
integers from 1 to 8. Only graph plots take `detail`.

```python
widget = graph.plot(renderer="text", rows=20, cols=100, align_path=True, show_history=False)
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

`align_path` (default `True`) lays the current path
out as one straight row with variation branching above and below; the current path is the one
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
  as the last expression in a notebook cell. It uses the plot dimensions as its render canvas,
  then trims blank space. For a sample it shows the first graph.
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
  and `save_png(path, *, cols=None, rows=None, scale=None)` to write the view to a PNG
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

Use `widget.save_png("plot.png", cols=120, rows=30)` when the user wants a file (a figure for
a document, slide or README), or when you can view or attach images. It needs no Jupyter
dependencies and trims blank space around the graph. Omitted `cols` and `rows` use the widget's
viewport size; larger values show more content without padding the image. It renders the same
view as the widget, so pass `show_history=True` to `plot()` first if the image should include
dimmed alternates and dashed edges. `save_png` returns `None`; finish navigation before calling it.
Use `graph.plot(renderer="image", rows=30, cols=120)` for an image without navigating first.
`graph.plot()`, `sample.plot()` and `gen view --png` draw at scale 2, which stays sharp on a
high-density screen or scaled down in a document.
From the shell, `gen view <graph> --sample <s> --png out.png` does the same. Keep the text frame
for answers in chat.

## Mistakes to avoid

- Asking for `renderer="widget"` outside a live Jupyter kernel; it raises an error there.
- Calling `print(widget)` before `refresh()` after graph edits and showing a stale frame.
- Describing `print(graph)` or `print(sample)` as "the plot".
- Pasting a text frame when the user asked for an image or file; use `save_png`.
