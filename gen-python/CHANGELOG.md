# Python API changelog

Changes since the latest release, `v0.3.1`.

## Breaking changes

### Removed or renamed classes

- `NodeSlice` and `SequencePart` are removed. Use `Sequence` (a named piece of sequence) for library parts and `Locus` for graph spans.
- `Position` and `SuperPosition` replace the old graph position types. `GraphController.go_to_pos` now takes a `Position`.
- `Locus.slices` is gone. A `Locus` is now a linear span with `sequence`, `strand`, `start`, `end`, `len()` and slicing.
- `HashId` can no longer be built directly with `HashId(...)`.

### Repository

- `get_samples()` is now the `samples` property.
- `get_remotes()` is now the `remotes` property.
- Removed: `get_node_sequence`, `get_sequence_graph_by_id`, `get_sequence_graphs_by_collection`, `make_stitch`, `update_with_sequence`, `Repository.plot`.
  - Use `get_sequence_graph(id)` and `get_sequence_graphs(name=, sample=, collection=)` for lookups.
  - Read node text from the new `GraphNode.sequence` or `Node.sequence`.
  - `make_stitch` (which took sample and region strings) has no direct replacement; use `stitch` with `SequenceGraph` or `Locus` parts.
  - `update_with_sequence` is replaced by `Sample.copy(new_name)` followed by `SequenceGraph.replace(region, sequence)` on the copy. These are two operations rather than one. `no_reference_path_update=True` corresponds roughly to `stack=True`.
- `derive_chunks`, `derive_subgraph`, `export_fasta`, `export_genbank` and `export_gfa` are no longer public on `Repository`. Call `chunks`, `subgraph` and the `export_*` methods on `SequenceGraph`.
- `bgs=` is renamed to `sgs=` in `search` and `clear_index`. `build_index` drops its `bgs` argument.
- `stitch` is rewritten. It takes a list of `SequenceGraph | Locus` parts and returns the new `SequenceGraph`.
- `import_library` and `update_with_library` take `Sequence` parts instead of `SequencePart`.
- Methods that took a branch, remote, operation or sample now accept either a string or the object. This covers `checkout`, `merge`, `apply`, `reset`, `push`, `pull`, `fetch`, `remove_remote`, `set_default_remote` and `get_assets`.
- `update_with_vcf(reference=)` accepts a string, a list of strings or `None`.

### SequenceGraph

- Removed: `get_node_sequence`, `list_annotations`. Read node text from `GraphNode.sequence`. Use the `annotations` property for annotations.
- `chunks(new_sample, breakpoints=None, chunk_size=None)` becomes `chunks(breakpoints, *, new_sample=None, new_name=None)`. Pass integer offsets, positions or loci that define overlaps. Use `range()` for regular cuts and supply `new_sample`, `new_name` or both.
- `subgraph` takes `Position | int` for its bounds.
- `translate_annotation(region=)` accepts a string, an `Annotation` or `None`.

### Annotation, GraphLocus and GraphController

- `Annotation.group` and `Annotation.segments` are removed. Use `Annotation.locus`.
- On the graph controller, these are removed: `add_annotation`, `add_track_annotations`, `add_track_file`, `clear_path`, `get_annotation_names`, `get_track_names`, `list_annotations`, `remove_annotation`.
  - `hide_path` replaces `clear_path`.
  - The `track_names` and `annotations` properties replace the getters.

### Widgets

- `SequenceGraph.plot()` and `Sample.plot()` accept `go_to=target` for initial navigation in interactive, text, and static presentations.
- Native PNG exports share the CLI Bézier renderer, use 10 × 22 pixel cells at scale 1, and retain streaming pixel bands. Cycle arrows follow curved edges.

- `save_png(path)` now returns `None`, and omitted `cols` and `rows` use the widget's viewport size instead of a 600 by 300 cell canvas.
- `GraphWidget` and `TextGraphWidget` are no longer exported from `gen`. Widgets are only returned by `plot()`.
- `dir(gen)` lists only the public names.
- Every navigation method returns the widget so calls can be chained: `zoom_in`, `zoom_out`, `scroll_*`, `next_page`, `prev_page`, `go_to`, `show`, `show_path`, `refresh` and the clear/hide methods. They previously returned `None`.
- `go_to` and `show` leave the cursor on their target, drawn as an accent-colored cell with an arrow above it. `hide_cursor()` and `show_cursor()` turn it off and on, e.g. before `save_png`.
- `show` highlights in one theme accent color instead of rotating colors between calls. Zooming keeps the cursor and camera on the same sequence offset.
- `go_to` and `show` now default to `center=True`, centering their target. A locus or annotation is centered on its middle; `center=False` places its start against the left edge, the previous default.
- Plots open at normal zoom with annotation names shown. `show_labels()` and `hide_labels()` toggle them and return the widget. Zoom now steps through minimal, normal without names, normal with names, then full sequence, which always names every annotation.
- Annotation track methods are renamed:
  - `add_annotation_track` is replaced by `show_track(name)`.
  - `remove_annotation_track` is replaced by `hide_track(name)`.
  - `clear_all_annotations` is replaced by `hide_all_tracks()`.
  - `annotation_tracks` is replaced by `tracks`.
  - `clear_path` is replaced by `hide_path`.
  - `highlight_match` is removed.
  - The widget `add_annotation`, `annotations`, `list_annotations` and `remove_annotation` methods are removed.
- `TextGraphWidget` has the full `GraphWidget` API. Its orientation header is shorter.

## New features

### Editing

- `SequenceGraph.insert(sequence, *, before=, after=, message=, stack=)` inserts sequence next to a `Position` or `SuperPosition`. It returns the `Locus` of the new sequence.
- `SequenceGraph.replace(target, sequence, message=, stack=)` replaces a region, `Locus` or `Annotation` and returns the `Locus` of the replacement.
- `SequenceGraph.delete(target, message=, stack=)` deletes the sequence under a region, `Locus` or `Annotation`.
- `stack=True` on any of the three adds the edit as a sibling option and leaves the current path unchanged.
- Each edit is recorded as its own operation, with an optional commit message.
- `SequenceGraph.splice(insert, *, before=, after=, stack=, update_path=)` inserts all routes of another graph at one position or replaces the routes between two positions.
- `Sample.copy(new_name, message=)` copies a sample into a new one so it can be edited in place. It is recorded as one operation.
- `Sample` is a live view. `sequence_graphs` is a property and the sample supports `len()`, indexing and iteration (`SampleIterator`).
- `Repository.sample(name, collection=)` returns a sample handle even before any graphs exist. `get_sample` still requires existing graphs.

### Positions and loci

- `Position` has `node`, `offset`, `strand` and `graph`, plus `on(graph)`, `+`, `-`, `|`, equality and hashing.
- `SuperPosition` is built with `SuperPosition(*positions)` or `a | b`. It has `positions`, `graph`, `on()`, `+`, `-`, `|` and `len()`.
- `SequenceGraph.locus(start, end)` and `SequenceGraph.region("chr1:100-200")` return a `Locus`.
- `Locus` has `sequence`, `strand`, `start`, `end`, `slice`, `reverse_complement`, `len()`, indexing and equality. `Locus.sequence` is new; `strand` stays a property.
- `Sequence(sequence, name=)` is a new public class with `str`, `len`, hash, comparison, `in` and slicing. It accepts the same inputs as `import_sequence`.

### Imports and annotations

- `Repository.import_sequence` and `import_reference_sequence` add an in-memory string, Biopython `Seq` or `SeqRecord` as a sequence graph. A `SeqRecord` supplies its own name.
- `exist_ok=True` on `import_sequence`, `copy` and `checkout` returns the existing result instead of raising when it already matches.
- `Repository.import_annotations` persists annotation files.
- `Repository.add_file` and `Repository.get_assets` manage tracked assets. `Asset` gains `id`, `name`, `path`, `save_as()`, equality and hashing.
- `SequenceGraph.add_annotation` persists an annotation from Python.
- `node[i]` returns the `Position` of one base of a `Node`, and `node[i:j]` the `Locus` of those bases.
- `SequenceGraph.mandatory_nodes(start=, end=)` lists the nodes that every path between two positions goes through.
- `Repository.add_reference_alias` declares equivalent sequence names (RefSeq, GenBank, Ensembl, UCSC and so on) so VCF and annotation files in another naming scheme still match.
- `SequenceGraph.all_sequences()` lists every path sequence as `Sequence` objects.
- `SequenceGraph.export_fasta(filename, all_sequences=True)` writes every path.
- `Sample.add_metadata(metadata)` stores string, signed 64-bit integer, finite float, and boolean
  values on a sample; `Sample.metadata` returns a fresh dictionary with the stored values. Updates
  are recorded in operation history and follow branch checkout and reset.

### Other additions

- `SequenceGraph.plot(interactive=False)` returns a displayable PNG in memory without writing a file; `Sample.plot(interactive=False)` renders its first graph. Static plots default to a 400x24-cell canvas instead of the interactive widget's 60x12, and cropping then trims the unused margin.
- `plot()` widgets gain `save_png(path, cols=, rows=, scale=)`, which writes the current view to a PNG without the `jupyter` extra.
- `SequenceGraph.plot()` and `Sample.plot()` accept `scale=` (1 to 8, default 2) to draw PNGs on that many image pixels per logical pixel. The interactive widget shows a scaled PNG at its logical size, so a scale of 2 is sharp on high-density screens, and `save_png` takes a `scale=` override. PNGs declare 96 dpi times the scale in their header. `gen view --png` has a matching `--png-scale` (default 2).
- With `align_path=True`, widgets draw a position scale for the aligned path: on the last rows of the view in interactive and text widgets, and two rows under the lowest node in PNGs. One 1-2-5 label step is chosen for the whole view, so the scale follows the node spacing in the truncated and minimal views too.
- `Repository(path, committer=, email=)` and `clone()` set the committer identity.
- `gen.clone` reuses an untouched initialized workspace.
- `Branch.head`, `Operation.id` and `Operation.parent_id` are new properties.
- `Operation` and `Annotation` gain `==` and hashing.
- `GraphNode` gains `id`, `sequence`, `py_sequence_start` and `py_sequence_end`.
- Relative file paths passed to the bindings resolve against the current directory.
- Search reports each hit once and lists chunks in numeric order.
- `Asset.save_as` restores the original bytes now that text assets are archived as BGZF.

## Tooling and docs

- Type stubs are generated with `pyo3-stub-gen` into `python/gen/gen/__init__.pyi`, and `py.typed` is added.
- `make stubs` and `make stubs-check` are new Makefile targets.
- pyo3 is upgraded to 0.27.
- `API.md` documents the surface, and the README is rewritten.
- New example notebooks: `editing_primitives` and `editing_targets_and_junctions`. All other example notebooks are updated for the API changes.
- The agent skill is replaced by a `gen-sequences` router with per-task references.
