# Python API changelog

## Since `v0.6.0`

- `plot()` accepts `font_size=` (8 to 24 pixels, default 13) for the interactive widget. Smaller text fits more of the graph. The previous size was about 17.
- The widget always fits the width of the notebook cell. `cols` is now the widest it may get and `rows` sets its height, where either one used to fix the size of the whole view and could push its controls out of sight.
- `plot()` and `save_png()` no longer take `scale`. PNGs are always drawn at twice the screen resolution, the previous default. Remove the argument.
- Text drawings are 24 rows high by default instead of 12, and the canvas of `renderer="image"` is 400 rows instead of 24, before cropping.
- `gen view --png` no longer takes `--png-rows` or `--png-scale`. `--png-columns` (default 600, now at most 2000) sets how much of the graph fits.
- `plot()` raises a `ValueError` for `rows` or `cols` below 1, and above 2000 for an image. Zero used to panic, draw nothing or raise an unclear `RuntimeError`.

# Changes from `v0.3.1` to `v0.6.0`

## Breaking changes

### Removed or renamed classes

- `NodeSlice` and `SequencePart` are removed. Use `Sequence` (a named piece of sequence) for library parts and `Locus` for graph spans.
- `Position` and `SuperPosition` replace the old graph position types. `GraphController.go_to_pos` now takes a `Position`.
- `Locus.slices` is gone. A `Locus` is now a linear span with `sequence`, `strand`, `start`, `end`, `len()` and slicing.
- `HashId` can no longer be built directly with `HashId(...)`.

### Repository

- `get_samples()` is now the `samples` property.
- `get_branches()` is now the `branches` property.
- `get_remotes()` is now the `remotes` property.
- Removed: `get_node_sequence`, `get_sequence_graph_by_id`, `get_sequence_graphs_by_collection`, `make_stitch`, `update_with_sequence`, `Repository.plot`.
  - Use `get_sequence_graph(id)` and `get_sequence_graphs(name=, sample=, collection=)` for lookups.
  - Read node text from `Node.sequence`.
  - `make_stitch` (which took sample and region strings) has no direct replacement; use `stitch` with `SequenceGraph` or `Locus` parts.
  - `update_with_sequence` is replaced by `Sample.copy(new_name)` followed by `SequenceGraph.replace(span, sequence)` on the copy. Use `add_variant` to retain the original routes.
- `derive_chunks`, `derive_subgraph`, `export_fasta`, `export_genbank` and `export_gfa` are no longer public on `Repository`. Call `chunks`, `subgraph` and the `export_*` methods on `SequenceGraph`.
- `bgs=` is renamed to `sgs=` in `search` and `clear_index`. `build_index` drops its `bgs` argument.
- `stitch` is rewritten. It takes a list of `SequenceGraph | Locus` parts and returns the new `SequenceGraph`.
- `import_library` takes `Sequence` parts instead of `SequencePart`.
- `update_with_library` and `update_with_library_files` are removed. Import the library into a separate sample with `import_library` or `import_library_files` (parts FASTA first, layout CSV second). Attach it with `SequenceGraph.add_subgraph` to keep existing routes or `SequenceGraph.splice` to replace them. Pass exclusive forward flanks.
- Methods that took a branch, remote, operation or sample now accept either a string or the object. This covers `checkout`, `merge`, `apply`, `reset`, `push`, `pull`, `fetch`, `remove_remote`, `set_default_remote` and `get_assets`.
- `update_with_vcf(reference=)` accepts a string, a list of strings or `None`.

### SequenceGraph

- Exported edge IDs are `HashId` values and compare by content.
- Removed: `get_node_sequence`, `list_annotations`. Read node text from `Node.sequence`. Use the `annotations` property for annotations.
- `chunks(new_sample, breakpoints=None, chunk_size=None)` becomes `chunks(breakpoints, *, new_sample=None, new_name=None)`. Pass integer offsets, positions or loci that define overlaps. Use `range()` for regular cuts and supply `new_sample`, `new_name` or both.
- `subgraph` accepts integer coordinates or inclusive `Position` and `SuperPosition` bounds.
- `translate()` replaces `translate_annotation()`. Omit `start` for the whole graph or supply a single `Position`, such as `graph[100]` or `feature.locus.start`. Use `get_annotation(name, kind=..., track=...)` to select a feature first. Only whole-graph translation accepts `strand`.

### Annotation, GraphLocus and GraphController

- `Annotation.group` and `Annotation.segments` are removed. Use `Annotation.locus`.
- On the graph controller, these are removed: `add_annotation`, `add_track_annotations`, `add_track_file`, `clear_path`, `get_annotation_names`, `get_track_names`, `list_annotations`, `remove_annotation`.
  - `hide_path` replaces `clear_path`.
  - The `track_names` and `annotations` properties replace the getters.

### Widgets

- `SequenceGraph.plot()` and `Sample.plot()` take `renderer="widget"`, `"text"` or `"image"`, which replaces `interactive=`. Use `renderer="image"` instead of `interactive=False`.
- Without a `renderer`, `plot()` returns the widget in a live Jupyter kernel and text elsewhere. In Jupyter without the `jupyter` extra it now raises an error instead of switching to text, and so does `renderer="widget"` outside Jupyter. The errors name the renderers that work there.
- The Jupyter widget and `renderer="image"` no longer also draw every view as text, which cost a second layout. The widget's `frame` is computed when read.
- The environment variable `GEN_PLOT_RENDERER` sets the renderer of `plot()` calls that do not name one.
- Text drawings no longer start with a `#` orientation header, and the `GEN_NOTEBOOK_TEXT_OUTPUT` environment variable is gone.
- The notebook output of a widget holds a PNG of the opening view instead of a text drawing, so saved notebooks show the graph on GitHub.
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

- `Sequence.reverse_complement()` toggles the read-only `strand` and preserves the name and DNA letter case. Library columns can mix both orientations.
- `SequenceGraph.compose(alleles)` follows the current path except at the selected edits. `compose_many(combinations)` returns one locus per selection in input order, loading the graph once. Both accept `reference_path=` to start from another route in the graph.
- `graph[i]` returns a `Position` and `graph[i:j]` returns a `Locus` on the current path. Use `reference[i].on(edited)` to follow a shared base across samples.
- `insert`, `replace`, `add_insertion` and `add_variant` return an `Allele` with the introduced bases in `.locus`. Pass `allele.locus` to `add_annotation`. For `delete` and `add_bypass`, `allele.span` holds the requested endpoints.
- `replace(span, sequence)`, `delete(span)`, `add_variant(span, sequence)` and `add_bypass(span)` accept a single `Position` or an inclusive `(start, end)` tuple. Each endpoint can be a `Position` or `SuperPosition`. The span includes later edits between saved endpoints. Every affected route must enter and leave through the selected boundaries.
- `insert(sequence, *, before=None, after=None)` requires at least one side. Every named position needs an adjacent match. A shared insertion, replacement or deletion can connect previously separate routes. Use separate calls to preserve pairings or insert at successive sites.
- Edits use the current neighbors.
- Use `add_variant`, `add_insertion`, `add_bypass` and `add_subgraph` to add alternatives without changing the current path. They take the same arguments as `replace`, `insert`, `delete` and `splice`, respectively. The public `stack` parameter has been removed.
- `span_between(after, before)` converts exclusive flanks into an inclusive span.
- Outside a transaction each edit records one operation. Use `graph.transaction(message)` for a custom commit message.
- Renamed chunks and relabeled subgraphs permanently mark clipped annotation names with a `..` prefix, suffix or both. Inherited annotations keep their names and IDs.
- Donor spans resolve on the donor graph. Omitting the span uses the whole graph. Both `splice` and `add_subgraph` reuse donor nodes unless a position overlaps the retained destination. Only `subgraph` accepts `relabel_nodes`. Set it to `True` to copy nodes and annotations at extraction.
- `SequenceGraph.splice(donor, span=None, *, before=None, after=None)` inserts all routes of another graph or replaces the routes strictly between forward flanks. With only `after=`, all selected positions must have the same set of immediate successors in the graph. With only `before=`, they must have the same set of immediate predecessors. With both sides given, every left position must reach every right position.
- A splice on the current path automatically follows the insert's current path. If the insert has no designated path, use `add_subgraph` to keep the original routes and current path.
- `Sample.copy(new_name, message=)` copies a sample into a new one so it can be edited in place. It is recorded as one operation.
- `Sample` is a live view. `sequence_graphs` is a property and the sample supports `len()`, indexing and iteration (`SampleIterator`).
- `Repository.new_sample(name, collection=)` returns a live view only when the sample has no graphs in that collection. It writes nothing and reserves no name. `get_sample` requires existing graphs and names other matching collections on lookup failure.
- `sample["chr1"]` gets a sequence graph by name, and `"chr1" in sample` tests for one. Before, `in` with a name was always false.

### Positions and loci

- `SequenceGraph.start` and `SequenceGraph.end` are properties giving the first and last base of every route, as a `Position` or a `SuperPosition`. `SequenceGraph.source` and `SequenceGraph.sink` are the zero-width positions outside them, marked by `Position.is_source` and `Position.is_sink`.
- `in` tests whether a `Position` or `SuperPosition` covers a position, as in `graph[0] in graph.start`.
- `Position` has `node`, `offset`, `strand` and `graph`, plus `on(graph)`, `+`, `-`, `|`, equality and hashing.
- `Position.node` and `Position.offset` follow node splits and raise `ValueError` when the graph no longer reaches the base. Positions returned by walking or projecting a `SuperPosition` retain their graph.
- `SuperPosition` is built with `SuperPosition(*positions)` or `a | b`. It has `positions`, `graph`, `on()`, `+`, `-`, `|` and `len()`.
- `SequenceGraph.locus(start, end)` and `SequenceGraph.region("chr1:100-200")` return a `Locus`.
- `Locus` has `sequence`, `strand`, `start`, `end`, `slice`, `reverse_complement`, `len()`, indexing and equality. `Locus.sequence` is new; `strand` stays a property.
- `Locus.nodes` lists the whole `Node` objects a locus runs through, in reading order.
- `Sequence(name, sequence)` is a new public class with `str`, `len`, hash, comparison, `in` and slicing. Pass `None` for an unnamed sequence.

### Imports and annotations

- `import_sequence()` accepts a keyword-only `sequence_type`. Use `"AA"` for protein sequences. New sequences still default to DNA.
- `Repository.import_sequence` and `import_reference_sequence` add an in-memory string, Biopython `Seq` or `SeqRecord` as a sequence graph. A `SeqRecord` supplies its own name.
- `exist_ok=True` on `import_sequence`, `import_reference_sequence` and `checkout` reuses a matching result. `Sample.copy` requires a new sample name.
- `Repository.import_annotations` persists annotation files.
- `Repository.add_file` and `Repository.get_assets` manage tracked assets. `Asset` gains `id`, `name`, `path`, `save_as()`, equality and hashing.
- `SequenceGraph.add_annotation` persists an annotation from Python.
- `SequenceGraph.get_annotation(name, *, kind=None, track=None)` returns the one matching annotation, and raises a `ValueError` listing the candidates otherwise. `SequenceGraph.get_annotations(name=None, *, kind=None, track=None)` returns all matches.
- `Annotation.kind` is the feature type, such as `"CDS"`, or `None`. It is read from GenBank features and GFF files.
- Features of a GFF file that share a name but differ in type, such as a gene and its CDS, are now separate annotations. They used to be merged into one that covered both.
- `node[i]` returns the `Position` of one base of a `Node`, and `node[i:j]` the `Locus` of those bases. `node.start` and `node.end` are its first and last positions.
- `SequenceGraph.mandatory_nodes(start=, end=)` lists the nodes that every path between two positions goes through.
- `SequenceGraph` gains `predecessors`, `successors`, `neighbors`, `in_degree`, `out_degree` and `has_path`. These follow current routes through junctions without changing the graph. As in NetworkX directed graphs, `neighbors` returns successors.
- Splicing a fully replaced subgraph back between its original flanks no longer reopens the retired route through the old bases.
- `Repository.add_reference_alias` declares equivalent sequence names (RefSeq, GenBank, Ensembl, UCSC and so on) so VCF and annotation files in another naming scheme still match.
- `SequenceGraph.all_sequences()` lists every path sequence as `Sequence` objects.
- `SequenceGraph.export_fasta(filename, all_sequences=True)` writes every path.
- `Sample.add_metadata(metadata)` stores string, signed 64-bit integer, finite float, and boolean
  values on a sample; `Sample.metadata` returns a fresh dictionary with the stored values. Updates
  are recorded in operation history and follow branch checkout and reset.

### Other additions

- The `codon` extra enables `reverse_translate()` and `reverse_translate_with_paths()` for protein graphs. After the reference, Gen optimizes supplied routes in order, checks fixed combinations and fills gaps in residue and deletion coverage. Partial loci are projected from complete routes. Only whole-sequence restriction enzyme site constraints get an additional graph-wide check.
- DNA Chisel randomizes starting codons and enforces translation. Both reverse translation methods accept `seed=42` to reproduce a run. Leave `seed` unset for a fresh attempt.
- `SequenceGraph.plot(renderer="image")` returns a displayable PNG in memory, which `save_png(path)` writes to a file; `Sample.plot(renderer="image")` renders its first graph. Static plots default to a 400x24-cell canvas instead of the interactive widget's 60x12, and cropping then trims the unused margin.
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
- The [editing primitives](examples/editing_primitives.ipynb), [forks and joins](examples/editing_targets_and_junctions.ipynb) and [junction selection](examples/junction_selection.ipynb) notebooks show inclusive tuple targets, shared insertions and independent edits.
- The agent skill is replaced by a `gen-sequences` router with per-task references.
