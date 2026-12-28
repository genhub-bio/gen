# gen-python

Python bindings to the Gen version control system for genetic sequences.

For the complete API organized by workflow, see the [Python API overview](API.md). The
full reference is at [gen.readthedocs.io](https://gen.readthedocs.io).

The package installs the `gen` command-line client and exposes the full Gen data
model — repositories, sequence graphs, import/export pipelines — from Python and
Jupyter notebooks. An optional Jupyter widget provides interactive graph
visualization. Terminals, scripts and AI agents get a text drawing instead, and
`plot(renderer="image")` draws a PNG image anywhere.

Use `pip install "gen[jupyter]"` for the interactive widget, `pip install "gen[codon]"`
for [reverse translation with DNA Chisel](API.md#reverse-translation), or
`pip install "gen[all]"` for both.

## Quick start

`Repository` import/update/query methods return live `Sample` or `SequenceGraph`
objects directly. A `Sample` is a named view over the graphs in a collection;
its list accessors query current membership, so an existing handle sees graphs
added later. If you don't specify `sample=`, imports go into the
repository's default sample, named `"reference"`:

```python
import gen

repo = gen.Repository("path/to/workspace")   # opens or creates .gen inside this folder

sample = repo.import_fasta("path/to.fa")     # -> Sample
sg = sample[0]                               # -> SequenceGraph
parts = repo.new_sample("parts")             # empty view before the first import
part = repo.import_sequence("ATG", "codon", sample=parts)
assert repo.get_sample("parts")["codon"].id == part.id

samples = repo.samples                       # -> list[Sample]
graphs = repo.get_sequence_graphs()          # -> list[SequenceGraph]

sample.plot()  # or sg.plot(); outside a notebook, print(sample.plot())
```

## GenHub browser notebooks

The `gen.browser` module opens an authenticated GenHub graph directly through
Gen's browser cloud remote. File metadata is listed lazily and file bodies are
read from their signed asset URLs only when requested. The browser session
cookie is used only for same-origin repository requests; edits stay local until
the commit widget pushes a branch:

Browser-cloud builds use the published crates.io release of
`rusqdoltlite` 0.41.5, which resolves `libdoltlite-sys` to 0.38.28. The root
and Python Cargo lockfiles pin both versions. Import raw GFF and BED files on a
native installation before opening the repository in a browser. Building their
indexes requires worker threads that the single-threaded Pyodide runtime lacks.

```python
from gen.browser import NotebookSession

session = await NotebookSession.open(
    "https://genhub.bio/api/repos/namespace/repository",
    branch="main",
)
repo = session.repository
graphs = repo.get_sequence_graphs()

# Discover tracked logical files without downloading their contents.
print(list(session.files))
file = session.files["reference/chr1.fa"]
file_url = await file.url()  # short-lived; keep it out of notebook output

# Stream logical (decompressed when Gen marks the archive as encoded) bytes.
async with file.open() as stream:
    first_chunk = await stream.read(64 * 1024)

# Refresh graph metadata without materializing every file body.
session.refresh()

# Save the active notebook into Gen history with the repository changes.
display(session.commit_widget())
```

The widget captures the notebook only after `Save notebook` is selected and
`Commit` is pressed. A successful commit adds the `.ipynb` through
`repo.add_file()` and pushes the current branch. To open a notebook tracked in
the repository, pass its logical path to
`NotebookSession.open(..., notebook_path="notebooks/analysis.ipynb")`. If you select a different existing
branch in the commit widget, open that branch before editing; the session will
not switch branches and discard the current checkout's edits. A new branch is
created from the current local head before it is pushed. Code can also add
ordinary repository files with `repo.add_file(path)`; they are tracked alongside
other Gen assets.

For a remote indexed BGZF FASTA, pass its FASTA and BGZF index files explicitly:

```python
sample = repo.import_fasta(
    "https://example.org/reference.fa.gz",
    sample="reference",
    fai="https://example.org/reference.fa.gz.fai",
    gzi="https://example.org/reference.fa.gz.gzi",
)
```

Add and retrieve sample metadata using a `Sample` object:

```python
sample.add_metadata({"group": "control", "replicate": 1, "score": 0.95})
metadata = sample.metadata  # -> dict
```

Keys must be strings. Values support strings, signed 64-bit integers, finite
floats, and booleans; nested values are rejected. Adding metadata updates existing
keys and preserves other keys, with the changes recorded in repository history.
Samples without metadata return `{}`; samples absent from the current branch raise `ValueError`.

Clone and version-control repositories with the same object-oriented workflow:

```python
repo = gen.clone("https://www.genhub.bio/api/repos/owner/repository")
feature = repo.checkout("experiment", create=True)
print([branch.name for branch in repo.branches])

# Import or update sequences on the feature branch.
repo.checkout("main")
repo.merge(feature)

operations = repo.get_operations()
repo.reset(operations[1])
```

`gen.clone(url, path=None)` accepts a string or an `os.PathLike` destination,
including `pathlib.Path`. The destination must be new or an empty directory.
Omitting `path` creates a directory named after the remote beneath the current
directory.

`gen.Repository(path, committer=None, email=None)` and `gen.clone(...)` take optional `committer`
and `email` arguments, applied once at construction or clone time. Both must be non-empty when
given. They appear as `committer` and `email` on the operations recorded from then on; without them
operations are recorded as `gen`.

`checkout(branch)` accepts a branch name or a `Branch` object. Use
`checkout("experiment", create=True)` to create a branch at the current HEAD and
switch to it in one call; it raises an error if that branch already exists. To
start at an earlier operation, pass it as `start`:

```python
base = repo.get_operations()[-1]
repo.checkout("recovered", create=True, start=base)
```

`start` accepts an `Operation`, its `HashId`, or a string ref. It requires
`create=True` and a new branch name. To create a branch without switching, use
`create_branch(name, start=None)`. Checkout switches branches; detached checkout
by operation hash is not supported. After a branch change or reset, query samples
and sequence graphs again so handles reflect the selected state.

`merge(branch)` adopts the branch into the current branch. `apply(operation)`
cherry-picks one operation onto it. Both return the new HEAD `Operation`.
`reset(operation)` hard-resets the current branch to an `Operation`, `HashId`,
or string ref and returns the resulting HEAD.

Push, pull, and fetch use the same remote selection, authentication, retries,
asset transfer, and conflict behavior as the command-line client:

```python
# Arguments may be names or the corresponding Remote/Branch objects.
origin = repo.remotes[0]
main = repo.current_branch

repo.push(remote=origin, branch=main)
repo.pull()                    # tracked remote and current branch
repo.fetch(branch="feature")  # updates origin/feature without checkout
```

Repositories opened with `gen.Repository(...)` can configure remotes directly:

```python
origin = repo.add_remote("origin", "file:///path/to/another/repository")
repo.set_default_remote(origin)  # available as repo.default_remote
repo.set_branch_remote(origin)  # omit the argument to clear branch tracking
remotes = repo.remotes
repo.remove_remote(origin)
```

`push(remote=None, branch=None, force=False)`,
`pull(remote=None, branch=None)`, and `fetch(remote=None, branch=None)` allow you
to optionally override the remote or use a different branch than is currently
checked out. For operations or repositories that require authentication, an API
key can be set through the environment variable `GENHUB_API_KEY`. If this variable
is not set, the extension falls back to the same login process the CLI uses. See 
the [branches, remotes, and authentication notebook](https://github.com/genhub-bio/gen/blob/main/gen-python/examples/branches_and_remotes.ipynb)
for a complete walkthrough.
For a self-contained graph with two branching regions and twelve overlapping
annotations, open [complex_annotations.ipynb](https://github.com/genhub-bio/gen/blob/main/gen-python/examples/complex_annotations.ipynb)
and run all cells using the project's Python environment.
The notebook creates a temporary repository and displays the existing `GraphWidget`.
The graph, annotations, and widget remain available for further exploration.

## Repository transactions

Edits and imports commit automatically by default when the graph connection is in SQLite
autocommit mode. Use `repo.transaction(message=None)` or
`graph.transaction(message=None)` to group changes. Both cover the whole repository, including
edits to other graphs. The graph form is for functions that only receive a graph.

Calling `transaction()` opens the transaction immediately, even without a `with` block. Commit or
roll it back explicitly when managing it manually:

```python
graph = repo.get_sequence_graphs(sample="design")[0]
transaction = repo.transaction()
graph.replace((graph[4], graph[7]), "GGGG")
operation = transaction.commit("update design sequences")
# Call transaction.rollback() instead to discard the trial edits.
```

```python
graph = repo.get_sequence_graphs(sample="design")[0]
with repo.transaction() as transaction:
    graph.replace((graph[4], graph[7]), "GGGG")
    repo.update_with_vcf("variants.vcf", reference="design")
    # Read the trial graph, then undo the most recent successful operation if needed.
    transaction.undo()
    operation = transaction.commit("update design sequences")
```

Successful context exit commits the remaining changes. The commit message is the message supplied
to `commit(message)`, otherwise the message supplied to `transaction(message)`, otherwise the
remaining operation messages joined by newlines in creation order. `undo()` removes undone messages
from that list. A raw SQL-only transaction uses `Update repository` when no operation messages exist.
An exception or `transaction.rollback()` rolls back the active scope. Explicit `commit()` finalizes
the scope immediately; context exit will not commit it again.

An outer transaction opens a SQLite transaction; nested transactions create savepoints and close in
reverse order, following SQLite's savepoint stack. Transactions can nest inside an already-open SQL
transaction. An inner successful exit or `commit()` releases its savepoint into the parent and
returns `None`; only a dirty outermost commit creates one Dolt history operation and returns its
`Operation`. An empty outermost transaction returns `None`. `transaction.undo()` rolls back to the
newest successful operation savepoint on the SQLite connection and returns whether it found one; it
follows connection savepoint order, so nested contexts do not form separate undo stacks. A failed
operation rolls back only its own changes.

Once an outermost transaction commits or rolls back, SQLite returns to autocommit mode and later writes
inside the still-open Python `with` block commit normally. Closing an inner transaction leaves its parent
transaction open, so later writes remain in that parent. Remote synchronization refreshes the graph
connection and should run outside an open transaction; the shared context refuses to replace a connection with an
active SQL transaction. Remote configuration is stored in a separate database and remains changed if a
graph transaction rolls back. Raw `execute()` and `query()` are available while a transaction is open.

Some operations such as file imports return `None` while a SQLite transaction is open because their operation
hash is not known until the outermost Dolt commit. `get_working_assets()` can be used to fetch working-set
additions and replacements on the committed view. Content-addressed file blobs may remain in `.gen` as
unreferenced cache files after a rollback; graph rows and asset metadata are rolled back.

## Sequence editing

Pass a single `Position` or an inclusive `(start, end)` tuple to `replace`, `delete`,
`add_variant` or `add_bypass`. For a locus, use `(locus.start, locus.end)`.
Each tuple endpoint can be a `Position` or `SuperPosition`. Supply both in reading
order on the same strand. Both are inclusive, so
`sg.delete((sg.start, midpoint))` removes every prefix through a shared
midpoint. The interval must enclose all affected routes. By default, replacement
and deletion remove the target from the active graph. Later edits using removed
positions raise `ValueError`.

Insertions are addressed by a `Position`, such as `locus.start` or
`locus.end`, the first and last position of a locus in reading order.

Index a graph along its current path. To follow a base across edits, index the
original graph and attach the resulting position to the edited graph with `.on()`.

```python
reference = repo.import_sequence("AATT", name="demo", sample="original")
edited = reference.sample.copy("edited")[0]
edited.insert("CC", before=edited[2])
assert edited[:].sequence == "AACCTT"
assert reference[2].on(edited) == edited[4]
```

Both graphs must share the underlying node at that base. If the target graph
doesn't contain it, `.on()` raises `ValueError`.

The same indexing and slicing rules apply to a search-result locus in reading order:

```python
locus[100]       # Position
locus[100:150]   # Locus, half-open interval [100, 150)
locus[-1]        # final Position, equivalent to locus.end
locus[:]        # a Locus covering the same span
```

Use Python slice syntax `locus[100:150]`; `locus[100-150]` evaluates to `locus[-50]`.
Offsets are relative to the locus, not to a graph node. `locus[0]` equals
`locus.start`. Negative indices count from the end; omitted and negative slice
bounds follow Python conventions, and slice bounds are clipped to the locus.
Out-of-range indices (including all indices on an empty locus) and empty or
inverted slices raise `IndexError`. Keys must be integers (including objects
implementing `__index__`) or slices; other keys raise `TypeError`. As with sample
indexing, `False` and `True` act as `0` and `1`. Only slice step `1` is supported;
other steps raise `ValueError`. The explicit `.slice(start, end)` method retains
its strict bounds checking.

For `bar = foo.reverse_complement()`, `bar[i]` addresses the same physical base
as `foo[len(foo) - 1 - i]`, with the opposite strand. Thus `foo[0] != bar[-1]`,
even though they refer to the same base. A Position's `offset` is relative to its
displayed node. Later edits can split nodes without changing the location a saved
Position refers to. Strand is part of Position identity and controls the reading
direction of `insert(after=...)` and `insert(before=...)`.

Loci compare equal and have the same hash when they cover the same positions in
the same reading order and strands, even if intervening edits split nodes.
You can use them directly as dictionary keys or set members; no manual normalization
is needed. Saved loci also work with `Annotation(locus, name)`, widget `show()`
and `go_to()`, and annotation tracks after unrelated edits.

Indexed positions can be passed to `sg.insert("ACGT", after=locus[100])` or
`sg.insert("ACGT", before=locus[100])`. To edit the bases in `locus[100:150]`, pass
`(locus[100], locus[149])` to `sg.replace` or `sg.delete`.

`insert(sequence, after=position)` adds the sequence right after that position
and `insert(sequence, before=position)` right before it. Pass both to select the
existing connections between them. With one side given, the insertion attaches
to whatever reads next to the position, so
inserting after the last position before a fork puts the new sequence on every
branch, while inserting before the first position of one branch puts it on that
branch only. To change the bases from `first` through `last`, including both,
use `sg.replace((first, last), sequence)`. A position keeps naming the same point of its node
when later edits split that node.

Use `|` to combine positions into one insertion boundary.
`position_a | position_b` gives a `SuperPosition`, and `|` also joins a
superposition with a position or with another superposition. `after` and
`before` each accept a `Position` or a `SuperPosition`, and a superposition
attaches the inserted sequence to every position it covers, so the positions you
combine choose which routes it lands on.

Positions and superpositions know the sequence graph their locus came from, so
they can walk it: `position + 1` is the next position on its strand, and
`position - 1` the one before. A walk from one `Position` returns a `Position`
when all routes reach the same base, or a `SuperPosition` when they reach
distinct bases. Stepping a superposition moves all its positions and returns
a superposition. Use `position.on(sg)` to attach a position to a different sequence graph
that shares its nodes, such as a copy of the sample.

Both sides matter most in a combinatorial layer, where every part of one column
reads into every part of the next. With parts `a1`, `a2`, `a3` each reading into
`b1`, `b2`, `b3`, `after=a1.end` puts the new sequence between `a1` and all of
`b1`, `b2`, `b3`, and adding `before=b1.start` narrows it to `a1` into `b1`.
`after=SuperPosition(a1.end, a2.end)` routes `a1` and `a2` through the new
sequence and leaves `a3` reading straight into the next column.

Each named position needs an adjacent match. One call connects every selected
source to every selected destination through one shared node, even across
parallel branches. If only a → b and c → d exist, the following call also
connects a to d and c to b.

```python
tag = sg.insert("ACGT", after=a.end | c.end)
```

To keep the original pairings, make separate calls on the starting graph.
Successive sites along the same route also require separate calls to avoid a cycle.

```python
for left in (a.end, c.end):
    sg.insert("ACGT", after=left)
```

Each edit connects the blocks that are neighbors when it is made. Imported variants
can share a zero-width junction, which Gen resolves as an edit reaches it. Resolution
preserves the existing routes. Sharing an inserted node can then add new pairings.
To check a position without writing, read `position.is_adjacent_to_junction`.
Use `position.resolve_junctions()` for both sides or
`sg.resolve_junctions(after=position)` for just the outgoing side. These calls
return a count and record no operation if there is nothing to resolve.

Each call records one operation when SQLite is in autocommit mode. Inside an
open SQL transaction or `repo.transaction()`, edits stay in the working
set until the outermost commit. Failed calls roll back their own changes and
operation record. Use `repo.transaction()` to group a series of edits into one
history entry. See [Repository transactions](#repository-transactions).
Use `graph.transaction("message")` for a custom commit message.

`insert`, `replace`, `delete` and `splice` update the current path when it crosses
the edit. Gen keeps the reference path intact. To keep all original routes and
leave the current path unchanged, use `add_variant` in place of `replace`,
`add_insertion` in place of `insert`, `add_bypass` in place of `delete`, or
`add_subgraph` in place of `splice`.

The flanks in `after=` and `before=` are exclusive. Supply one or both.
`sg.span_between(left, right)` returns the inclusive span inside those flanks.
`sg.add_variant(sg.span_between(left, right), "TT")` offers an alternative to that
span. `sg.add_insertion("TT", after=left)` offers an insertion after `left`.

`sg.splice(donor, span, before=sg.sink)` appends an inclusive donor span.
Omit `span` for the whole graph. Every endpoint resolves on the donor.
Both `splice` and `add_subgraph` reuse donor nodes unless a selected donor
position also occurs in the part of the graph you keep. In that case Gen
copies the selected nodes and their stored annotations. Returning an edited
piece to its original span can preserve annotations across both joins.
To make an independent copy up front, use
`sg.subgraph("copy", start, end, relabel_nodes=True)` when extracting it.

To return an edited subgraph or chunk, save the flanks around it before editing
and call `sg.splice(piece, after=left, before=right)`. Inherited annotations keep
their identities.
On independent copies made during extraction, `..` marks each clipped end of
the annotation name in feature reading order.

At a join or fork, `delete` and `replace` connect each selected incoming route
to every selected outgoing route. When some of those combinations were missing,
both edits can create new routes even after resolving local junctions.
The [junction selection notebook](examples/junction_selection.ipynb) plots
an example of each. For graph fragments, `splice` uses one shared fragment.
With only `after=`, all selected positions must have the same set of immediate
successors in the graph. With only `before=`, they must have the same set of
immediate predecessors. The DNA sequences can differ.
With both sides supplied, every left position must reach every right position.
See [Editing a sequence graph at forks and junctions](examples/editing_targets_and_junctions.ipynb)
for examples with follow-up insertions and variants.

Use the returned allele’s `locus` to target the next edit. Here the deletion removes just
the middle two bases of the replacement, leaving the trailing insertion intact.

```python
sg = repo.import_sequence("AGCCGGCT", name="chain", sample="edits")
replacement = sg.replace((sg[2], sg[5]), "ACGT").locus
sg.insert("TT", after=replacement.end)
sg.delete((replacement[1], replacement[2]))
assert str(sg.all_sequences()[0]) == "AGATTTCT"
```

`insert`, `replace`, `add_variant` and `add_insertion` return an `Allele` with a
`locus`. For `delete` and `add_bypass`, the allele holds the requested inclusive
`span`. To annotate introduced bases, use `sg.add_annotation(allele.locus, name)`.
For one base, pass a single position to any of the four interval edits,
for example `sg.replace(sg[2], "A")`.

Import a library into its own sample so it stays out of exports of the target
sample. Each column holds named alternatives. Set `merge_ends=True` on import
to share common ends at internal column boundaries.

```python
parts = [
    [gen.Sequence("a", "ATT"), gen.Sequence("b", "CTT")],
    [gen.Sequence("c", "AAC"), gen.Sequence("d", "AAG")],
]
with repo.transaction("Add library alternatives to a copy"):
    library = repo.import_library("cassette", parts, sample="inserts", merge_ends=True)
    target = sg.sample.copy("with_library")[sg.name]
    target.add_subgraph(library, after=target[1], before=target[6])
```

The original path remains available. To replace the bases between those flanks,
use `target.splice(library, after=target[1], before=target[6])` instead. For a
parts FASTA and layout CSV, import with
`repo.import_library_files("cassette", parts_fasta, layout_csv, sample="inserts")`.

Saved loci remain valid when unrelated edits shift or carve the
graph. Use `Sample.copy()` to create a complete child sample before editing its sequence graphs. The
destination name must be new; copying an existing sample raises an error.

```python
child = sg.sample.copy("edited")
sequence = child[0]
inserted = sequence.replace((sequence[0], sequence[1]), "ACGT").locus
sequence.add_annotation(inserted, "mutation")
```

At full detail, the widget uses the CLI's annotation display: packed directional
bars beneath nodes. `widget.show(annotation)` navigates to and highlights that annotation.
Both full and compact detail center annotation names inside their arrows when they fit
between the endpoint glyphs, or immediately to the left otherwise. Arrows and names
move together when packed into rows. Nodes reserve transparent horizontal padding where
labels overhang. Nodes attach edges on their top sequence row, with annotations growing
downward and no blank padding above, whether or not a path is aligned. By default,
`align_path=True` lays the current path out as one straight row with variation branching
above and below it. The current path is the one the viewer follows, not necessarily the
reference path. An aligned path also gets a position scale: a line of ticks and labels (0-based
bases along the path) on the last rows of the view, or two rows under the lowest node in a PNG.
The scale is not linear, since nodes take more or fewer columns than they have bases.
`plot(align_path=False)` leaves the path unpinned and draws no scale.
Labels never stretch the sequence. A name that does not fit inside its flag sits just
left of it, and a flag cut off by the edge of the view keeps its name in the visible part
of the flag. Annotation names are always drawn by the nodes themselves; only search and
path highlights get floating labels. Annotation colors apply to bars and labels;
sequence characters keep their normal colors unless `widget.show()` highlights a
selected locus, annotation, Position, or SuperPosition. A Position highlights one
base; a SuperPosition highlights each of its positions and navigates to the leftmost.

Compact detail retains enough nucleotides at each end of a labeled annotation segment
to fit its name between the arrow caps, with one period (`.`) for the skipped middle.
If the sequence is too short for the name, the label goes to the left. Other annotation
endpoints remain visible even inside a skipped middle. Each period occupies one cell;
it never expands with label length. Full detail shows every nucleotide. In both views,
annotation tails use brackets (`[` or `]`), directed heads use `<` or `>`, and
undirected annotations use brackets at both ends. Unannotated long nodes retain only
their two endpoint bases (`N.N`). Annotation endpoints align with the corresponding
displayed bases, and the cursor visits only displayed nucleotides, skipping periods
and padding.

## Annotation files

Add a GFF3, BED, or GenBank file to repository history with
`Repository.import_annotations()`. The file is
available on branches containing that operation; views match its sequence names
to block groups when loading it. An optional tabix index, display name, and
operation message can be supplied:

```python
commit_hash = repo.import_annotations(
    "features.gff3", name="genes", message="Add genes"
)
```

The format is inferred from the extension, including `.gz` and `.bgz` paths;
use `format="gff3"`, `format="bed"`, or `format="genbank"` to override it.
A neighboring `.tbi` index is discovered automatically, or `index=` can specify
another path. This records the file as an asset; it does not create database
annotation rows.

The widget lists imported files in `widget.tracks`. File tracks start hidden because
the file does not identify a sample. Use `widget.show_track(name)` for a file that
matches the displayed sample and `widget.hide_track(name)` to hide it again.
Indexed files are read in chunks around the current position as you scroll.
`SequenceGraph.annotations` includes the features of every imported file, read in
full, with the file's name as their `track`. Get one by name with
`sg.get_annotation(name, track=...)`, or filter the list with `sg.get_annotations(track=...)`.

## Enumerating sequences

Exporting a graph to FASTA yields one linear sequence by default: the path that
currently serves as its coordinate reference. Use `all_sequences=True` when
exporting, or use `SequenceGraph.all_sequences()`, to get every distinct sequence
the graph's paths spell. Both build the full list, so a graph with a very large
number of paths takes time and memory.

## Architecture

The package is built from three layers:

### Client (`src/main.rs`)

The existing Rust command-line client is compiled separately and staged in
maturin's wheel data `scripts` directory. Package installers place that executable
on `PATH` as `gen` on macOS and Linux or `gen.exe` on Windows.

### Rust (`src/python_api/`)

The core of the package. [PyO3](https://pyo3.rs) + [maturin](https://www.maturin.rs)
compile the Gen engine into a native extension module (`gen.so`). Release wheels
use CPython's stable ABI with Python 3.11 as the minimum supported version. This
layer owns:

- **`Repository`** — opens a Gen workspace, drives all import/export operations
  (FASTA, GenBank, GFA, VCF, GAF, …), exposes version-control and remote
  workflows, and provides node/sample/sequence-graph queries. These methods
  return live `Sample` (`PySample`) and `SequenceGraph` (`PySequenceGraph`)
  objects.
- **`Branch`, `Operation`, `Remote`** — typed version-control values accepted
  directly by the corresponding `Repository` methods.
- **`Node`, `HashId`, `Annotation`, `Sequence`** — typed wrappers around internal
  objects so Python code can work with them safely. `HashId` identifies sequence
  graphs, annotations, operations and branch heads alike, and is hashable.
  `Asset` is a file kept in the repository (`Repository.add_file()`). `Sequence` is a named sequence (library parts, `SequenceGraph.all_sequences()`)
  that reads like a `str`.
- **`PyGraphController`** — wraps the GraphController and owns the ratatui render loop for the Jupyter widget. On each
  frame request it renders the graph into a ratatui `Buffer` and serialises the
  result to a JSON structure that the frontend can paint.

### Python (`python/gen/`)

A thin layer on top of the compiled extension. `__init__.py` re-exports everything
from the native module at the package level and keeps `dir(gen)` to the public names.
`jupyter_widget.py` contains `GraphWidget`, an [anywidget](https://anywidget.dev) subclass
returned by `plot()` in a live Jupyter kernel (`plot(renderer="text")` returns
`text_widget.TextGraphWidget`, with the same methods and `rows`/`cols`/`page_index`/`page_count`/`frame` attributes). It:

- holds an internal Rust graph controller and requests rendered frames from it,
- syncs frames to the browser frontend via the `frame` traitlet (plus `page_count`/
  `page_index` for the pager indicator),
- forwards mouse and drag events from the frontend to Rust,
- exposes `zoom_in()`/`zoom_out()`, `scroll_left()`/`scroll_right()`/`scroll_up()`/
  `scroll_down()`, `next_page()`/`prev_page()`, and `refresh()` for programmatic
  control, plus higher-level helpers like `go_to()`, `show()`, `clear_highlights()`,
  and track management (`show_track()`, `hide_track()`, `tracks`,
  `hide_all_tracks()`).

The Python layer does no rendering or layout logic itself; it is a bridge.

### JavaScript (`gen-js/js/`, built to `gen-python/python/gen/static/jupyter_widget.js`)

Loaded by anywidget directly in the browser. Responsible for:

- painting each received JSON frame onto an HTML `<canvas>`,
- capturing mouse events and posting them back as custom widget messages.

## Building

```sh
make          # from the project root — builds the native extension via maturin
make python-wheel  # builds a wheel containing the extension and client
make jupyter  # also builds the JS widget bundle and installs the `jupyter` extras
```

## Testing

`gen-python/Makefile` has four testing targets:

- `bindings-test` — runs `cargo test` with the pyenv-managed Python interpreter set
  as the PyO3 Python — necessary because PyO3 must link against the same Python
  that will load the extension. Use it when working on the Rust layer.
- `api-test` — rebuilds the extension into the project-root `.venv` and runs
  `unittest discover` over `tests/`, exercising the installed extension's public
  API (including remote clone/push/pull/fetch against mock HTTP and file remotes).
  The direct-GCS push case starts `fsouza/fake-gcs-server:1.56.1` through Docker; have
  Docker running. The fixture pulls the pinned image automatically when it is missing.
- `notebook-test` — rebuilds the extension into the project-root `.venv` and runs
  `pytest --nbmake` over `examples/`, executing every example notebook end to end.
- `test` — runs all of the above.

```sh
cd gen-python && make bindings-test  # Rust-layer tests
cd gen-python && make api-test       # installed public API tests
cd gen-python && make notebook-test  # example notebooks
cd gen-python && make test           # all three
```

## For AI agents

`Sample.plot()` / `SequenceGraph.plot()` take a `renderer`:

- `"widget"`, the default in Jupyter, is the interactive widget. Asking for it outside a live
  Jupyter kernel raises an error that names the other two.
- `"text"`, the default everywhere else, returns a `TextGraphWidget`. Drive and inspect it without a browser or JS:
  `print(widget)` shows the current view in characters. Paste that in a fenced code block to show
  a graph to a user.
- `"image"` returns a PNG image in memory; `save_png(path)` writes it to a file.

The environment variable `GEN_PLOT_RENDERER` sets the renderer of calls that do not name one.
`make notebook-freeze RENDERER=text` uses it to save the example notebooks with text drawings, and
replaces any other image in their outputs with a short note.

In a notebook, the text stored next to a widget only says which renderers to use. Call
`plot(renderer="text")` to read the graph there.

The text and notebook widgets have the same methods:

- A widget from `sample.plot()` pages through every sequence graph in the
  sample; one from `sg.plot()` shows just that one graph (one page).
- `widget.next_page()` / `widget.prev_page()`: switch to a different sequence
  graph (paging wraps around). No-op on a single-graph widget.
- `widget.scroll_left()` / `scroll_right()` / `scroll_up()` / `scroll_down()`:
  pan the viewport by one screenful within the current graph. Distinct from
  `next_page`/`prev_page` — don't confuse "page" (sample pagination) with
  "scroll" (viewport panning).
- `widget.zoom_in()` / `widget.zoom_out()`: step the detail/zoom level: minimal, normal with
  annotation names hidden, normal with names shown, then full sequence.
- `widget.show_labels()` / `widget.hide_labels()`: show or hide annotation names at normal
  zoom. Plots open with names shown; zooming out once also hides them, so long names don't
  stretch the nodes, and the full-sequence view always names every annotation. Both return the
  widget.
- All of the above mutate the widget in place and re-render; `print(widget)`
  afterward to see the effect.
- `widget.save_png("plot.png", cols=120, rows=30)`: write the current view to
  a PNG. Works without `gen[jupyter]`; each omitted dimension uses the widget's
  current viewport size. Set either dimension independently to capture more of
  the graph. Dimensions are measured in terminal cells (10 by 22 pixels each, times
  `scale`). Blank rows and columns are trimmed, leaving a one-cell margin. `scale`
  (1 to 8) defaults to the widget's scale, which `plot(scale=...)` sets for the widget
  and its in-memory PNGs: `sg.plot()` and `sample.plot()` use 2, which is sharp on
  high-density screens.
- `sg.plot(go_to=target)` / `sample.plot(go_to=target)`: navigate before displaying.
  Accepts the same `Position`, `SuperPosition`, `Locus`, and `Annotation` targets as
  `widget.go_to()`, with any renderer. For example,
  `sg.plot(renderer="image", go_to=sg.region("chr1:900-920"))`.
- `sg.plot(renderer="image", rows=30, cols=120)`: return an in-memory PNG image
  that displays as the last expression in a notebook cell, without writing a file.
  `rows` and `cols` set its render canvas; blank space is trimmed as with `save_png`.
  `sample.plot(renderer="image")` renders its first sequence graph; its `go_to`
  target should belong to that graph. PNG exports use smooth curves, while the
  interactive/text views retain their terminal layout mode.

```python
import gen

repo = gen.Repository("path/to/workspace")
sample = repo.get_sample("reference")  # from the quick start

widget = sample.plot(renderer="text")  # pages through the sample's sequence graphs
print(widget)                # e.g. "[1/20] <name> ..."

widget.next_page()           # switch graphs: next_page() / prev_page()
widget.zoom_in()             # zoom_in() / zoom_out()
widget.scroll_right()        # pan within current graph: scroll_left/right/up/down()
print(widget)                # check the result, no browser needed
```
