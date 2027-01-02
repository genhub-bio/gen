# Python API overview

This guide follows the usual workflow: open a repository, import genetic sequence data, inspect
and edit graphs, then preserve or share the result. The generated type signatures are in
[`python/gen/gen/__init__.pyi`](python/gen/gen/__init__.pyi); runnable workflows are in
[`examples/`](examples/).

## 1. Open or clone a repository

`gen.Repository(path=None, committer=None, email=None)` opens or initializes a workspace.
Pass the workspace directory as a string. Gen opens or creates `.gen` inside it.
Omitting `path` uses the current directory, even inside another workspace.
`committer` and `email` set the identity on operations created through that
repository. `repo.gen_dir` returns the `.gen` directory.

Use `gen.clone(url, path=None, committer=None, email=None)` to clone a remote and return an open
`Repository`. A path may be a string or a `pathlib.Path`.

The repository is the entry point for imports, graph lookup, search, history, remotes, and assets.
`repo.samples` lists current non-empty sample views. `repo.get_sample(name, collection=None)`
requires at least one graph in the selected collection. `repo.new_sample(name, collection=None)`
requires a non-empty name with no graphs in that collection. Both raise `ValueError` if their
condition fails. `Sample` is a live, repository-bound view over graphs sharing a sample
name and collection. It queries current membership whenever accessed, and each iteration starts
from the graphs present at that point. `repo.get_sequence_graphs(name=None, sample=None,
collection=None)` lists graphs, with optional filters; a sample argument can be either a name or a
`Sample`. `repo.get_sequence_graph(id)` resolves a graph by its `HashId` or hash string. A graph
object retains its repository connection, so use its `id` and look it up through a newly opened
repository when crossing thread boundaries.

## 2. Import sequences and build samples

Gen stores genetic sequences as **sequence graphs** so it can represent multiple possible sequences
in one structure. Those alternatives may represent the two haplotypes of a diploid genome, designs in an
experimental library, or variation found across a natural population. A graph's **paths** are
walks through its nodes and edges, each spelling one possible sequence. The **current path**
defines integer offsets and graph-name regions. Edits and `graph.set_path()` can change
these coordinates while preserving the original reference path.

A **sample** groups sequence graphs that belong to one biological sample or design. For example,
the records of a multi-contig FASTA become multiple sequence graphs in one sample. Graphs can also
be assigned to a **collection**, which groups related data sets within the repository; if omitted,
the repository's default collection is used. A sample can be iterated or indexed like a list to
access its current graphs, and `sample.sequence_graphs` gives them as a Python list.
`sample["chr1"]` gets a graph by name and `"chr1" in sample` tests for one.

`new_sample()` checks the name only when called. It writes nothing and reserves no name.
Two handles obtained before the first import see the same graphs as they are added.

```python
design = repo.new_sample("design")
other = repo.new_sample("design")
repo.import_sequence("ACGT", name="first", sample=design)
assert "first" in other
assert "first" in repo.get_sample("design")
```

Imports return the resulting `Sample` or `SequenceGraph`, which can be used directly:

```python
import gen

repo = gen.Repository("work")
sample = repo.import_fasta("reference.fa", sample="reference")
graph = sample[0]
```

Common import methods are:

- `repo.import_fasta(filename, sample=None, collection=None, fai=None, gzi=None)` imports FASTA
  records from a local file as graphs and returns their `Sample`. Pass `.fai` for a
  FASTA index and `.gzi` for a BGZF compression index.
- `repo.import_reference_fasta(filename, reference, collection=None, fai=None, gzi=None)` imports
  FASTA records into a named reference sample.
- `repo.import_sequence(sequence, name=None, sample=None, circular=False, collection=None,
  *, exist_ok=False, sequence_type=None)` imports a string, Biopython `Seq`, or `SeqRecord`.
  A record can provide its own name. New sequences default to DNA. Use `sequence_type="AA"`
  for a protein. Pass a sample name or `Sample` to add several graphs to one sample.
  With `exist_ok=True`, reuse requires matching sequence text and any explicitly supplied type.
- `repo.import_reference_sequence(sequence, reference, name=None, circular=False,
  collection=None, *, exist_ok=False)` is the in-memory equivalent for reference samples.
- `repo.import_alignment(name, alignment, *, sequence_type=None, sample=None, collection=None)`
  accepts a forward `Bio.Align.Alignment` from `Align.read()`, a
  `Bio.Align.MultipleSeqAlignment` from `AlignIO.read()`, or an iterable of equal-width
  strings or `SeqRecord` objects. Use `-` for gaps.
  The sequence type defaults to `"DNA"`. Use `sequence_type="AA"` for proteins or
  `sequence_type="RNA"` for RNA. Gen stores any nonblank type label on all imported sequences.
  It returns a `SequenceGraph` and a list of `Locus` objects in input order, including duplicates.
  Only the first row is stored as a reference path. Keep the returned loci to distinguish
  the original rows from other combinations in the graph.
- `repo.import_gfa(filename, sample=None, collection=None)` imports a graph while preserving its
  nodes and edges. `repo.import_genbank(filename, sample=None, collection=None)` imports sequence
  and features. Records marked circular on the LOCUS line keep their circular topology.
  The first base in the file stays at index zero.
- `repo.import_library(library_name, parts_list, sample=None, collection=None, *, merge_ends=False, annotate_parts=True)` builds a
  combinatorial graph. `parts_list` is a list of columns, each a list of named `gen.Sequence`
  alternatives. `repo.import_library_files(...)` reads the same design from a parts FASTA and a
  headerless CSV. Both methods accept `merge_ends=True` to route shared suffixes and prefixes
  at internal column boundaries through the first alternative's original node. Fixed columns
  and all combinations are preserved. If sharing consumes a whole alternative, the import
  raises `ValueError`. Each part annotation covers its complete route across nodes.
  Use `import_library(..., annotate_parts=False)` to skip automatic annotations.

Update methods create or update samples from files: `update_with_fasta`, `update_with_gfa`,
`update_with_gaf`, `update_with_vcf`, and `update_with_genbank`.
Their parameters select the source sample, result sample, target
region, collection, and format-specific options; they return the resulting `Sample` (VCF returns a
list of samples). VCF updates process all sample columns by default. Select a result by name.
Supplying both `sample=` and `genotype=` applies a fixed genotype to one named output sample.
`in_place=True` uses coordinates in the existing target graphs without changing the output samples.
Use `add_reference_alias()` when VCF contig names differ from the
reference graph name.

`Sample` can be indexed and iterated like a list of graphs: use `len(sample)`, `sample[index]`,
iterate over it, or read `sample.sequence_graphs`. Each access fetches current membership from the
repository; an active iterator uses the graphs it found when iteration began. `sample.name` and
`sample.collection` identify its scope. `sample.copy(new_name, message=None)` creates a child sample
with matching graphs, ready for edits, and errors if the destination name already exists.
`sample.add_metadata({...})` stores string, signed 64-bit integer, finite float, and boolean values.
`sample.metadata` returns a fresh dictionary, or `{}` when no metadata is stored. Adding metadata
updates matching keys while preserving others; the update is recorded in operation history and
follows branch checkout and reset. Metadata keys must be strings, and nested or non-finite values
are rejected.

## 3. Read, search, and inspect graphs

A `SequenceGraph` exposes `name`, `id`, `sample`, `collection`, and `annotations`.

- `graph.current_path` is a read-only property. It returns a `Locus` snapshot of the
  whole path when you read it. Use `graph[:]` as shorthand. After an edit, read the
  property again to get the updated path. Both forms raise `ValueError` if the graph
  has no current path. Use `graph.all_sequences()` to read the distinct sequences.
- `graph.search(query, sequence_kind="dna")` returns matching `Locus` objects. Kinds include
  `"exact"`, `"dna"`, `"ssdna"`, and `"protein"`. `repo.search(query, sgs=None,
  sequence_kind="dna")` searches selected graphs or all graphs and returns `(graph, loci)` pairs.
- `repo.build_index(sequence_kind="dna", k=16)` indexes all graphs; `graph.build_index(...)`
  indexes one. Search loads an available index automatically. `repo.clear_index(sgs=None)` clears
  all or selected indexes; `graph.clear_index()` clears one.
- `graph[i]` returns a `Position` on the current path, counting from zero. `graph[-1]` is its
  last base. Indexing a graph without a current path raises `ValueError`.
  Use `reference[i].on(edited)` to find the same base in
  another graph after an edit shifts its coordinates. This requires a shared node containing
  that base and raises `ValueError` if the edited graph no longer reaches it.
- `graph[100:110]`, `graph.locus(100, 110)` and `graph.region("chr1:100-110")` select the
  same half-open interval on the current path of a graph named `chr1`. Slices clip to the
  path bounds. `graph.locus(first, last)` also takes two positions on the current path and covers
  both of them, so `graph.locus(locus.start, locus.end)` gives back `locus`.
- `graph.all_sequences()` returns one `Sequence` per distinct spelling across all routes.
  On a circular graph, each route stops at the origin before another pass. `str(sequence)` gives its bases.
  `Sequence(name, sequence)` also represents a named library part. Comparison, ordering and hashing
  use only the bases. Indexing yields one character. Unit-step slices keep the strand and drop the name.
- `part.reverse_complement()` returns a new DNA sequence with the same name and toggles the
  read-only `strand` between `"+"` (the default) and `"-"`. It preserves case and accepts IUPAC
  ambiguity codes. Uracil and other characters outside the DNA alphabet raise `ValueError`.
  Gen treats any text made entirely of DNA codes as DNA, even if it came from a protein or RNA.
- `graph.predecessors(node)` and `graph.successors(node)` list the distinct nodes one step
  upstream and downstream. `graph.neighbors(node)` is an alias for `graph.successors(node)`.
  `graph.in_degree(node)` and `graph.out_degree(node)` count those nodes. For example,
  `graph.successors(graph.source.node)` lists the first nodes on all current routes.
- `graph.has_path(source, target)` tests directed reachability between two nodes. A node
  reaches itself. All six navigation methods follow the pruned graph and step through
  zero-width junctions without writing an edit. The start and end nodes remain visible.
  An absent or split node raises `ValueError`. Read `position.node` again after an edit
  to get the block that now holds that base. Each call loads the full current graph,
  as does stepping a position. For repeated work on a small span, see
  [working on a subgraph](#working-on-a-subgraph).
- `graph.to_dict()` returns the graph before pruning, including junctions and the metadata
  for each connection. `graph.to_networkx()` and `graph.to_rustworkx()` export the same
  underlying graph for analysis in those libraries. Each container is a mutable snapshot.
  Changes to it stay local and later edits in Gen do not refresh it. Its `Node` objects
  still use the repository to read bases and resolve positions.
- `graph.mandatory_nodes(start=None, end=None)` returns, in path order, the nodes that every path
  from the node of one `Position` to the node of another goes through (the dominators of the
  target). Omitted ends are the start and end of the graph. The end nodes themselves are left out,
  and the list is empty if the target cannot be reached.

`graph.source` and `graph.sink` each return a single zero-width `Position` even at a fork
or join. Only these positions have `is_source` or `is_sink` set. Stepping outward from
them raises `IndexError`. `graph.start` and `graph.end` give the first and last base of
every route, the same as `graph.source + 1` and `graph.sink - 1`. Each is a `Position` when
all routes share that base and a `SuperPosition` otherwise. `in` works on both, so
`graph[0] in graph.start` holds when the current path has bases.
Use `graph.insert("AC", after=graph.source)` to prepend or
`graph.insert("GT", before=graph.sink)` to append across the graph. `after=graph.start`
inserts after the first base, and `before=graph.end` before the last one.
Use `graph.subgraph("prefix", graph.source, x)` or `graph.subgraph("suffix", x, graph.sink)`
to include all beginnings or endings and the base at `x`. Loci contain only bases.

An ordinary `Position` identifies one stored base on one strand. After an edit splits a node,
`position.node` returns the current slice containing that base and `position.offset` gives its
zero-based offset within that slice, measured on the forward strand. A previously saved `Node`
keeps its original bounds. The position's equality and hash stay stable. Both properties raise
`ValueError` if the attached graph no longer reaches the base.

`node[i]` is the position of base `i`
of a `Node` on the forward strand, with negative indexes counting from the end, and `node[i:j]` is the `Locus` of
those bases. `node.start` and `node.end` are the same as `node[0]` and `node[-1]`, and raise
`ValueError` on a node without bases. `position + n` and `position - n`
walk forward and backward through the graph along that strand. If a step crosses a junction and
reaches multiple positions, the result is a `SuperPosition` representing those positions at once.
Arithmetic on a `SuperPosition` moves every position by the same number of bases.
Routes that reach the same position on the same step merge. The result remains a
`SuperPosition` even if it has only one member. Arithmetic starting from a `Position`
returns a `Position` when all routes reach one endpoint. If any route runs off the
graph, the operation raises `IndexError`.

You can also make a `SuperPosition` by combining positions with `|` or by calling
`SuperPosition(pos_a, pos_b, ...)`. An edit treats these positions as one boundary.
To edit branches independently, make a separate call for each branch.
`position.on(graph)` and `superposition.on(graph)` use those coordinates on another graph
that shares and can reach the named nodes.

`Locus` represents an ordered graph span. Its `sequence`, `strand`, and `len(locus)` describe the
covered sequence. `locus.start` and `.end` return the first and last `Position` in reading
order. Integer indexing returns a position, and slicing returns a locus; negative indexes and
Python-style slice bounds are supported. Slice steps other than one and empty slices are rejected.
`locus.nodes` lists the graph's `Node` objects that the locus runs through, in reading order. The
first and last are whole nodes, so they can extend past the ends of the locus.
`locus.reverse_complement()` returns the same physical span read on the opposite strand. Loci can
be compared and used as dictionary keys.

## 4. Edit sequence graphs

Edits change a `SequenceGraph` in place. Each successful call outside a transaction
records one operation. Use `with graph.transaction("message"):` to set a custom
commit message. Edits preserve the reference path. Replacements, deletions and
insertions update the current path when it crosses the edited site.

```python
hit = graph.search("ATG")[0]
replacement = graph.replace((hit.start, hit.end), "GTG")
graph.add_annotation(replacement.locus, "changed")
graph.insert("AA", after=replacement.locus.end)
deleted = graph.delete(graph[100])
```

These six methods return a hashable `Allele`. For introduced sequence, `allele.locus`
holds the new `Locus` and `allele.span` is `None`. For a deletion or bypass, `allele.locus`
is `None` and `allele.span` holds the requested inclusive pair, even if a neighboring
deletion changes the stored connection. To annotate introduced sequence, pass
`allele.locus` to `graph.add_annotation()`. Deletions cannot be annotated.

| Edit | Keep existing routes and the current path |
| --- | --- |
| `graph.replace(span, sequence)` | `graph.add_variant(span, sequence)` |
| `graph.delete(span)` | `graph.add_bypass(span)` |
| `graph.insert(sequence, *, before=None, after=None)` | `graph.add_insertion(sequence, *, before=None, after=None)` |

For an insertion, supply at least one exclusive boundary. Use
`graph.span_between(after, before)` to get the inclusive span strictly between
two exclusive flanks. Adjacent flanks have no such span and raise `ValueError`.

Use `graph.connect(after=left, before=right)` to add a direct connection from
each position in `left` to each position in `right`. Existing routes stay intact.
`graph.disconnect(after=left, before=right)` removes only the direct connections
between those positions. Both keywords are required and accept a `Position` or
`SuperPosition` on the same strand. Both methods return `None` and leave the
current path unchanged, even if it uses a disconnected edge. If no pair changes,
the call raises `ValueError` and records no operation.

```python
left, right = graph[1], graph[5]
graph.connect(after=left, before=right)     # Add a route skipping bases 2 through 4.
graph.disconnect(after=left, before=right)  # Remove just that shortcut.
```

Use `delete(span)` to remove bases and join the flanks. Use `disconnect()` to
cut a route without adding a bypass. For example, given `A → B → D` and
`A → C → D`, deleting B creates `A → D`. Disconnecting A from B leaves only
`A → C → D`. Use `all_sequences()` to see the remaining routes. The unpruned
`to_dict()` export still shows retired edges with `chromosome_index = -2`.

Import a library as a graph in the same repository. Use a separate sample to keep
the donor available for reuse without including it in exports of the target sample.
For files, use `repo.import_library_files(name, parts_fasta, layout_csv, sample="inserts")`.
Both imports accept `merge_ends=True`.

```python
# parent contains a linear graph named vector with at least nine bases.
with repo.transaction("Keep the vector and add alternatives for [4:8]"):
    library = repo.import_library("cassette", parts_list, sample="inserts", merge_ends=True)
    graph = repo.get_sample("parent").copy("design")["vector"]
    graph.add_subgraph(library, after=graph[3], before=graph[8])
```

`add_subgraph` preserves the original routes and current path. To replace the
interval, use `graph.splice(library, after=graph[3], before=graph[8])` instead.
To insert at offset 4, use `graph.splice(library, before=graph[4])`.
Both operations take exclusive forward flanks, edit in place and return `None`.

To reverse one part, pass `part.reverse_complement()` in its column. To reverse the
whole design, also reverse the columns. File imports always use forward parts.

```python
columns = [[gen.Sequence("first", "AA")], [gen.Sequence("second", "GC")]]
reverse = [[part.reverse_complement() for part in column] for column in reversed(columns)]
library = repo.import_library("reverse", reverse, sample="inserts")
assert library[:].sequence == "GCTT"
first = library.get_annotation("first").locus
assert (first.strand, first.sequence) == ("-", "AA")
```

Gen assembles the supplied bases and finds shared ends in that order. Each part's
annotation reads the original sequence, including any shared ends. Reverse-strand
annotations return uppercase DNA even when the supplied part has mixed case. A palindrome
offered in both orientations has two annotations and one spelling in `all_sequences()`.
Keep both alternatives in a list because a Python set would collapse them.

Insertion and replacement require a nonempty sequence. To remove an interval, use
`delete()`. A failed edit leaves the graph and its history unchanged.

### Follow selected alleles on a route

Pass alleles returned by `add_variant`, `add_insertion` or `add_bypass` to
`graph.compose(alleles)`. Use `graph.compose_many(combinations)` to try several
selections at once. Both methods follow `graph.current_path` outside the chosen
edits by default. Pass `reference_path=reference` to start from a different complete
route without changing the current path.

```python
graph = repo.import_sequence("AAAACCGGTTAC", name="example")
reference = graph.current_path
first = graph.add_bypass((reference[4], reference[5]))
second = graph.add_bypass((reference[6], reference[7]))
variant = graph.add_variant((reference[8], reference[9]), "GA")
insertion = graph.add_insertion("TC", before=reference[10])

both = graph.compose([first, second])
assert str(both) == "AAAATTAC"
selections = [[], [first], [first, second, variant, insertion]]
loci = graph.compose_many(selections, reference_path=reference)
assert [str(locus) for locus in loci] == ["AAAACCGGTTAC", "AAAAGGTTAC", "AAAAGATCAC"]
```

The batch returns one `Locus` per selection in input order. An empty selection
returns the starting route. A complete bypass returns an empty locus. These
read-only queries load the live graph once per call, resolve each distinct
allele object once and check the resulting joins without enumerating paths.

Composition uses the graph as it exists now. A route saved before `set_path()`
can still be used with `reference_path=`. If `replace()` or `delete()` removes bases from
the starting route or a selected allele, composition raises `ValueError`.
On a graph without a current path, pass a complete route found by `graph.search()`.

To select a variant inside an insertion, apply the insertion first. Its bases
then provide the flanks for the nested variant.

```python
insert = graph.add_insertion("GACT", before=reference[4])
nested = graph.add_variant(insert.locus[1], "C")
inserted = graph.compose([insert])
changed = graph.compose([nested], reference_path=inserted)
assert str(changed) == "AAAAGCCTCCGGTTAC"
```

Use `graph.set_path(path=locus)` to make a complete forward route the current
path for indexing, coordinates and FASTA export. This also works on graphs
without a current path. It leaves all graph edges unchanged. Selecting the
current route again creates no history entry or transaction undo step.

```python
graph.set_path(path=both)
assert str(graph.current_path) == "AAAATTAC"
assert graph.compose([]) == both
assert graph.compose([], reference_path=reference) == reference
graph.set_path(path=reference)
```

The locus contains the bases between `graph.source` and `graph.sink`. Gen
checks both sentinel connections and every join against the live graph.
Partial loci and routes broken by `disconnect()` raise `ValueError`. An empty
locus is valid only when a route connects the sentinels without reading any
bases. In that case, `graph.current_path` and `graph[:]` both return an empty `Locus`.

For an introduced allele, composition finds the nearest blocks on the chosen route
that connect to the start and end of `allele.locus`. It can cross zero-width
junctions but cannot pick up extra bases to reach the path. This keeps
neighboring bases unless you also select their bypass. When the two flanks
are consecutive on that route, the allele acts as an insertion. This
also applies when a deletion brings those flanks together. An alternative to
an entire variant can itself be selected when both flanks connect to the
chosen route.

A deletion has no introduced bases. Its `allele.span` identifies the bases to
skip, even when two adjacent deletions share a single edge. Each endpoint must
match exactly once on the chosen route, including for superpositions.

Composition requires a nonempty forward path of whole blocks. You can target
bases on either strand. Results follow the forward path, so use
`locus.reverse_complement()` to read one in reverse. Give insertions at the same
site in forward graph order. Overlapping intervals, repeated block visits
and disconnected selections raise `ValueError`.

The [plotting example](examples/compose_paths.py) adds three replacements and a
bypass at each of two adjacent sites, `[4, 6)` and `[6, 8)`. It uses Gen's
`graph.plot(renderer="text", detail="full")`, `show(locus)` and `save_png()`
to highlight each returned walk in cyan on the same graph.

| First site | Second site | Highlighted walk |
| --- | --- | --- |
| CC | GG | [Reference](examples/compose_paths.png) |
| AG | TC | [AG directly to TC](examples/compose_ag_tc.png) |
| CT | AT | [CT directly to AT](examples/compose_ct_at.png) |
| TA | GA | [TA directly to GA](examples/compose_ta_ga.png) |
| Deleted | GG | [Skip CC](examples/compose_skip_cc.png) |
| CC | Deleted | [Skip GG](examples/compose_skip_gg.png) |
| Deleted | Deleted | [Skip both sites](examples/compose_skip_both.png) |

![Two adjacent replacements joined directly](examples/compose_ag_tc.png)

![A single edge skips both adjacent deletions](examples/compose_skip_both.png)

### Replacing or deleting an inclusive interval

Pass a `(start, end)` tuple as the span. For a locus, use `(locus.start, locus.end)`.
The tuple is one argument. Each endpoint can be a `Position` or `SuperPosition`,
and both bases are **included**. For one base, pass a single `Position`, as in
`graph.replace(graph[2], "A")` or `graph.add_bypass(graph[2])`.
Give the positions and the replacement sequence in reading order on the same strand.
Use `graph.region(text)` or `annotation.locus` to get a locus from a region or feature.

```python
hit = graph.locus(0, 5)
interval = (hit[2], hit[4])
replacement = graph.replace(span=interval, sequence="AC").locus
graph.delete((replacement.start, replacement.end))
```

The endpoints of a saved locus select the current subgraph between its first and last bases.
Both endpoints must still exist. An intervening insertion or alternative added
since the locus was saved is included. A search hit or returned locus kept across later edits can
therefore cover more sequence than it read when it was created. To leave that sequence in place,
edit the pieces on either side of it separately. Region string coordinates remain half-open.

Every route into the interval must enter at a start and every route out must
leave at an end. To edit one branch of a fork, choose the first and last bases
on that branch. Including the shared upstream base while ending on just one arm
would disconnect the other arm, so Gen rejects that selection.

```python
# Replace both alternatives of a column, leaving neighboring columns intact.
starts = first.start | second.start
ends = first.end | second.end
replacement = graph.replace((starts, ends), "ACGT")
```

Parallel alternatives can be selected together even if each start only reaches
its own end. Choose at most one start and one end per route.
All selected entries and exits share one replacement or connect directly on
deletion. If any entry could not previously reach an exit, both operations
can introduce new routes.
Edit isolated arms separately when the pairing matters. See the
[replacement and deletion plots](examples/junction_selection.ipynb).

To edit through a graph end, choose the outermost base as the endpoint.
`graph.start` and `graph.end` select the outermost bases of a nonempty
graph. `graph.source` and `graph.sink` are outside the sequence. When several routes begin
or finish the graph, such as a library with alternative final parts, the result is a
`SuperPosition` covering every first or last base, so one edit reaches all of them:

```python
# final1 and final2 are the loci of two alternative final parts.
graph.delete((final1.start | final2.start, graph.end))
```

To delete every prefix through a shared midpoint, use
`graph.delete((graph.start, midpoint))`. The midpoint is included and
must lie on every affected route. To stop just before that base, pass
`(graph.start, midpoint - 1)` when the prefix is nonempty.

### Choosing connections for an insertion

Think of the connections as a matrix with sources as rows and destinations as
columns. `after` selects whole rows, `before` selects whole columns, and specifying
both selects their intersection. The positions must read on the same strand.

```python
# Insert on just the connection from a to b, preserving other branches.
tag = graph.insert("ACGT", after=a.end, before=b.start)
```

Each named position needs at least one adjacent match on the opposite side.
An unmatched position raises `ValueError` even if other pairs are adjacent.
A single inserted node then connects every selected source to every selected
destination. Try joining two parallel routes. Initially the middle of the graph
reads either `CCGG` or `TTAA`.

```python
graph = repo.import_sequence("AGCCGGCT", name="parallel", sample="branches")
original = graph.locus(2, 6)
alternative = graph.add_variant((original.start, original.end), "TTAA").locus
tag = graph.insert("N", after=original[1] | alternative[1])
assert sorted(map(str, graph.all_sequences())) == [
    "AGCCNAACT", "AGCCNGGCT", "AGTTNAACT", "AGTTNGGCT"
]
```

`tag.locus` refers to one N on all four routes. Either prefix can
now lead to either suffix. Using `add_insertion()` would also keep
the two untagged routes. To keep the pairings independent, make separate calls
on the original and alternative arms. Inserting at successive sites on one
route also requires separate calls because sharing a node would create a cycle.

Edits apply one after another, and each one connects the blocks that are neighbors
at that moment. Two adjacent variants therefore give four combinations, and an
insertion between them can change just one.

```python
graph = repo.import_sequence("AACCGGTT", name="demo")
bases = graph.locus(0, 8)
left = graph.add_variant((bases[2], bases[3]), "TT").locus.end
right = graph.add_variant((bases[4], bases[5]), "AA").locus.start

before = set(map(str, graph.all_sequences()))
graph.insert("N", after=left, before=right)
assert set(map(str, graph.all_sequences())) == (before - {"AATTAATT"}) | {"AATTNAATT"}
```

A second `add_insertion()` with the same `after=` position reads in front of the
first one, and with the same `before=` position it reads behind it. Each insertion
also keeps a route of its own. The reverse order is not added.

Use `replace` for an interval with intervening bases.

See [Choosing connections in a 3×3 grid](examples/junction_selection.ipynb).

## 5. Annotations and translation

`repo.import_annotations(filename, format=None, index=None, name=None, message=None)` records an
annotation file. Gen can infer GFF, BED, and GenBank formats from the filename and detect a
neighboring tabix index. Use the exact graph name and check `graph.annotations` for matches.
GFF and BED coordinates follow the current path when the track is read. An upstream edit or
a call to `set_path()` can change which bases those coordinates select.

`graph.get_annotation(name, kind=None, track=None)` returns the one annotation with that name.
Names can repeat within a graph, so it raises a `ValueError` that lists the candidates when several
match; `kind` and `track` narrow the choice. `graph.get_annotations(name=None, kind=None,
track=None)` returns every match as a list, for example `graph.get_annotations(kind="CDS")`.

`graph.add_annotation(target, name, track="default")` persists an annotation over a
nonempty `Locus`. `Annotation` exposes `id`, `name`, `track`, `locus`, and optional
metadata. `kind` is the feature type from a GenBank feature key or GFF type column, such as
`"CDS"`. It is `None` for BED features and for `graph.add_annotation()`. Construct
`gen.Annotation(locus, name)` for an in-memory annotation, for example to pass to a widget; use
`graph.add_annotation()` to persist it.

### Translating a graph

`graph.translate(start=None, *, strand=None, frame=0, codon_table=1, name=None,
output_collection=None)` stores a new protein graph in the same sample. Its default name is
`"{graph.name} (protein)"` and it defaults to the DNA graph's collection.

```python
protein = graph.translate()
reverse = graph.translate(strand="reverse", name="reverse protein")
gene = graph.get_annotation("bla", kind="gene")
product = graph.translate(start=gene.locus.start, name="Bla")
```

With no start, translation includes every initial branch. Use `strand="reverse"` to read
from the opposite graph boundary. With a single `Position`, translation includes that base
and follows its strand, so omit `strand`. For example, `start=graph[0]` selects the first
base of the current path, which can exclude alternative first bases. A `SuperPosition`,
`graph.source` and `graph.sink` cannot serve as a starting base.

Each reachable route runs to its own first in-frame stop (included as `*`) or the graph
boundary. A frameshift can change where a route stops. An annotation's end places no limit
on translation. For GFF and BED features, use `feature.locus.start` just as for stored
annotations. This selects the first base in locus reading order. Translation does not splice
segments or infer a reading frame from feature metadata.

On a circular graph, translation stops at the stored path boundary if it reaches
that boundary before a stop codon. It does not wrap across the origin. Any other
cycle in the selected routes raises an error before translation writes a protein.

`frame` is the number of bases already read in the initial codon. Values 0, 1 and 2 skip
0, 2 and 1 leading bases respectively. `codon_table` selects an NCBI genetic code.

### Reverse translation

Install DNA Chisel with `python -m pip install "gen[codon]"`. To check the
installation, run `python -c "import gen.codon_optimization"`. A plain
`import gen` works without DNA Chisel. Both methods below raise `ImportError`
with the install command if DNA Chisel is missing.

- `protein.reverse_translate()` returns a new DNA graph.
- `protein.reverse_translate_with_paths(paths)` returns the graph and a
  list of DNA `Locus` objects in input order. Pass an iterable of nonempty,
  live forward loci from this graph. Slices and duplicates are allowed.

Both methods preserve all live variants and store only the reference as
a named path. Projected loci stay in memory. Keep them with their labels
because `dna.all_sequences()` returns distinct `Sequence` objects sorted
by their bases and can include combinations you did not select.

Both accept the same keyword-only options. The destination defaults to
the same sample and collection with the name `"<source> (DNA)"`. Use
`name` and `output_collection` to change the destination. The NCBI
`codon_table` (default 1) determines which codons encode each residue.
Use `CodonOptimize` in `objectives` to express preferences among synonymous
codons. Pass required conditions in `constraints`. Use `seed` to reproduce a run.

The [*Pichia pastoris* notebook](examples/pichia_codon_optimization.ipynb)
traces three numbered paths from an 80-member GFP library through reverse
translation. It uses three seeds, applies synthesis constraints and places
all 240 DNA paths in one pIB4 graph.

#### Reverse translate a protein library for yeast

This toy library has three choices at residue 6 and two at residue 9,
including the original residues. Keep the `Allele` objects from
`add_variant()` and compose all six combinations so every path gets
checked. A6V and A6T are alternatives at the same position.

The example uses three synthesis constraints. Each path must avoid
XbaI sites, have 30–70% GC overall and contain no run of six or more
identical bases. Adjust these illustrative limits to your requirements.
`CodonOptimize(species="s_cerevisiae")` favors common synonymous codons
in *Saccharomyces cerevisiae* while respecting the constraints.

```python
import gen
from gen.codon_optimization import AvoidPattern, CodonOptimize, EnforceGCContent

repo = gen.Repository("library-example")
with repo.transaction("Reverse translate a toy protein library for yeast"):
    protein = repo.import_sequence("MSRKKAGWP", name="library", sequence_type="AA")
    reference = protein[:]
    a6v = protein.add_variant(reference[5], "V")
    a6t = protein.add_variant(reference[5], "T")
    p9s = protein.add_variant(reference[8], "S")
    selections = {
        "A6V/P9S": [a6v, p9s],
        "A6T/P9S": [a6t, p9s],
        "A6V": [a6v],
        "A6T": [a6t],
        "P9S": [p9s],
        "reference": [],
    }
    protein_paths = protein.compose_many(list(selections.values()))
    dna, dna_paths = protein.reverse_translate_with_paths(
        protein_paths,
        constraints=[
            AvoidPattern("XbaI_site"),
            EnforceGCContent(mini=0.30, maxi=0.70),
            AvoidPattern("6xA"),
            AvoidPattern("6xC"),
        ],
        objectives=[CodonOptimize(species="s_cerevisiae")],
        seed=42,
    )
    by_label = dict(zip(selections, dna_paths, strict=True))
    assert by_label["reference"] == dna[:]
    assert len({path.sequence for path in dna_paths}) == 6

print(protein.plot(renderer="text", detail="full"))
print(dna.plot(renderer="text", detail="full"))

for label, source in zip(selections, protein_paths, strict=True):
    print(label, source.sequence, by_label[label].sequence)
```

**Protein** with three choices at residue 6 and two at residue 9

```text
         ╭─t─╮
         │   │    ╭─s──╢
         ├─v─┤    │
         │   │    │
╟──msrkk─┴─a─┴─gw─┴─p──╢
```

**DNA** with the same two forks and one codon per alternative

```text
                   ╭─act─╮
                   │     │
                   ├─gtt─┤
                   │     │
╟──atgtctaggaaaaag─┴─gct─┴─ggttgg─┬─cca──╢
                                  │
                                  ╰─tct──╢
```

The S branch appears above the reference in the protein plot and its
TCT codon appears below in the DNA plot. Use the labels to match paths.

With no location, `AvoidPattern` checks both strands by default. The
two homopolymer patterns therefore cover T and G runs too. The
`_site` suffix selects an enzyme pattern for Gen's extra graph-wide
check. GC and homopolymer checks cover all six combinations here
because we supplied them all.

#### Override a custom codon preference with a constraint

Keep each point mutation as an `Allele` so it can appear alone and in
combination. Both alternatives have two synonymous codons. The example
prefers `TTT` for F, but that would create the forbidden `ATGTTT` across
the first junction. The hard constraint forces `TTC` instead. For N the
objective can choose its preferred `AAC`.

```python
import gen
from gen.codon_optimization import AvoidPattern, CodonOptimize

repo = gen.Repository("example")
with repo.transaction("Reverse translate selected protein variants"):
    protein = repo.import_sequence("MKKW", name="toy", sequence_type="AA")
    reference = protein[:]
    k2f = protein.add_variant(reference[1], "F")
    k3n = protein.add_variant(reference[2], "N")
    # Solve both new codons together before checking the single variants.
    selections = {"both": [k2f, k3n], "K2F": [k2f], "K3N": [k3n], "original": []}
    protein_paths = protein.compose_many(list(selections.values()))

    usage = {
        "M": {"ATG": 1.0},
        "K": {"AAA": 0.1, "AAG": 0.9},
        "F": {"TTT": 0.8, "TTC": 0.2},
        "N": {"AAT": 0.3, "AAC": 0.7},
        "W": {"TGG": 1.0},
    }
    dna, dna_paths = protein.reverse_translate_with_paths(
        protein_paths,
        constraints=[AvoidPattern("ATGTTT", strand=1)],
        objectives=[CodonOptimize(codon_usage_table=usage)],
        seed=42,
    )

for label, source, result in zip(selections, protein_paths, dna_paths, strict=True):
    print(label, source.sequence, result.sequence)
```

```text
both MFNW ATGTTCAACTGG
K2F MFKW ATGTTCAAGTGG
K3N MKNW ATGAAGAACTGG
original MKKW ATGAAGAAGTGG
```

The example uses zero-based positions for the edits and one-based residue
numbers in the labels. To collect just the DNA strings in selection order,
use `[path.sequence for path in dna_paths]`.

#### Which paths get checked?

Gen optimizes the current path first. If there is no live current path,
Gen prefers chromosome-zero edges, then fewer edges. It processes supplied
loci in order, optimizing all new codons on each route together. Earlier
assignments stay fixed. Order can affect the result, and Gen does not
backtrack. Each distinct combination must pass the hard constraints, even
when every codon is already fixed. Identical routes reuse a successful check.

Gen then checks complete routes for any remaining live residues and deletion
bypasses. A bypass can change length or create a junction without adding
residues. Passing an empty list uses the same representative routes as
`reverse_translate()`.

Gen treats a partial locus as a truncation. It retains selected alternatives,
fills in compatible reference flanks where possible, and clips the DNA only
when returning the locus. Specification locations use DNA coordinates on
the complete route. When the same locus could also describe a complete
route via a terminal deletion, Gen checks that complete route.

Only whole-sequence `AvoidPattern` constraints with `EnzymeSitePattern`
(such as `AvoidPattern("FokI_site")`) get an additional graph-wide check,
including junctions on unselected combinations. Plain DNA motifs, repeated
k-mers, homopolymers, local enzyme restrictions and other hard constraints
apply to the reference, supplied routes and generated representatives.
Objectives guide optimization and receive no graph-wide check.

A failed check rolls back the operation, leaving no derived graph.

#### Reproduce a run or vary the starting codons

DNA Chisel randomizes the starting codons for each backing node and can
also use random search during optimization. Both methods accept `seed`
as an integer from 0 to 4,294,967,295. Reuse it with the same inputs and
dependency versions to replay a run. Omit it or pass `seed=None` for a
fresh attempt. Different starts can still converge to the same result.

Gen uses `EnforceTranslation` on each nonempty route and `AvoidChanges`
to keep previously assigned codons fixed. Gen makes one attempt per call.
It restores NumPy's global random state on exit, including when optimization
fails. Avoid concurrent draws from that global generator during the call.

## 6. Derive and assemble graphs

- `graph.subgraph(new_sample, start, end, *, relabel_nodes=False)` copies every route
  from a selected start to a selected end into a new sample. Forward `Position` and
  `SuperPosition` endpoints are inclusive. Use `None` to extend to either graph boundary.
  Two integers select a half-open range on the current path. Each endpoint must be
  on a selected route. The copy has a current path if the source path crosses both
  boundaries. By default it shares nodes and inherits annotations. With
  `relabel_nodes=True`, it gets fresh node IDs, unchanged sequence hashes and
  coordinates, and its own stored annotations clipped to the selected bases.
- `graph.chunks(breakpoints, *, new_sample=None, new_name=None)` returns one graph per
  piece in traversal order. The entire split is recorded in one transaction.
- `graph.splice(donor, span=None, *, before=None, after=None)`
  inserts all donor routes or replaces the region strictly between two flanks.
  Omit `span` to use the whole donor. For an inclusive `(start, end)` span, Gen
  resolves every forward `Position` or member of a `SuperPosition` on the donor.
  If any coordinate is missing the entire operation fails.
  The endpoints must enclose
  all affected routes, as for `replace` and `delete`. For example,
  `graph.splice(source, (source[1], source[3]), before=graph.sink)` appends bases 1
  through 3 and their alternatives without creating a sample. Stored annotations
  are clipped to the selected interval. Both graphs must belong to the same repository.
  Gen reuses donor nodes. If any selected donor position is also
  present on a retained part of the destination, Gen copies the entire selection
  with fresh node IDs and independent stored annotations. This check compares
  node IDs and coordinates across all routes, regardless of graph name.
  A two-sided splice excludes the region it replaces from the check.
  `graph.splice(graph, (graph[1], graph[3]), before=graph.sink)` appends a copy
  of three bases from the same graph.
  Each left position must reach every right position. The flanks must enclose all
  affected routes. Supply one side to
  insert the fragment next to it.
  With only `after=`, all selected positions must have the same set of immediate
  successors in the graph. With only `before=`, they must have the same set of
  immediate predecessors. The DNA sequences can differ.
  Splicing returns `None`. If the current path crosses the splice site, it
  follows the fragment's current path. If the fragment has no designated path
  or the source path misses either endpoint, this update raises `ValueError`.
  Off-path splices and splices into graphs without
  a current path require no designated path in the fragment.
- `graph.add_subgraph(donor, span=None, *, before=None, after=None)`
  accepts the same donor and flanks as `splice` and adds an alternative. The
  original routes remain available even if the donor has no current path.
  Because every destination position remains, any shared position triggers a
  copy.
- `repo.stitch(parts, new_sample, new_region)` joins `SequenceGraph` or `Locus` parts end to end
  into a new graph. Pass a locus directly as a part. Its selected route contributes to the
  new current path, and the graph retains all variants inside its bounds. Parts must be from
  one collection, forward strand, and non-overlapping; graph parts need a current path.
  Each part's stored annotations are copied, clipped to the sequence it contributes; a
  feature spanning two parts becomes one piece per part.
- `graph.circularize()` closes a linear assembly in place after stitching or
  splicing. It joins every last base to every first base and marks the graph
  as circular in one operation. The current path keeps its original start,
  sequence and coordinates. Calling it again on a fully closed graph raises
  `ValueError` without adding another operation.

```python
construct = repo.stitch([left, right], "assembly", "construct")
construct.circularize()
```

Use `connect()` for selected pairs of ends. Even a connection from the last
base to the first leaves the graph's circular marker unchanged.

### Working on a subgraph

To copy two parallel arms and keep each route intact, combine their start and
end positions separately. Fresh node IDs let you insert the copy into its source.

```python
starts = first.start | second.start
ends = first.end | second.end
graph.add_subgraph(graph, (starts, ends), before=graph.sink)
```

To edit part of a graph and put it back, extract it with shared nodes.
Save the original flanks first. They sit just outside the extracted span, so
the splice still works after the piece has lost both endpoints.

```python
left, right = graph[3], graph[12]
piece = graph.subgraph("design", 4, 12)
piece.replace((piece[1], piece[2]), "AT")
piece.add_insertion("TT", after=piece[4])
graph.splice(piece, after=left, before=right)
```

The splice replaces everything currently between the flanks, including later
changes there. Use `graph.source` or `graph.sink` as the flank for a piece that
reaches the start or end of the graph.

Shared-name pieces with shared nodes inherit the original annotations. Their
identities survive a join without stitching. Renamed chunks and relabeled
subgraphs get independent annotation copies. A clipped copy permanently
carries `..` on each missing end in feature reading order, as in `..gene`,
`gene..` or `..gene..`. Returning a clipped copy keeps it separate from
the original annotation.

To give a component independent nodes and annotations, request them when
extracting it. Both splice methods handle node identity automatically.

```python
piece = donor.subgraph("independent", 4, 12, relabel_nodes=True)
graph.splice(piece, before=graph.sink)
```

### Split a graph into named pieces

For circular graphs, `subgraph()`, `chunks()` and loci passed directly to
`repo.stitch()` use the linear path from the first base to the last. The pieces
omit the closing links, so stitching nonoverlapping chunks in order yields a
linear copy. The source stays circular.

Supply one kind of breakpoint in traversal order. Integer offsets count from zero
on the current path. A forward `Position` starts the next piece. A nonempty forward
`Locus` defines the entire region shared by adjacent pieces. Overlaps must be
unbranched, disjoint and in separate samples. Choose boundaries shared by all
routes to retain every alternative. A route bypassing a cut can be omitted.

Each list of identifiers must have one entry per piece. Two breakpoints produce
three pieces, and an empty list produces one. A string for `new_sample` selects
one shared sample. A one-element list is valid only for a single piece.
Python uses identifiers exactly as supplied.

```python
# Keep the original graph name and inherit annotations from the parent sample.
pieces = graph.chunks([4, 8], new_sample=["S1", "S2", "S3"])

# Give each piece a new graph name in one sample.
names = ["left", "middle", "right"]
parts = graph.chunks([4, 8], new_sample="components", new_name=names)

# On AAAACCCCGGGG, share two Cs and then three Gs.
regions = [graph.locus(4, 6), graph.locus(8, 11)]
left, middle, right = graph.chunks(regions, new_sample=["A", "B", "C"])
# AAAACC, CCCCGGG, GGGG
```

Omit `new_sample` to create named graphs in the original sample. Supply both lists
to choose each destination independently. Each sample and graph name pair must
be available. Renamed pieces copy intersecting database annotations, clipped to
their bases. Later source annotations propagate only to same-name descendants.

For regular cuts, pass integer offsets such as `range(500, 2501, 500)`. Use locus
slices for overlaps. The CLI supports fixed sizes and numbered names.

## 7. History, branches, and remotes

Every change is recorded as an operation in the repository database. This history lets you inspect
what happened, reset to a specific point in time, or check out a new branch from that point.
`repo.get_operations(branch=None, limit=None)` lists operations from newest to oldest. History
methods operate on the current checkout unless a branch is specified. `repo.branches`
lists branches by name. `repo.current_branch` returns the current `Branch`. `create_branch(name, start=None)`
creates a branch at HEAD or at a specified operation. `checkout(branch, *, create=False,
exist_ok=False)` switches branches and can create a branch at HEAD. `delete_branch(branch)` removes
one. Branch arguments can be names or `Branch` objects.

`merge(branch)` merges another branch. `apply(operation)` applies an operation and `reset(operation)` moves the
current branch to one; each accepts an operation, `HashId`, or hash string. `Branch` exposes its
name, tracked remote, current/dirty flags, and head hash. `Operation` exposes committer, email, date,
message, head status, id, and parent id.

Use `repo.transaction(message=None)` or `graph.transaction(message=None)` to group edits for a
repository. A successful context exit commits once. Its message comes from an explicit
`transaction.commit(message)`, the context message, or the remaining operation messages joined in
creation order; raw SQL-only changes use `Update repository`. `transaction.rollback()` and exceptions
roll back the scope. Nested contexts use SQLite savepoints, and only the outermost commit creates a
history entry.

A remote is another repository that you can fetch changes from or push changes to. Configure
remotes with `add_remote(name, url)`, `remove_remote(remote)`, `set_default_remote(remote=None)`,
and `set_branch_remote(remote=None)`. `repo.remotes` and `repo.default_remote` inspect the setup.
`push(remote=None, branch=None, force=False)`, `pull(remote=None, branch=None)`, and
`fetch(remote=None, branch=None)` accept remote and branch names or objects. `fetch()` updates the
remote-tracking reference without switching the checkout. Push, pull, and fetch use the CLI's
authentication and asset-transfer behavior.

## 8. Files, assets, and exports

`repo.add_file(filename, message=None)` stores a file as a repository asset without importing it
as sequence data. `repo.get_assets(branch=None)` lists committed assets from the current branch or
a requested branch. `repo.get_working_assets()` overlays current pending additions and replacements
on the committed materialized view. `Asset` exposes a snapshot `id`, original `name`, and stored
`path`; `asset.save_as(destination, overwrite=False)` writes a named readable copy.

Export methods are called on a `SequenceGraph`, but they export the sequence graphs in that graph's
sample and collection. `graph.export_fasta(filename, all_sequences=False)` writes current paths by
default. Pass `all_sequences=True` to write the distinct sequences. `graph.export_gfa(filename,
node_max=None)` writes the sample's graph structure, optionally splitting long nodes.
`graph.export_genbank(filename)` writes current paths with stored annotations that project
onto them. It omits tracks attached through `repo.import_annotations()`. Repository-level
export helpers also support selecting a sample and collection, but they are internal and not part
of the public Python API.

## 9. Plot and navigate

`graph.plot(...)` and `sample.plot(...)` generate a visual representation of the graph. The
`renderer` argument chooses which:

- `renderer="widget"`, the default in Jupyter, returns an interactive widget. It needs a live Jupyter
  kernel and the `jupyter` extra (`pip install gen[jupyter]`); without them it raises an error that
  names the other renderers.
- `renderer="text"`, the default everywhere else, returns a drawing in characters, to print in a terminal, a script or an AI
  agent's session.
- `renderer="image"` returns a PNG image, which notebooks display and `save_png(path)` writes to a file.

The widget and the text drawing share methods such as `go_to()`, `show()`, zoom, scrolling,
highlight controls, and annotation-track visibility. Plot options include viewport size,
annotation colors, graph detail, whether to show edit history (`show_history`), and whether to lay the current path
out as one straight row (`align_path`, on by default; `align_path=False` restores the centered layout).

| Size option | Widget | Text | Image |
| --- | --- | --- | --- |
| `font_size` (8 to 24 pixels, default 13) | smaller text fits more of the graph | ignored | ignored |
| `cols` | widest the widget may get; it otherwise fills the notebook cell, and never exceeds it | width, default 60 | canvas width before cropping, default 400 |
| `rows` | height; otherwise near a 16:9 aspect ratio | height, default 24 | canvas height before cropping, default 400 |

To see more of a graph in the widget, lower `detail` or `font_size`, or move with `go_to`; leave `rows`
and `cols` alone.

`plot(go_to=target)` navigates before returning, with any renderer, using the same target types as widget navigation.

Widgets support `go_to(target, center=True)` and `show(target, color=None, center=True)` for
positions, loci, annotations, or supported region targets. By default the target is centered, taking
the middle of a locus or annotation; `center=False` places its start against the left edge. Both leave the cursor on the target,
and `show` highlights it in the theme's highlight color unless `color` is given. They also expose zoom (minimal, normal with annotation names hidden, normal with names shown, full sequence), `show_labels()` and `hide_labels()` for annotation names at normal zoom (plots open with names shown; the full-sequence view always shows them), scrolling,
page navigation, refresh, highlight clearing, cursor visibility (`hide_cursor()`, `show_cursor()`), path visibility, and annotation-track controls such
as `show_track(name)`, `hide_track(name)`, `hide_all_tracks()`, and `tracks`.
`save_png(path, cols=None, rows=None)` writes the current view to a PNG file, with its highlights, and
works without the `jupyter` extra. Each omitted dimension uses the widget's current viewport size.
To write more of the graph than the view shows, use `plot(renderer="image").save_png(path)`, which
lays out as much as its canvas holds. For a sample, it renders the first sequence graph.
PNGs are cropped to a one-cell margin and drawn at twice the screen resolution with smooth Bézier
edges, and notebooks show them at their logical size.

## 10. Common value types

- `HashId` identifies stored objects; it supports equality, hashing, string conversion, and
  `to_bytes()`.
- `Node` exposes its sequence and length.
- `Remote` exposes its name and URL.
- `Asset`, `Annotation`, `Branch`, `Operation`, `Sample`, and `SequenceGraph` are returned by the
  repository or graph methods described above.

