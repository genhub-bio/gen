# Designing sequences

Before editing, read this page and [Graph positions and search](positions.md) in full.
For extraction, chunking, stitching or splicing, also read [Splitting and joining graphs](assembly.md).

## Workflow

1. Import the starting sequence (`files.md`). For an experiment, create a branch (`version-control.md`).
2. Open `with repo.transaction("what this design does") as transaction:` and do steps 3 to 6
   inside it, so the design is one history entry or, if anything fails, none.
3. `sample.copy("design")` so the parent stays intact, then select the graph by name, e.g. `design["vector"]`.
4. Locate the target with a region, search or annotation. Check which routes share it.
   At a fork, choose a shared position to affect all routes or a branch-specific position
   to edit one alternative.
5. Choose the edit by intent from the table below. Keep any returned `Allele` for
   follow-up edits, annotations and comparisons.
6. Read back as strings (`locus.sequence`, `graph.region(...).sequence`,
   `graph.all_sequences()`) and `assert` what you expect. An exception leaving the block discards the design.
   While still trying things out, end the block with `transaction.rollback()`. Once it is right,
   rerun without the rollback for automatic commit. Use `transaction.commit("...")`
   as the last line to override the message.
7. Export after the block has committed.

Use `replace()`, `insert()` and `delete()` for sequence changes from a single base
to a multi-site design. Never leave Gen to edit a string.

## Copy and edit

```text
sample.copy(new_name, message=None)
graph.replace(span, sequence)
graph.delete(span)
graph.insert(sequence, *, before=None, after=None)
graph.add_variant(span, sequence)
graph.add_bypass(span)
graph.add_insertion(sequence, *, before=None, after=None)
```

`copy()` returns a new `Sample` in the same collection, retaining the parent's
graphs and annotations for independent editing. Choose an unused sample name.
Pass a single `Position` or a pair of inclusive endpoints for `span`. For a region,
search result or annotation, get a locus first and use `(locus.start, locus.end)`.

The six sequence edits return a hashable `Allele`. Read `.locus` for introduced
sequence. Deletions and bypasses record the requested `.span`, even when a neighboring deletion
changes the stored connection. A single position becomes `(p, p)`. The unused
property is `None`. Use `repo.transaction("message")` to group changes and set
the history message. See [version-control.md](version-control.md).

```python
# The parent sample has a graph named vector with sequence AAAACCCCGGGGTTTT.
source = repo.get_sample("parent")
with repo.transaction("Replace the motif in design"):
    design = source.copy("design")
    graph = design["vector"]
    replacement = graph.replace((graph[4], graph[7]), "ACAC").locus
    assert replacement.sequence == "ACAC"
    inserted = graph.insert("GG", after=replacement.end).locus
    assert inserted.sequence == "GG"
    graph.delete((inserted.start, inserted.end))
    assert graph.region("vector:0-16").sequence == "AAAAACACGGGGTTTT"
    assert source["vector"].region("vector:0-16").sequence == "AAAACCCCGGGGTTTT"
```

### Choose an edit

| Intent | Call |
|---|---|
| change one base | `graph.replace(p, "A")` |
| replace an inclusive interval | `graph.replace((starts, ends), "AC")` |
| remove an inclusive interval | `graph.delete((starts, ends))` |
| tag one connection at a fork | `graph.insert("AC", after=left, before=right)` |
| tag every outgoing connection | `graph.insert("AC", after=left)` |
| replace a named feature | `graph.replace((annotation.locus.start, annotation.locus.end), "AC")` |
| keep the original and add an option | `add_variant`, `add_insertion` or `add_bypass` |
| close every end to every start and mark the graph as circular | [`graph.circularize()`](assembly.md#does-an-existing-graph-own-the-result) |
| allow a direct pairing between existing positions | [`graph.connect(after=left, before=right)`](#edit-direct-connections) |
| remove a direct pairing without joining its flanks | [`graph.disconnect(after=left, before=right)`](#edit-direct-connections) |
| replace a span or insert a library | [import into a separate sample, then splice](assembly.md#replace-a-span-or-insert-a-library) |
| apply many changes from a file | `update_with_*` in `files.md` |

For `graph.insert()`, `before` and `after` are keyword-only and each accepts a `Position`
or `SuperPosition`. Give one side to select every neighboring connection, or both to
select existing connections between two sets. With both sides supplied, each named
position needs at least one adjacent match in the opposite set. All positions must
read on the same strand. Use `after=graph.source` to prepend and `before=graph.sink`
to append. `after=graph.start` inserts after the first base instead.

Suppose the only connections are A → X and B → Y. One `SuperPosition` acts as
one boundary. The following call creates four routes through a single editable
locus, including A → ACGT → Y and B → ACGT → X. With `add_insertion()` the two
untagged routes also remain.

```python
sources = a.end | b.end
with graph.transaction("Tag both branches through one shared locus"):
    tag = graph.insert("ACGT", after=sources)
```

To preserve the two original pairings, start from the unedited graph and use
separate calls. A transaction can group them into one history entry while each
tag keeps its own locus. Successive sites on the same route also need separate
calls because sharing a node would create a cycle.

```python
sources = a.end | b.end
with graph.transaction("Tag both branches"):
    for left in sources.positions:
        graph.insert("ACGT", after=left)
```

Inserting beside the original sequence of a stacked replacement leaves the
alternative unchanged.

For an inclusive interval, pass `(start, end)` as one target to replace or delete.
Each endpoint can be a `Position` or `SuperPosition`. Give the endpoints in reading
order on the same strand. For example, `graph.delete((graph.start, midpoint))`
removes all prefixes through a shared midpoint. Passing a locus’s endpoints selects everything currently
between them, including changes made since the locus was saved. The saved locus itself
still names its original bases. Given two exclusive flanks, `graph.span_between(after, before)`
returns the inclusive endpoint pair inside them and raises `ValueError` for adjacent flanks.
Every route must enter through a start and leave through an end. To edit one fork arm,
keep both endpoints on that arm. To edit all alternatives, see the column walk in
[positions.md](positions.md). Select at most one start and one end on each route.
Check the flanks before editing several branches together. Replacement uses one shared
node and deletion joins each entry to every exit. Both can add previously missing
combinations. Use separate edits on isolated arms
when their pairings must be preserved.

Edits read sequence on the target strand, so replacement on a reverse locus uses the
reverse-oriented sequence. Insertion after a reverse position follows that strand's reading
direction. Targets must remain present in the edited graph; canonical locus identity survives
node splitting but does not make deleted bases valid targets. Re-query current sequence when
necessary.

`add_variant`, `add_insertion`, `add_bypass` and `add_subgraph` keep original routes
and leave the current path unchanged. Use `graph.all_sequences()` for small graphs
or export FASTA with `all_sequences=True` to inspect alternatives. Use `replace`, `insert`, `delete` and
`splice` to supersede the selected routes.

## Edit direct connections

Prefer a sequence edit when it expresses the change, including when a
`SuperPosition` selects several branches. Use `connect()` and `disconnect()`
when you need to change which existing positions can directly follow one another.

- To offer a route that skips a span, use `add_bypass(span)`. It returns an
  `Allele` for `compose()`. Use `connect()` to join two positions directly,
  even on separate branches.
- To remove a span and join its flanks, use `delete(span)`. Use `disconnect()`
  to cut a direct connection without creating a bypass.

For example, two adjacent library columns allow four pairings. To exclude only
A → Y, cut the connection between those parts. A still pairs with X and B still
pairs with Y.

```python
columns = [
    [gen.Sequence("A", "AA"), gen.Sequence("B", "CC")],
    [gen.Sequence("X", "GG"), gen.Sequence("Y", "TT")],
]
with repo.transaction("Exclude only the A to Y pairing"):
    library = repo.import_library("pairs", columns, sample="pairs")
    left = library.get_annotation("A").locus.end
    right = library.get_annotation("Y").locus.start
    library.disconnect(after=left, before=right)
    assert {str(s) for s in library.all_sequences()} == {"AAGG", "CCGG", "CCTT"}
```

To restore A → Y, call `library.connect(after=left, before=right)`. Check
[which routes share the connection](positions.md#selecting-a-single-connection)
before editing, especially if you imported with `merge_ends=True`.
For parts separated by other columns, see [Keep distant parts paired](#keep-distant-parts-paired).

Both methods leave `graph.current_path` unchanged, even if you cut a connection
it uses. Check `graph.all_sequences()` on small graphs to see which sequences
remain. Use `graph.set_path(path=locus)` to select a complete forward route
for indexing and default FASTA export.

## Annotations

```python
with graph.transaction("Annotate the motif"):
    annotation = graph.add_annotation(locus, "motif", track="motifs")
    assert annotation.locus == locus
ad_hoc = gen.Annotation(locus, "temporary label")
```

`graph.annotations` returns database and attached-file annotations together.
`graph.add_annotation(target, name, track="default")` accepts a nonempty `Locus` and returns a persisted `Annotation`,
recording an operation. `gen.Annotation(locus, name)` constructs an ad-hoc annotation, not a
persisted feature. Use it as a temporary highlight or take its locus endpoints for an edit. Annotations from
GFF, BED or GenBank files are loaded with `repo.import_annotations()` (`files.md`).

Get one annotation with `graph.get_annotation(name, *, kind=None, track=None)`. Names often repeat,
such as a gene and its signal peptide, so it raises a `ValueError` listing the candidates unless
exactly one matches; add `kind="gene"` or `track=` to choose. `graph.get_annotations(name=None, *,
kind=None, track=None)` returns every match as a list. Do not take the first match of a loop over
`graph.annotations`.

Annotation fields: `.name`, `.kind` (feature type such as `"CDS"`, or `None`), `.id` (`HashId`),
`.locus`, `.track`, `.metadata`. `.kind` comes from GenBank feature keys and GFF types, with case
kept as in the file; BED features have none. `.metadata` is `None` for features of files loaded
with `repo.import_annotations()`. Annotations hash by id and compare by id and location. Use `.locus.sequence` to inspect feature sequence, and
use the endpoints of its locus as an edit target.

```python
promoter = graph.get_annotation("promoter")
print(promoter.locus.sequence)
with graph.transaction("Replace the annotated promoter"):
    graph.replace((promoter.locus.start, promoter.locus.end), "TTGACA")
```

## Translation

```python
# This graph has a single gene feature named bla.
with graph.transaction("Translate the graph and its selected gene"):
    protein = graph.translate()
    feature = graph.get_annotation("bla", kind="gene")
    product = graph.translate(start=feature.locus.start, name="Bla")
```

`graph.translate(start=None, *, strand=None, frame=0, codon_table=1, name=None, output_collection=None)`
creates a protein `SequenceGraph` with the same sample name, in the source collection by default.
Omit `start` to translate from every starting branch, with `strand="reverse"` to read from the
opposite end. A single `Position` supplies both the first base and the strand, so omit `strand`
when giving `start`. Each branch runs to its own first in-frame stop (included as `*`) or the
graph boundary, even beyond the end of the feature. Translation does not splice feature segments.

For protein to DNA, see [Codon optimization](codon-optimization.md) for the
optional dependency and a [protein library example](codon-optimization.md#reverse-translate-a-protein-library-for-yeast).

## Combinatorial libraries

If you intend to build the library, [plan the assembly](assembly.md#plan-a-library-assembly)
while choosing the columns. Their shared ends determine where the graph can be split
across all alternatives.

```text
repo.import_library(library_name, parts_list, sample=None, collection=None, *, merge_ends=False, annotate_parts=True)
repo.import_library_files(library_name, parts, library, sample=None, collection=None, *, merge_ends=False)
```

Both imports accept `merge_ends=True`. At each internal boundary, routes share
the left column's common suffix and the right column's common prefix on the first
alternative's original nodes. All combinations remain available. Fixed columns stay
intact. If the shared ends consume a whole alternative, leave merging off.
Read `annotation.locus.sequence` for the whole part even when it spans several nodes.
Pass `annotate_parts=False` to `repo.import_library` to skip automatic part annotations.

Library `parts_list` is a list of columns, each containing alternative named
`gen.Sequence(name, sequence)` objects. Single-option columns are fixed flanks. Every path
through the resulting graph is one assembled design.

```python
parts_list = [
    [gen.Sequence("left", "AAAA")],
    [gen.Sequence("option-a", "CCCC"), gen.Sequence("option-b", "GGGG")],
    [gen.Sequence("right", "TTTT")],
]
with repo.transaction("Build and verify the cassette library"):
    library = repo.import_library("cassette", parts_list, sample="library")
    assert {str(s) for s in library.all_sequences()} == {"AAAACCCCTTTT", "AAAAGGGGTTTT"}
```

For a reverse DNA part, pass `part.reverse_complement()` in its column. This returns
a new named `Sequence` with the opposite `strand` (initially `"+"`) and preserves
case. It accepts IUPAC DNA codes and rejects uracil and other unsupported symbols.
When checking a reverse-strand annotation, expect uppercase DNA from `annotation.locus.sequence`.
A slice keeps the strand but loses the name required for import. FASTA/CSV parts
are always forward.

To reverse a whole design, reverse the column order and reverse-complement every
part. Keep the destination flanks forward for both attachment methods.

```python
columns = [[gen.Sequence("first", "AA")], [gen.Sequence("second", "GC")]]
reverse = [[part.reverse_complement() for part in column] for column in reversed(columns)]
with repo.transaction("Build the reverse library"):
    donor = repo.import_library("reverse", reverse, sample="inserts")
    assert donor[:].sequence == "GCTT"
    first = donor.get_annotation("first").locus
    assert (first.strand, first.sequence) == ("-", "AA")
```

A column can mix orientations. Keep the alternatives in a list because a set
compares only bases. For a palindrome in both orientations, `all_sequences()`
shows one spelling. Use `get_annotations(name)` to check both strands.

To make the library part of every vector route through a site, [splice the imported
library](assembly.md#replace-a-span-or-insert-a-library). Keep the insert in its own
sample so it stays out of whole-sample vector exports.

For file libraries, `parts` is a named-parts FASTA and `library` is a headerless CSV with one
slot per column and alternatives in rows. To keep the original routes and current
path, use `graph.add_subgraph(library, after=left, before=right)` with the imported
graph. Both flanks must be forward positions outside the interval. Import parallel
designs under distinct graph names and attach them at the same flanks.
The number of combinations is the product of the column sizes. Identical spellings
collapse in `all_sequences()`. Check the count before enumerating.

### Keep distant parts paired

Suppose A must pair with X and B with Y, with either M or N between them.
If A and B converge on the same middle nodes, either can reach both X and Y.
There is no direct A → Y connection for `disconnect()` to cut.

Import the intervening columns separately for each allowed pair. Reuse the
same part definitions in both imports so each branch has its own nodes for
the same sequences. Save the vector flanks, replace the intervening base
with the first branch using `splice()`, then add the second branch between
those same flanks with `add_subgraph()`.

```python
middle = [gen.Sequence("M", "AC"), gen.Sequence("N", "GT")]
ax_columns = [[gen.Sequence("A", "AA")], middle, [gen.Sequence("X", "GG")]]
by_columns = [[gen.Sequence("B", "CC")], middle, [gen.Sequence("Y", "TT")]]
with repo.transaction("Keep A paired with X and B with Y"):
    ax = repo.import_library("ax", ax_columns, sample="donors")
    by = repo.import_library("by", by_columns, sample="donors")
    vector = repo.import_sequence("TCA", name="paired", sample="design")
    left, right = vector[0], vector[-1]
    vector.splice(ax, after=left, before=right)
    vector.add_subgraph(by, after=left, before=right)
    assert {str(s) for s in vector.all_sequences()} == {
        "TAAACGGA", "TAAGTGGA", "TCCACTTA", "TCCGTTTA"
    }

print(vector.plot(renderer="text", rows=14, cols=34, align_path=False))
```

```text
              paired

             ╭──ac─╮
       ╭──cc─┤ m[> ├──tt─╮
       │ b[> │     │ y[> │
       │     ╰──gt─╯     │
       │       n[>       │
  ╟──t─┤                 ├─a──╢
       │     ╭──ac─╮     │
       ╰──aa─┤ m[> ├──gg─╯
         a[> │     │ x[>
             ╰──gt─╯
               n[>
```

Read left to right. The upper branch pairs B with Y and the lower pairs A
with X. Each has its own M and N. The branches rejoin only after Y and X,
so neither A → Y nor B → X is possible.

For a longer interval, duplicate all intervening columns. If only A → Y
is forbidden, give the B branch both X and Y in its last column. This
keeps B → X available without allowing a crossover in the middle.

## Mistakes to avoid

- Editing a string copy of the sequence and importing it back as a new sample. Edit the graph.
- Recomputing coordinates after an edit by hand. Use the returned allele’s `locus`, or
  re-query with `graph.region()`/`graph.search()`.
- Passing separate `start=` and `end=` keywords or two positional bounds to replace or
  delete. Pass the first and last included bases together, as in `graph.delete((a, b))`.
  To edit through a graph end, use `graph.start` or `graph.end`. `graph.source` and
  `graph.sink` sit outside the sequence and are only for insertions and other flanks.
- Making a series of edits outside a transaction, which leaves one history entry per call.
- Forgetting `sample.copy()` and editing the parent sample in place.
- Treating `locus.end` as an exclusive coordinate. It is the last included base.
- Enumerating `all_sequences()` on a large library without checking the combination count.
