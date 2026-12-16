# Designing sequences


Signatures were checked against `gen-python/src/python_api/` and the stub
`gen-python/python/gen/gen/__init__.pyi`, which has every signature and docstring. Check
`help()` in the actual interpreter when using a different release.

Before editing, read this page and [Graph positions and search](positions.md) in full.
For extraction, chunking, stitching or splicing, also read [Splitting and joining graphs](assembly.md).

## Workflow

1. Import the starting sequence (`files.md`). For an experiment, create a branch (`version-control.md`).
2. `sample.copy("design")` so the parent stays intact, then take the graph: `design[0]`.
3. Locate the target with a region, search or annotation. Check which routes share it.
   At a fork, choose a shared position to affect all routes or a branch-specific position
   to edit one alternative.
4. Edit with `replace`, `insert`, `delete`. Keep the returned `Locus` as the target for the
   next edit; do not recompute coordinates by hand.
5. Read back as strings (`locus.sequence`, `graph.region(...).sequence`,
   `graph.all_sequences()`) and check the result before exporting.

A single base change, a promoter swap and a multi-site design all use the same three edit
methods; only the number of calls differs. Never leave Gen to edit a string.

## Copy and edit

```python
sample.copy(new_name, message=None)
graph.replace(target, sequence, message=None, stack=False)
graph.delete(target, message=None, stack=False)
graph.insert(sequence, before=None, after=None, message=None, stack=False)
```

`copy()` returns a new `Sample` in the same collection, retaining the parent's
graphs and annotations for independent editing; an existing sample name fails. A `Sample` is a
live view: its list accessors query current membership, and a new iteration sees graphs added since
the handle was created. Replace/delete targets are region strings, loci, or annotations. These methods
edit the graph's existing sample, not a new sample, so copy first when the original matters.
Replace and insert return the new sequence's `Locus`; delete returns `None`. Each edit
records an operation by default, using `message` when supplied. Inside `repo.transaction()` or an
open SQL transaction, edits join the transaction and can be undone individually or committed together; see
`version-control.md`. Replacement/insertion require nonempty sequence; use delete to remove sequence.

```python
source = next(sample for sample in repo.samples if sample.name == "parent")
design = source.copy("design")
graph = design[0]
replacement = graph.replace("vector:4-8", "ACAC", message="replace motif")
assert replacement.sequence == "ACAC"
inserted = graph.insert("GG", after=replacement.end())
assert inserted.sequence == "GG"
graph.delete(inserted)
assert graph.region("vector:0-16").sequence == "AAAAACACGGGGTTTT"
assert source[0].region("vector:0-16").sequence == "AAAACCCCGGGGTTTT"
```

Which method for which intent:

| Intent | Call |
|---|---|
| change bases in a span | `graph.replace(region_or_locus, "NEW")` |
| remove a span | `graph.delete(region_or_locus)` |
| add bases between two bases | `graph.insert("NEW", after=position)` or `before=position` |
| replace a named feature | `graph.replace(annotation, "NEW")` |
| keep the original and add an option | any of the above with `stack=True` |
| apply many changes from a file | `update_with_*` in `files.md` |

For `graph.insert()`, `before` and `after` are keyword-only and each accepts `Position` or `SuperPosition`; pass
exactly one (both raise `TypeError`). The insertion connects to all current neighbors on the
other side. For example, at a fork, insertion after the shared upstream base affects all
outgoing alternatives, while insertion before one downstream option affects only that option.
Combine positions with `|` to choose several routes at once. One call adds one shared piece;
use separate calls to keep independent routes separate. To prepend or append across all
routes, use `after=graph.start()` or `before=graph.end()`, respectively.

Every route that reaches a node coordinate reads every route that leaves it. An insertion
that would split such a shared coordinate, such as before the first or after the last base of
a stacked edit's original sequence, raises `ValueError` instead of landing on the alternative
too. Replace and delete targets need only be present and connected, including across
zero-width routing blocks; they need not lie on one path.

Edits read sequence on the target strand, so replacement on a reverse locus uses the
reverse-oriented sequence. Insertion after a reverse position follows that strand's reading
direction. Targets must remain present in the edited graph; canonical locus identity survives
node splitting but does not make deleted bases valid targets. Re-query current sequence when
necessary.

`stack=True` retains original routes and adds the edit as an alternative. It leaves the
current named path unchanged. By default, insert, replace and delete supersede targeted routes and
update affected current paths. `splice()` keeps the reference path unless given
`update_path=True`. Use all-path reads/exports to inspect stacked alternatives; default FASTA
alone will still show the original path. Use `stack=True` when the user wants to compare
variants or pool options in one graph, and the default when they want the edit to become the
sequence.

## Annotations

```python
graph.annotations
annotation = graph.add_annotation(locus, "motif", track="motifs")
ad_hoc = gen.Annotation(locus, "temporary label")
```

`graph.annotations` returns database and attached-file annotations together.
`add_annotation()` requires a nonempty `Locus` and returns a persisted `Annotation`,
recording an operation. `gen.Annotation(locus, name)` constructs an ad-hoc annotation, not a
persisted feature; it is useful as a temporary edit target or highlight. Annotations from
GFF, BED or GenBank files are loaded with `repo.import_annotations()` (`files.md`).

Annotation fields: `.name`, `.id` (`HashId`), `.locus`, `.track`, `.metadata`. Annotations
hash and compare by id and location. Use `.locus.sequence` to inspect feature sequence, and
the annotation or its locus as a direct edit target:

```python
promoter = next(a for a in graph.annotations if a.name == "promoter")
print(promoter.locus.sequence)
graph.replace(promoter, "TTGACA")        # edit the feature by name, not by coordinates
```

## Translation

```python
graph.translate_annotation(region=None, output_collection=None, name=None,
                           strand=None, frame=0, codon_table=1, start=None)
```

Translation returns a protein `SequenceGraph` in the source sample. A string region resolves
first as a path, then an annotation in this graph; passing an `Annotation` disambiguates by
id. Translation reads from `start` (or the feature's entry point) until the first in-frame
stop; an end coordinate does not bound it.

## Combinatorial libraries

```python
repo.import_library(library_name, parts_list, sample=None, collection=None, merge_ends=False, annotate_parts=True)
repo.import_library_files(library_name, parts, library, sample=None, collection=None, merge_ends=False)
repo.update_with_library(sample, new_sample_name, path_name, parts_list, collection=None, *, merge_ends=False)
repo.update_with_library_files(sample, new_sample, path_name, library, parts, collection=None, *, merge_ends=False)
```

All four methods accept `merge_ends=True`. At each internal boundary, routes share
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
library = repo.import_library("cassette", parts_list, sample="library")
assert {str(s) for s in library.all_sequences()} == {"AAAACCCCTTTT", "AAAAGGGGTTTT"}
```

For file libraries, `parts` is a named-parts FASTA and `library` is a headerless CSV with one
slot per column and alternatives in rows. To replace an existing region with a library use
`update_with_library()`/`update_with_library_files()`; `import_library*` starts a new graph,
`update_with_library*` splices into an existing sample's region and stores the result as a new
sample. The number of designs is the product of the column sizes, so check it before
enumerating `all_sequences()`.

## Mistakes to avoid

- Editing a string copy of the sequence and importing it back as a new sample. Edit the graph.
- Recomputing coordinates after an edit by hand. Use the `Locus` the edit returned, or
  re-query with `graph.region()`/`graph.search()`.
- Passing both `before=` and `after=` to `insert()`, or inserting at the end points of a stacked edit
  (`ValueError`); replace the span between positions instead.
- Forgetting `sample.copy()` and editing the parent sample in place.
- Treating `locus.end()` as an exclusive coordinate. It is the last included base.
- Enumerating `all_sequences()` on a large library without checking the combination count.
