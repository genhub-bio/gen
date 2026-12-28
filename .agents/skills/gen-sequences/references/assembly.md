# Splitting and joining graphs

Before editing, read [Designing sequences](design.md) and [Graph positions and search](positions.md)
in full. Within a collection, a graph name identifies the design and a sample holds
an instance of it. Choose the identity of the result before choosing boundaries.

For a cut every route must traverse, first [find shared boundaries](positions.md#finding-shared-boundaries).

## Extracting one interval

```python
graph.subgraph(new_sample, locus.start(), locus.end())   # two Positions
graph.subgraph(new_sample, start, end)                    # integer path coordinates
```

Use `subgraph()` for one interval. Two forward positions include both endpoints. Pass
`locus.start()` and `locus.end()` separately. Integer bounds are zero-based and half-open.
The returned graph keeps the source name and all routes between the endpoints. It has a
local current path if the source path runs between them. With position bounds, pass
`None` for the corresponding graph edge, as in `graph.subgraph("prefix", None, last_base)`.

## Are the pieces still instances of one design?

For a long design split only for buildability, keep the graph name. For components that
will be tracked independently, give each a name. The same cuts work for either intent.

```python
# Choose one layout for a design longer than eight bases.
pieces = graph.chunks([4, 8], new_sample=["A", "B", "C"])
parts = graph.chunks([4, 8], new_sample="parts", new_name=["x", "y", "z"])
```

- **Same design** — Each piece is a distinct graph instance in its own sample. Later
  parent database annotations appear on pieces containing the affected bases. Annotations
  added to a piece stay local to it and its descendants.
- **Independent components** — Renaming copies a snapshot of database annotations clipped
  to each piece. Later parent changes do not propagate. This also applies if you assign
  separate samples as well as new names. File-backed annotations are excluded from copies.

`chunks()` returns graphs in traversal order. Supply one more name per list than there
are cuts. A single sample string groups pieces for whole-sample copy and export. Omit
`new_sample` to put named pieces in the source sample. Each sample and graph name pair
must be available and unique. Python never numbers pieces automatically.

Use one breakpoint type per call. Integer cuts must increase strictly inside the current
path. For regular spacing use `range(500, path_length, 500)`. A forward `Position` starts
the next piece. A nonempty forward `Locus` defines an unbranched overlap shared by adjacent
pieces. Overlap loci must be disjoint and overlapping pieces require separate samples.

## Does an existing graph own the result?

If a plasmid remains the destination, use `splice()`. It edits that graph in place and
returns `None`. Copy the sample first if you need to preserve the original.

```python
# Keep both flanking bases and replace only the interval between them.
vector.splice(insert, after=left_flank, before=right_flank)
```

One flank inserts all routes of the insert. For example,
`left.splice(right, before=left.end(), update_path=True)` appends to the left graph.
For a replacement reaching the first or last base, use the corresponding graph edge. With either form, `stack=True` keeps the
old routes as alternatives. The destination keeps its lineage and current path by default.
Use `update_path=True` to include the insert's path in the reference. Both graphs then
need current paths and each flank must select one reference site.

Splicing copies the insert's database annotations on contributed slices, excluding
file-backed features. It creates no new ancestry link. A later feature added to the
plasmid therefore stays local even on shared bases. Shared nodes require seamless joins
at consecutive bases, so splicing cannot generally undo a split with overlaps.

If the parts are peers forming a new identity, use `stitch()`. It leaves the inputs
intact and builds a new current path. It does **not** automatically copy source database
annotations or reconstruct features split across parts.

`repo.stitch(parts, new_sample, new_region)` joins `SequenceGraph` and `Locus` parts end to
end into a new `SequenceGraph`, e.g. `repo.stitch([a.region("a:0-100"), b], "asm",
"construct")`. A `Locus` is linear, but the subgraph of **every variant** between its first
and last positions is stitched, so no subgraph needs deriving first. Parts must share a
collection, be forward-strand (reverse loci are rejected) and not overlap, since that would
make the result cyclic. A `SequenceGraph` part must have a current path; a subgraph taken
between positions off the current path may not, so stitch a `Locus` of it instead (a `Locus`
part needs no path).

```python
construct = repo.stitch(
    [part_a, part_b, part_c],
    new_sample="assembly", new_region="construct",
)
```
