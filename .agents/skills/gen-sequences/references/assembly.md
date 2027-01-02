# Splitting and joining graphs

Before editing, read [Designing sequences](design.md) and [Graph positions and search](positions.md)
in full. Within a collection, a graph name identifies the design and a sample holds
an instance of it. Choose the identity of the result before choosing boundaries.

For a cut every route must traverse, first [find shared boundaries](positions.md#finding-shared-boundaries).

## Plan a library assembly

Plan the split while the design is still flexible. In the repository's
`gen-python/examples/assembly_planning.ipynb`, five alternatives in the first column,
three in the second and one fixed last part give **15 designs**. If each column can
be a separate piece, the inventory has **5 + 3 + 1 = 9 entries**. A piece spanning
both variable columns could itself require 15 distinct sequences.

Keep the intended construct and the pieces used to build it in separate samples.
When comparing methods, consider whether the same pieces can be reused across
vectors or future designs. Keeping adapters on derived pieces lets you change
methods without changing the product.

### Replace a span or insert a library

Import the [library columns](design.md#combinatorial-libraries) into a separate sample.
The insert remains available for planning and reuse, and whole-sample exports of the
vector omit the standalone insert. Use fresh sample names for the insert and the copy.

```python
# The parent sample contains one linear vector of at least nine bases.
parts_list = [
    [gen.Sequence("a", "ATT"), gen.Sequence("b", "CTT")],
    [gen.Sequence("c", "AAC"), gen.Sequence("d", "AAG")],
]
with repo.transaction("Replace vector bases [4:8] with a library"):
    library = repo.import_library("cassette", parts_list, sample="insert", merge_ends=True)
    vector = repo.get_sample("parent").copy("design")["vector"]
    vector.splice(library, after=vector[3], before=vector[8])
    assert len(vector.all_sequences()) == 4
```

Both flanks survive. **For insertion** at offset 4, use
`vector.splice(library, before=vector[4])` in place of the two-flank call.
For FASTA and CSV, substitute `repo.import_library_files("cassette", "parts.fa",
"design.csv", sample="insert", merge_ends=True)` and adjust the expected count.

Set `merge_ends` on import. [Splicing](#does-an-existing-graph-own-the-result)
includes all library routes and returns `None`. Where the vector's current path
crosses the site, it follows the library's current path. Keep the `library` handle
to inspect the insert independently.

### Choose the routes to build

To keep the unmodified vector as another option, substitute the following lines
for the splice and assertion above. Use the same exclusive forward flanks.

```python
vector.add_subgraph(library, after=vector[3], before=vector[8])
assert len(vector.all_sequences()) == 5
```

The original current path bypasses the library, so `vector.mandatory_nodes()`
can miss every internal library boundary. For planning, query the imported
`library` directly.

To inspect the library in place, put at least one bound **inside the library branch**
where every intended variant passes. Two vector flanks still admit the original route.
For example, with fixed first and last parts unique to the library, use their annotations.

```python
entry = vector.get_annotation("first-part").locus.start
exit_position = vector.get_annotation("last-part").locus.end
shared = vector.mandatory_nodes(start=entry, end=exit_position)
```

Each bound must be a single `Position` and excludes its entire node from the result.
Choosing one alternative as a bound can silently exclude its peers. With only one
shared anchor, supply just `start` or `end` and check which hits belong to the vector.

The bounds apply only to this query. To split just the insert, use
`library = vector.subgraph("extracted", entry, exit_position)` when the bounds cover
the whole insert. For variable ends, [extract all intended endpoints](#extracting-one-interval)
with `SuperPosition` bounds or use the standalone library. Calling `delete()` on the
original vector span joins its flanks directly, leaving a route around the library.

### Compare shared boundaries

`merge_ends=True` shares existing common suffixes and prefixes at internal column
boundaries without changing the sequences. Inspect where alternatives converge and
branch again. A [mandatory node](positions.md#finding-shared-boundaries) is common to
every route in scope. It may cover only part of a junction.

```python
for node in library.mandatory_nodes():
    print(len(node), node[:].sequence)
```

Check neighboring nodes with position arithmetic. For example, `left[-1] + 1 == right[0]`
checks adjacency when the next base is unambiguous. Compare candidate splits by the
number and lengths of distinct pieces, which pieces can be reused, and which alternatives
must stay together. Separating two linked choices can introduce unintended combinations.

If there is no suitable shared interval, consider introducing a common sequence only
if the design's biological constraints allow it. Otherwise, group
alternatives into subsets with shared ends. Import each subset under a distinct
graph name and plan it separately. Use `add_subgraph()` at the same flanks for
parallel routes. To exclude the original route, splice the first subset and add
the others with `add_subgraph()` using the saved flanks.
Check that their union covers the intended combinations and keep the subset labels
with the pieces. If merging would consume an entire alternative, leave it off for
that import.

### Record the junctions and build pieces

Record the method and its required junction lengths, including the two vector joins.
Gen can show which bases are shared. The chosen method determines how to interpret them.

| Method | What to record at each junction |
|---|---|
| Golden Gate cloning | The enzyme, recognition site and overhang. Distinguish the overhang retained at the join from any recognition site added in an adapter. |
| Gibson assembly | The homologous overlap shared by neighboring pieces and its length. |
| Homologous recombination | The homology arms, their lengths and the corresponding regions in the recipient or adjacent pieces. |

Whenever restriction enzymes are involved, [search](positions.md#search-and-reading-sequence)
the vector and library graphs with `graph.search(recognition_site, sequence_kind="dna")`.
This checks both strands, including alternative routes and matches across node boundaries.
Inspect the assembled graph for sites spanning new joins. Distinguish intentional sites
in the vector or adapters from unexpected internal matches.

Represent each shared interval as a forward `Locus`, for example `node[start:stop]`.
Pass disjoint, unbranched loci in traversal order. Each interval appears in both
neighboring pieces and once in the intended product. A `Position` instead gives a
cut with no shared bases. See [piece naming and overlap rules](#are-the-pieces-still-instances-of-one-design).

```python
# overlaps contains the chosen loci on the standalone library.
samples = [f"fragment.{i + 1}" for i in range(len(overlaps) + 1)]
with repo.transaction("Split the library into reusable pieces"):
    pieces = library.chunks(overlaps, new_sample=samples)
```

If the method requires adapters, add them to the derived pieces inside the same
transaction. Use `piece.insert(left_adapter, after=piece.source)` or
`piece.insert(right_adapter, before=piece.sink)` and [annotate](design.md#annotations)
the returned allele's locus. Check the resulting ends and any expected recognition sites.

### List the materials

Estimate the combinations in each piece first. `all_sequences()` materializes every
distinct sequence, so enumerate manageable pieces individually after all edits.

```python
materials = {
    sample: [str(sequence) for sequence in piece.all_sequences()]
    for sample, piece in zip(samples, pieces, strict=True)
}
```

For each entry record the subset, piece, sequence, length and source (order, PCR from
a named template, or existing stock). If identical sequences recur, retain every use
when deduplicating the list. Report the intended construct count separately from the
materials count. Flag unresolved [primer, assembly and ordering checks](cli.md#primer-and-synthesis-support)
before treating the list as ready to order.

## Extracting one interval

```text
graph.subgraph(new_sample, start, end, *, relabel_nodes=False)
graph.chunks(breakpoints, *, new_sample=None, new_name=None)
graph.splice(donor, span=None, *, before=None, after=None)
graph.add_subgraph(donor, span=None, *, before=None, after=None)
repo.stitch(parts, new_sample, new_region)
```

`graph.subgraph("piece", 4, 12)` uses zero-based, half-open current-path coordinates.
Alternatively pass forward positions separately, as in
`graph.subgraph("piece", locus.start, locus.end)`. Both bases are included. Either
position bound can be a `SuperPosition` to select several arms or `None` for the
corresponding graph edge. Each endpoint must participate in a route.

The returned graph keeps the source name and the routes between the bounds. It has a
local current path if the source path crosses both bounds. By default it shares nodes
and inherits annotations. With `relabel_nodes=True` it gets independent node identities
and copies stored annotations clipped to the selected bases.

For repeated edits within a region, work on a subgraph, then splice it back
into the same interval. Save the two positions **outside** the span for the splice.
The extraction includes its endpoints and the splice keeps its flanks.

```python
# Start with a linear forward graph longer than twelve bases.
site = graph[4:12]
left, right = site.start - 1, site.end + 1
with graph.transaction("Edit a piece and return it to the original graph"):
    piece = graph.subgraph("design", site.start, site.end)
    piece.replace((piece[1], piece[2]), "AT")
    piece.add_insertion("TT", after=piece[4])
    graph.splice(piece, after=left, before=right)
    assert graph[4:12].sequence == piece[:].sequence
```

On success the extracted piece remains in sample `design`. An exception that leaves
the block rolls back both the new sample and the changes to the destination.
Check that the flanks enclose all affected routes. A piece can include whole nodes
inside the interval. On small graphs verify all alternatives with `graph.all_sequences()`.

## Are the pieces still instances of one design?

For a long design split only for buildability, keep the graph name. For components that
will be tracked independently, give each a name. The same cuts work for either intent.

```python
# Choose one layout for a design longer than eight bases.
pieces = graph.chunks([4, 8], new_sample=["A", "B", "C"])
# Alternatively, put named components in a single sample.
# parts = graph.chunks([4, 8], new_sample="parts", new_name=["x", "y", "z"])
```

- **Same design** — Each piece is a distinct graph instance in its own sample. Later
  parent database annotations appear on pieces containing the affected bases. Annotations
  added to a piece stay local to it and its descendants.
- **Independent components** — Renaming copies a snapshot of database annotations clipped
  to each piece. Later parent changes do not propagate. This also applies if you assign
  separate samples as well as new names. File-backed annotations are excluded from copies.

One `chunks()` call groups all pieces in a transaction and returns graphs in traversal
order. Wrap it and any dependent edits in a single outer transaction. Supply one
more name per list than there are cuts. A single sample string groups pieces for whole-sample copy and export. Omit
`new_sample` to put named pieces in the source sample. Each sample and graph name pair
must be available and unique. Python never numbers pieces automatically.

Use one breakpoint type per call. Integer cuts must increase strictly inside the current
path. For regular spacing use `range(500, path_length, 500)`. A forward `Position` with a single preceding base starts
the next piece. A nonempty forward `Locus` defines an unbranched overlap shared by adjacent
pieces. Overlap loci must be disjoint and overlapping pieces require separate samples.

## Does an existing graph own the result?

If a plasmid remains the destination, use `splice()`. It edits that graph in place and
returns `None`. Copy the sample first if you need to preserve the original.

```python
# Keep both flanking bases and replace only the interval between them.
with vector.transaction("Replace the interval between the flanks"):
    vector.splice(insert, after=left_flank, before=right_flank)
```

For both `splice` and `add_subgraph`, `donor` is a `SequenceGraph` from the same repository.
Omit `span` for the whole donor or pass an inclusive pair of forward donor endpoints
(`Position` or `SuperPosition`). Even a single donor base needs a pair, such as `(p, p)`.
The keyword-only flanks belong to the destination and are excluded from the replacement.
Each flank accepts a forward `Position` or `SuperPosition`. With one side given, all selected positions
must have identical neighbors. With both sides given, every left flank must reach
every right flank. Adjacent flanks give an insertion. For `splice`, the flanks
must enclose all affected routes.

For a sequence string, `insert()` can join parallel branches through one new node
even when their neighbors differ. To replace the flanking bases too, use
`vector.replace((left_flank, right_flank), sequence)` with inclusive endpoints.

To append a graph, use
`left.splice(right, before=left.sink)`.
For a replacement reaching the first or last base, use the corresponding graph
edge. The destination keeps its lineage. If the current path crosses the splice,
it follows the insert's current path, which must exist in that case. Use
`add_subgraph()` to keep the original routes and current path.

Both methods return `None` and reuse donor nodes when possible. If any selected donor
base would also occur on a retained route, Gen copies the entire selection onto fresh
nodes. For `add_subgraph` all original routes are retained. The methods project stored
annotations on contributed slices, excluding file-backed features, and create no new
ancestry link. Returning a piece to its original site can preserve annotations spanning
both joins. Check for duplicated bases when joining pieces with overlaps.

If the parts are peers forming a new identity, use `stitch()`. It leaves the inputs
intact and builds a new current path. It copies database annotations clipped to
each part. A feature split across parts remains split in the assembly.

`repo.stitch(parts, new_sample, new_region)` joins `SequenceGraph` and `Locus` parts end to
end into a new `SequenceGraph`, e.g. `repo.stitch([a.region("a:0-100"), b], "asm",
"construct")`. A `Locus` is linear, but the subgraph of **every variant** between its first
and last positions is stitched, so no subgraph needs deriving first. Parts must share a
collection, be forward-strand (reverse loci are rejected) and not overlap, since that would
make the result cyclic. A `SequenceGraph` part must have a current path; a subgraph taken
between positions off the current path may not, so stitch a `Locus` of it instead (a `Locus`
part needs no path).

```python
with repo.transaction("Stitch three components into a construct"):
    construct = repo.stitch(
        [part_a, part_b, part_c],
        new_sample="assembly", new_region="construct",
    )
```

For a circular assembly, close the result after stitching or splicing. To record
the entire assembly as one operation, put both calls in the same transaction.

```python
construct = repo.stitch([left, right], "assembly", "ring")
construct.circularize()
```

This joins every last base to every first base, marks the graph as circular and
keeps the current path's original coordinates. Use `connect()` for individual
pairings. A direct connection alone does not mark the graph as circular.
