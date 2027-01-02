# Graph positions and search

Before editing, read this page and [Designing sequences](design.md) in full. Decide
which routes should change before choosing a target. A match on the current path
can share bases with other routes.

## Loci and positions

Read `graph.current_path` (shorthand `graph[:]`) for the whole path. This read-only
property returns a `Locus` snapshot, so read it again after edits. A path with zero
bases gives an empty `Locus`. A graph without a current path raises `ValueError`.
Use `graph.all_sequences()` for the distinct sequences across all routes.

**Check GFF and BED coordinates before using a feature as an edit target.**
Gen reads file coordinates along the selected graph's current path. An upstream
insertion or deletion can silently shift a reference feature onto different bases.
Verify that the current path matches the file's coordinate system, even if the
contig names match. See [Annotation files](files.md#annotation-files).

```python
# The graph is named vector and has at least eight bases.
# other_graph is a copy that shares the original nodes.
locus = graph.region("vector:4-8")
graph.locus(4, 8)             # same span from path coordinates, no region string
len(locus)
locus.sequence
locus.strand
locus.start
locus.end
locus[0]
locus[-1]
locus[1:3]
locus.slice(1, 3)
locus.reverse_complement()
position = locus.start
position.node
position.offset
position.strand
position.graph
position + 1
position - 1
position.on(other_graph)
combined = position | locus.end
gen.SuperPosition(position, locus.end)
combined.positions
combined.graph
combined.on(other_graph)
combined + 1
```

Region coordinates are 0-based and half-open along a named graph/path or annotation.
`graph.region()` rejects regions resolved to another graph, ambiguous routes, empty
intervals, and out-of-range spans. Graph-name regions use the current path when available.
Locus offsets count bases in reading order, including across nodes and on the reverse
strand. `start` and `end` are the first/last **included base**, not interval boundary
coordinates. `graph.start` and `graph.end` cover the first/last base of every route: a
`Position`, or a `SuperPosition` when routes differ. `graph[0] in graph.start` works on both.
In contrast, `graph.source` and `graph.sink` are zero-width positions outside all routes.
A route with no bases contributes the sink to `graph.start` and the source to `graph.end`.
Test `position.is_source` or `position.is_sink`. Moving beyond the graph raises `IndexError`.
Use `graph.locus(start, end)` directly on unnamed graphs with a current path. Integer bounds are half-open
(`graph.locus(4, 8)` reads offsets 4 through 7). Two positions include both bases
(`graph.locus(locus.start, locus.end)`) and must follow the current path's strand
and order. Do not mix bound types. Both forms require one nonempty, unambiguous span.
Use `subgraph()` to retain alternatives across a fork.

Indexing a graph follows its current path. On a graph or locus, integer indexing
returns a `Position` and unit-step slicing returns a `Locus`. Python slicing
supports omitted/negative/clipped bounds; explicit `locus.slice(start, end)` requires an in-range
nonempty span. Empty slices other than `graph[:]` raise `IndexError`. Only a step of one
is supported. Use `reverse_complement()` to reverse the reading order and change the strand.

A `Node` exposes its bases as `node.sequence` and its length as `len(node)` or `node.length`.
Indexing and slicing follow the same rules as for loci, on the forward strand. `node[-1]`
is the last graph-attached position, also available as `node.end` (`node.start` is `node[0]`), and `node[2:6]` spans node-local offsets 2 through 5
when present.
`Position.offset` counts from the start of the current node on the forward strand, even for a reverse hit. Use typed endpoints rather
than reconstructing targets from offsets.

Positions from search, regions, edits, and annotation loci carry graph context.
Walking from a `Position` returns a `Position` if all routes reach the same base
on the final step, or a `SuperPosition` if they reach several distinct bases.
Walking from a `SuperPosition` advances every member and merges duplicates at
each step. The result stays a `SuperPosition` even with one endpoint.

Use `gen.SuperPosition(*positions)` with individual positions, for example
`gen.SuperPosition(a, b)`. Use `|` to combine
positions or existing superpositions. The expression `a | b` names one boundary,
while `(a, b)` names an inclusive interval for replacement or deletion.
For `ends = a | b`, calling `graph.insert("AC", after=ends)` shares one inserted
node across the selected routes. Iterate over `ends.positions` for independent
insertions when the pairings must stay separate.

Objects read from one graph share its handle. `.on(graph)`
attaches the same address to another graph (for example a sample copy); it does not
translate path coordinates. Unions reject attached positions from different graphs.

### Navigating the current graph

Use `node = position.node` and `graph.predecessors(node)` or `graph.successors(node)`
to inspect one step across all current routes. `graph.neighbors(node)` also goes
downstream. `graph.in_degree(node)` and `graph.out_degree(node)` count distinct
neighbors. Junctions are transparent and the graph start and end nodes remain
visible. Read `position.node` again after an edit that splits the block.

`graph.has_path(source, target)` checks directed reachability between nodes.
Each of these six calls loads the full current graph, as does stepping a
position. For repeated analysis of the underlying connections,
take one snapshot with `graph.to_dict()`, `graph.to_networkx()` or `graph.to_rustworkx()`.
Each `edge_id` is a hashable `gen.HashId` that compares by value across snapshots.
These include junctions and unpruned edges, so a path in a snapshot can be absent
from the current routes. Refresh after edits. Changing the container leaves Gen
unchanged, but its nodes still use the repository for sequence and positions.
For many edits within a simple span, consider [working on a subgraph](assembly.md#extracting-one-interval).

### Selecting a library column from one variant

When each variant occupies a single node and the column shares its neighbors, step
out of one variant and back across the fork to collect all the first bases. Mirror
the walk at the join for the last bases, even when the variant lengths differ.

```python
# Use the cassette library from design.md.
locus = library.get_annotation("option-a").locus
starts = (locus[0].node[0] - 1) + 1
ends = (locus[-1].node[-1] + 1) - 1
print(starts, ends)
```

Check the returned positions before editing. A walk can pick up unrelated branches
at a fork or join. With merged ends or multi-node parts, inspect the annotations
and combine the intended boundaries explicitly with `|`. Node indexing reads forward.
Once verified, pass the whole column as an inclusive target, for example
`library.replace((starts, ends), "AC")`. This replaces all selected alternatives
with a single shared locus.

### Selecting a single connection

Use `graph.insert("AC", after=left, before=right)` to tag one adjacent pair.
Selecting several sources and destinations in one call can create new pairings
through the shared insertion.

To [edit a direct connection](design.md#edit-direct-connections) between existing
positions, use `graph.connect(after=left, before=right)` or
`graph.disconnect(after=left, before=right)`. Both keywords are required.
Each accepts a `Position` or `SuperPosition` on the same strand, in reading order.
For a single pair of bases, `right in (left + 1)` tests direct adjacency.
`graph.has_path()` also counts indirect routes.

With superpositions, `connect()` adds every missing left-to-right pair and
`disconnect()` removes every existing pair between the two sets. Use separate
calls for specific pairings. Every route using a removed connection loses that
step, even if the positions belong to shared ends of several library parts.
Both methods return `None` on success. If no pair changes, they raise `ValueError`
and record no operation.

### Finding shared boundaries

Use `graph.mandatory_nodes()` to find nodes every active route visits in traversal order,
including stacked alternatives. This avoids enumerating a library. To narrow the search,
pass `start=left.end`, `end=right.start`, or both. Each bound must be a single `Position`. Each supplied bound excludes its
**entire node**, regardless of offset or strand. An empty list can also mean the end is
unreachable.

```python
# Inspect candidates before choosing a boundary shared by all routes.
for node in graph.mandatory_nodes():
    print(len(node), node[:].sequence)
```

For a cut at a position with a single preceding base, use
`graph.chunks([node[i]], new_sample=["left", "right"])`. For an overlap, pass
`[node[i:j]]` instead. See [assembly.md](assembly.md) for destination rules.
For libraries, `merge_ends=True` can expose shared bases at internal column boundaries.
A mandatory node need not cover a whole annotated part.

## Compose alleles on a route

Call `graph.compose(alleles)` for one selection or `graph.compose_many(combinations)`
to load the graph once for a batch. Pass the `Allele` objects returned by
`add_variant()`, `add_insertion()` or `add_bypass()`. Both methods return routes
without changing the graph. The batch returns one `Locus` per selection in input
order, and an empty selection returns the starting route.

Both methods default to `graph.current_path`. Pass `reference_path=` with a
complete, nonempty forward `Locus` from source to sink to use a saved route
without changing the current path. On a graph with no current path, pass a
complete route found by `graph.search()`.

Use `graph.set_path(route)` to make a complete forward `Locus` the current path
for indexing, graph-name regions and default FASTA export. Every join must
still exist, including the connections to the source and sink. An empty locus
is valid only for a complete bypass. Selecting a path leaves graph edges intact.

```python
# Use an existing insertion allele and a variant inside its introduced bases.
inserted = graph.compose([insertion])
changed = graph.compose([nested], reference_path=inserted)
routes = graph.compose_many([[], [nested]], reference_path=inserted)
assert routes == [inserted, changed]
```

Select the insertion first so the nested allele has flanks on the starting
route. Composition follows live graph connections. If `replace()` or `delete()`
removed bases from the saved route or a selected allele, composition raises
`ValueError`. It cannot replay the earlier edit.

## Search and reading sequence

```python
query = "CCCC"
graph.build_index(sequence_kind="dna", k=16)
hits = graph.search(query, sequence_kind="dna")
matches = repo.search(query, sgs=[graph], sequence_kind="dna")
graph.clear_index()
graph.all_sequences()
graph.to_dict()
graph.to_networkx()   # requires networkx
graph.to_rustworkx()  # requires rustworkx
```

Graph search returns `list[Locus]`. Repository search returns
`list[tuple[SequenceGraph, list[Locus]]]`, with one pair per graph with hits.
`repo.build_index(sequence_kind="dna", k=16)` indexes every graph. For
`repo.search(query, sgs=None, sequence_kind="dna")` and `repo.clear_index(sgs=None)`,
supply a nonempty list of graphs to restrict the operation. Both `None` and `[]`
mean **all graphs**, including when clearing indexes.

Search kinds include `"exact"`, `"dna"`, `"ssdna"` and `"protein"`. Exact is case-sensitive raw-byte matching without IUPAC
expansion or reverse-complement search; DNA matches both strands with IUPAC support. Check
result count and strand before choosing a target; a restriction site such as `GAATTC` can
match more than once. Build an index for repeated large-graph searches.

`locus.sequence` is a string in reading order; `str(locus)` also reads sequence.
`all_sequences()` is a list of distinct `Sequence` objects, one per different spelling of the
graph's paths, sorted by bases. They compare and hash by sequence. Indexing gives a
one-character string and a unit-step slice gives a `Sequence`. Gen builds the
list in full, and combinatorial enumeration can be exponential.
Repository and graph handles cannot cross threads; open a repository in the worker and
retrieve the graph by its typed id instead. NetworkX/rustworkx conversions need their
optional packages and return `DiGraph`/`PyDiGraph`, respectively.
