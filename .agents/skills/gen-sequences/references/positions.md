# Graph positions and search

Before editing, read this page and [Designing sequences](design.md) in full. Decide
which routes should change before choosing a target. A match on the current path
can share bases with other routes.

## Loci and positions

```python
locus = graph.region("vector:4-8")
graph.locus(4, 8)             # same span from path coordinates, no region string
len(locus)
locus.sequence
locus.strand
locus.start()
locus.end()
locus[0]
locus[-1]
locus[1:3]
locus.slice(1, 3)
locus.reverse_complement()
position = locus.start()
position.node
position.offset
position.strand
position.graph
position + 1
position - 1
position.on(other_graph)
combined = position | locus.end()
gen.SuperPosition(position, locus.end())
combined.positions
combined.graph
combined.on(other_graph)
combined + 1
```

Region coordinates are 0-based and half-open along a named graph/path or annotation.
`graph.region()` rejects regions resolved to another graph, ambiguous routes, empty
intervals, and out-of-range spans. Graph-name regions use the current path when available.
Locus offsets count bases in reading order, including across nodes and on the reverse
strand. `start()`/`end()` are the first/last **included base**, not interval boundary
coordinates. In contrast, `graph.start()` and `graph.end()` are zero-width positions outside
all routes. Test `position.is_start` or `position.is_end`. Moving one step inward can give
several first or last bases. Moving beyond the graph raises `IndexError`.
Use `graph.locus()` directly even on unnamed graphs. Integer bounds are half-open
(`graph.locus(4, 8)` reads offsets 4 through 7). Two positions include both bases
(`graph.locus(locus.start(), locus.end())`) and must follow the current path's strand
and order. Do not mix bound types. Both forms require one nonempty, unambiguous span.
Use `subgraph()` to retain alternatives across a fork.

Integer indexing returns a `Position`; unit-step slicing returns a `Locus`. Python slicing
supports omitted/negative/clipped bounds; explicit `slice(start, end)` requires an in-range
nonempty span. Empty slices raise `IndexError` and steps other than one fail. Reverse
complement changes strand and reading order; use `reverse_complement()`, not `[::-1]`.

A `Node` exposes its bases as `node.sequence` and its length as `len(node)` or `node.length`.
Indexing and slicing follow the same rules as for loci, on the forward strand. `node[-1]`
is the last graph-attached position and `node[2:6]` spans node-local offsets 2 through 5
when present.
`Position.offset` is relative to its node, not a path coordinate. Use typed endpoints rather
than reconstructing targets from offsets.

Positions from search, regions, edits, and annotation loci carry graph context. Arithmetic
walks the current graph in reading order; a fork can turn a `Position` into `SuperPosition`.
Adding or subtracting steps from a `SuperPosition` advances every endpoint. Forks add
endpoints and routes reaching the same position on the same step merge. The result stays
a `SuperPosition` even with one endpoint. Inspect `.positions` before assuming a single site.
Objects read from one graph share its handle. `.on(graph)`
attaches the same address to another graph (for example a sample copy); it does not
translate path coordinates. Unions reject attached positions from different graphs.

### Finding shared boundaries

Use `graph.mandatory_nodes()` to find nodes every active route visits in traversal order,
including stacked alternatives. This avoids enumerating a library. To narrow the search,
pass `start=left.end()`, `end=right.start()`, or both. Each supplied bound excludes its
**entire node**, regardless of offset or strand. An empty list can also mean the end is
unreachable.

```python
# Inspect candidates before choosing a boundary shared by all routes.
for node in graph.mandatory_nodes():
    print(len(node), node[:].sequence)
```

Pass `[node[i]]` to `chunks()` for a cut or `[node[i:j]]` to share that span.
For libraries, `merge_ends=True` can expose shared bases at internal column boundaries.
A mandatory node need not cover a whole annotated part.

## Search and reading sequence

```python
graph.search(query, sequence_kind="dna")
repo.search(query, sgs=None, sequence_kind="dna")
graph.build_index(sequence_kind="dna", k=16)
repo.build_index(sequence_kind="dna", k=16)         # every sequence graph
graph.clear_index()
repo.clear_index(sgs=None)
graph.all_sequences()
graph.to_dict()
graph.to_networkx()
graph.to_rustworkx()
```

Graph search returns `list[Locus]`; repository search returns
`list[(SequenceGraph, list[Locus])]`. `sgs` is a list of graph objects to restrict the search to. Kinds: `"exact"`,
`"dna"`, `"ssdna"`, `"protein"`. Exact is case-sensitive raw-byte matching without IUPAC
expansion or reverse-complement search; DNA matches both strands with IUPAC support. Check
result count and strand before choosing a target; a restriction site such as `GAATTC` can
match more than once. Build an index for repeated large-graph searches.

`locus.sequence` is a string in reading order; `str(locus)` also reads sequence.
`all_sequences()` is a list of distinct `Sequence` objects, one per different spelling of the
graph's paths, sorted by bases (`str(sequence)` is the bases; they also compare, hash and slice
like that string). It is built in full, and combinatorial enumeration can be exponential. `node.sequence` reads a `Node`'s bases.
Repository and graph handles cannot cross threads; open a repository in the worker and
retrieve the graph by its typed id instead. NetworkX/rustworkx conversions need their
optional packages and return `DiGraph`/`PyDiGraph`, respectively.
