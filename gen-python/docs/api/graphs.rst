Samples and sequence graphs
===========================

.. currentmodule:: gen

A :class:`SequenceGraph` holds one sequence, such as a chromosome, a plasmid or a library, with
all of its variants and alternatives. Graphs are grouped into a :class:`Sample`, which usually
stands for one biological sample or design.

Live routes and the current path
--------------------------------

A **connection** is a single step between positions. For two bases,
``right in (left + 1)`` tests that step. A **route** follows a series of
connections. Several routes can spell the same sequence, so
:meth:`SequenceGraph.all_sequences` lists each distinct spelling once.

The **current path** sets the coordinates for indexing, graph-name regions,
aligned plots and default FASTA export. Read ``graph.current_path`` or
``graph[:]`` for a :class:`Locus` snapshot. After an edit, read it again to
see the current coordinates. Check that attached GFF or BED files still
match them before using a feature as an edit target.

:meth:`SequenceGraph.connect` adds a direct step.
:meth:`SequenceGraph.disconnect` removes one without joining the flanks.
Neither changes the saved current path, even if a step on it disappears.
For example, in a fresh repository, add a shortcut and then cut the original
route at the fork::

    graph = repo.import_sequence("AACCGGTT", name="demo")
    saved = graph.current_path
    graph.connect(after=saved[1], before=saved[6])
    [shortcut] = graph.search("AATT", sequence_kind="exact")
    graph.disconnect(after=saved[1], before=saved[2])

    assert [str(s) for s in graph.all_sequences()] == ["AATT"]
    assert graph.current_path.sequence == "AACCGGTT"
    graph.set_path(shortcut)
    assert graph.current_path.sequence == "AATT"

:meth:`SequenceGraph.set_path` checks that the selected forward route still
runs from source to sink. In this example, ``graph.set_path(saved)`` would
fail until the missing step is restored. To try alleles on a different live
route without changing coordinates, pass it as ``reference_path`` to
:meth:`SequenceGraph.compose` or :meth:`SequenceGraph.compose_many`.

With a :class:`SuperPosition` on either side, one call adds every missing
pair or removes every existing pair between the two sets. Use separate calls
for specific pairs. A connection from the last base to the first leaves the
circular marker unchanged. Use :meth:`SequenceGraph.circularize` to close all
ends and mark the graph as circular.

Graph and sample API
--------------------

.. autoclass:: Sample

.. autoclass:: SequenceGraph

.. autoclass:: Node

.. autoclass:: Allele

Inclusive edit intervals
------------------------

Pass a single :class:`Position` or a ``(start, end)`` tuple to :meth:`SequenceGraph.replace` or :meth:`SequenceGraph.delete`.
Each endpoint can be a :class:`Position` or :class:`SuperPosition`. Supply both
in reading order on the same strand. Both endpoints are included.
For example, ``graph.delete((graph.start, midpoint))`` deletes every prefix
through a shared midpoint. For a locus, pass ``(locus.start, locus.end)``.
Use :meth:`SequenceGraph.span_between` to convert exclusive flanks to an inclusive span.

The tuple is one argument. To replace three bases and then remove the replacement::

    hit = graph.locus(0, 5)
    replacement = graph.replace((hit[2], hit[4]), "AC").locus
    graph.delete(span=(replacement.start, replacement.end))

When assembling a new graph, :meth:`Repository.stitch` accepts a :class:`Locus`
directly as a part. Its selected route becomes part of the new current path,
and the assembly retains alternatives between its endpoints.

Consider a fork where each letter is one base::

         +--> B --+
    A ---+        +--> D
         +--> C --+

* ``(B, B)`` edits only the upper arm.
* ``(A, D)`` includes the fork, both arms and the join.
* ``(B | C, B | C)`` selects both alternatives while keeping A and D.
* ``(A, B)`` would detach C. Gen rejects edits with a side entrance or exit.

Choose at most one start and one end per route. Replacement shares a single node
and deletion joins the flanks directly. Both can add previously missing combinations
of flanks. Edit isolated arms separately if needed.

Selecting connections for insertions
-------------------------------------

For :meth:`SequenceGraph.insert`, use ``after=`` to select outgoing connections or
``before=`` for incoming connections. Supply both to select the existing connections
between the two sets. The returned :class:`Allele` holds a single :class:`Locus`.
Each named position needs an adjacent match. The shared node then connects
every selected source to every selected destination.

If A connects to X and Y while B connects only to X, inserting after ``A | B``
creates a route from B to Y through the new node. Insert separately after A
and B to preserve their original pairings. Gen raises ``ValueError`` if a
position has no adjacent match or the shared node would create a cycle
between successive insertion sites.

An insertion updates the current path if it crosses the site.
To retain every original route and leave
the current path unchanged, use :meth:`SequenceGraph.add_variant` for a
replacement, :meth:`SequenceGraph.add_insertion` for an insertion,
:meth:`SequenceGraph.add_bypass` for a deletion, and
:meth:`SequenceGraph.add_subgraph` for a donor graph. ``add_variant`` takes the
same inclusive span as ``replace``. ``add_insertion`` takes the same exclusive
flanks as ``insert``.

Pass the alleles returned by ``add_variant``, ``add_insertion`` or ``add_bypass``
to :meth:`SequenceGraph.compose` or try several combinations with
:meth:`SequenceGraph.compose_many`. Both start from the current path by
default. Pass a complete, nonempty forward locus as ``reference_path`` to start
from another route. Use :meth:`SequenceGraph.set_path` to change the current
path for indexing and default FASTA export.

Import a library in its own sample with :meth:`Repository.import_library` or
:meth:`Repository.import_library_files` (parts FASTA followed by layout CSV).
Set ``merge_ends=True`` on import to share common ends within the library.
For a linear target, the following alternatives both keep bases 3 and 8.
Choose one operation per copy.

.. code-block:: python

    library = repo.import_library("cassette", parts_list, sample="inserts")
    graph.add_subgraph(library, after=graph[3], before=graph[8])
    # To replace [4:8] instead, use the same exclusive forward flanks.
    # graph.splice(library, after=graph[3], before=graph[8])

To place a DNA part on the reverse strand, use :meth:`Sequence.reverse_complement`
in its column before importing. Forward and reverse alternatives can share a column.
To reverse a whole design, reverse the column order too. Keep the target flanks
forward. The graph spells the oriented bases, while the annotation reads the
original part across any shared ends. Reverse-strand loci return uppercase DNA.

.. code-block:: python

    columns = [[gen.Sequence("first", "AA")], [gen.Sequence("second", "GC")]]
    reverse = [[part.reverse_complement() for part in column] for column in reversed(columns)]
    donor = repo.import_library("reverse", reverse, sample="inserts")
    assert donor[:].sequence == "GCTT"
    first = donor.get_annotation("first").locus
    assert (first.strand, first.sequence) == ("-", "AA")

:meth:`SequenceGraph.splice` uses a single shared graph fragment. With only
``after=``, all selected positions must have the same set of immediate successors
in the graph. With only ``before=``, they must have the same set of immediate
predecessors. The DNA sequences can differ.

In the example above, ``splice(fragment, after=A | B)`` raises ``ValueError``
because A connects to both X and Y while B connects only to X. Sharing the
fragment would create a new route from B to Y.

With both sides supplied, each left position must reach every right position.

Both :meth:`SequenceGraph.splice` and :meth:`SequenceGraph.add_subgraph` reuse
donor nodes unless a selected donor position also occurs on a retained route.
In that case Gen copies the selected nodes and their stored annotations.
A two-sided splice can reuse positions inside the replaced region and preserve
inherited annotations across a join. An alternative keeps every original
position. To create independent nodes and annotations at extraction, pass
``relabel_nodes=True`` to :meth:`SequenceGraph.subgraph`.

To return an edited piece to its parent, save the flanks around it before editing
and pass them to :meth:`SequenceGraph.splice` as ``after`` and ``before``.
Inherited annotations keep their identities. Renamed
chunks and relabeled subgraphs copy annotations and mark each clipped end
of the name with ``..`` in feature reading order.

Graph dominance
---------------

A sequence graph holds many sequences at once, one for each path through it. Dominance describes
what those paths have in common. Seen from a source node, node ``d`` *dominates* node ``n`` when
every path from the source to ``n`` goes through ``d``. Every node dominates itself, and the source
dominates every node it can reach.

In the graph below, ``A`` forks into ``B`` and ``C``, which meet again at ``D``::

         +--> B --+
    A ---+        +--> D ---> E
         +--> C --+

``A`` and ``D`` dominate ``E``. ``B`` and ``C`` do not, since either one can be avoided by taking
the other.

The dominators of a node form a chain: apart from the source, each node has one *immediate
dominator*, the closest of the others that dominate it. Here that is ``D`` for ``E`` and ``A`` for
``D``. :meth:`SequenceGraph.mandatory_nodes` follows this chain back from the target and reverses
it, so it returns ``D`` alone between ``A`` and ``E``. It finds the chain with the algorithm of
Cooper, Harvey and Kennedy (*A Simple, Fast Dominance Algorithm*), without listing paths, which
matters because a combinatorial library has exponentially many of them.

Cycles do not change the definition. A path that goes around a loop visits nodes more than once,
but the nodes it cannot avoid are the same, and a self-loop or a second connection between two
nodes opens no way around anything.

Dominance says which nodes are unavoidable, not which sequence is conserved: two branches that
spell the same bases are still two branches. A node is a stretch of one stored sequence, so the
list can hold several adjacent nodes where the graph is split by an edit elsewhere.

.. code-block:: python

    library = repo.import_library(
        "library",
        [
            [gen.Sequence("promoter", "TTGACA")],
            [gen.Sequence("short", "ATG"), gen.Sequence("long", "ATGAAA")],
            [gen.Sequence("linker", "GGATCC")],
            [gen.Sequence("terminator", "TTTTT")],
        ],
    )
    [node.sequence for node in library.mandatory_nodes()]
    # ['TTGACA', 'GGATCC', 'TTTTT']
