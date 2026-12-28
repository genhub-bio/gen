Samples and sequence graphs
===========================

.. currentmodule:: gen

A :class:`SequenceGraph` holds one sequence, such as a chromosome, a plasmid or a library, with
all of its variants and alternatives. Graphs are grouped into a :class:`Sample`, which usually
stands for one biological sample or design.

.. autoclass:: Sample

.. autoclass:: SequenceGraph

.. autoclass:: Node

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
