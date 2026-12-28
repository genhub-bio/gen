Coordinates
===========

.. currentmodule:: gen

Gen addresses sequence by graph coordinates rather than by integer offsets, so a coordinate keeps
naming the same base after unrelated edits. A :class:`Locus` is a span, such as a search hit, a
region or an annotation. A :class:`Position` is one base of it, and a :class:`SuperPosition`
holds several positions at once, for example one on each branch after a fork.

Combining positions with ``a | b`` gives one :class:`SuperPosition`.
:meth:`SequenceGraph.insert` treats it as one side of an insertion and shares
the new sequence across the selected routes. A tuple ``(a, b)`` instead names
an inclusive interval for :meth:`SequenceGraph.replace` or
:meth:`SequenceGraph.delete`. Either endpoint can itself be a superposition.

.. autoclass:: Locus

.. autoclass:: Position

.. autoclass:: SuperPosition
