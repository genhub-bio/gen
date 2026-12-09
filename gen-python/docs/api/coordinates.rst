Coordinates
===========

.. currentmodule:: gen

Gen addresses sequence by graph coordinates rather than by integer offsets, so a coordinate keeps
naming the same base after unrelated edits. A :class:`Locus` is a span, such as a search hit, a
region or an annotation. A :class:`Position` is one base of it, and a :class:`SuperPosition`
holds several positions at once, for example one on each branch after a fork.

.. autoclass:: Locus

.. autoclass:: Position

.. autoclass:: SuperPosition
