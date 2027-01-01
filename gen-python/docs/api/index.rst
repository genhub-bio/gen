API reference
=============

Everything below is importable from the top-level ``gen`` package, for example
``gen.Repository`` or ``gen.Locus``.

.. currentmodule:: gen

Repositories and history
------------------------

.. autosummary::
   :nosignatures:

   Repository
   clone
   Branch
   Operation
   Transaction
   Asset
   Remote
   HashId

Samples and sequence graphs
---------------------------

.. autosummary::
   :nosignatures:

   Sample
   SequenceGraph
   Allele
   Node

Coordinates
-----------

.. autosummary::
   :nosignatures:

   Locus
   Position
   SuperPosition

Sequences and annotations
-------------------------

.. autosummary::
   :nosignatures:

   Sequence
   Annotation

Notebooks and tools
-------------------

.. autosummary::
   :nosignatures:

   freeze_all_widgets
   install_skill

.. toctree::
   :hidden:

   repository
   graphs
   coordinates
   sequences
   widgets
   notebooks
