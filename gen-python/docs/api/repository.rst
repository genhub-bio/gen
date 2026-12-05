Repositories and history
========================

.. currentmodule:: gen

A :class:`Repository` is a folder holding a ``.gen`` directory. It is where sequences are
imported, where every edit is recorded as an :class:`Operation`, and where branches and remotes
live.

.. autoclass:: Repository

.. autofunction:: clone

History
-------

.. autoclass:: Branch

.. autoclass:: Operation

.. autoclass:: Transaction

Files and remotes
-----------------

.. autoclass:: Asset

.. autoclass:: Remote

.. autoclass:: HashId
