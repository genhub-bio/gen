Plot widgets
============

.. currentmodule:: gen

:meth:`SequenceGraph.plot` and :meth:`Sample.plot` use the renderer you pass to
``renderer``, then the ``GEN_PLOT_RENDERER`` environment variable, then the
default for your Python session.

- ``"widget"``, the default in Jupyter, is the interactive widget. It needs a live Jupyter kernel and
  the ``jupyter`` extra.
- ``"text"``, the default everywhere else, draws the graph in characters for a terminal or script.
- ``"image"`` is a PNG image that notebooks display and ``save_png(path)`` writes to a file.

Text and interactive widgets
----------------------------

Both widgets support the navigation methods below. Chain them to choose a view
before saving it. This example assumes a single forward match for the query::

    [hit] = graph.search("GAATTC", sequence_kind="ssdna")
    widget = graph.plot(renderer="text")
    print(widget.show(hit).zoom_in())
    widget.save_png("ecori.png")

The interactive widget fills the width of the notebook cell. Lower ``detail`` or ``font_size`` to fit
more of the graph in it, or open it at a target with ``go_to``.

.. autoclass:: gen.text_widget.TextGraphWidget
   :exclude-members: __init__, __new__, handle_click

Static images
-------------

.. autoclass:: gen.png_image.PngImage
