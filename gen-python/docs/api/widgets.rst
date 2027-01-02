Plot widgets
============

.. currentmodule:: gen

:meth:`SequenceGraph.plot` and :meth:`Sample.plot` draw a graph with one of three renderers, which the
``renderer`` argument can name:

- ``"widget"``, the default in Jupyter, is the interactive widget. It needs a live Jupyter kernel and
  the ``jupyter`` extra.
- ``"text"``, the default everywhere else, draws the graph in characters, for a terminal, a script or an AI agent's Python session.
- ``"image"`` is a PNG image that notebooks display and ``save_png(path)`` writes to a file.

The widget and the text drawing offer the same navigation methods, listed below, and each returns
the widget so calls can be chained::

    widget = graph.plot()
    widget.go_to(graph.search("GAATTC")[0]).zoom_in()
    widget.save_png("ecori.png")

The interactive widget fills the width of the notebook cell. Lower ``detail`` or ``font_size`` to fit
more of the graph in it, or open it at a target with ``go_to``.

.. autoclass:: gen.text_widget.TextGraphWidget
   :exclude-members: __init__, __new__, handle_click
