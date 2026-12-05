Plot widgets
============

.. currentmodule:: gen

:meth:`SequenceGraph.plot` and :meth:`Sample.plot` return a widget. In a live Jupyter kernel with
the ``jupyter`` extra installed it is an interactive ``GraphWidget``; anywhere else, such as a
terminal, a script or an AI agent's Python session, it is a text widget that draws the graph as
text. Both offer the same navigation methods, listed below, and each returns the widget so calls
can be chained::

    widget = graph.plot()
    widget.go_to(graph.search("GAATTC")[0]).zoom_in()
    widget.save_png("ecori.png")

.. autoclass:: gen.text_widget.TextGraphWidget
   :exclude-members: __init__, __new__, handle_click
