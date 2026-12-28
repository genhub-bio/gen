"""Detect Jupyter, and explain why ``plot(renderer="widget")`` cannot be drawn without it.

A ``plot()`` that names no renderer draws text outside Jupyter. One that asks for the widget there
gets an error that names the renderers it can use instead.
"""

from __future__ import annotations

import sys

# Read mostly by AI agents, so it also says how to read the text.
_NO_KERNEL_MESSAGE = """\
renderer="widget" draws an interactive widget, which needs a live Jupyter kernel, and this Python \
session is not running in one. Choose another renderer:

  print(graph.plot(renderer="text"))
      The graph as text. Read it left to right: nodes are sequence fragments, lines are the ways
      they join into full sequences, and an ellipsis marks bases left out. The result can be
      moved and zoomed, e.g. .go_to(locus), .zoom_in(), .scroll_right().

  graph.plot(renderer="image").save_png("graph.png")
      The graph as a PNG image, for viewing or for a document.

Samples take the same argument: sample.plot(renderer="text")."""

_MISSING_EXTRA_MESSAGE = """\
The interactive widget needs the optional Jupyter packages. Install them with \
`pip install "gen[jupyter]"` and restart the kernel, or use plot(renderer="image") or \
plot(renderer="text"), which need no extra packages."""


def in_jupyter_kernel() -> bool:
    """Return whether this process is running inside a live Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ipython = get_ipython()
    if ipython is None:
        return False
    # Hosts such as Google Colab run their own subclass of the kernel's shell.
    if any(cls.__name__ == "ZMQInteractiveShell" for cls in type(ipython).__mro__):
        return True
    return sys.platform == "emscripten" and callable(
        getattr(ipython, "send_comm", None)
    )


def interactive_widget_class() -> type:
    """Return the Jupyter widget class, or raise an error naming the renderers that work here."""
    if not in_jupyter_kernel():
        raise RuntimeError(_NO_KERNEL_MESSAGE)
    try:
        from .jupyter_widget import GraphWidget
    except ImportError as error:
        raise ImportError(_MISSING_EXTRA_MESSAGE) from error
    return GraphWidget
