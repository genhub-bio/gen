"""Python bindings to the Gen version control system."""

import os as _os
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("gen")
except _PackageNotFoundError:
    __version__ = "0.0.0"


# Bindings can come through a Python intermediate layer (helpers.py) or the compiled Rust library itself

# Directly from Rust
from .gen import (
    Annotation,
    Asset,
    Branch,
    Transaction,
    HashId,
    Locus,
    Node,
    Operation,
    Position,
    Repository,
    Sample,
    Sequence,
    SequenceGraph,
    SuperPosition,
)
from .gen import Remote as Remote

try:
    from .gen import clone as clone
except ImportError:
    _has_clone = False
else:
    _has_clone = True

from .browser import NotebookSession, NotebookSessionError, execute_repository_command

# Only a live Jupyter kernel can display the browser canvas. Route terminals,
# scripts, and AI REPLs to the text widget even when the optional dependencies
# happen to be installed.
from .text_widget import TextGraphWidget, _in_jupyter_kernel

if _in_jupyter_kernel() and _os.environ.get("GEN_NOTEBOOK_TEXT_OUTPUT") != "1":
    try:
        from .jupyter_widget import GraphWidget, freeze_all_widgets
    except ImportError:
        GraphWidget = TextGraphWidget
        freeze_all_widgets = None
else:
    GraphWidget = TextGraphWidget
    freeze_all_widgets = None

# Widgets are only ever returned by plot(), so they are not part of the public namespace.
__all__ = [
    "Annotation",
    "Asset",
    "Branch",
    "Transaction",
    "HashId",
    "Locus",
    "Node",
    "NotebookSession",
    "NotebookSessionError",
    "Operation",
    "Position",
    "Remote",
    "Repository",
    "Sample",
    "Sequence",
    "SequenceGraph",
    "SuperPosition",
    "execute_repository_command",
    "freeze_all_widgets",
]

if _has_clone:
    __all__.append("clone")


def __dir__() -> list[str]:
    # Keep submodules and helper imports out of dir(gen) and tab completion.
    return sorted(__all__)
