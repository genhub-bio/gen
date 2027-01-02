"""Python bindings to the Gen version control system."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("gen")
except _PackageNotFoundError:
    __version__ = "0.0.0"


# Bindings can come through a Python intermediate layer (helpers.py) or the compiled Rust library itself

# Directly from Rust
from .gen import (
    Allele,
    Annotation,
    Asset,
    Branch,
    Transaction,
    HashId,
    Locus,
    Node,
    Operation,
    Position,
    Remote,
    Repository,
    Sample,
    Sequence,
    SequenceGraph,
    SuperPosition,
    clone,
    install_skill,
)

from ._renderers import in_jupyter_kernel as _in_jupyter_kernel

# Freezing talks to the notebook's frontend, so it only exists where there can be one.
if _in_jupyter_kernel():
    try:
        from .jupyter_widget import freeze_all_widgets
    except ImportError:
        freeze_all_widgets = None
else:
    freeze_all_widgets = None

# Widgets are only ever returned by plot(), so they are not part of the public namespace.
__all__ = [
    "Allele",
    "Annotation",
    "Asset",
    "Branch",
    "Transaction",
    "HashId",
    "Locus",
    "Node",
    "Operation",
    "Position",
    "Remote",
    "Repository",
    "Sample",
    "Sequence",
    "SequenceGraph",
    "SuperPosition",
    "clone",
    "freeze_all_widgets",
    "install_skill",
]


def __dir__() -> list[str]:
    # Keep submodules and helper imports out of dir(gen) and tab completion.
    return sorted(__all__)
