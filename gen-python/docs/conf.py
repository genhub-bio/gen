"""Sphinx configuration for the gen Python API documentation.

The compiled extension `gen.gen` is documented from its generated type stub instead of an
imported build, so the docs need no Rust toolchain and carry the stub's type annotations.
README.md in this folder explains the choice.
"""

import importlib.util
import sys
import types
from pathlib import Path

DOCS = Path(__file__).resolve().parent
PACKAGE_ROOT = DOCS.parent
PYTHON_SOURCE = PACKAGE_ROOT / "python"
STUB = PYTHON_SOURCE / "gen" / "gen" / "__init__.pyi"


def _load_stub_module():
    """Execute the extension's stub as the `gen.gen` module.

    A stub is valid Python whose bodies are docstrings, so executing it gives classes and
    functions that autodoc reads like any other: docstrings from the Rust doc comments and
    signatures with their annotations. Postponed annotations let a class name another that is
    defined further down, and dropping the `builtins.` prefix makes `str` render as `str`.
    """
    source = STUB.read_text(encoding="utf-8").replace("builtins.", "")
    source = "from __future__ import annotations\n" + source
    module = types.ModuleType("gen.gen")
    module.__file__ = str(STUB)
    sys.modules["gen.gen"] = module
    exec(compile(source, str(STUB), "exec"), module.__dict__)
    return module


def _import_gen():
    """Import the pure-Python `gen` package from the source tree on top of the stub."""
    for name in [
        name for name in sys.modules if name == "gen" or name.startswith("gen.")
    ]:
        del sys.modules[name]
    sys.path.insert(0, str(PYTHON_SOURCE))
    _load_stub_module()
    spec = importlib.util.spec_from_file_location(
        "gen",
        PYTHON_SOURCE / "gen" / "__init__.py",
        submodule_search_locations=[str(PYTHON_SOURCE / "gen")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["gen"] = package
    package.gen = sys.modules["gen.gen"]
    spec.loader.exec_module(package)
    return package


gen = _import_gen()

# `freeze_all_widgets` is only bound inside a live Jupyter kernel, so document the function the
# kernel would bind. It needs the optional `jupyter` extra, which the docs requirements install.
if gen.freeze_all_widgets is None:
    from gen.jupyter_widget import freeze_all_widgets as _freeze_all_widgets

    gen.freeze_all_widgets = _freeze_all_widgets

# Everything in `gen.__all__` is documented, and cross-referenced, under the name users import.
for _name in gen.__all__:
    _value = getattr(gen, _name)
    if getattr(_value, "__module__", "").startswith("gen"):
        try:
            _value.__module__ = "gen"
        except (AttributeError, TypeError):
            pass


project = "gen"
author = "the Gen developers"
copyright = "the Gen developers"
release = gen.__version__ if gen.__version__ != "0.0.0" else ""
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "README.md"]

# Single backticks in docstrings name Python objects, as they do in the stubs and the Markdown
# guides, so they link when the name resolves and render as code when it does not.
default_role = "py:obj"

autodoc_member_order = "groupwise"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
autodoc_default_options = {
    "members": True,
    "special-members": (
        "__len__, __getitem__, __contains__, __iter__, __add__, __sub__, __or__, __enter__, "
        "__exit__"
    ),
}
python_use_unqualified_type_names = True
python_display_short_literal_types = True

# NumPy-style sections, with "optional", "default ..." and literal choices such as {"soft", "hard"}
# in parameter types rendered as such rather than looked up as classes.
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = False
napoleon_preprocess_types = True
napoleon_type_aliases = {"TextGraphWidget": "~gen.text_widget.TextGraphWidget"}

# Every reference must resolve, apart from these names from other packages and from the plot
# widgets, which are not part of the documented namespace.
nitpicky = True
nitpick_ignore = [
    ("py:class", name)
    for name in [
        "callable",
        "iterable",
        "iterator",
        "Mapping",
        "Comm",
        "GraphWidget",
        "PngImage",
        "gen.gen.SampleIterator",
        "Bio.Seq.Seq",
        "Bio.SeqRecord.SeqRecord",
        "ipywidgets.Widget",
        "networkx.DiGraph",
        "rustworkx.PyDiGraph",
    ]
] + [
    ("py:obj", "networkx.DiGraph"),
    ("py:obj", "rustworkx.PyDiGraph"),
]


def _resolve_in_gen(app, env, node, contnode):
    """Resolve a Python reference that failed as written by looking it up under `gen`.

    Docstrings name objects as users import them, such as `Locus` or `Sample.plot`, also from
    modules documented under another name, such as the plot widget.
    """
    if node.get("refdomain") != "py":
        return None
    target = node["reftarget"]
    if target.startswith("gen.") or target.startswith("~"):
        return None
    domain = env.get_domain("py")
    return domain.resolve_xref(
        env,
        node["refdoc"],
        app.builder,
        node["reftype"],
        f"gen.{target}",
        node,
        contnode,
    )


def setup(app):
    # Autodoc sees the re-exported classes in gen/__init__.py. Invalidate its
    # cached signatures and docstrings when the underlying stub changes too.
    app.add_config_value("gen_stub_mtime", STUB.stat().st_mtime_ns, "env")
    app.connect("missing-reference", _resolve_in_gen)


intersphinx_mapping = {"python": ("https://docs.python.org/3", None)}

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

html_theme = "furo"
html_title = "gen Python API"
html_static_path = []
