# How these docs are built

`make -C gen-python docs` builds the HTML into `gen-python/docs/_build/html` and fails on any
warning, including a cross-reference that does not resolve. Read the Docs runs the same build from
`.readthedocs.yaml` at the repository root.

## Tools

- **Sphinx autodoc with napoleon.** The docstrings use the NumPy style (`Parameters`, `Returns`,
  `Raises`, `Examples`), which napoleon turns into Sphinx fields.
- **The type stub instead of the compiled module.** Most of the API is the PyO3 extension
  `gen.gen`. Imported, its classes expose docstrings but no type annotations, and its signatures
  have no types. Its stub, `python/gen/gen/__init__.pyi`, is generated from the same Rust doc
  comments by `make stubs`, carries the annotations, and `make stubs-check` says when it is stale.
  `conf.py` executes the stub as the module `gen.gen` and imports the pure-Python package from the
  source tree on top of it, so autodoc documents real Python objects with full signatures. Tools
  that parse stubs statically, such as sphinx-autoapi, would also work, but give less control over
  page layout and the names objects are documented under.
- **Public names.** Everything in `gen.__all__` is documented as `gen.<name>`, the way it is
  imported. A reference that does not resolve as written, such as `Locus` or `Sample.plot`, is
  looked up again under `gen`, so docstrings can name objects as users do.
- **Reference only.** Apart from the landing page, these docs are the API reference. Tutorials
  live at genhub.bio/docs and in the example notebooks, which these docs link to but do not
  include.

## Read the Docs and the Rust build

The build on Read the Docs installs only `requirements.txt`. Building the extension there would
need Rust (edition 2024), capnp and maturin, and a release build of the extension takes about four
minutes on a recent laptop with many cores. Read the Docs builders have fewer cores and a build
time limit, so a full build would be slow and could time out, and it would add nothing: the docs
read the stub, which `make stubs-check` compares with the Rust source.

If the extension is ever needed, for example to execute code in the docs, something like this
untested sketch would go in `.readthedocs.yaml`:

```yaml
build:
  os: ubuntu-24.04
  tools:
    python: "3.12"
    rust: "latest"
  apt_packages:
    - capnproto
  jobs:
    pre_install:
      - pip install maturin
      - maturin build --release --manifest-path gen-python/Cargo.toml --features abi3,extension-module --out dist
      - pip install dist/*.whl
```

## Writing docstrings

Fix a docstring of the extension in the Rust doc comment under `src/python_api`, then run
`make stubs`; never edit the `.pyi` by hand. Use single backticks for names of Python objects,
which become links, and double backticks for literal values such as ``"soft"``. Write for a
biologist using the package: what a method does to the sequences, not how it is implemented.
