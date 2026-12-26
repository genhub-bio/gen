PYENV_PYTHON := $(shell pyenv which python)
PYENV_PREFIX := $(shell pyenv prefix)
VENV := $(abspath ../.venv)
VENV_PYTHON := $(VENV)/bin/python
VENV_PYTEST := $(VENV)/bin/pytest
VENV_JUPYTER := $(VENV)/bin/jupyter
VENV_PIP := $(VENV)/bin/pip
VENV_PLAYWRIGHT := $(VENV)/bin/playwright
RENDERER ?= image
STUB_FILE := python/gen/gen/__init__.pyi
DOCS_BUILD := docs/_build/html
DOCS_SINGLE := docs/_build/singlehtml
DOCS_PDF := docs/_build/gen-python-docs.pdf

.PHONY: help bindings-test api-test notebook-clear-output notebook-test notebook-freeze test stubs stubs-check docs docs-pdf

help:
	@echo "Available targets:"
	@echo "  bindings-test         Run Rust binding tests using the pyenv Python and its library path"
	@echo "  api-test              Build via the root Makefile's 'python' target, then exercise the"
	@echo "                        installed extension's public API (tests/*.py)"
	@echo "  notebook-clear-output Clear outputs from example notebooks in place"
	@echo "  notebook-test         Build via the root Makefile's 'python' target, then run notebook tests"
	@echo "  notebook-freeze       Execute example notebooks and save their graphs as images (RENDERER=text for text and no images), clearing any that take over 5 minutes"
	@echo "  stubs                 Regenerate the Python type stubs from the Rust annotations"
	@echo "  stubs-check           Fail if the committed stubs are stale (leaves files untouched)"
	@echo "  docs                  Build the Sphinx API docs into $(DOCS_BUILD), failing on any warning"
	@echo "  docs-pdf              Build the docs as one PDF, $(DOCS_PDF) (needs Pango)"
	@echo "  test                  Run all tests (bindings-test + api-test + notebook-test)"

bindings-test:
	PYO3_PYTHON="$(PYENV_PYTHON)" \
	LD_LIBRARY_PATH="$(PYENV_PREFIX)/lib:$(LD_LIBRARY_PATH)" \
	DYLD_LIBRARY_PATH="$(PYENV_PREFIX)/lib:$(DYLD_LIBRARY_PATH)" \
	cargo t

# Regenerates $(STUB_FILE) from the #[gen_stub_*] annotations and doc comments in src/. Fix a wrong
# stub in the Rust source (override_type, skip, docs), not in the .pyi, which is overwritten.
stubs:
	cargo run --features abi3 --bin stub_gen
	ruff format $(STUB_FILE)

# Fails when the committed stub is stale, without leaving the regenerated file behind.
stubs-check:
	cp $(STUB_FILE) $(STUB_FILE).committed
	$(MAKE) stubs
	@if cmp -s $(STUB_FILE) $(STUB_FILE).committed; then \
		rm $(STUB_FILE).committed; echo "stubs are up to date"; \
	else \
		diff -u $(STUB_FILE).committed $(STUB_FILE) | head -40; \
		mv $(STUB_FILE).committed $(STUB_FILE); \
		echo "stubs are stale: run 'make -C gen-python stubs' and commit the result"; exit 1; \
	fi

# The docs read the committed stub, so run `make stubs` first after changing Rust doc comments.
docs:
	@[ -d $(VENV) ] || python3 -m venv $(VENV)
	$(VENV_PIP) install -q -r docs/requirements.txt
	$(VENV_PYTHON) -m sphinx -W --keep-going -b html docs $(DOCS_BUILD)

# One PDF of the docs: a single-page HTML build in Sphinx's plain theme, laid out for print with
# docs/pdf/print.css and rendered by WeasyPrint.
docs-pdf:
	@[ -d $(VENV) ] || python3 -m venv $(VENV)
	$(VENV_PIP) install -q -r docs/requirements.txt -r docs/pdf/requirements.txt
	$(VENV_PYTHON) -m sphinx -W --keep-going -b singlehtml -D html_theme=basic docs $(DOCS_SINGLE)
	$(VENV_PYTHON) docs/pdf/build_pdf.py $(DOCS_SINGLE)/index.html $(DOCS_SINGLE)/print.html
	$(VENV_PYTHON) -m weasyprint -q -s docs/pdf/print.css $(DOCS_SINGLE)/print.html $(DOCS_PDF)
	@echo "Wrote $(DOCS_PDF)"

api-test:
	$(MAKE) -C .. python
	$(VENV_PYTHON) -m unittest discover -s tests -v

notebook-clear-output:
	$(VENV_JUPYTER) nbconvert --clear-output --inplace examples/*.ipynb

notebook-test:
	$(MAKE) -C .. python
	$(VENV_PYTEST) --nbmake --nbmake-timeout=120 examples/

# Execute example notebooks and save their graphs as images, or as text without any images with RENDERER=text.
# Pass NOTEBOOKS to select files.
notebook-freeze:
	$(MAKE) -C .. python
	$(VENV_PYTHON) scripts/freeze_notebooks.py --renderer=$(RENDERER) $(NOTEBOOKS)

test: notebook-clear-output bindings-test api-test notebook-test
