"""Execute example notebooks with text graph output, and strip images and per-run details so
re-running leaves them unchanged."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

PYTHON_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PYTHON_DIR / "examples"
REPOSITORY_DIR = PYTHON_DIR.parent
TEMPORARY_PLACEHOLDER = "/tmp/gen-notebook"
DEFAULT_NOTEBOOK_TIMEOUT_SECONDS = 300


def merge_adjacent_streams(
    outputs: list[nbformat.NotebookNode],
) -> list[nbformat.NotebookNode]:
    """Join consecutive outputs of one stream, which the kernel splits at timing-dependent points."""
    merged: list[nbformat.NotebookNode] = []
    for output in outputs:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and output.output_type == "stream"
            and previous.output_type == "stream"
            and previous.name == output.name
        ):
            previous.text += output.text
        else:
            merged.append(output)
    return merged


def normalize_notebook(notebook: nbformat.NotebookNode, execution_temp: Path) -> None:
    """Remove execution timestamps and normalize machine-specific output paths."""
    replacements = (
        (
            re.compile(rf"{re.escape(str(execution_temp))}/[^/\s\"']+"),
            TEMPORARY_PLACEHOLDER,
        ),
        (re.compile(rf"{re.escape(str(REPOSITORY_DIR))}(?=/|[\s\"']|$)"), "$REPO"),
        (re.compile(rf"{re.escape(str(Path.home()))}(?=/|[\s\"']|$)"), "$HOME"),
    )

    def normalize_output(value):
        if isinstance(value, str):
            for pattern, replacement in replacements:
                value = pattern.sub(replacement, value)
        elif isinstance(value, dict):
            for key, item in value.items():
                value[key] = normalize_output(item)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = normalize_output(item)
        return value

    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.metadata.pop("execution", None)
        cell.outputs = merge_adjacent_streams(cell.outputs)
        for output in cell.outputs:
            normalize_output(output)


def clear_notebook(path: Path) -> None:
    """Remove every output, execution count and execution timestamp from a notebook."""
    notebook = nbformat.read(path, as_version=4)
    notebook.metadata.pop("widgets", None)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
    nbformat.write(notebook, path)


def is_graphical(mime_type: str) -> bool:
    return (
        mime_type.startswith("image/")
        or mime_type == "application/vnd.jupyter.widget-view+json"
    )


def has_graphical_output(notebook: nbformat.NotebookNode) -> bool:
    return any(
        is_graphical(mime_type)
        for cell in notebook.cells
        for output in cell.get("outputs", [])
        for mime_type in output.get("data", {})
    )


def strip_graphical_outputs(notebook: nbformat.NotebookNode) -> int:
    """Remove images and widgets from the outputs, and return how many outputs had one.

    The text beside an image stays, such as `PngImage(51234 bytes)`, so that a reviewer can see
    that the cell draws something.
    """
    notebook.metadata.pop("widgets", None)
    stripped = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for output in cell.outputs:
            graphical = [
                mime_type
                for mime_type in output.get("data", {})
                if is_graphical(mime_type)
            ]
            for mime_type in graphical:
                del output.data[mime_type]
                output.metadata.pop(mime_type, None)
            stripped += bool(graphical)
            if output.get("data") or not graphical:
                kept.append(output)
        cell.outputs = kept
    return stripped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--if-graphical", action="store_true")
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_NOTEBOOK_TIMEOUT_SECONDS,
        help="seconds a notebook may take end to end before its outputs are cleared instead",
    )
    parser.add_argument("notebooks", nargs="*")
    arguments = parser.parse_args()

    filenames = arguments.notebooks or sorted(EXAMPLES_DIR.glob("*.ipynb"))
    environment = os.environ.copy()
    environment["GEN_PLOT_RENDERER"] = "text"
    # Figures are stripped from the result, so matplotlib needs no display.
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(PYTHON_DIR / "python"), environment.get("PYTHONPATH")))
    )

    for filename in filenames:
        path = Path(filename)
        if not path.exists() and len(path.parts) == 1:
            path = EXAMPLES_DIR / path
        path = path.resolve()
        if path.parent != EXAMPLES_DIR or path.suffix != ".ipynb" or not path.is_file():
            parser.error(f"Expected an example notebook: {filename}")

        if arguments.if_graphical and not has_graphical_output(
            nbformat.read(path, as_version=4)
        ):
            print(f"Skipping {path.name}: no embedded graphical output", flush=True)
            continue

        print(f"Executing {path.name} with text graph output ...", flush=True)
        # Publish only the normalized notebook after execution and validation succeed.
        with tempfile.TemporaryDirectory() as staging_directory:
            staging = Path(staging_directory).resolve()
            execution_temp = staging / "tmp"
            execution_temp.mkdir()
            kernel_environment = environment | dict.fromkeys(
                ("TMPDIR", "TEMP", "TMP"), str(execution_temp)
            )
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "nbconvert",
                        "--to=notebook",
                        "--execute",
                        f"--output-dir={staging}",
                        "--ExecutePreprocessor.store_widget_state=False",
                        "--ExecutePreprocessor.timeout=120",
                        str(path),
                    ],
                    env=kernel_environment,
                    check=False,
                    timeout=arguments.timeout,
                )
            except subprocess.TimeoutExpired:
                clear_notebook(path)
                print(
                    f"{path.name} took longer than {arguments.timeout} seconds; its outputs were cleared",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if result.returncode:
                return result.returncode
            executed = nbformat.read(staging / path.name, as_version=4)
            stripped = strip_graphical_outputs(executed)
            if stripped:
                print(
                    f"Stripped {stripped} graphical outputs from {path.name}",
                    flush=True,
                )
            normalize_notebook(executed, execution_temp)
        nbformat.write(executed, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
