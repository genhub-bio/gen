"""Execute example notebooks and keep their graphs as images or text, since the interactive widgets
do not work in a saved notebook. Per-run details are stripped so re-running leaves them unchanged."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

WIDGET_MIME_TYPE = "application/vnd.jupyter.widget-view+json"
IMAGE_NOTE = "[This output is a {format} image, stripped from the saved notebook. Run the cell to see it.]"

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


def keep_images_of_widgets(notebook: nbformat.NotebookNode) -> None:
    """Drop the live view of each widget, leaving the image that its output also holds."""
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            output.get("data", {}).pop(WIDGET_MIME_TYPE, None)


def strip_images(notebook: nbformat.NotebookNode) -> int:
    """Replace every image a cell produced with a note, and return how many there were.

    Some cells ask for an image whatever the default renderer is, or draw one with another library.
    Images pasted into markdown cells are part of the text and stay.
    """
    stripped = 0
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            images = [kind for kind in data if kind.startswith("image/")]
            if not images:
                continue
            for kind in images:
                del data[kind]
                output.metadata.pop(kind, None)
            image_format = images[0].removeprefix("image/").split("+")[0].upper()
            data["text/plain"] = IMAGE_NOTE.format(format=image_format)
            stripped += 1
    return stripped


def normalize_notebook(notebook: nbformat.NotebookNode, execution_temp: Path) -> None:
    """Remove execution timestamps and normalize machine-specific output paths."""
    notebook.metadata.pop("widgets", None)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_NOTEBOOK_TIMEOUT_SECONDS,
        help="seconds a notebook may take end to end before its outputs are cleared instead",
    )
    parser.add_argument(
        "--renderer",
        choices=("image", "text"),
        default="image",
        help="how to save graphs; text also strips every other image, which keeps the notebooks small",
    )
    parser.add_argument("notebooks", nargs="*")
    arguments = parser.parse_args()

    filenames = arguments.notebooks or sorted(EXAMPLES_DIR.glob("*.ipynb"))
    environment = os.environ.copy()
    # Notebooks chain calls onto their plots, which an image does not support. So images come from
    # the widget's own output, and only text needs a different renderer.
    environment["GEN_PLOT_RENDERER"] = (
        "text" if arguments.renderer == "text" else "widget"
    )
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

        print(f"Executing {path.name} with {arguments.renderer} graphs ...", flush=True)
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
            keep_images_of_widgets(executed)
            if arguments.renderer == "text" and (stripped := strip_images(executed)):
                print(f"Stripped {stripped} images from {path.name}", flush=True)
            normalize_notebook(executed, execution_temp)
        nbformat.write(executed, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
