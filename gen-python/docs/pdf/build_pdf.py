"""Turn the Sphinx singlehtml build into print HTML for WeasyPrint.

Adds a cover and a contents page, fixes singlehtml's `#document-x#anchor` links, and fits wide
text-widget drawings to the page instead of wrapping them. Run through `make -C gen-python docs-pdf`.
"""

import html
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SOURCE, TARGET = sys.argv[1], sys.argv[2]
DRAWING = re.compile(r"[─━│┃┊┏┓┗┛├┠┡┢┤┨┩┪┬┯┱┲┴┷┹┺┼┿╃╄╅╆╌═╟╢╭╮╯╰◀◁]")
PORTRAIT_COLS = 106  # characters of 7.3pt Menlo across the A4 portrait text width
LANDSCAPE_COLS = 162

text = Path(SOURCE).read_text(encoding="utf8")
text = re.sub(r'href="#document-[^"#]*#', 'href="#', text)


def fit(match):
    attributes, body = match.group(1), match.group(2)
    plain = html.unescape(re.sub(r"<[^>]+>", "", body))
    if not DRAWING.search(plain):
        return match.group(0)
    # Strip trailing spaces and runs of empty canvas rows; a fully empty row holds no drawing.
    body = re.sub(r"[ \t]+(?=\n|$)", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    plain = html.unescape(re.sub(r"<[^>]+>", "", body))
    # The text widget prints the graph's name on its own first row, at the right of the canvas.
    # Move it to the left so it does not set the width of the whole drawing.
    first = re.match(r"((?:<[^>]+>)*)( +)([^\s<]+)((?:<[^>]+>)*)\n", body)
    if first and not DRAWING.search(first.group(3)):
        body = (
            first.group(1)
            + first.group(3)
            + first.group(4)
            + "\n"
            + body[first.end() :]
        )
        plain = html.unescape(re.sub(r"<[^>]+>", "", body))
    # Remove the indentation every row of the drawing below its name shares. Each row may start
    # with highlighting tags, so the spaces are removed after them.
    head, _, rest = body.partition("\n")
    rows = html.unescape(re.sub(r"<[^>]+>", "", rest)).split("\n")
    indent = min(
        (len(row) - len(row.lstrip(" ")) for row in rows if row.strip()), default=0
    )
    if indent:
        rest = re.sub(rf"(^|\n)((?:<[^>]+>)*) {{{indent}}}", r"\1\2", rest)
        body = head + "\n" + rest
        plain = html.unescape(re.sub(r"<[^>]+>", "", body))
    width = max(len(line) for line in plain.split("\n"))
    if width <= PORTRAIT_COLS:
        return f"<pre{attributes}>{body}</pre>"
    if width <= PORTRAIT_COLS * 7.3 / 4.2:
        size = 7.3 * PORTRAIT_COLS / width
        return f'<pre{attributes} class="drawing" style="font-size:{size:.2f}pt">{body}</pre>'
    size = max(2.4, 7.3 * LANDSCAPE_COLS / width)
    return f'<pre{attributes} class="drawing wide" style="font-size:{size:.2f}pt">{body}</pre>'


text = re.sub(r"<pre([^>]*)>(.*?)</pre>", fit, text, flags=re.DOTALL)

GEN_PYTHON = Path(__file__).resolve().parents[2]
revision = subprocess.run(
    ["git", "-C", str(GEN_PYTHON), "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    check=False,
).stdout.strip()
with open(GEN_PYTHON / "Cargo.toml", "rb") as manifest:
    package_version = tomllib.load(manifest)["package"]["version"]
cover = (
    '<div class="cover"><div class="title">gen</div>'
    '<div class="subtitle">Python API documentation</div>'
    '<div class="subtitle">Guides and API reference</div>'
    f'<div class="meta">Version {package_version} · built from {revision}</div></div>'
)
entries = []
for match in re.finditer(r'<span id="(document-[^"]+)"></span>', text):
    heading = re.search(r"<h([1-6])[^>]*>(.*?)</h\1>", text[match.end() :], re.DOTALL)
    title = (
        html.unescape(re.sub(r"<[^>]+>", "", heading.group(2))).replace("¶", "").strip()
    )
    document = match.group(1)[len("document-") :]
    level = 0 if "/" not in document or document == "api/index" else 1
    entries.append((match.group(1), title, level))
contents = (
    '<div class="pdf-toc"><h2>Contents</h2><ul>'
    + "".join(
        f'<li class="l{level}"><a href="#{anchor}">{html.escape(title)}</a></li>'
        for anchor, title, level in entries
    )
    + "</ul></div>"
)
marker = '<div class="body" role="main">'
assert marker in text
text = text.replace(marker, marker + cover + contents, 1)
Path(TARGET).write_text(text, encoding="utf8")
print(f"{len(entries)} contents entries, revision {revision}")
