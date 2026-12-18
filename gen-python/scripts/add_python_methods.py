"""Include Python methods attached to extension classes in the generated stub."""

import ast
from pathlib import Path
from textwrap import indent

package = Path(__file__).resolve().parents[1] / "python" / "gen"
stub = package / "gen" / "__init__.pyi"
source = ast.parse((package / "_subgraphs.py").read_text())
method = next(
    item
    for item in source.body
    if isinstance(item, ast.FunctionDef) and item.name == "chunks"
)
method.body = [method.body[0], ast.Expr(ast.Constant(Ellipsis))]
text = stub.read_text()
index = text.index("    def subgraph(", text.index("class SequenceGraph:"))
stub.write_text(
    text[:index] + indent(ast.unparse(method), "    ") + "\n" + text[index:]
)
