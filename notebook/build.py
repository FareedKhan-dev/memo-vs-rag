"""Build the course notebook from its section files, optionally execute it, then check it.

Section files live in notebook/sections, read in name order. A line starting with "%% md" or "%% code"
opens a new cell. "%% code @source memokit.clients:digest,Store" opens a code cell whose first
lines are the exact source of those definitions in the package, so the notebook shows the tested code.

    python notebook/build.py            # assemble only
    python notebook/build.py --execute  # assemble, run every cell, save the outputs
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import re
import textwrap
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
OUT = HERE / "memory_as_a_model.ipynb"
# "%% md [repo]" marks a cell written for the public repository's edition only, and "[norepo]" one left out of
# it; this build skips [repo] cells, and the repository's copy of the sections carries no marks at all
MARK = re.compile(r"^%% (md|code)((?:\s+\[(?:repo|norepo)\])*)(?:\s+@source\s+(\S+))?\s*$")


def source_of(spec: str) -> str:
    """The exact text of top-level definitions (functions, classes, assignments) of a package module."""
    mod_name, _, names = spec.partition(":")
    mod = importlib.import_module(mod_name)
    text = inspect.getsource(mod)
    tree = ast.parse(text)
    lines = text.splitlines()
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    found = {}
    for node in tree.body:
        targets = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            targets = [node.name]
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        for t in targets:
            if t in wanted:
                start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
                found[t] = (start, "\n".join(lines[start - 1: node.end_lineno]))
        if isinstance(node, ast.ClassDef):  # "Class.method" shows one method, dedented to stand alone
            for sub in node.body:
                name = f"{node.name}.{getattr(sub, 'name', '')}"
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and name in wanted:
                    start = min([d.lineno for d in sub.decorator_list] + [sub.lineno])
                    found[name] = (start, textwrap.dedent("\n".join(lines[start - 1: sub.end_lineno])))
    missing = [w for w in wanted if w not in found]
    if missing:
        raise KeyError(f"{mod_name} has no top-level {missing}")
    return "\n\n\n".join(found[w][1] for w in sorted(wanted, key=lambda w: found[w][0]))


def parse(path: Path) -> list:
    cells, kind, spec, buf, flags = [], None, None, [], ""

    def flush():
        if kind is None or "[repo]" in flags:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "md":
            cell = nbformat.v4.new_markdown_cell(body)
        else:
            code = source_of(spec) + ("\n\n\n" + body if body else "") if spec else body
            cell = nbformat.v4.new_code_cell(code)
        cell.metadata["section"] = path.stem
        cells.append(cell)

    for line in path.read_text(encoding="utf-8").splitlines():
        m = MARK.match(line)
        if m:
            flush()
            kind, flags, spec, buf = m.group(1), m.group(2), m.group(3), []
        else:
            buf.append(line)
    flush()
    return cells


def assemble(upto: str = "") -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for f in sorted((HERE / "sections").glob("*.txt")):
        if upto and f.stem[:len(upto)] > upto:
            continue
        nb.cells += parse(f)
    return nb


def execute(nb: nbformat.NotebookNode, timeout: int = 3600, allow_errors: bool = False) -> nbformat.NotebookNode:
    from nbclient import NotebookClient

    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", allow_errors=allow_errors,
                            resources={"metadata": {"path": str(HERE)}})
    client.execute()
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--upto", default="", help="only the sections whose names sort up to this prefix")
    ap.add_argument("--allow-errors", action="store_true", help="keep going past a failing cell (drafts only)")
    args = ap.parse_args()
    nb = assemble(args.upto)
    broken = []
    for i, cell in enumerate(nb.cells):  # a cell that does not even parse fails here, not an hour into a run
        if cell.cell_type == "code":
            try:
                ast.parse(cell.source)
            except SyntaxError as exc:
                broken.append(f"cell {i} ({cell.metadata['section']}), line {exc.lineno}: {exc.msg}")
    if broken:
        raise SystemExit("cells that do not parse:\n  " + "\n  ".join(broken))
    if args.execute:
        nb = execute(nb, allow_errors=args.allow_errors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(args.out))
    code = sum(c.cell_type == "code" for c in nb.cells)
    print(f"  wrote {args.out.name}: {len(nb.cells)} cells ({code} code), executed={args.execute}")
