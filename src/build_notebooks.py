"""Turn the phase sources in src/phases/*.py into executed notebooks in notebooks/.

Each source uses the "percent" cell format:
    # %% [markdown]      -> a markdown cell (lines prefixed with "# ")
    # %%                 -> a code cell

The cells are run here, in order, in one namespace, and their printed text, tables and
matplotlib figures are stored in the .ipynb, so the notebooks open with outputs already
in place. Jupyter is only needed if you want to re-run them interactively.

    python src/build_notebooks.py              # all phases
    python src/build_notebooks.py 04_patterns  # one phase
"""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "phases"
OUT = ROOT / "notebooks"


def parse_cells(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            kind = "markdown" if "[markdown]" in line else "code"
            cells.append((kind, []))
        elif cells:
            cells[-1][1].append(line)
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        body = "\n".join(lines).strip("\n")
        if body.strip():
            out.append((kind, body))
    return out


class Runner:
    def __init__(self) -> None:
        self.ns: dict = {"__name__": "__main__", "display": self.display}
        self.outputs: list[dict] = []
        self.buf = io.StringIO()
        plt.switch_backend("Agg")

        def show(*args, **kwargs):  # every plt.show() in a cell becomes an image output
            self.show()

        plt.show = show

    def flush(self) -> None:
        text = self.buf.getvalue()
        if text:
            self.outputs.append({"output_type": "stream", "name": "stdout", "text": text})
        self.buf.seek(0)
        self.buf.truncate()

    def display(self, *objs) -> None:
        for obj in objs:
            self.flush()
            data = {"text/plain": repr(obj)}
            html = getattr(obj, "_repr_html_", None)
            if callable(html):
                rendered = html()
                if rendered:
                    data["text/html"] = rendered
            self.outputs.append({"output_type": "display_data", "data": data, "metadata": {}})

    def show(self, *args, **kwargs) -> None:
        self.flush()
        for num in plt.get_fignums():
            png = io.BytesIO()
            plt.figure(num).savefig(png, format="png", dpi=110, bbox_inches="tight")
            self.outputs.append({
                "output_type": "display_data",
                "data": {"image/png": base64.b64encode(png.getvalue()).decode(),
                         "text/plain": "<Figure>"},
                "metadata": {},
            })
        plt.close("all")

    def run(self, source: str) -> list[dict]:
        self.outputs = []
        tree = ast.parse(source)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        with contextlib.redirect_stdout(self.buf):
            exec(compile(tree, "<cell>", "exec"), self.ns)
            if last is not None:
                value = eval(compile(last, "<cell>", "eval"), self.ns)
                if value is not None:
                    self.display(value)
        self.flush()
        if plt.get_fignums():
            self.show()
        return self.outputs


def build(name: str) -> None:
    cells = parse_cells((SRC / f"{name}.py").read_text(encoding="utf-8"))
    runner = Runner()
    nb_cells, count = [], 0
    os.chdir(OUT)
    start = time.time()
    for i, (kind, body) in enumerate(cells):
        src_lines = body.splitlines(keepends=True)
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src_lines})
            continue
        count += 1
        cell_start = time.time()
        try:
            outputs = runner.run(body)
            if time.time() - cell_start > 5:
                first = body.splitlines()[0][:70]
                sys.stderr.write(f"  cell {count}: {time.time() - cell_start:.0f}s  {first}\n")
                sys.stderr.flush()
        except Exception:
            sys.stderr.write(f"\n{name}: cell {i} (code cell {count}) failed:\n{body}\n\n")
            traceback.print_exc()
            raise SystemExit(1)
        nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                         "outputs": outputs, "source": src_lines})
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    target = OUT / f"{name}.ipynb"
    target.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    sys.stderr.write(f"{name}: {count} code cells, {time.time() - start:.0f}s, "
                     f"{target.stat().st_size / 1e6:.1f} MB\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or sorted(p.stem for p in SRC.glob("*.py"))
    for n in names:
        build(n)
