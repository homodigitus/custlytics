"""Run every Python block in the docs; with --update also refresh outputs and figures.

* A ``text`` block directly after a ``python`` block holds its printed output.
* ``![...](../img/fig-name.png)`` after a block holds the figure the block drew.

Usage: uv run python scripts/run_docs.py [--update]
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl

DOCS = Path(__file__).parent.parent / "docs"
BLOCK = re.compile(
    r"```python\n(?P<code>.*?)```\n"
    r"(?:\n```text\n(?P<out>.*?)```\n)?"
    r"(?:\n!\[[^\]]*\]\((?P<img>[^)]*fig-[^)]*)\))?",
    re.S,
)


def run(page: Path, update: bool = False) -> None:
    text = page.read_text(encoding="utf-8")
    scope: dict[str, object] = {"__name__": "docs"}

    def execute(match: re.Match[str]) -> str:
        plt.close("all")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(match["code"], str(page), "exec"), scope)
        result = match[0]
        if match["out"] is not None:
            result = result.replace(
                f"```text\n{match['out']}```", f"```text\n{printed.getvalue().rstrip()}\n```"
            )
        if match["img"] and update:
            plt.gcf().savefig(page.parent / match["img"], dpi=130)
        return result

    settings = {"tbl_width_chars": 92, "tbl_rows": 8, "tbl_cols": 12, "float_precision": 2}
    with pl.Config(**settings, tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
        new = BLOCK.sub(execute, text)
    plt.close("all")
    if update:
        page.write_text(new, encoding="utf-8")


def pages() -> list[Path]:
    return sorted(p for p in DOCS.rglob("*.md") if "```python" in p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    for page in pages():
        print(page.relative_to(DOCS))
        run(page, update="--update" in sys.argv)
