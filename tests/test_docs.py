"""The code shown in the README and the docs runs as written."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("run_docs", ROOT / "scripts" / "run_docs.py")
assert spec is not None and spec.loader is not None
run_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_docs)


@pytest.mark.parametrize("page", [ROOT / "README.md", *run_docs.pages()], ids=lambda p: p.stem)
def test_page_runs(page: Path) -> None:
    run_docs.run(page)
