from datetime import datetime

import narwhals as nw
import pytest

# Hand-checked toy log. Observation end used in most tests: 2025-01-31.
ROWS = [
    ("A", datetime(2025, 1, 1, 9), 10.0),
    ("A", datetime(2025, 1, 1, 18), 5.0),  # same day as above -> one purchase period
    ("A", datetime(2025, 1, 11), 20.0),
    ("A", datetime(2025, 1, 31), 30.0),
    ("A", datetime(2025, 3, 5), 5.0),  # after observation end
    ("B", datetime(2025, 1, 21), 50.0),
    ("C", datetime(2025, 1, 15), 100.0),
    ("C", datetime(2025, 1, 31), 60.0),
    ("D", datetime(2025, 2, 10), 70.0),  # after observation end
    ("D", datetime(2025, 3, 20), 30.0),
]
END = datetime(2025, 1, 31)


@pytest.fixture(params=["pandas", "polars"])
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def tx(backend: str):  # type: ignore[no-untyped-def]
    cols = list(zip(*ROWS, strict=True))
    data = {"customer_id": list(cols[0]), "date": list(cols[1]), "amount": list(cols[2])}
    return nw.from_dict(data, backend=backend).to_native()


def rows(native) -> dict[str, dict[str, object]]:  # type: ignore[no-untyped-def]
    """Convert any native frame to {customer_id: row_dict} for easy asserts."""
    return {r["customer_id"]: r for r in nw.from_native(native).rows(named=True)}
