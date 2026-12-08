from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.data.catalog import DataCatalog  # noqa: E402
from analyst.data.loader import LoadedTable, load_csv  # noqa: E402

SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(scope="session")
def sample_tables() -> dict[str, LoadedTable]:
    out: dict[str, LoadedTable] = {}
    for name in ("sales", "customers", "products"):
        path = SAMPLES / f"{name}.csv"
        out[name] = load_csv(path.read_bytes(), path.name)
    return out


@pytest.fixture()
def catalog(sample_tables) -> DataCatalog:
    cat = DataCatalog(max_result_rows=1000, query_timeout_s=10)
    for t in sample_tables.values():
        cat.add_table(t)
    return cat


@pytest.fixture()
def small_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=120, freq="D")
    values = 100 + rng.normal(0, 5, len(dates))
    values[60] = 400  # spike
    return pd.DataFrame({
        "day": dates,
        "sales": values,
        "region": rng.choice(["A", "B", "C"], len(dates)),
        "units": rng.integers(1, 10, len(dates)),
    })
