"""Shared synthetic data for the tests (no network, no saved data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True


def monthly_events(series, start="1995-01", periods=240, lag_days=12, seed=0, level=100., drift=.002):
    """One release per month, published lag_days after the month ends; values a noisy trending level."""
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, periods=periods, freq="M")
    values = level * np.exp(np.cumsum(rng.normal(drift, .01, periods)))
    return pd.DataFrame({"Series": series, "Period": months.start_time, "Available": months.end_time.normalize() + pd.Timedelta(days=lag_days), "Value": values})


@pytest.fixture
def panel_inputs():
    """Events and a catalog for five monthly indicators in two blocks, plus NYSE sessions."""
    from src.sessions import trading_sessions
    names = ["A1", "A2", "A3", "B1", "B2"]
    events = pd.concat([monthly_events(s, seed=i, lag_days=8 + 3 * i) for i, s in enumerate(names)], ignore_index=True)
    catalog = pd.DataFrame({"Series": names, "Block": ["Activity"] * 3 + ["Labor"] * 2, "Frequency": "M", "Transform": "growth",
                            "Direction": 1, "MaxAgeDays": 75})
    return events, catalog, trading_sessions("1995-01-01", "2014-12-31")
