"""Native-frequency transformations: moving averages, slopes, unchanged releases and missing observations."""
import numpy as np
import pandas as pd

from src.data import release_periods
from src.features import library, window_features, window_size


def test_claims_moving_averages_and_slope():
    rng = np.random.default_rng(3)
    x = 300 + np.cumsum(rng.normal(0, 5, 120))
    x[60] = np.nan  # a missing week invalidates every average and slope window that contains it
    lib, state, _ = library(x, "W", "claims")
    for n, name in ((4, "State"), (8, "MA8"), (13, "MA13"), (17, "MA17")):
        expected = pd.Series(x).rolling(n).mean().to_numpy()
        np.testing.assert_allclose(lib[name], expected, equal_nan=True)
        assert np.isnan(lib[name][60:60 + n]).all() and np.isfinite(lib[name][60 + n])
    m4 = pd.Series(x).rolling(4).mean().to_numpy()
    i = 119  # windows after the missing week
    fitted = np.polyfit(np.arange(27), np.log(m4[i - 26:i + 1]), 1)[0] * 26 * 100
    assert np.isclose(lib["Slope"][i], fitted)
    low = pd.Series(m4).rolling(52).min().to_numpy()
    assert np.isclose(lib["Dist52"][i], 100 * (m4[i] / low[i] - 1))


def test_growth_rates_need_only_the_periods_compared():
    x = np.exp(np.linspace(0, .5, window_size("M")))
    x[-7] = np.nan  # one missing month inside the year
    out = window_features(x, "M", "growth", 1)
    assert np.isfinite(out["State"]) and np.isfinite(out["Momentum"])  # YoY and 3-month growth skip the gap
    assert np.isnan(out["Trend"])  # the State six months ago needs the missing month
    assert np.isfinite(out["StateAvg"])  # the average of the last three YoY rates does not involve the missing month


def test_unchanged_release_repeats_value_known_only_at_next_change():
    days = pd.to_datetime(["2020-10-02", "2020-11-06", "2020-12-04", "2021-02-05", "2021-03-05"])
    changes = pd.Series([7.9, 6.9, 6.7, 6.3, 6.2], index=days)  # the January 2021 release (6.7 again) left no trace
    frame = release_periods(changes, "M", 1)
    december = frame[frame.Period == pd.Timestamp("2020-12-01")]
    assert len(december) == 1 and december.Value.iloc[0] == 6.7
    assert december.Available.iloc[0] == pd.Timestamp("2021-02-05")  # known only when the next change appeared
    long_gap = release_periods(pd.Series([1., 2.], index=pd.to_datetime(["2020-01-10", "2020-07-10"])), "M", 1)
    assert len(long_gap) == 2  # a gap of six periods stays missing, nothing is filled
