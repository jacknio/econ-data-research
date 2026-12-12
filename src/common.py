"""Constants, paths and small helpers shared by the study."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START = "1990-01-01"
HORIZON, MOVE = 21, 0.05             # equity outcome: terminal return over the next 21 sessions beyond +/-5%
TRAIN_MONTHS, MIN_MONTHS = 120, 60   # PCA: trailing training window and minimum history, in month-end snapshots
MAX_K = 5                            # global factors kept in the daily file
MAX_K_TEST = 8                       # component counts studied
DEV_END = pd.Timestamp("2012-12-31")  # within-indicator selection uses month ends up to here; later data are the holdout
FREQ = {"D": "D", "W": "W-SAT", "M": "M", "Q": "Q"}
SPANS = {"D": (365, 91, 182), "W": (52, 13, 26), "M": (12, 3, 6), "Q": (4, 1, 2)}  # year, short window, half year
PERIOD_DAYS = {"D": 1, "W": 7, "M": 30.44, "Q": 91.31}
BLOCKS = ("Activity", "Labor", "Inflation", "Housing", "Credit", "PolicyLiquidity", "TransportEnergy")
ECONOMY, MARKET = "Economy", "Market"  # blocks of workbook columns without metadata: economic data, market data
BASELINE = ("State", "Momentum", "Trend", "Drawdown", "Percentile", "Jump")  # the original six features
PCA_KINDS = ("State", "Momentum", "Trend")                                 # the original factor inputs
DUPLICATE = (.95, .8)   # near-duplicates: State correlation above .95 and Trend correlation above .8 in a window
PLACEBO_SHIFT = 104     # placebo test: features shift against outcomes by at least two years of weekly samples
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def month_end_rows(index):
    """The last available session of every completed month."""
    series = index.to_series(index=index)
    return pd.DatetimeIndex(series.groupby(index.to_period("M")).max().iloc[:-1])


def num(value, decimals=2):
    return "–" if value is None or pd.isna(value) else f"{round(value, decimals) + 0:,.{decimals}f}"  # + 0: no "-0.00"


def pct(value, decimals=0):
    return "–" if value is None or pd.isna(value) else f"{value:.{decimals}%}"


def signed(value, decimals=2):
    return "–" if value is None or pd.isna(value) else f"{round(value, decimals) + 0:+,.{decimals}f}"


def plabel(period):
    """A native period as text: 2026-11 (month), 2026-12-05 (week ending), 2026Q3 (quarter), 2026-12-10 (day)."""
    if period is None or pd.isna(period):
        return "–"
    return {"M": period.strftime("%Y-%m"), "Q": f"{period.year}Q{period.quarter}"}.get(period.freqstr[0], period.end_time.strftime("%Y-%m-%d"))


def describe(value, levels):
    """Words for a factor value in standard deviations; levels = six labels from low to high, then 'not available'."""
    if pd.isna(value):
        return levels[5]
    return levels[0 if value < -1 else 1 if value < -.25 else 2 if value <= .25 else 3 if value <= 1 else 4]


def fast_auc(y, x):
    """AUC of score x for binary y (ties count half), from rank sums; NaN if either class is empty."""
    ranks = pd.Series(x).rank().to_numpy()
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    return (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
