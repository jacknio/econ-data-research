"""Actual NYSE trading-session alignment."""
import pandas as pd

from src.common import DATA
from src.sessions import trading_sessions


def test_known_holidays_and_closures():
    s = trading_sessions("2000-01-01", "2026-12-31")
    for day in ("2026-11-26", "2026-04-03", "2022-06-20", "2025-01-09", "2012-10-29", "2001-09-11", "2021-12-24", "2027-01-01"):
        assert pd.Timestamp(day) not in s or pd.Timestamp(day) > s[-1]
    for day in ("2021-12-31", "2026-12-11", "2026-11-27"):
        assert pd.Timestamp(day) in s


def test_matches_recorded_trading_days():
    path = DATA / "market" / "spx.csv"
    if not path.exists():
        return
    days = pd.DatetimeIndex(pd.read_csv(path, parse_dates=["Date"]).Date)
    s = trading_sessions(days[0], days[-1])
    assert s.equals(days)
