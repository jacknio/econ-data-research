"""Point-in-time reconstruction: release timing, truncation invariance, no future release or revision leakage."""
import numpy as np
import pandas as pd

from src.features import feature_panel


def test_release_enters_next_trading_session(panel_inputs):
    events, catalog, sessions = panel_inputs
    one = events[events.Series == "A1"]
    panel, _, _, log = feature_panel(one, catalog.iloc[:1], sessions, [])
    release = pd.Timestamp("2010-05-08")  # a Saturday: the April value published then
    row = one.Available.searchsorted(release)
    assert one.Available.iloc[row] == release
    assert panel.at[pd.Timestamp("2010-05-07"), "A1__Period"] < pd.Timestamp("2010-04-30")  # Friday: not yet known
    assert panel.at[pd.Timestamp("2010-05-10"), "A1__Period"] == pd.Timestamp("2010-04-30")  # Monday: known
    assert log[(log.Series == "A1") & log.New].Date.isin(sessions).all()


def test_truncation_invariance(panel_inputs):
    events, catalog, sessions = panel_inputs
    full, *_ = feature_panel(events, catalog, sessions, ["Activity"])
    cut = pd.Timestamp("2006-06-15")
    early, *_ = feature_panel(events[events.Available <= cut], catalog, sessions[sessions <= cut], ["Activity"])
    before = sessions[sessions <= cut]
    pd.testing.assert_frame_equal(full.loc[before, early.columns], early.loc[before], check_freq=False)


def test_future_releases_and_revisions_do_not_leak(panel_inputs):
    events, catalog, sessions = panel_inputs
    base, *_ = feature_panel(events, catalog, sessions, [])
    when = pd.Timestamp("2008-03-03")
    revised = events.copy()
    future = revised.Available > when
    revised.loc[future, "Value"] *= 1.5  # different future values
    revision = pd.DataFrame({"Series": "A1", "Period": [pd.Timestamp("2001-01-01")], "Available": [when + pd.Timedelta(days=30)], "Value": [1.]})
    changed, *_ = feature_panel(pd.concat([revised, revision]), catalog, sessions, [])
    rows = sessions[sessions <= when]
    pd.testing.assert_frame_equal(base.loc[rows], changed.loc[rows], check_freq=False)
    after = sessions[sessions > when + pd.Timedelta(days=31)][0]
    assert not np.isclose(base.at[after, "A1__Percentile"], changed.at[after, "A1__Percentile"]) or not np.isclose(base.at[after, "A1__State"], changed.at[after, "A1__State"])
