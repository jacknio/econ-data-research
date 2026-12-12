"""Features on each indicator's native periods, recomputed at every publication from the history known then.

The candidate library extends the original six features (State, Momentum, Trend, Drawdown, Percentile, Jump, whose
definitions are unchanged) with economically motivated alternatives. Growth rates and changes need only the periods
they compare; averages, slopes and extremes need every period in their window; nothing is filled."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .common import BASELINE, FREQ, SPANS

ROLE = {  # what a feature describes: the level of the economy, its direction of travel, or stress and news
    "State": "state", "StateAvg": "state", "Raw": "state", "MA8": "state", "MA13": "state", "MA17": "state", "Avg6": "state",
    "Growth12": "state", "Z10": "state", "Percentile": "state",
    "Change1": "dynamics", "Growth3": "dynamics", "Growth6": "dynamics", "Momentum": "dynamics", "Accel": "dynamics",
    "Trend": "dynamics", "Change12": "dynamics", "Change13": "dynamics", "Spread": "dynamics", "Slope": "dynamics",
    "Drawdown": "stress", "DrawdownAvg": "stress", "Dist52": "stress", "Jump": "stress"}
DOC = {  # transform -> kind -> definition (S = short window: 3 months, 13 weeks or 1 quarter; H = half year; Y = year)
    "growth": {"State": "YoY % growth", "StateAvg": "average of YoY growth over S", "Change1": "annualized one-period growth",
               "Growth3": "annualized growth over S", "Growth6": "annualized growth over H", "Momentum": "annualized growth over S minus YoY",
               "Accel": "YoY growth minus YoY growth S earlier", "Trend": "YoY growth minus YoY growth H earlier",
               "Slope": "OLS-fitted change of YoY growth over H"},
    "growth_yoy": {"State": "YoY % growth (not seasonally adjusted)", "StateAvg": "average of YoY growth over S",
                   "Momentum": "YoY growth minus YoY growth S earlier", "Trend": "YoY growth minus YoY growth H earlier",
                   "Slope": "OLS-fitted change of YoY growth over H"},
    "level": {"State": "level", "StateAvg": "average level over S", "Change1": "one-period change", "Momentum": "change over S",
              "Trend": "change over H", "Change12": "change over Y", "Spread": "average over S minus average over Y",
              "Slope": "OLS-fitted change over H", "DrawdownAvg": "direction x (strongest S-average of the past Y - current S-average); the Sahm rule for unemployment"},
    "payroll": {"State": "average monthly change over 3 months", "Change1": "monthly change", "Avg6": "average monthly change over 6 months",
                "Growth12": "YoY % growth of the level", "Momentum": "3-month average change minus its value 3 months earlier",
                "Trend": "3-month average change minus its value 6 months earlier"},
    "claims": {"Raw": "weekly level", "State": "4-week average", "MA8": "8-week average", "MA13": "13-week average",
               "MA17": "17-week (about 4-month) average", "Growth12": "YoY % growth of the 4-week average",
               "Change13": "% change of the 4-week average over 13 weeks", "Momentum": "% gap of the 4-week to the 13-week average",
               "Trend": "4-week average minus its value 26 weeks earlier", "Slope": "OLS-fitted % change of the 4-week average over 26 weeks",
               "Dist52": "% above the lowest 4-week average of the past 52 weeks"},
    "common": {"Z10": "State minus its mean over the previous 10 years, in standard deviations",
               "Percentile": "rank of State among the previous 10 years of States, 0-100",
               "Drawdown": "direction x (strongest State of the past year - State), >= 0",
               "Jump": "change of State at a new period / (1.4826 x median absolute change of the previous 36 releases)"},
}


def _shift(a, n):
    out = np.full(len(a), np.nan)
    if n < len(a):
        out[n:] = a[:len(a) - n]
    return out


def _rolling(a, n, how=np.mean):
    """Rolling statistic over n consecutive periods; NaN if any of them is missing."""
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        out[n - 1:] = how(sliding_window_view(a, n), axis=1)
    return out


def slope(a, n):
    """Fitted change over the last n periods of an OLS line through n + 1 consecutive values (NaN if one is missing)."""
    out = np.full(len(a), np.nan)
    if len(a) > n:
        t = np.arange(n + 1) - n / 2
        out[n:] = sliding_window_view(a, n + 1) @ (t / (t @ t) * n)
    return out


def library(x, frequency, transform):
    """Every candidate feature of a native-period array x (NaN = not published) as arrays over x's periods, plus
    the State array and, where defined, its short-window average."""
    year, short, half = SPANS[frequency]
    x = np.asarray(x, float)
    lib, average = {}, None
    with np.errstate(invalid="ignore", divide="ignore"):
        positive = np.where(x > 0, x, np.nan)
        if transform in ("growth", "growth_yoy"):
            state = 100 * (positive / _shift(positive, year) - 1)
            average = _rolling(state, short) if short > 1 else None
            if transform == "growth":
                annualized = lambda n: 100 * ((positive / _shift(positive, n)) ** (year / n) - 1)
                growth3 = annualized(short)
                lib.update(Growth3=growth3, Growth6=annualized(half), Momentum=growth3 - state, Accel=state - _shift(state, short))
                if frequency in ("M", "Q"):
                    lib["Change1"] = annualized(1)
            else:  # not seasonally adjusted: short-window growth would pick up seasonal patterns
                lib["Momentum"] = state - _shift(state, short)
            lib.update(Trend=state - _shift(state, half), Slope=slope(state, half))
        elif transform == "level":
            state = x
            average = _rolling(x, short) if short > 1 else None
            lib.update(Momentum=x - _shift(x, short), Trend=x - _shift(x, half), Change12=x - _shift(x, year), Slope=slope(x, half))
            if average is not None:
                lib["Spread"] = average - _rolling(x, year)
            if frequency in ("M", "Q"):
                lib["Change1"] = x - _shift(x, 1)
        elif transform == "payroll":
            state = (x - _shift(x, 3)) / 3
            lib.update(Change1=x - _shift(x, 1), Avg6=(x - _shift(x, 6)) / 6, Growth12=100 * (positive / _shift(positive, 12) - 1),
                       Momentum=state - _shift(state, 3), Trend=state - _shift(state, 6))
        elif transform == "claims":
            state = _rolling(x, 4)
            average13 = _rolling(x, 13)
            lib.update(Raw=x, MA8=_rolling(x, 8), MA13=average13, MA17=_rolling(x, 17),
                       Growth12=100 * (state / _shift(state, 52) - 1), Change13=100 * (state / _shift(state, 13) - 1),
                       Momentum=100 * (state / np.where(average13 > 0, average13, np.nan) - 1), Trend=state - _shift(state, 26),
                       Slope=100 * slope(np.log(np.where(state > 0, state, np.nan)), 26),
                       Dist52=100 * (state / _rolling(state, 52, np.min) - 1))
        else:
            raise ValueError("Unknown transform: " + transform)
    if average is not None:
        lib["StateAvg"] = average
    return {"State": state, **lib}, state, average


def window_size(frequency):
    year, short, _ = SPANS[frequency]
    return 11 * year + short + 1


def native_features(x, frequency, transform):
    """State and Momentum for every period of a native-period series x (worked examples, revision measure)."""
    lib, state, _ = library(x.to_numpy(float), frequency, transform)
    return pd.Series(state, index=x.index), pd.Series(lib["Momentum"], index=x.index)


def window_features(x, frequency, transform, direction):
    """Features of the last period of a native-period array x (the latest window_size periods). Drawdown = how far
    State is below its strongest reading of the past year, in the indicator's direction; Percentile and Z10 compare
    State with the previous ten years of States (at least five years needed)."""
    year, short, half = SPANS[frequency]
    lib, state, average = library(x, frequency, transform)
    out = {k: v[-1] for k, v in lib.items()}
    now, recent = state[-1], state[-year:]
    past = state[-10 * year - 1:-1]
    past = past[~np.isnan(past)]
    best = (np.nanmax(recent) if direction > 0 else np.nanmin(recent)) if np.mean(~np.isnan(recent)) >= .75 else np.nan
    enough = len(past) >= 5 * year and not np.isnan(now)
    spread = past.std(ddof=1) if enough else np.nan
    out.update(Drawdown=direction * (best - now) + 0.,  # + 0.: no -0.0
               Percentile=50 * ((past < now).mean() + (past <= now).mean()) if enough else np.nan,
               Z10=(now - past.mean()) / spread if enough and spread > 0 else np.nan)
    if average is not None and transform in ("level", "claims"):
        recent_average = average[-year:]
        best_average = (np.nanmax(recent_average) if direction > 0 else np.nanmin(recent_average)) if np.mean(~np.isnan(recent_average)) >= .75 else np.nan
        out["DrawdownAvg"] = direction * (best_average - average[-1]) + 0.
    return out


def latest_features(history, frequency, transform, direction):
    """Features of the latest period from the values known now ({period: value})."""
    x = pd.Series(history, dtype=float).reindex(pd.period_range(end=max(history), periods=window_size(frequency), freq=FREQ[frequency]))
    return window_features(x.to_numpy(float), frequency, transform, direction)


def kinds_of(transform, frequency):
    """The feature kinds defined for an indicator, in a fixed order."""
    sample = window_features(np.ones(window_size(frequency)), frequency, transform, 1)
    order = list(BASELINE) + [k for k in ROLE if k not in BASELINE]
    return [k for k in order if k in sample or k == "Jump"]


def series_features(row, raw, sessions):
    """Daily features, definitions, revision measure and release log of one indicator (see feature_panel)."""
    kinds = kinds_of(row.Transform, row.Frequency)
    freq, size = FREQ[row.Frequency], window_size(row.Frequency)
    raw = raw.sort_values(["Available", "Period"])
    raw = raw.assign(Session=sessions[np.minimum(sessions.searchsorted(raw.Available, side="right"), len(sessions) - 1)],
                     Ordinal=pd.PeriodIndex(raw.Period, freq=freq).asi8)
    raw = raw[raw.Available < sessions[-1]]
    base = raw.Ordinal.min()
    values = np.full(raw.Ordinal.max() - base + 1, np.nan)  # the history known so far, by period
    published = np.full(len(values), np.datetime64("NaT"), dtype="datetime64[ns]")
    records, log, states, latest, latest_seen, jump, first_state = [], [], [], None, None, np.nan, {}
    archive_start = raw.Available.min()
    for session, batch in raw.groupby("Session", sort=True):
        before = latest
        ordinals = batch.Ordinal.to_numpy() - base
        values[ordinals] = batch.Value.to_numpy(float)
        published[ordinals] = batch.Available.to_numpy("datetime64[ns]")
        latest = max(ordinals.max(), -1 if before is None else before)
        window = values[max(0, latest - size + 1):latest + 1]
        if len(window) < size:
            window = np.concatenate([np.full(size - len(window), np.nan), window])
        features = window_features(window, row.Frequency, row.Transform, row.Direction)
        state = features["State"]
        if latest != latest_seen:
            changes = np.abs(np.diff(states[-37:])) if len(states) > 1 else np.array([])
            changes = changes[np.isfinite(changes)]
            scale = np.median(changes) * 1.4826 if len(changes) >= 12 else np.nan
            jump = (state - states[-1]) / scale if states and np.isfinite(scale) and scale > 0 else np.nan
            states.append(state)
            latest_seen = latest
            if session > archive_start:  # a period first published inside the archive
                first_state[latest] = state
        log.append({"Date": session, "Series": row.Series, "Initial": before is None, "New": before is not None and latest > before,
                    "Revision": before is not None and bool((ordinals <= before).any()), "Values": len(batch)})
        records.append({"Date": session, **features, "Jump": jump, "Published": published[latest],
                        "Period": pd.Period(ordinal=int(latest + base), freq=freq).end_time.normalize()})
    source = pd.DataFrame(records).set_index("Date")
    position = source.index.searchsorted(sessions, side="right") - 1
    frame = source.iloc[np.maximum(position, 0)].set_axis(sessions)
    frame[position < 0] = np.nan
    frame["AgeDays"] = (sessions.to_series(index=sessions) - pd.to_datetime(frame.Published)).dt.days
    frame.loc[frame.AgeDays > row.MaxAgeDays, kinds] = np.nan
    final = pd.Series(values, index=pd.period_range(pd.Period(ordinal=int(base), freq=freq), periods=len(values), freq=freq))
    final_state = native_features(final, row.Frequency, row.Transform)[0].to_numpy()
    change = [abs(final_state[o] - s) for o, s in first_state.items() if np.isfinite(final_state[o] - s)]
    definitions = [{"Feature": f"{row.Series}__{kind}", "Series": row.Series, "Block": row.Block, "Kind": kind, "Role": ROLE[kind],
                    "Baseline": kind in BASELINE, "Direction": row.Direction, "Frequency": row.Frequency, "Transform": row.Transform,
                    "Definition": DOC.get(row.Transform, {}).get(kind) or DOC["common"].get(kind, "")} for kind in kinds]
    return (frame[[*kinds, "Period", "AgeDays"]].add_prefix(row.Series + "__"), definitions,
            {"Series": row.Series, "MedianStateRevision": np.median(change) if change else np.nan}, log)


def feature_panel(events, catalog, sessions, breadth_blocks):
    """Daily point-in-time features. A release dated D enters on the next trading session after D; revisions update
    history only from their own publication. Stale values (older than MaxAgeDays) become missing. Breadth = share
    of a block's indicators whose direction-adjusted Trend is positive (at least three available). Also returns the
    feature definitions, each series' median revision of State, and a release log (one row per series and session
    with new data: whether a new reference period arrived and whether older periods were revised)."""
    results = [series_features(row, events[events.Series == row.Series], sessions) for row in catalog.itertuples(index=False)]
    frames, definitions, revisions, log = [r[0] for r in results], sum((r[1] for r in results), []), [r[2] for r in results], sum((r[3] for r in results), [])
    panel, breadth = pd.concat(frames, axis=1), {}
    for block in breadth_blocks:
        part = catalog[catalog.Block == block]
        trend = panel[[s + "__Trend" for s in part.Series]].mul(part.Direction.to_numpy(float), axis=1)
        count = trend.notna().sum(axis=1)
        breadth[block + "__Breadth"] = (100 * (trend > 0).sum(axis=1) / count.where(count >= 3)).astype(float)
        definitions.append({"Feature": block + "__Breadth", "Series": block, "Block": block, "Kind": "Breadth", "Role": "stress",
                            "Baseline": True, "Direction": 1, "Frequency": "", "Transform": "",
                            "Definition": "% of the block's indicators whose direction-adjusted Trend is positive"})
    panel = pd.concat([panel, pd.DataFrame(breadth, index=panel.index)], axis=1)
    panel.index.name = "Date"
    return panel, pd.DataFrame(definitions), pd.DataFrame(revisions), pd.DataFrame(log)


def feature_trail(events, row, session):
    """For the report's worked examples: the values of one indicator known on `session`, their first publication
    dates, and the numbers behind its latest features (computed by the same functions as the daily panel)."""
    known = events[(events.Series == row.Series) & (events.Available < session)].sort_values("Available")
    known = known.assign(P=known.Period.dt.to_period(FREQ[row.Frequency]))
    values = known.drop_duplicates("P", keep="last").set_index("P").Value
    first = known.drop_duplicates("P", keep="first").set_index("P").Available
    year, short, half = SPANS[row.Frequency]
    x = values.reindex(pd.period_range(end=values.index.max(), periods=11 * year + short + 1, freq=FREQ[row.Frequency]))
    state, momentum = native_features(x, row.Frequency, row.Transform)
    recent = state.iloc[-year:]
    at = lambda k: x.iloc[-1 - k]
    return {"row": row, "features": latest_features(values.to_dict(), row.Frequency, row.Transform, row.Direction),
            "table": pd.DataFrame({"Value": x, "FirstPublished": first.reindex(x.index), "State": state, "Momentum": momentum}).tail(14),
            "t": x.index[-1], "x0": at(0), "short": short, "xs": at(short), "ts": x.index[-1 - short], "year": year, "xy": at(year),
            "ty": x.index[-1 - year], "half": half, "state_half": state.iloc[-1 - half], "th": x.index[-1 - half],
            "pace": 100 * ((at(0) / at(short)) ** (year / short) - 1) if at(0) > 0 and at(short) > 0 else np.nan,
            "average13": x.iloc[-13:].mean(), "best": recent.max() if row.Direction > 0 else recent.min(),
            "best_period": (recent.idxmax() if row.Direction > 0 else recent.idxmin()) if recent.notna().any() else None}
