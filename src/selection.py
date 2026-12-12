"""Feature selection in layers. A: data quality from explicit metadata. B: within-indicator choice among candidate
transformations, on the development sample only (month ends up to DEV_END); later data are the untouched holdout.
C: cross-indicator redundancy that separates duplicated content from duplicated release timing."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, spearmanr

from .common import DEV_END, DUPLICATE, fast_auc

PREFERENCE = ("State", "Momentum", "Trend", "StateAvg", "Percentile", "Z10")  # tie-breaks favour the simpler, original features


# ---- Layer A --------------------------------------------------------------------------------------------------
def quality_table(catalog, panel, log, as_of):
    """Per indicator: point-in-time history, missing or stale share since it began, new releases and revision-only
    days per year (last five years), publication lag, share of periods ever revised and typical revision size."""
    rows = []
    for r in catalog.itertuples(index=False):
        state = panel[r.Series + "__State"]
        first = state.first_valid_index()
        live = state.loc[first:] if first is not None else state.iloc[:0]
        sub = log[(log.Series == r.Series) & (log.Date >= as_of - pd.DateOffset(years=5))]
        years = (panel.index[-1] - first).days / 365.25 if first is not None else 0.
        flags = [f for f, bad in (("history under 5 years", years < 5), ("over 25% missing or stale", live.isna().mean() > .25)) if bad]
        rows.append({"Series": r.Series, "Block": r.Block, "Frequency": r.Frequency, "Transform": r.Transform,
                     "SeasonalAdjustment": getattr(r, "SeasonalAdjustment", ""), "PointInTimeFrom": first, "Years": years,
                     "MissingShare": live.isna().mean(), "ReleasesPerYear": sub.New.sum() / 5,
                     "RevisionOnlyDaysPerYear": (sub.Revision & ~sub.New).sum() / 5, "MedianLagDays": r.MedianReleaseLagDays,
                     "RevisedShare": r.RevisedShare, "MedianStateRevision": getattr(r, "MedianStateRevision", np.nan),
                     "LayerA": "flag: " + "; ".join(flags) if flags else "pass"})
    return pd.DataFrame(rows)


# ---- Layer B --------------------------------------------------------------------------------------------------
def _association(x, targets, names):
    """Mean of |Spearman| with continuous targets and 2|AUC - 0.5| with binary ones (each needs 36 months)."""
    values = []
    for name in names:
        pair = pd.concat([x, targets[name]], axis=1).dropna()
        if len(pair) < 36:
            continue
        if name == "REC6":
            positives = pair.iloc[:, 1].sum()
            if positives >= 6 and len(pair) - positives >= 6:
                values.append(2 * abs(fast_auc(pair.iloc[:, 1], pair.iloc[:, 0]) - .5))
        else:
            values.append(abs(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]))
    return np.mean(values) if values else np.nan


def candidate_metrics(panel, definitions, targets, rows):
    """Every candidate feature on month-end snapshots. Validation targets are independent of the factor inputs:
    activity, labor, housing, credit, liquidity and transport features against CFNAI (3-month average) and a
    recession in the next six months; inflation features against core PCE inflation and its change over the next
    six months (an internal-consistency target, since PCE prices are also inputs). Development-sample (selection)
    metrics: association, stability (same sign and similar size in both halves), roughness (s.d. of monthly changes
    / s.d. of levels). Reported only: holdout association, the lead with the largest correlation, excess kurtosis."""
    X = panel.loc[rows]
    dev, hold = rows <= DEV_END, rows > DEV_END
    out = []
    for d in definitions[definitions.Kind != "Breadth"].itertuples(index=False):
        x = X[d.Feature]
        names = ("CORE", "CORE6") if d.Block == "Inflation" else ("CFNAI3", "REC6")
        names = [n for n in names if n in targets]
        first = names[0]
        xd = x[dev].dropna()
        halves = [xd.iloc[:len(xd) // 2], xd.iloc[len(xd) // 2:]]
        signs = [spearmanr(h, targets[first].reindex(h.index), nan_policy="omit")[0] if len(h) >= 24 else np.nan for h in halves]
        stability = (min(map(abs, signs)) / max(map(abs, signs)) if np.sign(signs[0]) == np.sign(signs[1]) else 0.) if all(np.isfinite(signs)) else np.nan
        lags = {lag: x.corr(targets[first].shift(-lag)) for lag in range(-6, 7)}
        best = max(lags, key=lambda k: abs(lags[k]) if np.isfinite(lags[k]) else -1)
        diff = xd.diff().dropna()
        out.append({"Feature": d.Feature, "Series": d.Series, "Block": d.Block, "Kind": d.Kind, "Role": d.Role,
                    "DevMonths": len(xd), "AssocDev": _association(x[dev], targets, names), "Stability": stability,
                    "Roughness": diff.std() / xd.std() if len(xd) > 24 and xd.std() > 0 else np.nan,
                    "AssocHoldout": _association(x[hold], targets, names), "LeadMonths": best, "LeadCorr": lags[best],
                    "Kurtosis": kurtosis(x.dropna()) if x.notna().sum() > 24 else np.nan,
                    "CorrState": x.corr(X[d.Series + "__State"]) if d.Kind != "State" else 1.})
    table = pd.DataFrame(out)
    table["Score"] = table.AssocDev * (.5 + .5 * table.Stability.fillna(0))
    return table


def select_features(metrics, panel, rows, min_dev_months=60, max_corr=.8):
    """Per indicator, on the development sample: the state candidate with the highest score (association times
    stability) and the dynamics candidate with the highest score among those correlated below max_corr with it;
    a stress candidate is added only if its score beats both by 25% and it is not redundant with them. Indicators
    with less than min_dev_months of development history keep the original State and Momentum. Returns every
    candidate with its decision and reason, and the selected feature list."""
    X = panel.loc[rows[rows <= DEV_END]]
    decisions = []
    for series, part in metrics.groupby("Series", sort=False):
        part = part.set_index("Kind")
        months = part.at["State", "DevMonths"] if "State" in part.index else 0
        picks, reasons = {}, {}
        if months < min_dev_months or part.Score.notna().sum() < 2:
            picks = {"State": "state", "Momentum": "dynamics"}
            reason = f"default: {months} development months < {min_dev_months}"
            reasons = {k: reason if k in picks else "not selected: " + reason for k in part.index}
        else:
            order = lambda kinds: sorted(kinds, key=lambda k: (-np.nan_to_num(part.at[k, "Score"], nan=-1), PREFERENCE.index(k) if k in PREFERENCE else 99))
            corr = X[[f"{series}__{k}" for k in part.index]].corr().set_axis(part.index, axis=0).set_axis(part.index, axis=1)
            state = order([k for k in part.index if part.at[k, "Role"] == "state" and np.isfinite(part.at[k, "Score"])])[0]
            picks[state] = "state"
            dynamics = [k for k in order([k for k in part.index if part.at[k, "Role"] == "dynamics" and np.isfinite(part.at[k, "Score"])])
                        if abs(corr.at[state, k]) < max_corr]
            if dynamics:
                picks[dynamics[0]] = "dynamics"
            stress = [k for k in order([k for k in part.index if part.at[k, "Role"] == "stress" and np.isfinite(part.at[k, "Score"])])
                      if part.at[k, "Score"] > 1.25 * max(part.at[p, "Score"] for p in picks) and all(abs(corr.at[p, k]) < max_corr for p in picks)]
            if stress:
                picks[stress[0]] = "stress"
            for k in part.index:
                s = part.at[k, "Score"]
                if k in picks:
                    reasons[k] = f"selected as {picks[k]}: highest development score ({s:.2f}) in its role" + (" without redundancy" if picks[k] != "state" else "")
                elif not np.isfinite(s):
                    reasons[k] = "not selected: too little development data for this transformation"
                else:
                    chosen = [p for p, role in picks.items() if role == part.at[k, "Role"]]
                    redundant = [p for p in picks if abs(corr.at[p, k]) >= max_corr]
                    reasons[k] = (f"not selected: correlation {corr.at[redundant[0], k]:+.2f} with selected {redundant[0]}" if redundant and not chosen
                                  else f"not selected: score {s:.2f} below selected {chosen[0]} ({part.at[chosen[0], 'Score']:.2f})" if chosen
                                  else f"not selected: score {s:.2f}")
        for k in part.index:
            decisions.append({"Feature": f"{series}__{k}", "Series": series, "Kind": k, "Selected": picks.get(k, ""), "Reason": reasons.get(k, "")})
    decisions = metrics.merge(pd.DataFrame(decisions), on=["Feature", "Series", "Kind"])
    return decisions, list(decisions.Feature[decisions.Selected != ""])


# ---- Layer C --------------------------------------------------------------------------------------------------
def redundancy(panel, rows, catalog, scores, timing_days=5, min_months=48):
    """Pairs of indicators whose States correlate above .95 and Trends above .8 (same sign) on the development
    sample. A pair with release dates less than timing_days apart is duplicated content AND timing: the member with
    less development history is excluded, or, if their histories differ by less than a year, the one with the lower
    development score (scores: series -> best selection score; scores from different windows are not comparable). Otherwise both stay (their real-time information differs) and the factor model
    weights them as one family. Also clusters indicators by full-sample correlation of States (|corr| > 0.7)."""
    X = panel.loc[rows]
    dev = X[X.index <= DEV_END]
    series = list(catalog.Series)
    states, trends = dev[[f"{s}__State" for s in series]], dev[[f"{s}__Trend" for s in series]]
    level = states.corr(min_periods=min_months).set_axis(series, axis=0).set_axis(series, axis=1)
    change = trends.corr(min_periods=min_months).set_axis(series, axis=0).set_axis(series, axis=1)
    lag = catalog.set_index("Series").MedianReleaseLagDays
    history = dev.notna().sum()
    pairs, excluded = [], {}
    for i, a in enumerate(series):
        for b in series[i + 1:]:
            l, c = level.at[a, b], change.at[a, b]
            if np.isfinite(l) and np.isfinite(c) and abs(l) > DUPLICATE[0] and c * np.sign(l) > DUPLICATE[1]:
                gap = abs(lag.get(a, np.nan) - lag.get(b, np.nan))
                same = bool(np.isfinite(gap) and gap < timing_days)
                ha, hb = history[f"{a}__State"], history[f"{b}__State"]
                worse = (b if hb < ha else a) if abs(ha - hb) >= 12 else (b if np.nan_to_num(scores.get(b, 0)) <= np.nan_to_num(scores.get(a, 0)) else a)
                drop = worse if same else ""
                if drop:
                    excluded[drop] = a if drop == b else b
                pairs.append({"A": a, "B": b, "StateCorr": l, "TrendCorr": c, "LagGapDays": gap,
                              "Decision": f"exclude {drop}: same content and release timing" if drop else "keep both, one family: different release timing"})
    full = X[[f"{s}__State" for s in series]].corr(min_periods=min_months).set_axis(series, axis=0).set_axis(series, axis=1)
    distance = (1 - full.abs()).fillna(1).to_numpy(copy=True)
    np.fill_diagonal(distance, 0)
    clusters = pd.Series(fcluster(linkage(squareform(distance, checks=False), "average"), .3, "distance"), index=series)
    return pd.DataFrame(pairs, columns=["A", "B", "StateCorr", "TrendCorr", "LagGapDays", "Decision"]), excluded, clusters, full
