"""Economic validation against independent benchmarks and supplementary equity relevance: walk-forward evaluation,
block-bootstrap uncertainty, a joint circular-shift placebo and multiple-testing control."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

from .common import HORIZON, MOVE, PLACEBO_SHIFT, fast_auc


# ---- Targets --------------------------------------------------------------------------------------------------
def _monthly(series):
    return series.groupby(series.index.to_period("M")).mean()


def monthly_targets(benchmarks, usrec, rows, as_of):
    """Benchmarks aligned to month-end snapshot rows. A snapshot at the end of month M mostly holds data about M-1,
    so contemporaneous targets refer to M-1. Latest-vintage values (the 'truth'), never model inputs.
    CFNAI3: Chicago Fed National Activity Index, 3-month average. GDP: real GDP YoY % of the quarter containing M-1.
    IP: industrial production YoY %. CORE: core PCE inflation YoY %. WEI: Weekly Economic Index, monthly mean.
    REC: NBER recession in M-1. Forward targets: UNEMP6 = unemployment rate change from M-1 to M+5; CORE6 = change
    of core PCE inflation over the same span; REC6 = a recession in any of M+1..M+6 (only labels older than 18 months,
    because the NBER dates recessions late)."""
    month = rows.to_period("M")
    prev = month - 1
    out = pd.DataFrame(index=rows)
    b = benchmarks
    if "CFNAI" in b:
        out["CFNAI3"] = _monthly(b["CFNAI"]).rolling(3).mean().reindex(prev).to_numpy()
    if "GDPC1" in b:
        gdp = b["GDPC1"].groupby(b["GDPC1"].index.to_period("Q")).last()
        out["GDP"] = (100 * (gdp / gdp.shift(4) - 1)).reindex(prev.asfreq("Q")).to_numpy()
    if "INDPRO" in b:
        ip = _monthly(b["INDPRO"])
        out["IP"] = (100 * (ip / ip.shift(12) - 1)).reindex(prev).to_numpy()
    if "UNRATE" in b:
        un = _monthly(b["UNRATE"])
        out["UNEMP6"] = (un.shift(-6) - un).reindex(prev).to_numpy()
    if "PCEPILFE" in b:
        core = _monthly(b["PCEPILFE"])
        yoy = 100 * (core / core.shift(12) - 1)
        out["CORE"] = yoy.reindex(prev).to_numpy()
        out["CORE6"] = (yoy.shift(-6) - yoy).reindex(prev).to_numpy()
    if "WEI" in b:
        out["WEI"] = _monthly(b["WEI"]).reindex(prev).to_numpy()
    if usrec is not None:
        rec = usrec.groupby(usrec.index.to_period("M")).max()
        out["REC"] = rec.reindex(prev).to_numpy()
        ahead = pd.Series({m: rec.loc[m + 1:m + 6].max() if (m + 6) in rec.index else np.nan for m in rec.index})
        out["REC6"] = np.where(rows <= as_of - pd.DateOffset(months=18), ahead.reindex(month).to_numpy(), np.nan)
    return out


def equity_outcomes(spx, usrec, sessions, as_of):
    """Weekly samples (last session of each week): terminal S&P 500 return over the next 21 sessions, the
    three-class label (+1 above +5%, -1 below -5%, else 0) and a recession in the next six months."""
    frame = pd.DataFrame(index=sessions[sessions.to_series().groupby(sessions.to_period("W-FRI")).transform("max") == sessions])
    if spx is not None:
        forward = spx.shift(-HORIZON) / spx - 1
        frame["Return"] = forward.reindex(frame.index)
        frame["Up"] = np.where(frame.Return.notna(), (frame.Return > MOVE) * 1., np.nan)
        frame["Down"] = np.where(frame.Return.notna(), (frame.Return < -MOVE) * 1., np.nan)
        frame["Class"] = np.where(frame.Return.notna(), np.sign(frame.Up - frame.Down), np.nan)
    if usrec is not None:
        months = usrec.groupby(usrec.index.to_period("M")).max()
        ahead = pd.Series({m: months.loc[m + 1:m + 6].max() if (m + 6) in months.index else np.nan for m in months.index})
        mature = as_of - pd.DateOffset(months=18)
        frame["Recession"] = np.where(frame.index <= mature, ahead.reindex(frame.index.to_period("M")).to_numpy(), np.nan)
    return frame


# ---- Statistics ---------------------------------------------------------------------------------------------
def block_bootstrap(values, statistic, block, draws=500, seed=0):
    """Moving-block bootstrap 5th and 95th percentiles of statistic(rows) for persistent, overlapping data."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n < 2 * block:
        return np.nan, np.nan
    starts = np.arange(n - block + 1)
    out = []
    for _ in range(draws):
        index = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, int(np.ceil(n / block)))])[:n]
        out.append(statistic(values[index]))
    out = np.array(out, float)
    out = out[np.isfinite(out)]
    return (np.percentile(out, 5), np.percentile(out, 95)) if len(out) > draws / 2 else (np.nan, np.nan)


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p-values (false discovery rate), NaN kept."""
    p = pd.Series(p, dtype=float)
    valid = p.dropna().sort_values()
    m = len(valid)
    adjusted = (valid * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return adjusted.reindex(p.index)


def average_precision(y, x):
    """Average precision of score x for binary y (area under the precision-recall curve)."""
    order = np.argsort(-np.asarray(x))
    y = np.asarray(y, float)[order]
    hits = np.cumsum(y)
    return (hits / np.arange(1, len(y) + 1))[y == 1].mean() if y.sum() else np.nan


def joint_placebo(frame, label, min_shift=PLACEBO_SHIFT):
    """Placebo test for one indicator: all its features (columns of frame, NaN allowed) shift together on one
    common index against the label by every offset of at least min_shift rows, so they stay aligned with each
    other. Returns (observed best |AUC - 0.5|, p-value, number of shifts). Computed with the FFT from rank sums and
    counts, treating missing feature values exactly."""
    y = label.to_numpy(float)
    n = len(y)
    fy = np.fft.rfft(y)
    curves = []
    for column in frame.columns:
        x = frame[column].to_numpy(float)
        present = ~np.isnan(x)
        if present.sum() < 50:
            continue
        ranks = np.zeros(n)
        ranks[present] = rankdata(x[present])
        sums = np.fft.irfft(fy * np.conj(np.fft.rfft(ranks)), n)
        n1 = np.rint(np.fft.irfft(fy * np.conj(np.fft.rfft(present.astype(float))), n))
        n0 = present.sum() - n1
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = (sums - n1 * (n1 + 1) / 2) / (n1 * n0)
        curves.append(np.where((n1 >= 20) & (n0 >= 20), np.abs(auc - .5), np.nan))
    if not curves:
        return np.nan, np.nan, 0
    stacked = np.array(curves)
    stat = np.where(np.isnan(stacked).all(axis=0), np.nan, np.max(np.nan_to_num(stacked, nan=-np.inf), axis=0))
    shifts = np.arange(min_shift, n - min_shift + 1)
    placebo = stat[shifts]
    placebo = placebo[np.isfinite(placebo)]
    if not np.isfinite(stat[0]) or len(placebo) < 100:
        return stat[0], np.nan, len(placebo)
    return stat[0], (1 + (placebo >= stat[0] - 1e-9).sum()) / (1 + len(placebo)), len(placebo)


# ---- Walk-forward models ------------------------------------------------------------------------------------
def walk_forward(X, y, horizon_months=0, first_year=2000, kind="ols"):
    """Annual refits: fit on rows dated before 1 January of year t minus horizon_months (so every training label
    was known), predict the rows of year t. kind = 'ols' (with intercept) or 'logit'. X may have no columns
    (prediction = training mean / frequency)."""
    X = X.astype(float)
    pred = pd.Series(np.nan, index=X.index)
    for year in range(first_year, X.index.max().year + 1):
        start = pd.Timestamp(year=year, month=1, day=1)
        train = X.index < start - pd.DateOffset(months=horizon_months)
        test = (X.index >= start) & (X.index < start + pd.DateOffset(years=1))
        tr = train & X.notna().all(axis=1).to_numpy() & y.notna().to_numpy()
        te = test & X.notna().all(axis=1).to_numpy()
        if tr.sum() < 36 or not te.any():
            continue
        xt, yt = X[tr].to_numpy(), y[tr].to_numpy(float)
        if kind == "ols":
            design = np.column_stack([np.ones(len(xt)), xt])
            beta = np.linalg.lstsq(design, yt, rcond=None)[0]
            pred[te] = np.column_stack([np.ones(te.sum()), X[te].to_numpy()]) @ beta
        else:
            if yt.sum() < 5 or (1 - yt).sum() < 5:
                continue
            if X.shape[1] == 0:
                pred[te] = yt.mean()
                continue
            mu, sd = xt.mean(axis=0), xt.std(axis=0) + 1e-12
            model = LogisticRegression(C=1.0, max_iter=1000).fit((xt - mu) / sd, yt)
            pred[te] = model.predict_proba((X[te].to_numpy() - mu) / sd)[:, 1]
    return pred


def oos_r2(X, y, horizon_months=0, first_year=2000):
    """Out-of-sample R2 of walk-forward OLS against the walk-forward training mean, on common rows."""
    pred = walk_forward(X, y, horizon_months, first_year)
    base = walk_forward(X.iloc[:, :0], y, horizon_months, first_year)
    ok = pred.notna() & base.notna() & y.notna()
    if ok.sum() < 24:
        return np.nan
    return 1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - base[ok]) ** 2).sum()


def recession_skill(X, y, horizon_months=6, first_year=2000):
    """Walk-forward logistic recession probabilities: out-of-sample AUC, Brier score and the Brier score of the
    training frequency, on common rows."""
    prob = walk_forward(X, y, horizon_months, first_year, "logit")
    base = walk_forward(X.iloc[:, :0], y, horizon_months, first_year, "logit")
    ok = prob.notna() & base.notna() & y.notna()
    if ok.sum() < 24 or y[ok].nunique() < 2:
        return {"AUC": np.nan, "Brier": np.nan, "BrierBase": np.nan, "Probability": prob}
    return {"AUC": fast_auc(y[ok], prob[ok]), "Brier": ((prob[ok] - y[ok]) ** 2).mean(),
            "BrierBase": ((base[ok] - y[ok]) ** 2).mean(), "Probability": prob}


# ---- Economic validation ------------------------------------------------------------------------------------
def factor_validation(factors, targets):
    """Per factor and benchmark: contemporaneous correlation with a 90% block-bootstrap interval (12-month blocks),
    correlations by subsample (decades, before and after 2008, excluding COVID 2020-03..2021-12), the lead or lag
    with the largest absolute correlation (positive = factor leads), and recession versus expansion means."""
    rows = []
    for factor in factors.columns:
        for target in [c for c in targets.columns if c != "REC"]:
            d = pd.concat([factors[factor], targets[target]], axis=1).dropna()
            if len(d) < 36:
                continue
            values = d.to_numpy()
            corr = np.corrcoef(values.T)[0, 1]
            low, high = block_bootstrap(values, lambda v: np.corrcoef(v.T)[0, 1], 12)
            lags = {lag: factors[factor].corr(targets[target].shift(-lag)) for lag in range(-12, 13)}
            best = max(lags, key=lambda k: abs(lags[k]) if np.isfinite(lags[k]) else -1)
            sub = lambda mask: d[mask].corr().iloc[0, 1] if mask.sum() > 24 else np.nan
            ex = d[~((d.index >= "2020-03-01") & (d.index <= "2021-12-31"))]
            rows.append({"Factor": factor, "Target": target, "Months": len(d), "Corr": corr, "Low90": low, "High90": high,
                         "Corr1990s": sub(d.index.year < 2000), "Corr2000s": sub((d.index.year >= 2000) & (d.index.year < 2010)),
                         "Corr2010s": sub((d.index.year >= 2010) & (d.index.year < 2020)), "Corr2020s": sub(d.index.year >= 2020),
                         "CorrPre2008": sub(d.index < "2008-01-01"), "CorrPost2008": sub(d.index >= "2008-01-01"),
                         "CorrExCovid": ex.corr().iloc[0, 1] if len(ex) > 24 else np.nan, "BestLag": best, "BestLagCorr": lags[best]})
        if "REC" in targets:
            d = pd.concat([factors[factor], targets.REC], axis=1).dropna()
            rows.append({"Factor": factor, "Target": "REC (means)", "Months": len(d), "MeanRecession": d[factor][d.REC == 1].mean(),
                         "MeanExpansion": d[factor][d.REC == 0].mean()})
    return pd.DataFrame(rows)


def turning_points(factors, usrec, window=(-24, 12)):
    """Average path of each factor (month-end) around NBER recession starts, and the months before each start
    at which the factor first fell below -0.5 standard deviations within the previous 18 months."""
    months = usrec.groupby(usrec.index.to_period("M")).max()
    starts = [m for m in months.index[1:] if months[m] == 1 and months[m - 1] == 0 and m >= factors.index[0].to_period("M") + 24]
    paths, leads = {}, []
    monthly = factors.groupby(factors.index.to_period("M")).last()
    for factor in factors.columns:
        x = monthly[factor]
        paths[factor] = pd.DataFrame({str(s.year): x.reindex(pd.period_range(s + window[0], s + window[1], freq="M")).to_numpy()
                                      for s in starts}, index=range(window[0], window[1] + 1))
        for s in starts:
            before = x.reindex(pd.period_range(s - 18, s, freq="M"))
            below = before[before < -.5]
            leads.append({"Factor": factor, "Recession": s.year, "LeadMonths": (s - below.index[0]).n if len(below) else np.nan})
    return paths, pd.DataFrame(leads)


# ---- Equity relevance ---------------------------------------------------------------------------------------
def equity_metrics(x, target):
    """Rank IC, AUC and average precision (with base rates) for one series against weekly equity outcomes, with
    90% block-bootstrap intervals (26-week blocks) for the AUCs and the IC."""
    d = target.join(x.rename("x")).dropna(subset=["x", "Return"])
    if len(d) < 200:
        return {}
    out = {"Weeks": len(d), "RankIC": spearmanr(d.x, d.Return)[0]}
    values = d[["x", "Return", "Up", "Down"]].to_numpy()
    out["IC_Low"], out["IC_High"] = block_bootstrap(values, lambda v: spearmanr(v[:, 0], v[:, 1])[0], 26, 300)
    for name, col in (("Up", 2), ("Down", 3)):
        out[f"AUC_{name}"] = fast_auc(d[name], d.x)
        out[f"AUC_{name}_Low"], out[f"AUC_{name}_High"] = block_bootstrap(values, lambda v: fast_auc(v[:, col], v[:, 0]), 26, 300)
        sign = 1 if out[f"AUC_{name}"] >= .5 else -1
        out[f"AP_{name}"], out[f"Base_{name}"] = average_precision(d[name], sign * d.x), d[name].mean()
    return out


def quintiles(x, target):
    """Equity outcomes by quintile of a series: mean 21-day return, share of rallies and falls, weeks."""
    d = target.join(x.rename("x")).dropna(subset=["x", "Return"])
    d["Q"] = pd.qcut(d.x.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    return d.groupby("Q", observed=True).agg(MeanReturn=("Return", "mean"), Rally=("Up", "mean"), Fall=("Down", "mean"), Weeks=("x", "size"))


def walk_forward_classes(X, target, sessions, first_year=2002, select=None):
    """Three-class walk-forward logistic model (rally / neutral / fall over the next 21 sessions). Annual refits;
    training samples end 26 sessions (21-day label plus a 5-session gap) before the test year, so no training label
    overlaps the test period. select(train_X, train_target) may choose columns inside each training window.
    Returns predicted probabilities and those of the training class frequencies."""
    d = target.join(X).dropna(subset=["Class"])
    probs, base = [], []
    for year in range(first_year, d.index.max().year + 1):
        start = pd.Timestamp(year=year, month=1, day=1)
        cut = sessions[max(0, sessions.searchsorted(start) - HORIZON - 5)]
        train, test = d[d.index < cut], d[(d.index >= start) & (d.index < start + pd.DateOffset(years=1))]
        columns = select(train[X.columns], train) if select else list(X.columns)
        columns = [c for c in columns if train[c].notna().mean() >= .8]  # inputs that existed through most of the window
        if not columns:
            continue
        train = train[train[columns].notna().mean(axis=1) >= .75]
        if len(train) < 260 or test.empty:
            continue
        xt = train[columns]
        median = xt.median()
        xt = xt.fillna(median)
        mu, sd = xt.mean(), xt.std() + 1e-12
        model = LogisticRegression(C=0.5, max_iter=2000).fit((xt - mu) / sd, train.Class.astype(int))
        p = model.predict_proba((test[columns].fillna(median) - mu) / sd)
        probs.append(pd.DataFrame(p, index=test.index, columns=[int(c) for c in model.classes_]))
        frequency = train.Class.value_counts(normalize=True)
        base.append(pd.DataFrame([[frequency.get(c, 0) for c in (-1, 0, 1)]] * len(test), index=test.index, columns=[-1, 0, 1]))
    if not probs:
        return None, None
    return pd.concat(probs).reindex(columns=[-1, 0, 1]).fillna(0), pd.concat(base)


def class_scores(prob, base, target, every=1):
    """Multi-class Brier score and log loss of model and base rates, and the down/up AUCs, on every n-th sample."""
    y = target.Class.reindex(prob.index).astype(int).iloc[::every]
    p, b = prob.iloc[::every], base.reindex(prob.index).iloc[::every]
    onehot = pd.get_dummies(y).reindex(columns=[-1, 0, 1], fill_value=0).to_numpy(float)
    brier = lambda q: ((q.to_numpy() - onehot) ** 2).sum(axis=1).mean()
    loss = lambda q: -np.log(np.clip((q.to_numpy() * onehot).sum(axis=1), 1e-6, 1)).mean()
    return {"Samples": len(y), "Brier": brier(p), "BrierBase": brier(b), "LogLoss": loss(p), "LogLossBase": loss(b),
            "AUC_Down": fast_auc(y == -1, p[-1]), "AUC_Up": fast_auc(y == 1, p[1])}


def calibration(prob, target, column=-1, bins=5):
    """Predicted versus observed frequency of one class by quintile of its predicted probability."""
    y = (target.Class.reindex(prob.index) == column).astype(float)
    q = pd.qcut(prob[column].rank(method="first"), bins, labels=False)
    return pd.DataFrame({"Predicted": prob[column].groupby(q).mean(), "Observed": y.groupby(q).mean(), "Weeks": y.groupby(q).size()})
