"""Controlled experiments on month-end out-of-sample factors: construction methods, estimation frequency,
indicator ablation, universe size, component counts, and the information flow of the daily factors."""
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

from sklearn.linear_model import LogisticRegression

from .common import fast_auc, month_end_rows
from .factors import rolling_factors

FIRST_TEST = pd.Timestamp("2000-01-01")


def month_end_model(panel, definitions, sessions, models, snapshot="M", release_days=None):
    """Annual refits (ten-year windows of snapshots before each January), scored on month ends."""
    rows = month_end_rows(sessions)
    factors, loadings, table, fits = rolling_factors(panel, definitions, sessions, models, refit="A", snapshot=snapshot,
                                                     score_rows=rows, release_days=release_days)
    return factors, fits


def stability(fits, model="G"):
    """Mean squared cosine of the principal angles between consecutive annual fits (1 = same factor space)."""
    keys = sorted(o for o, m in fits if m == model)
    values = []
    for a, b in zip(keys[:-1], keys[1:]):
        fa, fb = fits[(a, model)], fits[(b, model)]
        common = [c for c in fa.columns if c in set(fb.columns)]
        if len(common) > fa.pca.n_components_:
            la = fa.loading_frame().loc[common].to_numpy()
            lb = fb.loading_frame().loc[common].to_numpy()
            values.append(np.mean(np.cos(subspace_angles(la, lb)) ** 2))
    return np.mean(values) if values else np.nan


def reconstruction(panel, fits, scores, reference, model="G"):
    """Out-of-sample R2 of a common reference panel (the State of every input indicator) explained by a model's
    factors: OLS of standardized training States on training scores, applied to the following year's month ends."""
    sse = sst = 0.
    for (origin, name), fit in fits.items():
        if name != model or origin < FIRST_TEST or isinstance(fit, EqualWeightFit):
            continue
        columns = [c for c in reference if panel.loc[fit.train_index, c].notna().mean() >= .8]
        train = panel.loc[fit.train_index, columns]
        mu, sd = train.mean(), train.std() + 1e-12
        z_train = ((train - mu) / sd).fillna(0).to_numpy()
        f_train = fit.pca.transform(fit.train_matrix) / fit.score_std
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(f_train)), f_train]), z_train, rcond=None)[0]
        test_rows = scores.index[(scores.index >= origin) & (scores.index < origin + pd.DateOffset(years=1))]
        f_test = scores.loc[test_rows, [c for c in scores.columns if c.startswith(model)]].to_numpy()
        ok = ~np.isnan(f_test).any(axis=1)
        z_test = ((panel.loc[test_rows, columns] - mu) / sd).to_numpy()[ok]
        fitted = np.column_stack([np.ones(ok.sum()), f_test[ok]]) @ beta
        observed = ~np.isnan(z_test)
        sse += np.sum((z_test - fitted)[observed] ** 2)
        sst += np.sum(z_test[observed] ** 2)
    return 1 - sse / sst if sst else np.nan


HORIZONS = {"CFNAI3": 1, "GDP": 4, "UNEMP6": 7, "CORE": 1, "REC6": 18}  # months until a label is known (NBER: ~a year late)


class EqualWeightFit:
    """Equal-weight block composites fitted on a training window: each feature standardized with training means
    and standard deviations, signed by its direction, averaged per indicator and then per block."""
    def __init__(self, train, definitions):
        self.columns = list(train.columns[train.notna().mean() >= .8])
        if len(self.columns) < 3:
            raise ValueError("fewer than three usable features")
        defs = definitions.set_index("Feature").loc[self.columns]
        self.train_index, self.mean, self.std = train.index, train[self.columns].mean(), train[self.columns].std() + 1e-12
        self.direction, self.series = defs.Direction, defs.Series
        self.block_of = defs.groupby("Series").Block.first()
        self.names = [f"EW_{b}" for b in sorted(set(self.block_of))]
        self.train_scores = self.score_frame(train)

    def score_frame(self, frame):
        z = (frame[self.columns] - self.mean) / self.std * self.direction
        per_series = z.T.groupby(self.series).mean().T
        blocks = per_series.T.groupby(self.block_of.loc[per_series.columns]).mean().T
        return blocks.add_prefix("EW_").reindex(columns=self.names)


def score_columns(model, fit):
    if isinstance(fit, EqualWeightFit):
        return fit.names
    k = fit.pca.n_components_
    return [f"{model}{i + 1}" for i in range(k)] if fit.global_model or k > 1 else [model]


def training_scores(model, fit):
    """Scores of a fit's own training rows, with the same columns as its out-of-sample scores."""
    if isinstance(fit, EqualWeightFit):
        return fit.train_scores
    return pd.DataFrame(fit.pca.transform(fit.train_matrix) / fit.score_std, index=fit.train_index, columns=score_columns(model, fit))


def fitted_skill(fits, scores, target, horizon, kind="ols"):
    """Out-of-sample predictions in which each year's mapping from factors to a target is estimated on that year's
    fit applied to its own training rows (labels known by the refit date only), so factor rotations, sign or order
    changes between refits cannot break the mapping. Returns predictions and training-mean (or frequency) baselines."""
    pred, base = pd.Series(np.nan, index=scores.index), pd.Series(np.nan, index=scores.index)
    for origin in sorted({o for o, _ in fits}):
        if origin < FIRST_TEST:
            continue
        models = [m for o, m in fits if o == origin]
        train = pd.concat([training_scores(m, fits[(origin, m)]) for m in models], axis=1, join="inner").dropna()
        columns = list(train.columns)
        y = target.reindex(train.index)
        known = (train.index <= origin - pd.DateOffset(months=horizon)) & y.notna().to_numpy()
        xt, yt = train[known].to_numpy(), y[known].to_numpy(float)
        test = scores.index[(scores.index >= origin) & (scores.index < origin + pd.DateOffset(years=1))]
        xs = scores.reindex(test)[columns].dropna()
        if len(yt) < 36 or xs.empty:
            continue
        if kind == "ols":
            beta = np.linalg.lstsq(np.column_stack([np.ones(len(xt)), xt]), yt, rcond=None)[0]
            pred[xs.index] = np.column_stack([np.ones(len(xs)), xs.to_numpy()]) @ beta
            base[xs.index] = yt.mean()
        else:
            if yt.sum() < 5 or (1 - yt).sum() < 5:
                continue
            mu, sd = xt.mean(axis=0), xt.std(axis=0) + 1e-12
            model = LogisticRegression(C=1.0, max_iter=1000).fit((xt - mu) / sd, yt)
            pred[xs.index] = model.predict_proba((xs.to_numpy() - mu) / sd)[:, 1]
            base[xs.index] = yt.mean()
    return pred, base


def evaluate(scores, targets, fits, panel=None, reference=None):
    """Economic information of month-end factors, out of sample from 2000: R2 (against the training mean) of CFNAI,
    real GDP growth, the next six months' change in unemployment and core PCE inflation; recession-in-six-months
    AUC and Brier score (against the training frequency) from a logistic model; factor-space stability between
    refits; and the out-of-sample reconstruction of a common panel of every input's State. Metrics that cannot be
    computed (for example, no fit at all) are NaN."""
    out = dict.fromkeys(("R2_CFNAI", "R2_GDP", "R2_Unemp6", "R2_Core", "RecessionAUC", "RecessionBrier", "RecessionBrierBase",
                         "Stability", "Reconstruction"), np.nan)
    for name, label in (("CFNAI3", "R2_CFNAI"), ("GDP", "R2_GDP"), ("UNEMP6", "R2_Unemp6"), ("CORE", "R2_Core")):
        if name in targets:
            pred, base = fitted_skill(fits, scores, targets[name], HORIZONS[name])
            y = targets[name].reindex(pred.index)
            ok = pred.notna() & y.notna()
            out[label] = 1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - base[ok]) ** 2).sum() if ok.sum() > 24 else np.nan
    if "REC6" in targets:
        prob, base = fitted_skill(fits, scores, targets.REC6, HORIZONS["REC6"], "logit")
        y = targets.REC6.reindex(prob.index)
        ok = prob.notna() & y.notna()
        out.update(RecessionAUC=fast_auc(y[ok], prob[ok]) if ok.sum() > 24 else np.nan,
                   RecessionBrier=((prob[ok] - y[ok]) ** 2).mean(), RecessionBrierBase=((base[ok] - y[ok]) ** 2).mean())
    models = sorted({m for o, m in fits if not isinstance(fits[(o, m)], EqualWeightFit)})
    if models:
        out["Stability"] = np.nanmean([stability(fits, m) for m in models])
        if panel is not None and reference is not None and models == ["G"]:
            out["Reconstruction"] = reconstruction(panel, fits, scores, reference)
    return out


def equal_weight(panel, definitions, sessions, features):
    """Equal-weight block composites refitted every January on the previous ten years of month ends."""
    rows = month_end_rows(sessions)
    X = panel.loc[rows, features]
    scores, fits = pd.DataFrame(index=rows, dtype=float), {}
    for year in range(rows[0].year + 5, rows[-1].year + 1):
        origin = pd.Timestamp(year=year, month=1, day=1)
        train = X[(X.index < origin) & (X.index >= origin - pd.DateOffset(years=10))]
        test = X[(X.index >= origin) & (X.index < origin + pd.DateOffset(years=1))]
        if len(train) < 60 or test.empty:
            continue
        try:
            fit = EqualWeightFit(train, definitions)
        except ValueError:
            continue
        fits[(origin, "EW")] = fit
        values = fit.score_frame(test)
        for column in values.columns:
            scores.loc[test.index, column] = values[column].to_numpy()
    return scores.dropna(how="all", axis=1), fits


def method_comparison(panel, definitions, sessions, targets, feature_sets, blocks, k, reference):
    """Controlled comparison of factor constructions on the same indicators, dates and targets."""
    rows, scores = [], {}
    for name, features in feature_sets.items():
        factors, fits = month_end_model(panel, definitions, sessions, {"G": (features, k, True)})
        scores[name] = factors
        rows.append({"Method": name, "Features": len(features), "Factors": k,
                     **evaluate(factors, targets, fits, panel, reference)})
    selected = feature_sets["Selected"]
    defs = definitions.set_index("Feature")
    block_models = {b: ([f for f in selected if defs.at[f, "Block"] == b], 1, False) for b in blocks}
    block_models = {b: m for b, m in block_models.items() if defs.loc[m[0], "Series"].nunique() >= 3}
    factors, fits = month_end_model(panel, definitions, sessions, block_models)
    rows.append({"Method": "Group-wise PCA (selected)", "Features": len(selected), "Factors": factors.shape[1], **evaluate(factors, targets, fits)})
    scores["Group-wise PCA (selected)"] = factors
    split = {}
    for b, (features, _, _) in block_models.items():
        for role, label in (("state", "S"), ("dynamics", "M")):
            part = [f for f in features if defs.at[f, "Role"] == ("state" if role == "state" else "dynamics") or (role == "dynamics" and defs.at[f, "Role"] == "stress")]
            if defs.loc[part, "Series"].nunique() >= 3 if part else False:
                split[f"{b}_{label}"] = (part, 1, False)
    factors, fits = month_end_model(panel, definitions, sessions, split)
    rows.append({"Method": "Group-wise state and momentum PCA", "Features": len(selected), "Factors": factors.shape[1], **evaluate(factors, targets, fits)})
    scores["Group-wise state and momentum PCA"] = factors
    composites, fits = equal_weight(panel, definitions, sessions, selected)
    rows.append({"Method": "Equal-weight block composites", "Features": len(selected), "Factors": composites.shape[1], **evaluate(composites, targets, fits)})
    scores["Equal-weight block composites"] = composites
    return pd.DataFrame(rows), scores


def frequency_comparison(panel, definitions, sessions, targets, features, k, reference, release_days):
    """The selected PCA estimated on month-end, week-end, daily and release-day snapshots (same refit dates, same
    month-end evaluation rows). Reports loading similarity to the month-end fit, training rows and their effective
    number (first-order autocorrelation of the first training score), and the out-of-sample metrics."""
    rows, base = [], None
    for snapshot, label in (("M", "Month-end snapshots"), ("W", "Weekly snapshots"), ("D", "Daily snapshots"), ("R", "Release-day snapshots")):
        factors, fits = month_end_model(panel, definitions, sessions, {"G": (features, k, True)}, snapshot, release_days)
        keys = sorted(o for o, m in fits if m == "G")
        effective, similarity = [], []
        for o in keys:
            s = fits[(o, "G")].pca.transform(fits[(o, "G")].train_matrix)[:, 0]
            rho = np.corrcoef(s[:-1], s[1:])[0, 1]
            effective.append(len(s) * (1 - rho) / (1 + rho))
            if base is not None and (o, "G") in base:
                common = [c for c in fits[(o, "G")].columns if c in set(base[(o, "G")].columns)]
                similarity.append(np.mean(np.cos(subspace_angles(fits[(o, "G")].loading_frame().loc[common].to_numpy(),
                                                                 base[(o, "G")].loading_frame().loc[common].to_numpy())) ** 2))
        if snapshot == "M":
            base = fits
        rows.append({"Estimation": label, "TrainingRows": np.mean([len(fits[(o, 'G')].train_index) for o in keys]),
                     "EffectiveRows": np.mean(effective), "SimilarityToMonthEnd": np.mean(similarity) if similarity else 1.,
                     **evaluate(factors, targets, fits, panel, reference)})
    return pd.DataFrame(rows)


def ablation(panel, definitions, sessions, targets, features, k, reference, core, log, catalog):
    """Leave-one-indicator-out (from the full selected set) and add-one-indicator-in (to a small core). For each
    indicator: change in out-of-sample economic metrics and stability, how much of the full factors cannot be
    reproduced without it, its release lead over its block, and the share of sessions on which it is the only new
    release in its block (information no related indicator supplies that day)."""
    defs = definitions.set_index("Feature")
    series_of = {f: defs.at[f, "Series"] for f in features}
    full, full_fits = month_end_model(panel, definitions, sessions, {"G": (features, k, True)})
    base = evaluate(full, targets, full_fits, panel, reference)
    core_features = [f for f in features if series_of[f] in core]
    core_scores, core_fits = month_end_model(panel, definitions, sessions, {"G": (core_features, min(k, 3), True)})
    core_eval = evaluate(core_scores, targets, core_fits, panel, reference)
    lag = catalog.set_index("Series").MedianReleaseLagDays
    block = catalog.set_index("Series").Block
    new = log[log.New & log.Series.isin(set(series_of.values()))].assign(Block=lambda d: d.Series.map(block))
    per_day = new.groupby(["Date", "Block"]).Series.nunique()
    rows = []
    for series in dict.fromkeys(series_of.values()):
        without = [f for f in features if series_of[f] != series]
        scores, fits = month_end_model(panel, definitions, sessions, {"G": (without, k, True)})
        e = evaluate(scores, targets, fits, panel, reference)
        both = pd.concat([full, scores.add_suffix("_x")], axis=1).dropna()
        unique = np.nan
        if len(both) > 24:
            y, x = both[full.columns].to_numpy(), np.column_stack([np.ones(len(both)), both[[c + "_x" for c in full.columns]].to_numpy()])
            residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            unique = (residual ** 2).sum() / ((y - y.mean(axis=0)) ** 2).sum()
        added, added_fits = month_end_model(panel, definitions, sessions, {"G": (core_features + [f for f in features if series_of[f] == series], min(k, 3), True)}) if series not in core else (None, None)
        a = evaluate(added, targets, added_fits, panel, reference) if added is not None else {}
        own = new[new.Series == series]
        alone = (per_day.reindex(pd.MultiIndex.from_arrays([own.Date, own.Block])).to_numpy() == 1).mean() if len(own) else np.nan
        block_lag = lag[block == block[series]].median()
        rows.append({"Series": series, "Block": block[series], "UniqueShare": unique, "SessionsAloneInBlock": alone,
                     "LeadOverBlockDays": block_lag - lag.get(series, np.nan),
                     **{f"LOO_{m}": base[m] - e[m] for m in ("R2_CFNAI", "R2_GDP", "R2_Unemp6", "RecessionAUC", "Stability", "Reconstruction")},
                     **{f"Add_{m}": a.get(m, np.nan) - core_eval[m] for m in ("R2_CFNAI", "R2_GDP", "R2_Unemp6", "RecessionAUC", "Stability")}})
    return pd.DataFrame(rows), base, core_eval


def universe_size(panel, definitions, sessions, targets, features, k, reference, sizes=(8, 16, 24, 32, 48), draws=8, seed=0):
    """Random indicator subsets of increasing size (same selected features per indicator): out-of-sample metrics,
    to test whether more indicators make better factors."""
    defs = definitions.set_index("Feature")
    series = list(dict.fromkeys(defs.loc[features, "Series"]))
    rng = np.random.default_rng(seed)
    rows = []
    for size in [s for s in sizes if s < len(series)] + [len(series)]:
        for draw in range(draws if size < len(series) else 1):
            chosen = set(rng.choice(series, size, replace=False)) if size < len(series) else set(series)
            subset = [f for f in features if defs.at[f, "Series"] in chosen]
            try:
                scores, fits = month_end_model(panel, definitions, sessions, {"G": (subset, min(k, size // 3), True)})
            except ValueError:
                continue
            if scores.dropna(how="all").empty:
                continue
            rows.append({"Indicators": size, "Draw": draw, **evaluate(scores, targets, fits, panel, reference)})
    return pd.DataFrame(rows)


def information_flow(log, catalog, factors, attribution_rows, sessions, threshold=.02):
    """How often the daily factors receive new information: sessions with a new release or a revision, releases
    per week and month by native frequency, sessions with a meaningful data-driven factor move (|change| from
    releases and revisions above threshold s.d.), the average gap between such moves, persistence, and the typical
    move per indicator on its release days."""
    inputs = set(catalog.Series)
    sub = log[log.Series.isin(inputs) & ~log.Initial & (log.Date >= "2000-01-01")]
    days = sessions[sessions >= "2000-01-01"]
    frequency = catalog.set_index("Series").Frequency
    new = sub[sub.New]
    summary = {"Sessions": len(days), "ShareWithNewRelease": new.Date.nunique() / len(days),
               "ShareWithRevisionOnly": sub[sub.Revision & ~sub.New].Date.nunique() / len(days),
               "NewReleasesPerWeek": len(new) / (len(days) / 5), "NewReleasesPerMonth": len(new) / (len(days) / 21)}
    by_frequency = new.assign(Frequency=new.Series.map(frequency)).groupby("Frequency").size().rename("Releases").to_frame()
    by_frequency["Share"] = by_frequency.Releases / by_frequency.Releases.sum()
    per_factor = []
    for column in factors.columns:
        rows = attribution_rows[attribution_rows.Factor == column]
        data = rows[rows.Type.isin(["release", "revision"])].groupby("Date").Contribution.sum().reindex(days).fillna(0)
        meaningful = data.abs() >= threshold
        gaps = np.diff(np.flatnonzero(meaningful.to_numpy()))
        x = factors[column].reindex(days)
        rel = rows[rows.Type == "release"].assign(Frequency=lambda d: d.Series.map(frequency))
        share = rel.groupby("Frequency").Contribution.apply(lambda c: c.abs().sum())
        per_factor.append({"Factor": column, "ShareMeaningful": meaningful.mean(), "MeanGapSessions": gaps.mean() if len(gaps) else np.nan,
                           "Autocorr1": x.autocorr(1), "Autocorr21": x.autocorr(21),
                           **{f"MoveShare_{f}": share.get(f, 0.) / share.sum() if share.sum() else np.nan for f in ("D", "W", "M", "Q")}})
    sensitivity = (attribution_rows[attribution_rows.Type == "release"].assign(Size=lambda d: d.Contribution.abs())
                   .groupby(["Factor", "Series"]).Size.agg(["median", "max", "size"]).reset_index())
    return summary, by_frequency, pd.DataFrame(per_factor), sensitivity


def claims_study(claims, usrec, threshold=.2):
    """Initial jobless claims transformations on the latest-vintage weekly history since 1967 (descriptive: claims
    are revised little, but this is not point-in-time data). Per transformation: roughness (s.d. of weekly changes /
    s.d. of the level), the lag a centred moving average implies, AUC for a recession within the next 26 weeks (all
    years and excluding 2020-2021) and stability across halves; for level transformations, a warning rule (the
    series 20% above its 52-week low): weeks of warning before each NBER recession start and false alarms (warnings
    not followed by a recession start within a year)."""
    x = claims.dropna()
    ma = lambda n: x.rolling(n).mean()
    m4 = ma(4)
    log4 = np.log(m4)
    slope26 = log4.rolling(27).apply(lambda v: np.polyfit(np.arange(27), v, 1)[0] * 26, raw=True)
    transforms = {"Raw": x, "MA4": m4, "MA8": ma(8), "MA13": ma(13), "MA17": ma(17), "Growth12": 100 * (m4 / m4.shift(52) - 1),
                  "Change13": 100 * (m4 / m4.shift(13) - 1), "Slope": 100 * slope26, "Dist52": 100 * (m4 / m4.rolling(52).min() - 1)}
    weeks = usrec.reindex(pd.date_range(usrec.index.min(), usrec.index.max() + pd.offsets.MonthEnd(0), freq="D")).ffill()
    rec = weeks.reindex(x.index).ffill()
    ahead = pd.Series([rec.iloc[i + 1:i + 27].max() if i + 26 < len(rec) else np.nan for i in range(len(rec))], index=x.index)
    starts = [d for d, prev, now in zip(rec.index[1:], rec.to_numpy()[:-1], rec.to_numpy()[1:]) if prev == 0 and now == 1]
    rows, signals = [], {}
    for name, s in transforms.items():
        d = pd.concat([s.rename("x"), ahead.rename("y")], axis=1).dropna()
        ex = d[(d.index < "2020-01-01") | (d.index > "2021-12-31")]
        half = len(d) // 2
        aucs = [fast_auc(p.y, p.x) for p in (d.iloc[:half], d.iloc[half:])]
        level = name in ("Raw", "MA4", "MA8", "MA13", "MA17")
        row = {"Transform": name, "Roughness": s.diff().std() / s.std(), "ImpliedLagWeeks": (int(name[2:]) - 1) / 2 if name.startswith("MA") else (0. if name == "Raw" else np.nan),
               "AUC": fast_auc(d.y, d.x), "AUCExCovid": fast_auc(ex.y, ex.x), "AUCFirstHalf": aucs[0], "AUCSecondHalf": aucs[1],
               "MaxZ": ((s - s.mean()) / s.std()).abs().max()}
        if level:
            warn = (s / s.rolling(52).min() - 1 > threshold).astype(int)
            onsets = warn.index[(warn == 1) & (warn.shift() == 0)]
            episodes = [o for i, o in enumerate(onsets) if i == 0 or (o - onsets[i - 1]).days > 182]
            leads = {}
            for start in starts:
                before = [o for o in episodes if start - pd.Timedelta(weeks=52) <= o <= start + pd.Timedelta(weeks=26)]
                leads[start.year] = (start - before[0]).days / 7 if before else np.nan
            false = [o for o in episodes if not any(o <= s0 <= o + pd.Timedelta(weeks=52) or s0 - pd.Timedelta(weeks=26) <= o <= s0 for s0 in starts)]
            row.update({"FalseAlarms": len(false), "MedianLeadWeeks": np.nanmedian(list(leads.values())) if leads else np.nan,
                        "RecessionsWarned": int(np.sum(np.isfinite(list(leads.values()))))})
            signals[name] = leads
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(signals), transforms
