"""The full study, from data to results: features, selection layers, factor count, production factors,
experiments, economic validation, equity relevance, attribution and information flow."""
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D, experiments as EX, factors as FA, features as F, selection as S, validation as V
from .common import BLOCKS, ECONOMY, MARKET, MAX_K, MAX_K_TEST, ROOT, START, fast_auc, month_end_rows
from .sessions import trading_sessions

EXCLUDE_FOR = {"IP": ("INDPRO", "IPMAN", "TCU", "IPUTIL"), "UNEMP6": ("UNRATE", "U6RATE"),
               "CORE": ("PCEPILFE", "PCEPI", "PCETRIM12M159SFRBDAL")}  # inputs that share a benchmark's source data


def step(message, start):
    print(f"[{time.time() - start:5.0f}s] {message}", flush=True)


def load(settings, start):
    """Data: refresh if asked, then ALFRED events or the workbook; sessions; market data and benchmarks."""
    as_of = pd.Timestamp(settings["as_of"] or date.today()).normalize()
    catalog_all = pd.read_csv(ROOT / "catalog.csv", encoding="utf-8-sig")
    failed = []
    if settings["refresh"]:
        inputs = catalog_all[catalog_all.Role == "input"]
        needed = [] if settings["data_file"] else list(dict.fromkeys(
            p for r in inputs.itertuples() for p in (r.Derived.split("/") if isinstance(r.Derived, str) and r.Derived else [r.Series])))
        for name in needed + ["S&P 500, recession dates and benchmarks"]:
            step("Downloading " + name, start)
            try:
                D.download_series(name, f"{as_of:%Y-%m-%d}") if name in needed else D.download_market(as_of)
            except Exception as exc:  # network errors, blocked sites, changed pages: keep the saved copy
                failed.append(name)
                print(f"  failed ({exc}); using the saved copy", flush=True)
    sessions = trading_sessions(START, as_of)
    audit, workbook_spx = None, None
    if settings["data_file"]:
        events, catalog, audit, workbook_spx = D.read_workbook(Path(settings["data_file"]), settings["data_sheet"], as_of, settings["spx_column"])
    else:
        inputs = catalog_all[catalog_all.Role == "input"]
        events, info = D.load_events(inputs, as_of)
        catalog = inputs.merge(info, on="Series")
    for column in ("Name_zh", "Unit_zh", "Meaning_zh", "Rationale_zh", "Bloomberg", "ReleaseSchedule", "Interpretation", "Derived"):
        if column not in catalog:
            catalog[column] = catalog[column.removesuffix("_zh")] if column.endswith("_zh") else ""
    spx, usrec = D.load_market(sessions, workbook_spx, settings["spx_file"])
    return {"as_of": as_of, "catalog_all": catalog_all, "catalog": catalog, "events": events, "audit": audit, "failed": failed,
            "sessions": sessions, "spx": spx, "usrec": usrec, "benchmarks": D.load_benchmarks()}


def production_models(selected, definitions, economic, k):
    """Global PCA on the selected features, and per economic block (three or more indicators) a block factor plus
    separate state and momentum factors."""
    defs = definitions.set_index("Feature")
    models = {"PC": (selected, max(MAX_K, k), True)}
    if len(economic) >= 2:
        for block in economic:
            features = [f for f in selected if defs.at[f, "Block"] == block]
            if defs.loc[features, "Series"].nunique() >= 3:
                models[block] = (features, 1, False)
                for suffix, roles in (("_S", ("state",)), ("_M", ("dynamics", "stress"))):
                    part = [f for f in features if defs.at[f, "Role"] in roles]
                    if part and defs.loc[part, "Series"].nunique() >= 3:
                        models[block + suffix] = (part, 1, False)
    return models


def run(settings):
    start = time.time()
    r = load(settings, start)
    catalog, events, sessions, as_of = r["catalog"], r["events"], r["sessions"], r["as_of"]
    order = [b for b in dict.fromkeys([*BLOCKS, *catalog.Block]) if (catalog.Block == b).any()]
    economic = [b for b in order if b != MARKET and (catalog.Block == b).sum() >= 3]
    breadth_blocks = [b for b in economic if b != ECONOMY]
    step(f"{len(events):,} published values for {len(catalog)} indicators; building point-in-time features", start)
    panel, definitions, revisions, log = F.feature_panel(events, catalog, sessions, breadth_blocks)
    catalog = catalog.merge(revisions, on="Series")
    rows = month_end_rows(sessions)
    targets = V.monthly_targets(r["benchmarks"], r["usrec"], rows, as_of)
    equity = V.equity_outcomes(r["spx"], r["usrec"], sessions, as_of)

    step("Feature selection (layers A-C)", start)
    economic_defs = definitions[(definitions.Block != MARKET) & (definitions.Kind != "Breadth")]
    quality = S.quality_table(catalog, panel, log, as_of)
    metrics = S.candidate_metrics(panel, economic_defs, targets, rows)
    decisions, selected = S.select_features(metrics, panel, rows)
    scores = decisions[decisions.Selected != ""].groupby("Series").Score.max().to_dict()
    pairs, excluded, clusters, level_corr = S.redundancy(panel, rows, catalog[catalog.Block != MARKET], scores)
    final = [s for s in catalog.Series if s not in excluded and catalog.set_index("Series").at[s, "Block"] != MARKET]
    selected = [f for f in selected if f.split("__")[0] in set(final)]
    defs = definitions.set_index("Feature")

    step("Number of factors", start)
    scree, rolling, scree_start, latest_fit = FA.factor_count_evidence(panel, definitions, sessions, selected, MAX_K_TEST)
    summary = rolling.groupby("K")[["RelativeMSE", "Overlap", "ICp1", "ICp2", "ICp3"]].mean()
    gains = -summary.RelativeMSE.diff()
    k_parallel = int((scree.Eigenvalue > scree.Random95).cumprod().sum())
    k_error = max(1, int((gains.loc[1:] >= .03).cumprod().sum()))
    k_ic = {c: int(rolling.loc[rolling.groupby("TestStart")[c].idxmin(), "K"].median()) for c in ("ICp1", "ICp2", "ICp3")}
    chosen = max(1, min(k_parallel, k_error))
    reference = [f"{s}__State" for s in final]
    count_rows = []
    for k in range(1, MAX_K_TEST + 1):
        scores_k, fits_k = EX.month_end_model(panel, definitions, sessions, {"G": (selected, k, True)})
        count_rows.append({"K": k, **EX.evaluate(scores_k, targets, fits_k, panel, reference)})
    count_validation = pd.DataFrame(count_rows).set_index("K")
    shares = pd.DataFrame(latest_fit.pca.components_[:MAX_K_TEST].T ** 2, index=latest_fit.columns).groupby(latest_fit.definitions.Series).sum()
    shares = shares / shares.sum()
    interpret = pd.DataFrame({"Component": [f"PC{k + 1}" for k in range(MAX_K_TEST)],
                              "EffectiveIndicators": (1 / (shares ** 2).sum()).to_numpy(),
                              "TopIndicatorShare": shares.max().to_numpy(),
                              "TopBlockShare": shares.groupby(catalog.set_index("Series").Block).sum().max().to_numpy()})

    step("Production daily factors (quarterly refits)", start)
    models = production_models(selected, definitions, economic, chosen)
    factors, loadings, fit_table, fits = FA.rolling_factors(panel, definitions, sessions, models, refit="Q", snapshot="M")
    pcs = [f"PC{k}" for k in range(1, chosen + 1)]
    block_factors = [b for b in economic if b in factors]
    split_factors = [c for c in factors if c.endswith(("_S", "_M"))]

    step("Factor construction and estimation-frequency experiments", start)
    econ = defs[defs.Series.isin(final) & (defs.Kind != "Breadth")]
    feature_sets = {"Level or growth only (State)": list(econ.index[econ.Kind == "State"]),
                    "Smoothed state": [f"{s}__StateAvg" if f"{s}__StateAvg" in econ.index else f"{s}__State" for s in final],
                    "Momentum and trend only": list(econ.index[econ.Kind.isin(["Momentum", "Trend"])]),
                    "Original State + Momentum + Trend": list(econ.index[econ.Kind.isin(["State", "Momentum", "Trend"])]),
                    "Selected": selected}
    methods, method_scores = EX.method_comparison(panel, definitions, sessions, targets, feature_sets, economic, chosen, reference)
    release_days = pd.DatetimeIndex(log[log.New & log.Series.isin(final)].Date.unique())
    frequency = EX.frequency_comparison(panel, definitions, sessions, targets, selected, chosen, reference, release_days)

    step("Indicator ablation and universe size", start)
    years = quality.set_index("Series").Years
    core = [max((s for s in final if catalog.set_index("Series").at[s, "Block"] == b), key=lambda s: years[s], default=None) for b in economic]
    core = [s for s in core if s]
    ablation, full_eval, core_eval = EX.ablation(panel, definitions, sessions, targets, selected, chosen, reference, core, log, catalog[catalog.Series.isin(final)])
    universe = EX.universe_size(panel, definitions, sessions, targets, selected, chosen, reference)

    step("Economic validation", start)
    month = factors.loc[factors.index.intersection(rows), pcs + block_factors]
    validation = V.factor_validation(month, targets[[c for c in ("CFNAI3", "GDP", "IP", "UNEMP6", "CORE", "WEI", "REC") if c in targets]])
    paths, leads = V.turning_points(month, r["usrec"]) if r["usrec"] is not None else ({}, pd.DataFrame())
    internal = []
    scores_f, fits_f = EX.month_end_model(panel, definitions, sessions, {"G": (selected, chosen, True)})
    for target, series in EXCLUDE_FOR.items():
        if target not in targets or not any(s in final for s in series):
            continue
        kept = [f for f in selected if f.split("__")[0] not in series]
        scores_x, fits_x = EX.month_end_model(panel, definitions, sessions, {"G": (kept, chosen, True)})
        for label, (sc, ft) in (("all selected indicators", (scores_f, fits_f)), ("excluding " + ", ".join(s for s in series if s in final), (scores_x, fits_x))):
            pred, base = EX.fitted_skill(ft, sc, targets[target], EX.HORIZONS.get(target, 1))
            y = targets[target].reindex(pred.index)
            ok = pred.notna() & y.notna()
            internal.append({"Target": target, "Factors": label, "R2": 1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - base[ok]) ** 2).sum() if ok.sum() > 24 else np.nan,
                             "Months": int(ok.sum())})
    internal = pd.DataFrame(internal)

    step("Equity relevance (supplementary)", start)
    equity_results = equity_study(panel, definitions, final, factors, pcs, block_factors, equity, sessions, r["usrec"]) if r["spx"] is not None else None

    step("Attribution and information flow", start)
    attributed = []
    for column in pcs + block_factors:
        model, k = ("PC", int(column[2:]) - 1) if column in pcs else (column, 0)
        attributed.append(FA.attribution(panel, fits, model, k, column, factors, log))
    attribution = pd.concat(attributed, ignore_index=True)
    check = attribution.groupby(["Factor", "Date"]).Contribution.sum().unstack(0)
    delta = factors[pcs + block_factors].diff().reindex(check.index)
    reconciliation = float((check - delta).abs().max().max())
    flow, by_frequency, per_factor, sensitivity = EX.information_flow(log, catalog[catalog.Series.isin(final)], factors[pcs + block_factors], attribution, sessions)
    claims = EX.claims_study(r["benchmarks"]["ICSA"], r["usrec"]) if "ICSA" in r["benchmarks"] and r["usrec"] is not None else None
    step("Results ready", start)
    return dict(r, catalog=catalog, panel=panel, definitions=definitions, log=log, rows=rows, targets=targets, equity=equity,
                order=order, economic=economic, breadth_blocks=breadth_blocks, quality=quality, metrics=metrics, decisions=decisions,
                selected=selected, pairs=pairs, excluded=excluded, clusters=clusters, level_corr=level_corr, final=final,
                scree=scree, rolling=rolling, scree_start=scree_start, summary=summary, gains=gains, k_parallel=k_parallel,
                k_error=k_error, k_ic=k_ic, chosen=chosen, count_validation=count_validation, interpret=interpret,
                models=models, factors=factors, loadings=loadings, fit_table=fit_table, fits=fits, pcs=pcs,
                block_factors=block_factors, split_factors=split_factors, methods=methods, frequency=frequency,
                ablation=ablation, full_eval=full_eval, core_eval=core_eval, core=core, universe=universe,
                validation=validation, paths=paths, leads=leads, internal=internal, equity_results=equity_results,
                attribution=attribution, reconciliation=reconciliation, flow=flow, by_frequency=by_frequency,
                per_factor=per_factor, sensitivity=sensitivity, claims=claims, release_days=release_days,
                elapsed=time.time() - start)


def equity_study(panel, definitions, final, factors, pcs, block_factors, equity, sessions, usrec):
    """Supplementary equity relevance: descriptive feature statistics, per-indicator joint placebo tests with
    Benjamini-Hochberg control, factor statistics with block-bootstrap intervals, quintiles and regimes, and
    walk-forward three-class models (factors, targeted features and base rates) with purged training windows."""
    defs = definitions[definitions.Series.isin(final) & (definitions.Kind != "Breadth")]
    weekly = panel.reindex(equity.index)
    rows = []
    for d in defs.itertuples(index=False):
        x = weekly[d.Feature]
        ok = x.notna() & equity.Return.notna()
        if ok.sum() < 200:
            continue
        row = {"Feature": d.Feature, "Series": d.Series, "Kind": d.Kind, "Weeks": int(ok.sum()),
               "AUC_Up": fast_auc(equity.Up[ok], x[ok]), "AUC_Down": fast_auc(equity.Down[ok], x[ok]),
               "RankIC": pd.Series(x[ok]).rank().corr(equity.Return[ok].rank())}
        if "Recession" in equity:
            rk = x.notna() & equity.Recession.notna()
            row["AUC_Recession"] = fast_auc(equity.Recession[rk], x[rk]) if equity.Recession[rk].sum() >= 20 else np.nan
        rows.append(row)
    features = pd.DataFrame(rows)
    variables = []
    for series, part in defs.groupby("Series", sort=False):
        row = {"Series": series}
        for outcome in ("Down", "Up", "Recession"):
            if outcome not in equity:
                continue
            label = equity[outcome].dropna()
            frame = weekly.loc[label.index, list(part.Feature)]
            covered = label[frame.notna().any(axis=1)]
            if outcome == "Recession" and ((covered == 1) & (covered.shift() == 0)).sum() < 2:
                row.update({f"{outcome}_Best": None, f"{outcome}_AUC": np.nan, f"{outcome}_P": np.nan, f"{outcome}_Shifts": 0})
                continue  # one recession (usually 2020) decides the result: not assessed
            observed, p, shifts = V.joint_placebo(frame, label)
            stats = features[(features.Series == series)].set_index("Feature").get(f"AUC_{outcome}")
            best = (stats - .5).abs().idxmax() if stats is not None and stats.notna().any() else None
            row.update({f"{outcome}_Best": best, f"{outcome}_AUC": stats[best] if best else np.nan, f"{outcome}_P": p, f"{outcome}_Shifts": shifts})
        variables.append(row)
    variables = pd.DataFrame(variables)
    for outcome in ("Down", "Up", "Recession"):
        if f"{outcome}_P" in variables:
            variables[f"{outcome}_Q"] = V.benjamini_hochberg(variables[f"{outcome}_P"])
    columns = pcs + block_factors
    stats = pd.DataFrame({c: V.equity_metrics(factors[c].reindex(equity.index), equity) for c in columns}).T
    quintile = {c: V.quintiles(factors[c].reindex(equity.index), equity) for c in columns}
    regimes = []
    for c in columns:
        x = factors[c].reindex(equity.index)
        for name, mask in (("Before 2008", equity.index < "2008-01-01"), ("From 2008", equity.index >= "2008-01-01")):
            d = equity[mask].join(x.rename("x")).dropna(subset=["x", "Return"])
            regimes.append({"Factor": c, "Regime": name, "AUC_Down": fast_auc(d.Down, d.x), "AUC_Up": fast_auc(d.Up, d.x),
                            "RankIC": d.x.rank().corr(d.Return.rank()), "Weeks": len(d)})
    regimes = pd.DataFrame(regimes)

    def targeted(train_x, train):  # Layer D: the ten features most related to the outcomes inside the training window
        ok = train_x.columns[train_x.notna().mean() >= .8]
        score = {f: (abs(fast_auc(train.Down[train_x[f].notna()], train_x[f].dropna()) - .5) + abs(fast_auc(train.Up[train_x[f].notna()], train_x[f].dropna()) - .5)) / 2 for f in ok}
        return [f for f, _ in sorted(score.items(), key=lambda kv: -np.nan_to_num(kv[1]))[:10]]

    models, calibration = [], None
    for name, X, select in (("Global factors", factors[pcs].reindex(equity.index), None),
                            ("Block factors", factors[block_factors].reindex(equity.index), None),
                            ("Targeted features (top 10 per training window)", weekly[list(defs.Feature)], targeted)):
        if X.shape[1] == 0:
            continue
        prob, base = V.walk_forward_classes(X, equity, sessions, select=select)
        if prob is None:
            continue
        for label, every in (("all weekly samples", 1), ("non-overlapping (every 4th week)", 4)):
            models.append({"Model": name, "Sample": label, **V.class_scores(prob, base, equity, every)})
        if name == "Global factors":
            calibration = V.calibration(prob, equity, -1)
    return {"features": features, "variables": variables, "stats": stats, "quintiles": quintile, "regimes": regimes,
            "models": pd.DataFrame(models), "calibration": calibration}
