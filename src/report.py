"""Report tables, charts, the bilingual HTML reports and the output files."""
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import charts as C
from .common import DEV_END, HORIZON, MAX_K, MOVE, ROOT, describe, month_end_rows, num, pct, plabel, signed
from .factors import explain, refit_stability
from .features import feature_trail

BLOCK_NAMES = {
    "en": {"Activity": "Activity", "Labor": "Labor", "Inflation": "Inflation", "Housing": "Housing", "Credit": "Credit",
           "PolicyLiquidity": "Policy and liquidity", "TransportEnergy": "Transport and energy", "Economy": "Economy", "Market": "Market"},
    "zh": {"Activity": "经济活动", "Labor": "就业", "Inflation": "通胀", "Housing": "房地产", "Credit": "信贷",
           "PolicyLiquidity": "政策与流动性", "TransportEnergy": "交通与能源", "Economy": "经济", "Market": "市场"}}
KIND_NAMES = {
    "en": {"State": "level", "StateAvg": "smoothed level", "Raw": "raw weekly", "MA8": "8-week average", "MA13": "13-week average",
           "MA17": "17-week average", "Avg6": "6-month average gain", "Growth12": "YoY growth", "Z10": "10-year z-score",
           "Percentile": "10-year percentile", "Change1": "1-period change", "Growth3": "3-month annualized growth",
           "Growth6": "6-month annualized growth", "Momentum": "momentum", "Accel": "change in YoY growth", "Trend": "trend",
           "Change12": "12-month change", "Change13": "13-week change", "Spread": "short minus long average", "Slope": "regression slope",
           "Drawdown": "drawdown", "DrawdownAvg": "drawdown of the smoothed level", "Dist52": "distance from 52-week low", "Jump": "jump",
           "Breadth": "breadth"},
    "zh": {"State": "水平", "StateAvg": "平滑水平", "Raw": "原始周值", "MA8": "8 周平均", "MA13": "13 周平均", "MA17": "17 周平均",
           "Avg6": "6 个月平均新增", "Growth12": "同比增长", "Z10": "10 年 Z 分数", "Percentile": "10 年分位", "Change1": "单期变化",
           "Growth3": "3 个月年化增速", "Growth6": "6 个月年化增速", "Momentum": "动量", "Accel": "同比增速的变化", "Trend": "趋势",
           "Change12": "12 个月变化", "Change13": "13 周变化", "Spread": "短均值减长均值", "Slope": "回归斜率", "Drawdown": "回撤",
           "DrawdownAvg": "平滑水平的回撤", "Dist52": "距 52 周低点", "Jump": "跳变", "Breadth": "扩散"}}
LEVELS = {"en": ("well below average", "below average", "near average", "above average", "well above average", "not available"),
          "zh": ("明显低于均值", "低于均值", "接近均值", "高于均值", "明显高于均值", "无数据")}
UNUSED = [  # candidates considered but not used: (indicator, source, reason)
    ("Empire State manufacturing survey", "FRED GACDINA066MSFRBNY; Bloomberg EMPRGBCI Index (unverified)", "no ALFRED vintage archive, so actual release history cannot be reconstructed"),
    ("EIA weekly gasoline product supplied", "FRED WGFUPUS2", "no ALFRED vintage archive"),
    ("ISM manufacturing PMI", "Bloomberg NAPMPMI Index (unverified)", "not on FRED since 2016; needs Bloomberg with verified release dates"),
    ("Conference Board consumer confidence and leading index", "Bloomberg CONCCONF Index, LEI TOTL Index (unverified)", "not on FRED; needs Bloomberg"),
    ("NFIB small business optimism", "Bloomberg SBOITOTL Index (unverified)", "not on FRED; needs Bloomberg"),
    ("ADP private payrolls", "FRED ADPMNUSNERSA", "ALFRED archive starts in 2022: too short"),
    ("Atlanta Fed wage growth tracker", "FRED FRBATLWGT3MMAUMHWGO", "ALFRED archive starts in 2023: too short"),
    ("Average hourly earnings, all private employees", "FRED CES0500000003", "archive starts in 2011 and duplicates production-worker earnings (AHETPI)"),
    ("Initial claims, not seasonally adjusted", "FRED ICNSA", "duplicates the seasonally adjusted series"),
    ("Chicago Fed financial conditions index; St. Louis Fed financial stress index", "FRED NFCI, STLFSI4", "built partly from asset prices and volatility: market-derived, kept out of the macro factors"),
    ("Treasury yield curve (10y-2y), high-yield spreads, VIX, MOVE, S&P 500 momentum", "FRED T10Y2Y and others", "market-derived; they belong to the existing early-warning baseline"),
]


def localized(catalog, language):
    suffix = "" if language == "en" else "_" + language
    out = catalog.copy()
    for column in ("Name", "Unit", "Meaning", "Rationale"):
        local = column + suffix
        out["Show" + column] = (out[local] if local in out else out[column]).fillna(out[column]).replace("", np.nan).fillna(out[column])
    return out


def tables(res):
    """Language-independent tables for the report and the output files."""
    catalog, decisions, quality = res["catalog"], res["decisions"], res["quality"]
    picks = decisions[decisions.Selected != ""].pivot_table(index="Series", columns="Selected", values="Kind", aggfunc="first")
    default = decisions.groupby("Series").Reason.apply(lambda r: r.str.startswith("default").any())
    excluded = res["excluded"]
    families = {}
    for text in res["fit_table"].loc[res["fit_table"].Model == "PC", "Families"].dropna().tail(1):
        for group in [g for g in text.split("; ") if g]:
            members = group.split(" ~ ")
            families.update({m: members for m in members})
    ab = res["ablation"].set_index("Series")
    eq = res["equity_results"]["variables"].set_index("Series") if res["equity_results"] else pd.DataFrame()
    rows = []
    for r in catalog.itertuples(index=False):
        s = r.Series
        decision = ("excluded (Layer C): duplicates " + excluded[s] + " with the same release timing" if s in excluded
                    else "market data: assessed, not in the macro factors" if r.Block == "Market" else "included")
        rows.append({"Series": s, "Block": r.Block, "LayerA": quality.set_index("Series").at[s, "LayerA"],
                     "State": picks.at[s, "state"] if s in picks.index and "state" in picks else "",
                     "Dynamics": picks.at[s, "dynamics"] if s in picks.index and "dynamics" in picks else "",
                     "Stress": picks.at[s, "stress"] if s in picks.index and "stress" in picks and pd.notna(picks.at[s, "stress"]) else "",
                     "Default": bool(default.get(s, False)), "Family": " ~ ".join(families.get(s, [])),
                     "UniqueShare": ab.UniqueShare.get(s, np.nan), "LOO_R2_CFNAI": ab.LOO_R2_CFNAI.get(s, np.nan),
                     "Add_R2_GDP": ab.Add_R2_GDP.get(s, np.nan), "AloneInBlock": ab.SessionsAloneInBlock.get(s, np.nan),
                     "LeadOverBlockDays": ab.LeadOverBlockDays.get(s, np.nan),
                     "EquityQ": np.nanmin([eq[c].get(s, np.nan) for c in ("Down_Q", "Up_Q") if c in eq]) if len(eq) else np.nan,
                     "RecessionQ": eq["Recession_Q"].get(s, np.nan) if "Recession_Q" in eq else np.nan, "Decision": decision})
    scorecard = pd.DataFrame(rows)
    q = quality.set_index("Series")
    measured = catalog[["Series", "OfficialTitle", "Units", "SeasonalAdjustment", "FirstAvailable", "LastAvailable", "Vintages",
                        "MedianReleaseLagDays", "RevisedShare", "MedianStateRevision"]]
    base = res["catalog_all"] if res["audit"] is None else catalog.drop(columns=measured.columns[1:]).assign(Role="input")
    dictionary = base.merge(measured, on="Series", how="left")
    dictionary["MissingShare"] = dictionary.Series.map(q.MissingShare)
    dictionary["ReleasesPerYear"] = dictionary.Series.map(q.ReleasesPerYear)
    dictionary["LayerA"] = dictionary.Series.map(q.LayerA)
    dictionary["Decision"] = dictionary.Series.map(scorecard.set_index("Series").Decision).fillna(
        dictionary.get("Role", pd.Series("", index=dictionary.index)).map({"benchmark": "benchmark: validation only, not an input", "auxiliary": "auxiliary: denominator of a derived input"}))
    unused = pd.DataFrame(UNUSED, columns=["Name", "Bloomberg", "Decision"]).assign(Role="not used")
    dictionary = pd.concat([dictionary, unused], ignore_index=True)
    metrics = res["metrics"]
    family = metrics.groupby("Kind")[["AssocDev", "AssocHoldout", "Roughness", "Stability"]].median().join(metrics.groupby("Kind").size().rename("Features"))
    selected = decisions[decisions.Selected != ""]
    holdout = {"Selected": selected.AssocHoldout.mean(), "Original State + Momentum": decisions[decisions.Kind.isin(["State", "Momentum"])].AssocHoldout.mean(),
               "All candidates": decisions.AssocHoldout.mean()}
    universe = res["universe"].groupby("Indicators")[["R2_CFNAI", "R2_GDP", "R2_Unemp6", "RecessionAUC", "Stability", "Reconstruction"]].agg(["mean", "min", "max"])
    return {"scorecard": scorecard, "dictionary": dictionary, "family": family, "holdout": holdout, "universe": universe}


def context(res, tab, language):
    """Everything the template of one language needs, including its charts."""
    C.set_language(language)
    T = C.TEXT[language]
    catalog = localized(res["catalog"], language)
    names = dict(zip(catalog.Series, catalog.ShowName))
    blocks = {b: BLOCK_NAMES[language].get(b, b) for b in res["order"]}
    kinds = KIND_NAMES[language]
    factors, pcs, block_factors = res["factors"], res["pcs"], res["block_factors"]
    latest = res["loadings"][(res["loadings"].Model == "PC") & (res["loadings"].Quarter == res["loadings"].Quarter.max())]
    latest = latest.merge(res["definitions"][["Feature", "Series", "Block", "Kind"]], on="Feature")
    shares = latest.assign(Square=latest.Loading ** 2).pivot_table(index="Series", columns="Factor", values="Square", aggfunc="sum")
    shares = shares / shares.sum()
    block_shares = shares.groupby(catalog.set_index("Series").Block).sum()
    pc_rows = []
    for pc in [f"PC{k}" for k in range(1, max(MAX_K, res["chosen"]) + 1)]:
        part = latest[latest.Factor == pc].assign(Size=lambda d: d.Loading.abs()).nlargest(5, "Size")
        main = block_shares[pc].sort_values(ascending=False).head(3)
        pc_rows.append({"Factor": pc, "Main": (", " if language == "en" else "、").join(f"{blocks.get(b, b)} {v:.0%}" for b, v in main.items()),
                        "Largest": ("; " if language == "en" else "；").join(f"{names.get(r.Series, r.Series)} ({kinds.get(r.Kind, r.Kind)}) {r.Loading:+.2f}" for r in part.itertuples())})
    pc_table = pd.DataFrame(pc_rows).set_index("Factor").join(refit_stability(res["loadings"], "PC"))
    labels = {pc: f"{pc}: {pc_table.at[pc, 'Main']}" for pc in pc_table.index}
    for b in res["economic"]:
        labels[b] = (f"{blocks.get(b, b)} factor" if language == "en" else f"{blocks.get(b, b)}因子")
        labels[b + "_S"] = (f"{blocks.get(b, b)} state" if language == "en" else f"{blocks.get(b, b)}水平因子")
        labels[b + "_M"] = (f"{blocks.get(b, b)} momentum" if language == "en" else f"{blocks.get(b, b)}动量因子")
    current_date = factors[pcs + block_factors].dropna(how="all").index[-1]
    current = factors.loc[current_date, pcs + block_factors + res["split_factors"]].dropna()
    row = res["panel"].loc[[current_date]]
    drivers = {}
    for column in pcs + block_factors:
        model, k = ("PC", int(column[2:]) - 1) if column in pcs else (column, 0)
        origin = max(o for o, m in res["fits"] if m == model)
        drivers[column] = explain(res["fits"][(origin, model)], row, k).head(6)
    examples = [s for s in ("CPILFESL", "UNRATE", "ICSA") if s in set(catalog.Series)] if res["audit"] is None else list(catalog.Series[:3])
    trails = []
    for s in examples:
        trail = feature_trail(res["events"], catalog[catalog.Series == s].iloc[0], current_date)
        trail["jump"] = res["panel"].at[current_date, s + "__Jump"]
        trails.append(trail)
    month = factors.loc[factors.index.intersection(res["rows"]), pcs + block_factors]
    block_of = catalog.set_index("Series").Block.map(blocks)
    show_blocks = [b for b in block_factors if b in ("Activity", "Labor", "Inflation", "Housing")] or block_factors[:4]
    eq = res["equity_results"]
    short = {**labels, **{pc: pc for pc in pc_table.index}}  # compact titles for small panels
    charts = {
        "calendar": C.calendar(res["log"], res["final"], names, T),
        "staggered": C.staggered(factors[pcs[0]], res["attribution"][res["attribution"].Factor == pcs[0]], block_of, T),
        "waterfall": C.waterfall(factors[pcs[0]], res["attribution"][res["attribution"].Factor == pcs[0]], names, T),
        "waterfall_block": C.waterfall(factors[block_factors[0]], res["attribution"][res["attribution"].Factor == block_factors[0]], names, T) if block_factors else None,
        "claims": C.claims(res["claims"][2], res["usrec"], T) if res["claims"] is not None else None,
        "families": C.families(tab["family"].drop(index=[k for k in ("Breadth",) if k in tab["family"].index]), kinds, T),
        "heatmap": C.heatmap(res["level_corr"].loc[res["final"], res["final"]], names),
        "ablation": C.ablation(res["ablation"], names, T),
        "universe": C.universe(res["universe"], T),
        "methods": C.methods(res["methods"], T),
        "scree": C.scree(res["scree"].head(12), res["chosen"], T),
        "count": C.count_evidence(res["summary"], res["count_validation"], res["chosen"], T),
        "loadings": C.loadings(shares[pcs], names, T),
        "global": C.factors(factors, pcs, labels, res["usrec"], res["spx"], T["spx"]),
        "blocks": C.factors(factors, block_factors, labels, res["usrec"]) if block_factors else None,
        "split": C.factors(factors, [c for c in res["split_factors"] if c.split("_")[0] in show_blocks], labels, res["usrec"]) if res["split_factors"] else None,
        "leadlag": C.leadlag(month, res["targets"], show_blocks + pcs[:2], short, "CFNAI3", T) if "CFNAI3" in res["targets"] else None,
        "turning": C.turning(res["paths"], show_blocks + pcs[:2], short, T) if res["paths"] else None,
        "quintiles": C.quintile_returns(eq["quintiles"], pcs[:2] + show_blocks[:2], short, T) if eq else None,
        "calibration": C.calibration(eq["calibration"], T) if eq and eq["calibration"] is not None else None}
    validation, leads = res["validation"], res["leads"]

    def vcorr(factor, target):
        match = validation[(validation.Factor == factor) & (validation.Target == target)].Corr
        return match.iloc[0] if len(match) else np.nan

    def lead(factor, year):
        match = leads[(leads.Factor == factor) & (leads.Recession == year)].LeadMonths if len(leads) else []
        return match.iloc[0] if len(match) else np.nan

    def flips(factor, target):  # correlation with the benchmark clearly positive in one decade and negative in another
        match = validation[(validation.Factor == factor) & (validation.Target == target)]
        values = match[["Corr1990s", "Corr2000s", "Corr2010s", "Corr2020s"]].to_numpy().ravel() if len(match) else np.array([])
        return bool((values > .15).any() and (values < -.15).any())

    return dict(res, T=T, lang=language, vcorr=vcorr, lead=lead, flips=flips, catalog=catalog, names=names, blocks=blocks, kinds=kinds, labels=labels, pc_table=pc_table,
                block_shares=block_shares, current_date=current_date, current=current, drivers=drivers, trails=trails, charts=charts,
                levels=LEVELS[language], describe=lambda v: describe(v, LEVELS[language]), num=num, pct=pct, signed=signed, plabel=plabel,
                horizon=HORIZON, move=MOVE, dev_end=DEV_END, month_rows=month_end_rows(res["sessions"]), **tab)


def write(res, languages):
    """The reports and the output files."""
    tab = tables(res)
    environment = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=select_autoescape(["html"]))
    for language in languages:
        html = environment.get_template(f"report_{language}.html").render(**context(res, tab, language))
        (ROOT / f"research_report_{language}.html").write_text(html, encoding="utf-8")
    definitions = res["definitions"].merge(res["decisions"][["Feature", "Selected", "Reason"]], on="Feature", how="left")
    tab["dictionary"].to_csv(ROOT / "macro_data_dictionary.csv", index=False, encoding="utf-8-sig")
    definitions.to_csv(ROOT / "feature_dictionary.csv", index=False, encoding="utf-8-sig")
    res["decisions"].to_csv(ROOT / "feature_selection_results.csv", index=False, encoding="utf-8-sig")
    pd.concat([res["methods"].assign(Experiment="construction method"),
               res["frequency"].rename(columns={"Estimation": "Method"}).assign(Experiment="estimation frequency")],
              ignore_index=True).to_csv(ROOT / "factor_method_comparison.csv", index=False)
    with pd.ExcelWriter(ROOT / "factor_validation_results.xlsx") as writer:
        sheets = {"Indicator scorecard": tab["scorecard"], "Data quality (layer A)": res["quality"], "Redundant pairs (layer C)": res["pairs"],
                  "Ablation": res["ablation"], "Universe size": res["universe"], "Methods": res["methods"], "Estimation frequency": res["frequency"],
                  "Factor count scree": res["scree"], "Factor count rolling": res["rolling"], "Factor count validation": res["count_validation"].reset_index(),
                  "Component interpretability": res["interpret"], "Economic validation": res["validation"], "Benchmark exclusion": res["internal"],
                  "Turning points": res["leads"], "Quarterly fits": res["fit_table"], "Information flow": pd.DataFrame([res["flow"]]),
                  "Releases by frequency": res["by_frequency"].reset_index(), "Factor update frequency": res["per_factor"],
                  "Release sensitivity": res["sensitivity"]}
        if res["claims"] is not None:
            sheets.update({"Claims transformations": res["claims"][0], "Claims warning leads": res["claims"][1].reset_index()})
        if res["equity_results"]:
            e = res["equity_results"]
            sheets.update({"Equity factor statistics": e["stats"].reset_index(), "Equity regimes": e["regimes"], "Equity walk-forward": e["models"],
                           "Equity indicators placebo": e["variables"], "Equity features": e["features"]})
            if e["calibration"] is not None:
                sheets["Equity calibration"] = e["calibration"].reset_index()
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    kinds = [c for c in res["panel"].columns if not c.endswith(("__Period", "__AgeDays"))]
    res["panel"][kinds].dropna(how="all").astype("float32").to_parquet(ROOT / "macro_features_daily.parquet")
    res["factors"].dropna(how="all").to_parquet(ROOT / "macro_factors_daily.parquet")
    res["attribution"].to_parquet(ROOT / "factor_attribution_daily.parquet", index=False)
    return tab
