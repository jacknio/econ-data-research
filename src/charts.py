"""Charts for the report (matplotlib, embedded as PNG). Labels come from TEXT[language]."""
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .common import COLORS

CJK_FONTS = ("Microsoft YaHei", "SimHei", "PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK SC", "WenQuanYi Zen Hei")
TEXT = {
    "en": {"day": "Day of the month", "share_releases": "share of the indicator's releases", "factor": "Factor (s.d.)",
           "contribution": "Contribution by block on each session", "start": "Start", "end": "End", "other": "Other indicators",
           "revision": "Revisions", "staleness": "Staleness or missing data", "refit": "Quarterly refit",
           "claims_title": ("2006-2010", "2019-2021"), "claims_y": "Initial claims (thousands per week)",
           "claims_labels": {"Raw": "Weekly", "MA4": "4-week average", "MA13": "13-week average", "MA17": "17-week (about 4-month) average"},
           "dev": "Development sample (to 2012)", "holdout": "Holdout (2013 onward)", "assoc": "Median association with independent targets",
           "unique": "Share of the full factors lost without the indicator", "alone": "Share of its releases with no other new release in its block",
           "indicators": "Number of indicators (random subsets; dots = draws, line = mean)", "components": "Number of factors",
           "eigen": "Eigenvalue", "data": "Data", "random": "Joint-shift random data, 95th percentile", "cumulative": "Cumulative share of variance (right axis)",
           "oos": "Out-of-sample error left unexplained", "stability": "Factor-space stability between refits",
           "lag": "Lead of the factor (months; positive = factor leads)", "corr": "Correlation", "months": "Months from the start of the recession",
           "quintile": "Factor quintile (1 = lowest)", "mean_return": "Mean 21-session S&P 500 return", "predicted": "Predicted probability of a fall", "observed": "Observed frequency",
           "spx": "S&P 500 (log scale); shaded = NBER recessions", "share": "Share of the factor's squared loadings",
           "metrics": {"R2_CFNAI": "R2 CFNAI", "R2_GDP": "R2 GDP growth", "R2_Unemp6": "R2 unemployment change (6m ahead)", "R2_Core": "R2 core PCE inflation", "RecessionAUC": "Recession AUC (6m ahead)"}},
    "zh": {"day": "每月几号", "share_releases": "占该指标公布次数的比例", "factor": "因子（标准差）",
           "contribution": "每个交易日各板块的贡献", "start": "起点", "end": "终点", "other": "其他指标",
           "revision": "修订", "staleness": "过期或缺失", "refit": "季度重估",
           "claims_title": ("2006-2010 年", "2019-2021 年"), "claims_y": "初请人数（千人/周）",
           "claims_labels": {"Raw": "周度原始值", "MA4": "4 周平均", "MA13": "13 周平均", "MA17": "17 周（约 4 个月）平均"},
           "dev": "开发样本（至 2012 年）", "holdout": "检验样本（2013 年起）", "assoc": "与独立目标关联度的中位数",
           "unique": "去掉该指标后无法复现的因子比例", "alone": "公布当天板块内没有其他新公布的比例",
           "indicators": "指标个数（随机子集；点 = 每次抽样，线 = 平均）", "components": "因子个数",
           "eigen": "特征值", "data": "实际数据", "random": "整体平移后的随机数据第 95 百分位", "cumulative": "累计解释方差（右轴）",
           "oos": "样本外未解释的误差", "stability": "重估之间因子空间的稳定性",
           "lag": "因子领先的月数（正 = 因子领先）", "corr": "相关系数", "months": "相对衰退开始的月数",
           "quintile": "因子五分位（1 = 最低）", "mean_return": "标普 500 未来 21 个交易日平均收益", "predicted": "预测的下跌概率", "observed": "实际频率",
           "spx": "标普 500（对数坐标）；阴影 = NBER 衰退", "share": "占该因子载荷平方和的比例",
           "metrics": {"R2_CFNAI": "R2 CFNAI", "R2_GDP": "R2 GDP 增长", "R2_Unemp6": "R2 未来 6 个月失业率变化", "R2_Core": "R2 核心 PCE 通胀", "RecessionAUC": "衰退 AUC（未来 6 个月）"}},
}


def set_language(language):
    if language == "zh":
        available = {f.name for f in font_manager.fontManager.ttflist}
        plt.rcParams["font.sans-serif"] = [f for f in CJK_FONTS if f in available] + ["DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def png(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b8c2c6")
    ax.tick_params(colors="#4d5b61", labelsize=8)
    if grid:
        ax.grid(axis=grid, color="#e6ebec", linewidth=.8)
    ax.set_axisbelow(True)


def shade(ax, usrec, start, end=None):
    if usrec is None:
        return
    flag = usrec.loc[start:end]
    for _, block in flag[flag == 1].groupby((flag != 1).cumsum()):
        ax.axvspan(block.index[0], block.index[-1] + pd.offsets.MonthEnd(0), color="#e6ebec", zorder=0)


def calendar(log, series, names, T, years=5):
    """Share of each indicator's new releases by day of the month over the last years."""
    recent = log[log.New & log.Series.isin(series) & (log.Date >= log.Date.max() - pd.DateOffset(years=years))]
    table = pd.crosstab(recent.Series, recent.Date.dt.day, normalize="index").reindex(columns=range(1, 32), fill_value=0)
    table = table.loc[table.mul(np.arange(1, 32)).sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, .18 * len(table) + 1.2))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=max(.3, table.to_numpy().max()))
    ax.set_yticks(range(len(table)), [names.get(s, s) for s in table.index], fontsize=6.5)
    ax.set_xticks(range(0, 31, 2), range(1, 32, 2), fontsize=7)
    ax.set_xlabel(T["day"], fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(image, ax=ax, shrink=.5, label=T["share_releases"]).ax.tick_params(labelsize=7)
    return png(fig)


def staggered(factor, attribution, block_of, T, days=63):
    """A daily factor over the last sessions and the contribution of each block's releases on every session."""
    end = factor.dropna().index[-1]
    window = factor.loc[:end].dropna().iloc[-days:]
    rows = attribution[(attribution.Date >= window.index[0]) & attribution.Type.isin(["release", "revision"])]
    table = rows.assign(Block=rows.Series.map(block_of)).pivot_table(index="Date", columns="Block", values="Contribution", aggfunc="sum").reindex(window.index).fillna(0)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    top.plot(window.index, window, color=COLORS[0], linewidth=1.6)
    top.set_ylabel(T["factor"], fontsize=8)
    style(top)
    positive, negative = np.zeros(len(table)), np.zeros(len(table))
    for i, block in enumerate(table.columns):
        v = table[block].to_numpy()
        bottom.bar(table.index, np.where(v > 0, v, 0), bottom=positive, color=COLORS[i % len(COLORS)], width=.8, label=block)
        bottom.bar(table.index, np.where(v < 0, v, 0), bottom=negative, color=COLORS[i % len(COLORS)], width=.8)
        positive += np.where(v > 0, v, 0)
        negative += np.where(v < 0, v, 0)
    bottom.axhline(0, color="#4d5b61", linewidth=.6)
    bottom.set_ylabel(T["contribution"], fontsize=8)
    bottom.legend(frameon=False, fontsize=7, ncol=4, loc="lower left", bbox_to_anchor=(0, 1))
    style(bottom)
    fig.tight_layout()
    return png(fig)


def waterfall(factor, attribution, names, T, days=21, top=10):
    """Change of a factor over the last sessions, split into indicators' releases, revisions, staleness and refits."""
    end = factor.dropna().index[-1]
    window = factor.loc[:end].dropna().iloc[-days - 1:]
    rows = attribution[(attribution.Date > window.index[0]) & (attribution.Date <= end)]
    label = {"revision": T["revision"], "staleness": T["staleness"], "refit": T["refit"], "other": T["other"]}
    keys = rows.apply(lambda r: names.get(r.Series, r.Series) if r.Type == "release" else label.get(r.Type, r.Type), axis=1)
    sums = rows.Contribution.groupby(keys).sum()
    sums = sums.reindex(sums.abs().sort_values(ascending=False).index)
    if len(sums) > top:
        sums = pd.concat([sums.iloc[:top], pd.Series({T["other"]: sums.iloc[top:].sum()})])
    values = [window.iloc[0], *sums.to_numpy(), window.iloc[-1]]
    labels = [f"{T['start']} {window.index[0]:%m-%d}", *sums.index, f"{T['end']} {end:%m-%d}"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    level = values[0]
    ax.bar(0, values[0], color="#8a9a9f")
    for i, v in enumerate(values[1:-1], start=1):
        ax.bar(i, v, bottom=level, color=COLORS[2] if v >= 0 else COLORS[7])
        level += v
    ax.bar(len(values) - 1, values[-1], color="#203c46")
    ax.axhline(0, color="#4d5b61", linewidth=.6)
    ax.set_xticks(range(len(values)), labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel(T["factor"], fontsize=8)
    style(ax)
    return png(fig)


def claims(transforms, usrec, T):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
    for ax, (start, end), title in zip(axes, (("2006-01-01", "2010-12-31"), ("2019-07-01", "2021-12-31")), T["claims_title"]):
        shade(ax, usrec, start, end)
        for (name, color) in (("Raw", "#b8c2c6"), ("MA4", COLORS[0]), ("MA13", COLORS[2]), ("MA17", COLORS[1])):
            s = transforms[name].loc[start:end] / 1000
            ax.plot(s.index, s, color=color, linewidth=1 if name == "Raw" else 1.6, label=T["claims_labels"][name])
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_locator(matplotlib.dates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
        style(ax)
    axes[0].set_ylabel(T["claims_y"], fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return png(fig)


def families(table, kinds, T):
    """Median development and holdout association by feature kind."""
    t = table.sort_values("AssocDev")
    fig, ax = plt.subplots(figsize=(8, .28 * len(t) + 1))
    y = np.arange(len(t))
    ax.barh(y - .2, t.AssocDev, height=.38, color=COLORS[0], label=T["dev"])
    ax.barh(y + .2, t.AssocHoldout, height=.38, color=COLORS[1], label=T["holdout"])
    ax.set_yticks(y, [kinds.get(k, k) for k in t.index], fontsize=8)
    ax.set_xlabel(T["assoc"], fontsize=8)
    style(ax, "x")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return png(fig)


def heatmap(corr, labels):
    distance = (1 - corr.abs()).fillna(1).to_numpy(copy=True)
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), "average"))
    c, n = corr.iloc[order, order], len(corr)
    fig, ax = plt.subplots(figsize=(min(.17 * n + 2.6, 13), min(.17 * n + 1.8, 12)))
    image = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), [labels.get(s, s) for s in c.columns], rotation=90, fontsize=5.5)
    ax.set_yticks(range(n), [labels.get(s, s) for s in c.index], fontsize=5.5)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(image, ax=ax, shrink=.5).ax.tick_params(labelsize=7)
    return png(fig)


def ablation(table, names, T, top=15):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, .3 * top + 1.2))
    for ax, column, title in ((left, "UniqueShare", T["unique"]), (right, "SessionsAloneInBlock", T["alone"])):
        t = table.dropna(subset=[column]).nlargest(top, column).iloc[::-1]
        ax.barh(range(len(t)), t[column], color=COLORS[0] if column == "UniqueShare" else COLORS[2])
        ax.set_yticks(range(len(t)), [names.get(s, s) for s in t.Series], fontsize=7)
        ax.set_title(title, fontsize=8, loc="left")
        style(ax, "x")
    fig.tight_layout()
    return png(fig)


def universe(table, T, metrics=("R2_GDP", "R2_CFNAI", "RecessionAUC")):
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 3))
    for ax, metric, color in zip(axes, metrics, COLORS):
        ax.scatter(table.Indicators, table[metric], s=12, color=color, alpha=.5)
        mean = table.groupby("Indicators")[metric].mean()
        ax.plot(mean.index, mean, color=color, linewidth=2)
        ax.set_title(T["metrics"][metric], fontsize=8, loc="left")
        style(ax)
    axes[1].set_xlabel(T["indicators"], fontsize=8)
    fig.tight_layout()
    return png(fig)


def methods(table, T, metrics=("R2_CFNAI", "R2_GDP", "R2_Core", "RecessionAUC")):
    t = table.set_index("Method")
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, .32 * len(t) + 1.2), sharey=True)
    y = np.arange(len(t))
    for ax, metric, color in zip(axes, metrics, COLORS):
        values = t[metric] - (.5 if metric == "RecessionAUC" else 0)
        ax.barh(y, values, color=color)
        ax.axvline(0, color="#4d5b61", linewidth=.6)
        ax.set_title(T["metrics"][metric] + (" - 0.5" if metric == "RecessionAUC" else ""), fontsize=8, loc="left")
        style(ax, "x")
    axes[0].set_yticks(y, t.index, fontsize=7)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return png(fig)


def scree(table, chosen, T):
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.plot(table.K, table.Eigenvalue, marker="o", color=COLORS[0], linewidth=2, label=T["data"])
    ax.plot(table.K, table.Random95, linestyle="--", color=COLORS[1], linewidth=2, label=T["random"])
    ax.axvline(chosen, color="#b8c2c6", linewidth=1)
    ax.set_xlabel(T["components"], fontsize=8)
    ax.set_ylabel(T["eigen"], fontsize=8)
    right = ax.twinx()
    right.plot(table.K, table.Cumulative, color=COLORS[2], linewidth=1.2, label=T["cumulative"])
    right.set_ylim(0, 1)
    right.tick_params(labelsize=8, colors="#4d5b61")
    style(ax)
    lines = ax.get_legend_handles_labels()
    extra = right.get_legend_handles_labels()
    ax.legend(lines[0] + extra[0], lines[1] + extra[1], frameon=False, fontsize=7, loc="center right")
    return png(fig)


def count_evidence(summary, validation, chosen, T):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    axes[0].plot(summary.index, summary.RelativeMSE, marker="o", color=COLORS[0])
    axes[0].set_title(T["oos"], fontsize=8, loc="left")
    axes[1].plot(summary.index[1:], summary.Overlap.iloc[1:], marker="o", color=COLORS[2])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(T["stability"], fontsize=8, loc="left")
    for metric, color in (("R2_GDP", COLORS[0]), ("R2_CFNAI", COLORS[1]), ("R2_Unemp6", COLORS[3]), ("RecessionAUC", COLORS[6])):
        axes[2].plot(validation.index, validation[metric], marker="o", color=color, label=T["metrics"][metric], linewidth=1.4)
    axes[2].axhline(0, color="#4d5b61", linewidth=.6)
    axes[2].legend(frameon=False, fontsize=6.5)
    for ax in axes:
        ax.axvline(chosen, color="#b8c2c6", linewidth=1)
        ax.set_xlabel(T["components"], fontsize=8)
        style(ax)
    fig.tight_layout()
    return png(fig)


def loadings(shares, labels, T):
    s = shares.assign(_k=shares.to_numpy().argmax(axis=1), _v=shares.max(axis=1)).sort_values(["_k", "_v"], ascending=[True, False]).drop(columns=["_k", "_v"])
    fig, ax = plt.subplots(figsize=(1.1 * s.shape[1] + 3.4, .17 * len(s) + 1.2))
    ax.imshow(s.to_numpy(), cmap="Blues", vmin=0, vmax=s.to_numpy().max(), aspect="auto")
    for (i, j), v in np.ndenumerate(s.to_numpy()):
        if v >= .03:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=5.5, color="white" if v > .6 * s.to_numpy().max() else "#203c46")
    ax.set_xticks(range(s.shape[1]), s.columns, fontsize=8)
    ax.set_yticks(range(len(s)), [labels.get(x, x) for x in s.index], fontsize=6)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(T["share"], fontsize=8, loc="left")
    return png(fig)


def factors(frame, columns, labels, usrec, spx=None, spx_title=""):
    weekly = frame[columns].dropna(how="all").resample("W-FRI").last()
    fig, axes = plt.subplots(len(columns) + (spx is not None), 1, figsize=(10, 1.45 * (len(columns) + 1)), sharex=True, squeeze=False)
    axes = axes.ravel()
    for ax, column, color in zip(axes, columns, COLORS * 3):
        shade(ax, usrec, weekly.index[0])
        ax.plot(weekly.index, weekly[column], color=color, linewidth=1.1)
        ax.axhline(0, color="#b8c2c6", linewidth=.8)
        ax.set_title(labels.get(column, column), fontsize=8.5, loc="left")
        style(ax)
    if spx is not None:
        ax = axes[-1]
        shade(ax, usrec, weekly.index[0])
        ax.plot(spx.loc[weekly.index[0]:].index, spx.loc[weekly.index[0]:], color="#203c46", linewidth=1)
        ax.set_yscale("log")
        ax.set_title(spx_title, fontsize=8.5, loc="left")
        style(ax)
    return png(fig)


def leadlag(month, targets, columns, labels, target, T):
    fig, ax = plt.subplots(figsize=(7, 3))
    lags = range(-12, 13)
    for column, color in zip(columns, COLORS * 2):
        ax.plot(lags, [month[column].corr(targets[target].shift(-lag)) for lag in lags], color=color, linewidth=1.5, label=labels.get(column, column))
    ax.axvline(0, color="#b8c2c6", linewidth=1)
    ax.axhline(0, color="#4d5b61", linewidth=.6)
    ax.set_xlabel(T["lag"], fontsize=8)
    ax.set_ylabel(T["corr"], fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    style(ax)
    return png(fig)


def turning(paths, columns, labels, T):
    rows = (len(columns) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(10.5, 2.2 * rows), squeeze=False)
    years = sorted({y for c in columns for y in paths[c].columns})
    colors = dict(zip(years, COLORS))
    for ax, column in zip(axes.ravel(), columns):
        for year in paths[column].columns:
            ax.plot(paths[column].index, paths[column][year], color=colors[year], linewidth=1.3, label=year)
        ax.axvline(0, color="#b8c2c6", linewidth=.8)
        ax.axhline(0, color="#4d5b61", linewidth=.5)
        ax.set_title(labels.get(column, column), fontsize=8, loc="left")
        style(ax)
    for ax in axes.ravel()[len(columns):]:
        ax.axis("off")
    axes.ravel()[0].legend(frameon=False, fontsize=7)
    fig.supxlabel(T["months"], fontsize=8)
    fig.tight_layout()
    return png(fig)


def quintile_returns(quintiles, columns, labels, T):
    fig, ax = plt.subplots(figsize=(9, 3))
    width = .8 / len(columns)
    for i, (column, color) in enumerate(zip(columns, COLORS * 2)):
        q = quintiles[column]
        ax.bar(np.arange(1, 6) + (i - (len(columns) - 1) / 2) * width, q.MeanReturn * 100, width=width * .95, color=color, label=labels.get(column, column))
    ax.axhline(0, color="#4d5b61", linewidth=.6)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel(T["quintile"], fontsize=8)
    ax.set_ylabel(T["mean_return"] + " (%)", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, ncol=3)
    style(ax)
    return png(fig)


def calibration(table, T):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    top = max(table.Predicted.max(), table.Observed.max()) * 1.1
    ax.plot([0, top], [0, top], color="#b8c2c6", linewidth=1)
    ax.plot(table.Predicted, table.Observed, marker="o", color=COLORS[7], linewidth=1.5)
    ax.set_xlabel(T["predicted"], fontsize=8)
    ax.set_ylabel(T["observed"], fontsize=8)
    style(ax, "both")
    return png(fig)
