"""Training-only preprocessing and selection, attribution reconciliation, refit stability, placebo arithmetic."""
import numpy as np
import pandas as pd

from src.common import month_end_rows
from src.factors import FactorFit, attribution, rolling_factors
from src.features import feature_panel
from src.selection import candidate_metrics, select_features
from src.validation import joint_placebo
from src.common import fast_auc


def build(panel_inputs):
    events, catalog, sessions = panel_inputs
    panel, definitions, _, log = feature_panel(events, catalog, sessions, [])
    features = list(definitions.Feature[definitions.Kind.isin(["State", "Momentum", "Trend"])])
    return panel, definitions, log, sessions, features


def test_fit_uses_training_rows_only(panel_inputs):
    panel, definitions, _, sessions, features = build(panel_inputs)
    rows = month_end_rows(sessions)
    train = panel.loc[rows[(rows >= "2000-01-01") & (rows < "2010-01-01")], features]
    fit = FactorFit(train, definitions, 2, True)
    later = panel.copy()
    later.loc[later.index >= "2010-01-01", features] *= 10
    refit = FactorFit(later.loc[train.index, features], definitions, 2, True)
    np.testing.assert_allclose(fit.pca.components_, refit.pca.components_)
    np.testing.assert_allclose(fit.median.to_numpy(), refit.median.to_numpy())


def test_rolling_fits_ignore_the_future(panel_inputs):
    panel, definitions, _, sessions, features = build(panel_inputs)
    models = {"PC": (features, 2, True)}
    a, _, _, fits_a = rolling_factors(panel, definitions, sessions, models)
    changed = panel.copy()
    changed.loc[changed.index >= "2009-01-01", features] *= -3
    b, _, _, fits_b = rolling_factors(changed, definitions, sessions, models)
    rows = sessions[sessions < "2009-01-01"]
    pd.testing.assert_frame_equal(a.loc[rows], b.loc[rows], check_freq=False)
    for (origin, model), fit in fits_a.items():
        assert fit.train_index.max() < origin


def test_selection_uses_development_sample_only(panel_inputs):
    panel, definitions, _, sessions, _ = build(panel_inputs)
    rows = month_end_rows(sessions)
    rng = np.random.default_rng(0)
    targets = pd.DataFrame({"CFNAI3": rng.normal(size=len(rows)), "REC6": (rng.random(len(rows)) < .15) * 1.}, index=rows)
    decisions, selected = select_features(candidate_metrics(panel, definitions, targets, rows), panel, rows)
    changed = panel.copy()
    changed.loc[changed.index > "2012-12-31"] = rng.normal(size=changed.loc[changed.index > "2012-12-31"].shape)
    targets2 = targets.copy()
    targets2.loc[targets2.index > "2012-12-31"] = 0.
    decisions2, selected2 = select_features(candidate_metrics(changed, definitions, targets2, rows), changed, rows)
    assert selected == selected2
    assert (decisions.Score.fillna(-1) == decisions2.Score.fillna(-1)).all()


def test_attribution_reconciles_with_factor_changes(panel_inputs):
    panel, definitions, log, sessions, features = build(panel_inputs)
    factors, _, _, fits = rolling_factors(panel, definitions, sessions, {"PC": (features, 2, True)})
    rows = attribution(panel, fits, "PC", 0, "PC1", factors, log)
    total = rows.groupby("Date").Contribution.sum()
    change = factors.PC1.diff().reindex(total.index)
    assert np.abs(total - change).max() < 1e-9
    assert {"release", "refit"} <= set(rows.Type)


def test_signs_continue_across_refits(panel_inputs):
    panel, definitions, _, sessions, features = build(panel_inputs)
    _, loadings, _, _ = rolling_factors(panel, definitions, sessions, {"PC": (features, 2, True)})
    table = loadings[loadings.Factor == "PC1"].pivot(index="Feature", columns="Quarter", values="Loading")
    quarters = list(table.columns)
    for a, b in zip(quarters[:-1], quarters[1:]):
        shared = table[[a, b]].dropna()
        assert (shared[a] * shared[b]).sum() > 0  # no sign flip between consecutive refits


def test_joint_placebo_matches_direct_auc():
    rng = np.random.default_rng(1)
    n = 600
    y = pd.Series((rng.random(n) < .2) * 1.)
    x = pd.DataFrame({"a": rng.normal(size=n) + y, "b": rng.normal(size=n)})
    x.loc[:99, "a"] = np.nan  # features with different coverage stay aligned
    observed, p, shifts = joint_placebo(x, y, min_shift=50)
    direct = max(abs(fast_auc(y[x[c].notna()], x[c].dropna()) - .5) for c in x)
    assert np.isclose(observed, direct) and p < .05 and shifts > 100
