"""Factor models: training-only preprocessing and weighted PCA, rolling refits on point-in-time snapshots, factor
counts, stability and the daily attribution of factor changes."""
import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA

from .common import DUPLICATE, MARKET, MIN_MONTHS, PCA_KINDS, TRAIN_MONTHS, month_end_rows


class FactorFit:
    """Training-only screening (80% coverage, non-constant), median fill, 1st/99th percentile clipping,
    standardization and weighted PCA. Each indicator gets equal total weight. Near-duplicate indicators (State
    correlation above .95 and Trend correlation above .8 in this window) form a family that shares one indicator's
    weight, so a duplicated signal does not count twice while each member's own release timing is kept. In the
    global model each block also gets equal total weight (counting families)."""
    def __init__(self, train, definitions, n_components, global_model=False, previous=None):
        keep = (train.notna().mean() >= .8) & (train.std() > 1e-10)
        self.columns = list(train.columns[keep])
        self.definitions = definitions.set_index("Feature").loc[self.columns]
        if self.definitions.Series.nunique() < 3 or len(self.columns) < n_components:
            raise ValueError("fewer than three usable indicators")
        x = train[self.columns]
        self.train_index, self.global_model = train.index, global_model
        self.median, self.low, self.high = x.median(), x.quantile(.01), x.quantile(.99)
        self._bounds = (self.median.to_numpy(), self.low.to_numpy(), self.high.to_numpy())
        clipped = pd.DataFrame(self._prepare(x), index=x.index, columns=self.columns)
        self.mean, self.std = clipped.mean(), clipped.std(ddof=0)
        if (self.std <= 1e-10).any():
            raise ValueError("a feature is constant after clipping")
        self.family = self._families(clipped)
        series = self.definitions.Series
        per_series = series.groupby(series).transform("size").astype(float)
        family = series.map(self.family)
        per_family = family.map(pd.Series(self.family).value_counts()).astype(float)
        self.weight = 1 / np.sqrt(per_series) / np.sqrt(per_family)
        if global_model:
            families = pd.DataFrame({"Block": self.definitions.Block, "Family": family}).drop_duplicates()
            self.weight /= np.sqrt(self.definitions.Block.map(families.groupby("Block").size()).astype(float))
        self.train_matrix = self.matrix(train)
        self.pca = PCA(n_components=n_components, svd_solver="full").fit(self.train_matrix)
        if global_model and previous is not None:  # sign: continue the previous fit (loadings by feature)
            shared = previous.index.intersection(self.columns)
            sign = np.where(self.loading_frame().loc[shared].mul(previous.loc[shared]).sum().to_numpy() < 0, -1., 1.)
        elif global_model:  # first fit: largest absolute loading positive
            sign = np.sign(self.pca.components_[np.arange(n_components), np.abs(self.pca.components_).argmax(axis=1)])
        else:  # aligned with the equal-weight average of direction-signed inputs
            scores = self.pca.transform(self.train_matrix)
            anchor = self.anchor(train)
            sign = np.array([1. if np.corrcoef(scores[:, k], anchor)[0, 1] >= 0 else -1. for k in range(n_components)])
        self.pca.components_ *= sign[:, None]
        self.score_std = self.pca.transform(self.train_matrix).std(axis=0)
        if (self.score_std <= 1e-10).any():
            raise ValueError("too little independent variation for the requested components")

    def _families(self, clipped):
        """Series -> representative of its near-duplicate family (its first member in catalog order); singletons
        map to themselves."""
        series, kinds = self.definitions.Series, self.definitions.Kind
        def by_series(kind):
            cols = [c for c in self.columns if kinds[c] == kind]
            return clipped[cols].set_axis([series[c] for c in cols], axis=1)
        level, change = by_series("State").corr(), by_series("Trend").corr()
        names = list(dict.fromkeys(series))
        parent = {s: s for s in names}
        def root(s):
            while parent[s] != s:
                s = parent[s]
            return s
        for i, a in enumerate(level.columns):
            for b in level.columns[i + 1:]:
                if a in change and b in change and abs(level.at[a, b]) > DUPLICATE[0] and change.at[a, b] * np.sign(level.at[a, b]) > DUPLICATE[1]:
                    parent[root(b)] = root(a)
        return {s: root(s) for s in names}

    def loading_frame(self):
        return pd.DataFrame(self.pca.components_.T, index=self.columns)

    def _prepare(self, frame):
        """Training median for missing values, then the training 1st/99th percentiles as bounds (numpy, fast)."""
        median, low, high = self._bounds
        x = frame[self.columns].to_numpy(float)
        return np.clip(np.where(np.isnan(x), median, x), low, high)

    def matrix(self, frame):
        return (self._prepare(frame) - self.mean.to_numpy()) / self.std.to_numpy() * self.weight.to_numpy()

    def anchor(self, frame):
        signed = (self._prepare(frame) - self.mean.to_numpy()) / self.std.to_numpy() * self.definitions.Direction.to_numpy(float)
        return pd.DataFrame(signed.T, index=self.definitions.Series).groupby(level=0).mean().mean(axis=0).to_numpy(float)

    def score(self, frame):
        scores = self.pca.transform(self.matrix(frame)) / self.score_std
        scores[frame[self.columns].notna().mean(axis=1).to_numpy() < .75] = np.nan
        return scores

    def families(self):
        """Families with more than one member, as {representative: [members]}."""
        groups = pd.Series(self.family).groupby(pd.Series(self.family)).groups
        return {k: list(v) for k, v in groups.items() if len(v) > 1}


def usable(train, min_rows):
    """Training rows that cover 75%+ of the columns with 80%+ coverage in the window, or None if too few."""
    columns = train.columns[train.notna().mean() >= .8]
    rows = train[columns].notna().mean(axis=1) >= .75 if len(columns) else pd.Series(False, index=train.index)
    return train[rows] if rows.sum() >= min_rows else None


def snapshot_rows(sessions, snapshot, release_days=None):
    """Training rows: month-end (M), week-end (W), every session (D) or sessions with a new release (R)."""
    if snapshot == "M":
        return month_end_rows(sessions)
    if snapshot == "W":
        series = sessions.to_series(index=sessions)
        return pd.DatetimeIndex(series.groupby(sessions.to_period("W-FRI")).max().iloc[:-1])
    if snapshot == "R":
        return sessions.intersection(release_days)
    return sessions


def rolling_factors(panel, definitions, sessions, models, refit="Q", snapshot="M", score_rows=None, release_days=None, first=None):
    """Refit every model at the start of each quarter (Q) or year (A) on the snapshots of the previous ten years
    strictly before it (at least five years' worth), and score the rows of that period with that fit. models =
    {name: (features, n_components, global_model)}. Returns factor scores, loadings, a fit table and the fitted
    objects {(origin, model): fit}."""
    score_rows = sessions if score_rows is None else score_rows
    rows = snapshot_rows(sessions, snapshot, release_days)
    per_month = len(rows) / max(1, len(month_end_rows(sessions)))
    X = panel.reindex(columns=sorted(set().union(*[set(m[0]) for m in models.values()]))).astype(float)
    factors, loadings, table, fits, previous = pd.DataFrame(index=score_rows), [], [], {}, {}
    periods = score_rows.to_series(index=score_rows).groupby(score_rows.to_period("Q" if refit == "Q" else "Y"))
    for _, period in periods:
        origin = period.iloc[0]
        if first is not None and origin < first:
            continue
        window_rows = rows[(rows < origin) & (rows >= origin - pd.DateOffset(months=TRAIN_MONTHS))]
        window = X.loc[window_rows]
        test = X.loc[period.index]
        for name, (features, n_components, global_model) in models.items():
            train = usable(window[features], int(MIN_MONTHS * per_month))
            if train is None:
                continue
            try:
                fit = FactorFit(train, definitions, n_components, global_model, previous.get(name) if global_model else None)
            except ValueError as exc:
                table.append({"Quarter": origin, "Model": name, "Status": str(exc)})
                continue
            if global_model:
                previous[name] = fit.loading_frame()
            fits[(origin, name)] = fit
            scores = fit.score(test)
            columns = [f"{name}{k + 1}" for k in range(n_components)] if global_model else ([name] if n_components == 1 else [f"{name}{k + 1}" for k in range(n_components)])
            for k, column in enumerate(columns):
                factors.loc[test.index, column] = scores[:, k]
                loadings += [{"Quarter": origin, "Model": name, "Factor": column, "Feature": f, "Loading": w}
                             for f, w in zip(fit.columns, fit.pca.components_[k])]
            table.append({"Quarter": origin, "Model": name, "Status": "fitted", "TrainStart": train.index[0], "TrainEnd": train.index[-1],
                          "Rows": len(train), "Features": len(fit.columns), "Indicators": fit.definitions.Series.nunique(),
                          "Explained": fit.pca.explained_variance_ratio_.sum(),
                          "Families": "; ".join(" ~ ".join(v) for v in fit.families().values())})
    factors.index.name = "Date"
    return factors, pd.DataFrame(loadings), pd.DataFrame(table), fits


def refit_stability(loadings, model="Global"):
    """Per global factor, across consecutive fits: median |cosine| between old and new loadings (1 = same direction)
    and the share of refits in which another old factor matches it better (order change)."""
    table = loadings[loadings.Model == model].pivot_table(index=["Quarter", "Feature"], columns="Factor", values="Loading")
    quarters, rows = sorted(set(table.index.get_level_values(0))), []
    for a, b in zip(quarters[:-1], quarters[1:]):
        old, new = table.loc[a].dropna(how="all"), table.loc[b].dropna(how="all")
        shared = old.index.intersection(new.index)
        old, new = old.loc[shared].fillna(0), new.loc[shared].fillna(0)
        cos = (old / np.linalg.norm(old, axis=0)).T @ (new / np.linalg.norm(new, axis=0))
        rows += [{"Factor": f, "Cos": abs(cos.at[f, f]), "Reordered": cos[f].abs().idxmax() != f} for f in cos.columns]
    return pd.DataFrame(rows).groupby("Factor").agg(RefitSimilarity=("Cos", "median"), OrderChanges=("Reordered", "mean"))


def explain(fit, row, k=0):
    """Each feature's contribution to factor k on one day (a one-row frame): raw value, standardized value, weight,
    loading and contribution, largest first. The contributions add up to the factor's value."""
    matrix = fit.matrix(row)[0]
    contribution = (matrix - fit.pca.mean_) * fit.pca.components_[k] / fit.score_std[k]
    weight = fit.weight.to_numpy(float)
    table = pd.DataFrame({"Value": row[fit.columns].iloc[0].to_numpy(float), "Z": matrix / weight, "Weight": weight,
                          "Loading": fit.pca.components_[k], "Contribution": contribution}, index=fit.columns)
    return table.reindex(table.Contribution.abs().sort_values(ascending=False).index)


def attribution(panel, fits, model, k, column, factors, log):
    """Daily change of one factor split into its sources: new releases, revisions, staleness or missing data (a
    feature that disappears or returns without new data), and refits (a new quarter's fit applied to the previous
    day). Contributions are exact: per day they add up to the change of the reported factor. Returns rows Date,
    Factor, Series, Type, Contribution (non-zero only)."""
    origins = sorted(o for o, m in fits if m == model)
    sessions = panel.index
    events = log.assign(Type=np.where(log.New | log.Initial, "release", np.where(log.Revision, "revision", "other")))
    event_type = events.drop_duplicates(["Date", "Series"]).set_index(["Date", "Series"]).Type
    rows, previous_fit = [], None
    for i, origin in enumerate(origins):
        fit = fits[(origin, model)]
        end = origins[i + 1] if i + 1 < len(origins) else sessions[-1] + pd.Timedelta(days=1)
        days = sessions[(sessions >= origin) & (sessions < end)]
        start = sessions.searchsorted(days[0])
        if start == 0:
            continue
        block = panel.iloc[start - 1:start + len(days)]
        matrix = fit.matrix(block)
        weight = fit.pca.components_[k] / fit.score_std[k]
        change = np.diff(matrix, axis=0) * weight
        present = block[fit.columns].notna().to_numpy()
        flipped = present[1:] != present[:-1]
        series = fit.definitions.Series.to_numpy()
        frame = pd.DataFrame(change, index=days, columns=fit.columns)
        long = frame.stack()
        long = long[long.abs() > 1e-12].rename("Contribution").reset_index()
        long.columns = ["Date", "Feature", "Contribution"]
        position = {c: j for j, c in enumerate(fit.columns)}
        long["Series"] = series[[position[f] for f in long.Feature]]
        kind = event_type.reindex(pd.MultiIndex.from_arrays([long.Date, long.Series])).to_numpy()
        flip = flipped[days.get_indexer(long.Date), [position[f] for f in long.Feature]]
        long["Type"] = np.where(pd.isna(kind), np.where(flip, "staleness", "other"), kind)
        rows.append(long.groupby(["Date", "Series", "Type"], as_index=False).Contribution.sum())
        if previous_fit is not None:  # refit effect on the first day: new fit minus old fit, both on the previous day
            prior = panel.iloc[[start - 1]]
            new = (fit.matrix(prior)[0] - fit.pca.mean_) @ fit.pca.components_[k] / fit.score_std[k]
            old_k = previous_fit.pca.components_.shape[0] > k
            old = ((previous_fit.matrix(prior)[0] - previous_fit.pca.mean_) @ previous_fit.pca.components_[k] / previous_fit.score_std[k]) if old_k else np.nan
            rows.append(pd.DataFrame({"Date": [days[0]], "Series": ["(refit)"], "Type": ["refit"], "Contribution": [new - old]}))
        previous_fit = fit
    out = pd.concat(rows, ignore_index=True).assign(Factor=column)
    reported = factors[column]
    valid = reported.notna() & reported.shift().notna()
    return out[out.Date.isin(reported.index[valid])][["Date", "Factor", "Series", "Type", "Contribution"]]


def joint_shift_parallel(matrix, groups, draws=200, seed=0, k=10):
    """Parallel analysis: eigenvalues of data in which every indicator's features are shifted in time by one common
    random offset. This keeps each series' persistence and the dependence among an indicator's own features, and
    destroys only the co-movement between indicators."""
    rng = np.random.default_rng(seed)
    labels = pd.Series(groups).astype("category").cat.codes.to_numpy()
    out = []
    for _ in range(draws):
        offsets = rng.integers(len(matrix), size=labels.max() + 1)
        shifted = np.column_stack([np.roll(matrix[:, j], offsets[labels[j]]) for j in range(matrix.shape[1])])
        out.append(PCA().fit(shifted).explained_variance_[:k])
    return np.percentile(np.array(out), 95, axis=0)


def factor_count_evidence(panel, definitions, sessions, features, max_k):
    """Scree, cumulative variance and joint-shift parallel analysis on the latest training window; rolling two-year
    out-of-sample reconstruction, Bai-Ng ICp1-ICp3 and subspace stability back to the earliest possible fit."""
    X = panel[features].astype(float).loc[month_end_rows(sessions)]
    latest = usable(X.tail(TRAIN_MONTHS), MIN_MONTHS)
    full = FactorFit(latest, definitions, min(12, latest.shape[1]), True)
    matrix = full.train_matrix
    variance = PCA().fit(matrix).explained_variance_
    random = joint_shift_parallel(matrix, full.definitions.Series.to_numpy(), k=12)
    scree = pd.DataFrame({"K": range(1, 13), "Eigenvalue": variance[:12], "Share": variance[:12] / variance.sum(), "Random95": random})
    scree["Cumulative"] = scree.Share.cumsum()
    rows, previous = [], {}
    for year in range(X.index[0].year + 5, pd.Timestamp(sessions[-1]).year + 1, 2):
        origin = pd.Timestamp(year=year, month=1, day=1)
        train = usable(X[X.index < origin].tail(TRAIN_MONTHS), MIN_MONTHS)
        test = X[(X.index >= origin) & (X.index < origin + pd.DateOffset(years=2))]
        if train is None or len(test) < 6:
            continue
        fit = FactorFit(train, definitions, max_k, True)
        test = test[test[fit.columns].notna().mean(axis=1) >= .75]
        centered, scores = fit.matrix(test) - fit.pca.mean_, fit.pca.transform(fit.matrix(test))
        observed = test[fit.columns].notna().to_numpy()
        t, n = fit.train_matrix.shape
        train_scores = fit.pca.transform(fit.train_matrix)
        for k in range(0, max_k + 1):
            residual = centered - scores[:, :k] @ fit.pca.components_[:k]
            train_residual = fit.train_matrix - fit.pca.mean_ - train_scores[:, :k] @ fit.pca.components_[:k]
            v = np.mean(train_residual ** 2)
            overlap = np.nan
            if k and k in previous:
                common = [c for c in fit.columns if c in previous[k].index]
                current = pd.DataFrame(fit.pca.components_[:k].T, index=fit.columns).loc[common].to_numpy()
                overlap = np.mean(np.cos(subspace_angles(current, previous[k].loc[common].to_numpy())) ** 2)
            penalty = (n + t) / (n * t)
            rows.append({"TestStart": origin, "K": k, "TestMSE": np.mean(residual[observed] ** 2), "Overlap": overlap,
                         "ICp1": np.log(v) + k * penalty * np.log(n * t / (n + t)), "ICp2": np.log(v) + k * penalty * np.log(min(n, t)),
                         "ICp3": np.log(v) + k * np.log(min(n, t)) / min(n, t)})
            if k:
                previous[k] = pd.DataFrame(fit.pca.components_[:k].T, index=fit.columns)
    rolling = pd.DataFrame(rows)
    rolling["RelativeMSE"] = rolling.TestMSE / rolling.groupby("TestStart").TestMSE.transform("first")
    return scree, rolling, latest.index[0], full


def pca_definitions(definitions, kinds=PCA_KINDS):
    """Features of economic (non-market) indicators of the given kinds."""
    return definitions[definitions.Kind.isin(kinds) & (definitions.Block != MARKET) & (definitions.Kind != "Breadth")]
