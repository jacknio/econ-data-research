# KNOWLEDGE: single source of truth for agents (updated 2026-12-11)

Read this first. Keep it current: after any change in behaviour, data assumptions, decisions or results, update the
relevant section in the same change. All project artifacts are in English; the user discusses in Chinese.

## 1. Latest manager instructions (2026-12-11)

A pasted methodology specification ("US Macro Factor Research: Methodology Enhancement and Empirical Validation")
supersedes earlier scope. Required, and implemented unless listed under section 9:

1. Expand the macro universe, with special attention to daily and weekly economic indicators; classify economic
   versus market-derived variables by meaning, not frequency; exclude equity-derived variables from core factors.
   Document every candidate (sources, unverified Bloomberg tickers, frequency, units, SA, history, release schedule,
   lag, revisions, missing share, updates per year, interpretation, decision).
2. Point-in-time, release-driven daily data: separate reference period, release date, timestamp, first release,
   revisions and effective date; next-session convention when timestamps are unknown; never reconstruct reference
   periods from future release dates; native-frequency features before daily alignment; report daily observations
   versus independent updates.
3. Systematic feature engineering: a candidate library (levels, averages, z-scores, percentiles, thresholds,
   growth at several horizons, acceleration, slopes, MA spreads, drawdowns, diffusion, jumps), the specific initial
   claims comparison (raw, 4/8/13/17-week averages, YoY, 13-week change, slope, distance from 52-week low, claims per
   covered worker), monthly 1/3/4/6/12-month windows, and for each transformation its information, noise and lag,
   stability, extreme sensitivity and incremental value. No double growth transforms.
4. Feature selection in layers: A data quality from explicit metadata; B within-indicator; C cross-indicator
   redundancy separating content from release timing, leave-one-out and add-one-in ablation, universe-size
   comparison; D optional target-aware screening, fitted only in training windows.
5. Factor construction experiments (level baseline, smoothed state, momentum and trend only, original S+M+T,
   selected features, group-wise, equal-weight composites; DFM optional), separate state and momentum factors,
   labels from loadings only, indicator and block weighting.
6. Estimation frequency: month-end (benchmark), weekly, daily, release-event snapshots; information-flow metrics;
   a release-calendar heatmap and a staggered-release chart.
7. Factor count from multiple criteria (scree, cumulative variance, persistence-aware parallel analysis, Bai-Ng,
   out-of-sample reconstruction, marginal contribution, stability, interpretability, economic validation);
   everything fitted on training data only.
8. Economic validation independent of equities (GDP, IP, labor deterioration, NBER, inflation, CFNAI, WEI), avoiding
   circularity; contemporaneous versus forward; turning points, lead-lag, subsamples, ex-COVID; uncertainty for
   persistent overlapping data.
9. Supplementary equity relevance with terminal 21-session returns and +/-5% thresholds: rank IC, AUCs, precision-
   recall, conditional distributions, quantiles, regimes, walk-forward probability models with purging, Brier, log
   loss, calibration, block bootstrap, multiple-testing correction, a fixed joint placebo.
10. Stability and attribution: loadings, contributions, communality, refit and subspace stability, order changes,
    indicator removal, daily change attribution (releases, revisions, staleness, refits) that reconciles exactly,
    a waterfall chart.
11. Bilingual report organized around 16 research questions; real results; evidence labels; negative findings kept.
12. `Clean Folder` holds the deliverables, `src/`, `tests/`, and this file; communicate with a linked agent if one
    exists (ListAgents showed none on 2026-12-11, so this file is the handoff).

Earlier user requests that still hold: read a Bloomberg-layout workbook with headers as variable names (workbook
mode); the report is bilingual (the user asked for Chinese first; English is now the institutional version);
settings at the top of `macro_research.py`, press Run, no command line; never commit market data. On 2026-12-12 the user made the
repository public, leaving out series whose owners restrict republishing (see section 11).

## 2. Scope and exclusions

- The deliverable is the macro factor research framework and report, not a production early-warning model. The
  user's XGBoost (economics, VIX, MOVE, surprises, momentum; S&P 500 above +5%, below -5% or between over 21
  sessions) is context; its code and data are not available here.
- Core factors exclude market-derived signals (equity prices and momentum, VIX, MOVE, credit spreads, the yield
  curve, financial-conditions indices built from asset prices). The daily federal funds rate is a policy variable and
  is included. Covered employment is auxiliary (denominator). CFNAI, real GDP, WEI and latest-vintage IP,
  unemployment, core PCE and initial claims are validation benchmarks or descriptive data, never inputs.
- The core factors are unsupervised; nothing is selected to maximize S&P 500 performance. Target-aware screening is
  supplementary and walk-forward only.

## 3. Data assumptions and release dates

- Source of inputs: ALFRED vintage archives (`data/alfred/<ID>/vintages_*.zip`, `manifest.json`). `realtime_start`
  is the publication date. A value is usable from the next NYSE session after it (`src/sessions.py`, holidays and
  special closures; identical to all 9,305 recorded trading days 1990-2026). Revisions enter from their own date.
  Nothing exists before an archive's first vintage and nothing is back-filled.
- Release timestamps (time of day) are not available; same-session use was not evaluated.
- Large daily archives (DFF, 5,184 vintages) are downloaded in automatically halved request chunks.
- Derived input `ICSA_RATE` = each initial-claims release divided by the latest covered employment known at that
  moment, times 100 (point-in-time).
- Benchmarks (`data/benchmarks/*.csv`, fredgraph latest vintage) are the truth for validation only. The claims
  transformation study uses latest-vintage weekly ICSA since 1967 and is labelled descriptive.
- Workbook mode (`DATA_FILE`): wide Bloomberg layout; an `Events` sheet (Series, ReferencePeriod, ReleaseDate,
  Value) gives explicit release events and is preferred; an `Info` sheet gives explicit metadata (Frequency,
  Transform, Block, Direction, LagPeriods, Dating). Without them, a change of value is a release, unchanged
  releases are inferred from 2-3-period gaps and become known at the next change, reference periods come from each
  release's own date (period of the release minus LagPeriods, never earlier than the previous one + 1: no future
  dates), frequency and transform come from heuristics flagged "heuristic" in the audit, and columns whose changes
  fall on weekends or month boundaries are excluded as dated by reference period. Bloomberg fields
  (`RELEASE_DATE_OVERRIDE=1`, `ECO_RELEASE_DT`, `ACTUAL_RELEASE`) and all tickers are unverified.

## 4. Universe (catalog.csv)

69 inputs in 7 blocks (Activity 20, Labor 14, Inflation 12, Housing 6, Credit 8, PolicyLiquidity 5,
TransportEnergy 4), 1 auxiliary (COVEMP), 1 benchmark (CFNAI). 31 were added on 2026-12-11 (regional Fed surveys,
vehicle and truck sales, saving rate, construction, utilities and manufacturing output, freight, rail, vehicle miles,
gasoline price, insured unemployment rate, claims rate, layoffs, hours, U-6, median/sticky/trimmed inflation,
inflation expectations, Case-Shiller, mortgage rate, Fed balance sheet, fed funds, reserves, consumer and real
estate loans, consumer credit, card delinquencies). The old CreditLiquidity block was split into Credit and
PolicyLiquidity. Not used (reasons in the dictionary and report): Empire State and EIA gasoline supplied (no
ALFRED archive), ISM, Conference Board, NFIB (not on FRED), ADP and the Atlanta wage tracker (archives start
2022-2023), CES0500000003 (duplicate, short), ICNSA (NSA duplicate), NFCI/STLFSI4/yield curve/spreads/VIX/MOVE
(market-derived). Many added series have archives only from 2009-2016.

## 5. Feature engineering

- `src/features.py`: per indicator, at every release, from the history known then, on native periods (D, W, M, Q).
  The original six features (State, Momentum, Trend, Drawdown, Percentile, Jump) keep their exact definitions
  (verified identical to the previous implementation within 3e-14). Candidates added by transform type: StateAvg
  (S-period average), Change1, Growth3/Growth6 (annualized), Accel, Change12, Spread (S-average minus 12-period
  average), Slope (OLS fitted change over H), Z10, DrawdownAvg (Sahm-type), payroll Avg6/Growth12, claims
  Raw/MA8/MA13/MA17/Growth12/Change13/Slope/Dist52. Roles: state, dynamics, stress. 1,013 panel columns.
- Series that are already growth rates (median CPI, sticky CPI, trimmed-mean PCE) use `level`. NSA growth series use
  `growth_yoy` (no short annualized growth).
- Implementation is numpy on a dense per-series history array (about 25 s for the whole panel).

## 6. Selection methodology

- Development sample = month ends to 2012-12-31 (DEV_END); holdout = 2013 onward, never used for decisions.
- Targets (latest vintage, snapshot month M compared with M-1): activity-type blocks use CFNAI 3-month average and a
  recession in M+1..M+6 (labels older than 18 months); inflation uses core PCE YoY and its 6-month change
  (internal-consistency target, flagged).
- Layer A: history, missing or stale share, releases and revision-only days per year, lag, revised share. All 69 pass.
- Layer B: score = association x (0.5 + 0.5 x stability across dev halves); pick the best state candidate and the
  best dynamics candidate with |corr| < 0.8 to it; a stress candidate only if 25% better and not redundant;
  indicators with < 60 development months keep State + Momentum (33 indicators). Every decision and reason is in
  `feature_selection_results.csv`.
- Layer C: State corr > .95 and Trend corr > .8 on the development sample. Same release timing (< 5 days apart):
  exclude the member with less history, or the lower score if histories differ by < 12 months. Different timing:
  keep both; FactorFit groups such near-duplicates per training window into a family sharing one indicator's
  weight (no removal). Result: RSAFS excluded (duplicate of real retail sales RRSFS), IPMAN excluded (duplicate of
  INDPRO). Clusters at |corr| > .7 are reported.
- Layer D: walk-forward top-10 features by training-window AUC, supplementary only.

## 7. Factors and experiments

- FactorFit: training-only 80% coverage screen, median fill, 1st/99th clipping, standardization, weights
  1/sqrt(features per indicator)/sqrt(family size), global model also 1/sqrt(families per block); global signs
  continue the previous fit, block signs follow the direction-signed anchor; scores need 75% coverage.
- Production (`macro_factors_daily.parquet`): quarterly refits on the previous 120 month-end snapshots; global PC1-PC5
  on the selected features (chosen K = 4), block factors and block state (_S) and momentum (_M) factors.
- Experiments use annual refits and month-end evaluation from 2000. Each year's factor-to-benchmark mapping is fitted
  on that year's fit applied to its own training rows with labels known at the refit date (horizons: CFNAI 1,
  GDP 4, unemployment change 7, core PCE 1, recession 18 months). An earlier evaluation that pooled scores from
  different fits gave spurious negative R2 (rotations between refits) and was replaced.
- Factor count: joint-shift parallel analysis (all features of an indicator shifted together) = 4; rolling OOS
  reconstruction keeps gaining >= 3% up to 8; Bai-Ng ICp1-3 = 8 (upper bound); chosen = min(parallel, OOS) = 4.
  Validation by K: recession AUC best at K = 2 (0.98) and 3 (0.95), 0.81 at K = 4; unemployment R2 negative from K = 5.
  K = 3 is a defensible alternative.

## 8. Results as of 2026-12-11 (ALFRED data)

- Information flow since 2000: 88% of sessions have a new release, 36% have revision-only news, ~21 releases a
  week; PC1 moves >= 0.02 s.d. on 22% of sessions (every ~4.5 sessions); 88% of its release-driven movement comes
  from monthly data; day-to-day autocorrelation 0.995.
- Transformations (median holdout association): YoY growth, smoothed level and 6-month growth rank high; 1-period
  changes and jumps low. Claims (1967-2026, descriptive): roughness raw 0.34, MA4 0.23, MA17 0.09; recession AUC
  levels 0.60-0.66 versus Dist52 0.885, Slope 0.88, Growth12 0.86; warning rule (20% above 52-week low): MA4 warned
  8 of 8 recessions with 12 false alarms, MA17 6 false alarms but later warnings and 7 of 8.
- Selection holdout check: selected features 0.32 versus original State+Momentum 0.30.
- More is not better: random subsets, GDP R2 0.08 (8 indicators), 0.22 (16), 0.31 (32), 0.33 (all 67); CFNAI R2
  flat after ~30; a 7-indicator core (INDPRO, UNRATE, CPIAUCSL, HOUST, TOTLL, M2SL, IPUTIL) gives recession AUC 0.99
  versus 0.81. Leave-one-out effects are tiny (max CFNAI R2 drop 0.012); share of factors lost without M2 0.69,
  real disposable income 0.48, headline CPI 0.33.
- Methods (OOS from 2000): equal-weight block composites CFNAI R2 0.61 (best), GDP 0.47; group-wise state and
  momentum PCA recession AUC 0.89 (best); original S+M+T GDP 0.36, AUC 0.88; selected GDP 0.33, AUC 0.82,
  unemployment 0.08 (only positive global PCA); level-only AUC 0.39; momentum-only core PCE R2 -0.15.
- Estimation frequency: weekly, daily and release-day loadings 0.98-0.99 similar to month-end; no improvement.
- Validation: Activity factor vs GDP 0.69, Labor vs CFNAI 0.40, Inflation vs core PCE 0.61; global PC1 vs CFNAI
  changes sign across decades. Excluding source-sharing inputs: IP R2 0.50 -> 0.46, core PCE 0.42 -> 0.38.
- Equity (negative): walk-forward 3-class models worse than base rates (global factors Brier 0.385 vs 0.376,
  log loss 0.719 vs 0.688; targeted top-10 features worse still, 0.428 vs 0.356); after Benjamini-Hochberg no
  indicator is significant for +/-5% moves (lowest q 0.16). Recession placebo (only the 33 indicators whose history
  covers two or more recessions): lowest q 0.16 (housing starts), so no indicator passes q < 0.1 either.
- Attribution reconciles to 2e-14.

## 9. Known limitations, blockers and decisions needing validation

- No Bloomberg access: tickers and release-date fields unverified; ISM, Conference Board, NFIB, Empire missing.
- No release timestamps: same-session updating not evaluated.
- Mixed-frequency dynamic factor model not estimated (rolling re-estimation on a ragged point-in-time panel).
- Short point-in-time archives for many added series; their selection defaults to the original features.
- The equity walk-forward models are small logistic models, not the production XGBoost; incremental value must be
  tested inside the early-warning model with its folds.
- Workbook mode heuristics (frequency, transform, period inference) are fallbacks; explicit Events/Info sheets
  should be used on the Bloomberg machine. Workbook mode was tested end to end only on an ALFRED-derived test
  workbook (13 indicators plus a period-dated, a daily, a step and a text column): it runs and renders both reports
  (parallel analysis chose 1 factor there); it has not seen a real Bloomberg workbook.
- Decide with the user: K = 4 (rule) versus K = 3 (better recession ranking); whether to use block factors or
  equal-weight composites as the main economic summary.

## 10. Rejected approaches (do not reintroduce)

- Dropping correlated indicators regardless of release timing (replaced by families and the timing rule).
- Full-sample heuristics for frequency and transform of ALFRED inputs (explicit catalog metadata instead).
- Counting reference periods back from the latest release in workbook mode (used future release dates).
- Parallel analysis shifting each feature column independently (destroys within-indicator dependence).
- Evaluating factors with regressions pooled across refits.
- Daily or release-day snapshot estimation (no gain over month-end).
- Treating all daily series as market data (the fed funds rate is economic).
- Placebo tests that shift an indicator's features by different amounts (now one common index and shift).

## 11. Reproduce and test

- Press Run in `macro_research.py` (settings at the top); outputs listed in README.md. Runtime on an idle Mac:
  about 5 minutes for the study (ablation is the slowest step, about 3.5 minutes) and 3 minutes for the two reports;
  much slower when other programs load the CPU. Agent tools that move commands past 10 minutes to the background
  throttle them: run `src.pipeline.run` and `src.report.write` as separate steps when testing.
- `python -m pytest tests` (14 tests, about one minute): truncation invariance, no future release or revision
  leakage, next-session alignment, NYSE calendar, native moving averages and slopes, growth rates across a missing
  month, unchanged and long-gap releases, training-only fits, future-blind rolling fits, development-only
  selection, attribution reconciliation, sign continuity, placebo arithmetic.
- Verified identical results under pandas 1.5 and 3.1 for the previous version; re-check after major changes.
- Version control (2026-12-12): this folder is its own git repository (branch `main`) for the public GitHub
  repository `econ-data-research`; the parent project ignores `Clean Folder/`. Git-ignored: `data/market/` (S&P 500
  prices), the ALFRED archives of UMCSENT and MICH (University of Michigan), CSUSHPISA (S&P Dow Jones Indices) and
  MORTGAGE30US (Freddie Mac), whose owners restrict republishing, and `macro_features_daily.parquet`, which contains
  their values. A fresh clone needs `REFRESH_DATA = True` once. Check the source's terms before committing a new
  series.
