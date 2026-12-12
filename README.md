# US macro factor research

A reproducible research framework that identifies informative US macroeconomic indicators, chooses their
transformations, and builds a small number of interpretable, release-driven daily macro factors. It produces a
bilingual research report (`research_report_en.html` for the US Equity Strategy audience,
`research_report_zh.html` for internal review) and the data files below.

The existing early-warning model (XGBoost on economics, VIX, MOVE, surprises and momentum; S&P 500 above +5%,
below -5% or in between over 21 sessions) is context for a possible downstream test. This project does not build
or replace it; equity relevance is a supplementary analysis.

`KNOWLEDGE.md` is the single source of truth for decisions, experiments, results and open items. Agents: read it first.

## Run

1. Python 3.9+ with `requirements.txt` (Anaconda has everything; otherwise `pip install -r requirements.txt` once).
2. Open `macro_research.py`, edit the settings at the top, and press Run. A full run takes about ten minutes.

| Setting | Meaning |
|---|---|
| `REFRESH_DATA` | `False`: use the saved data in `data/`. `True`: first download the latest ALFRED vintages of every input, S&P 500 closes (Yahoo Finance), NBER recession dates and the validation benchmarks (FRED). A failed download keeps the saved copy and the report names it. |
| `AS_OF` | `None` = today; a date such as `"2024-03-20"` rebuilds everything as it would have looked that day. |
| `DATA_FILE` | `None` = the ALFRED indicators in `catalog.csv`. Or a workbook in the Bloomberg layout (see below). |
| `DATA_SHEET`, `SPX_COLUMN` | Sheet of `DATA_FILE` with the data, and the header of its S&P 500 column (the equity outcome, never an input). |
| `SPX_FILE` | Optional CSV/XLSX with columns `Date` and `SPX`; otherwise the workbook column or the Yahoo copy. Without prices the equity section is skipped. |
| `LANGUAGES` | Reports to write, `("en", "zh")` by default. |

Tests: `python -m pytest tests` (about one minute; synthetic data, no network).

## Outputs

| File | Content |
|---|---|
| `research_report_en.html`, `research_report_zh.html` | The research report, standalone (charts embedded). |
| `macro_data_dictionary.csv` | Every candidate indicator: source ID, Bloomberg ticker (unverified), frequency, units, seasonal adjustment, point-in-time start, release schedule and lag, revision share, missing share, releases per year, interpretation, inclusion decision; plus candidates not used and why. |
| `feature_dictionary.csv` | Every candidate feature: indicator, kind, role (state, dynamics, stress), definition, selection decision and reason. |
| `feature_selection_results.csv` | Layer B metrics of every candidate (development and holdout association, stability, roughness, lead, kurtosis) and its decision. |
| `factor_method_comparison.csv` | Factor construction methods and estimation frequencies compared out of sample. |
| `factor_validation_results.xlsx` | Indicator scorecard, data quality, redundancy, ablation, universe size, factor-count evidence, economic validation, turning points, information flow, claims study, equity results, quarterly fits. |
| `macro_features_daily.parquet` | Daily point-in-time features (all candidates), one row per NYSE session. Not in the public repository: run the study to create it. |
| `macro_factors_daily.parquet` | Daily factors: global `PC1`..`PC5` (the study selects the first few), block factors and block state (`_S`) and momentum (`_M`) factors. |
| `factor_attribution_daily.parquet` | Each factor's daily change split by indicator and source (release, revision, staleness, refit); reconciles exactly. |

A row dated *t* uses only releases published before *t* (a release enters on the next NYSE session), so it can be
combined with that day's market close.

## Project structure

| Path | Content |
|---|---|
| `macro_research.py` | Settings and the Run entry point. |
| `catalog.csv` | Indicator metadata: block, frequency, transform, direction, staleness limit, role (input, auxiliary, benchmark), derived formula, Bloomberg ticker (unverified), release schedule, interpretation, names and texts in English and Chinese. |
| `src/sessions.py` | NYSE trading calendar (holidays and special closures since 1990; matches every recorded trading day). |
| `src/data.py` | ALFRED download and loading (actual release dates and vintages), derived series, market data, benchmarks, Bloomberg-layout workbooks. |
| `src/features.py` | Candidate transformation library on native periods and the daily point-in-time panel with a release log. |
| `src/selection.py` | Layer A data quality, layer B within-indicator selection (development sample only), layer C redundancy. |
| `src/factors.py` | Training-only preprocessing and weighted PCA, rolling refits on any snapshot frequency, factor-count evidence, stability, daily attribution. |
| `src/experiments.py` | Construction methods, estimation frequency, ablation, universe size, information flow, claims study. |
| `src/validation.py` | Benchmarks, walk-forward evaluation, block bootstrap, joint placebo test, Benjamini-Hochberg, equity relevance. |
| `src/charts.py`, `src/report.py`, `templates/` | Charts, report tables, the two report templates and the output files. |
| `src/pipeline.py` | The whole study in order. |
| `tests/` | Point-in-time, feature, session, selection, attribution and stability tests. |
| `data/alfred/<SERIES>/` | Saved ALFRED vintage archives and manifests. `data/benchmarks/`: latest-vintage validation series. `data/usrec.csv`: NBER recessions. `data/market/`: S&P 500 (git-ignored). UMCSENT, MICH, CSUSHPISA and MORTGAGE30US are not in the public repository: set `REFRESH_DATA = True` once. |

## Adding an indicator

Add a row to `catalog.csv` (keep it CSV UTF-8): FRED ID with an ALFRED archive, block, frequency (`D`, `W`, `M`,
`Q`), transform (`growth` for trending levels, `growth_yoy` for not seasonally adjusted ones, `level` for rates,
ratios, indices and series that are already growth rates, `payroll`, `claims`), direction, staleness limit, role
`input`, and the texts. Set `REFRESH_DATA = True` once and press Run.

## Bloomberg workbooks

`DATA_FILE` reads a sheet in the Bloomberg layout (dates in column A, one column per variable, the header is its
name, values carried forward). Economic data must be laid out by **actual release date**, e.g.
`=BDH("CPI YOY Index","ACTUAL_RELEASE","1990-01-01","","RELEASE_DATE_OVERRIDE=1","Days=A","Fill=P")`. This formula is
**not verified on a terminal**: check that November 2026 CPI first appears on 10 December 2026. Columns that look
dated by reference period (changes on weekends or month boundaries) are excluded. Preferred: an `Events` sheet
(Series, ReferencePeriod, ReleaseDate, Value) with explicit release events, and an `Info` sheet (Variable, Block,
Direction, Transform, Frequency, LagPeriods, Dating, Unit, Meaning) with explicit metadata. Without them, release
events are inferred from value changes and frequency and transform come from heuristics, flagged in the report.

## Data notes

- Point-in-time history starts with each ALFRED archive (1990s for most original series, 2009-2016 for many added ones); nothing is back-filled.
- Release times of day are not available: every value enters on the next trading session after its release date.
- FRED/ALFRED data may be copyrighted by their sources; see https://fred.stlouisfed.org/legal. The public repository leaves out the series whose owners restrict republishing (University of Michigan: UMCSENT, MICH; S&P Dow Jones Indices: CSUSHPISA; Freddie Mac: MORTGAGE30US) and the daily feature file that contains their values. Set `REFRESH_DATA = True` once to download them before running.
