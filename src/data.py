"""Data: ALFRED vintages (actual publication dates), a Bloomberg-layout workbook, market prices and benchmarks."""
import io
import json
import time
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from .common import DATA, ECONOMY, FREQ, MARKET, START

BENCHMARKS = ("GDPC1", "CFNAI", "WEI", "UNRATE", "INDPRO", "PCEPILFE", "ICSA")  # latest vintages: validation truth and descriptive studies only


# ---- ALFRED -----------------------------------------------------------------------------------------------------
def metadata_field(readme, name):
    """The current entry of a field in an ALFRED archive README."""
    lines = readme.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == name and i + 1 < len(lines):
            entries = []
            for item in lines[i + 1:]:
                if item.strip() in {"Source", "Release", "Units", "Frequency", "Seasonal Adjustment", "Notes"}:
                    break
                if "Current" in item:
                    entries.append(item.split("  ")[0].strip())
            return entries[-1] if entries else lines[i + 1].split("  ")[0].strip()
    return "Not supplied"


def download_series(series, as_of):
    """All vintages of one series from ALFRED, replacing the cached copy only after a complete download."""
    url = "https://alfred.stlouisfed.org/series/downloaddata?seid=" + series
    page = requests.get(url, timeout=(15, 60))
    page.raise_for_status()
    soup = BeautifulSoup(page.text, "html.parser")
    form = soup.find("form", attrs={"name": "form"})
    if form is None or not form.select_one("#form_obs_end_date"):
        raise ValueError("ALFRED has no vintage download for " + series)
    first, last = form.select_one("#form_obs_start_date")["value"], form.select_one("#form_obs_end_date")["value"]
    dates = [o["value"] for o in form.select("#form_selected_vintage_dates option") if START <= o["value"] <= as_of]

    def fetch(chunk):  # one archive per request; a request that is too large (daily series) is split in halves
        payload = {"form[units]": "lin", "form[obs_start_date]": max(START, first), "form[obs_end_date]": min(as_of, last),
                   "form[file_type]": "1", "form[file_format]": "csv", "form[download_data]": "",
                   "form[selected_vintage_dates][]": chunk}
        response = requests.post(url, data=payload, timeout=(15, 180))
        response.raise_for_status()
        time.sleep(2)
        if zipfile.is_zipfile(io.BytesIO(response.content)):
            return [response.content]
        if len(chunk) <= 50:
            raise ValueError("ALFRED did not return an archive for " + series)
        return fetch(chunk[:len(chunk) // 2]) + fetch(chunk[len(chunk) // 2:])

    archives = [a for i in range(0, len(dates), 800) for a in fetch(dates[i:i + 800])]
    folder = DATA / "alfred" / series
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("vintages_*.zip"):
        old.unlink()
    for number, content in enumerate(archives):
        (folder / f"vintages_{number:02d}.zip").write_bytes(content)
    readme = zipfile.ZipFile(io.BytesIO(archives[0])).read("README.txt").decode("utf-8-sig")
    title = soup.find("h1").get_text(" ", strip=True).removeprefix("Download Data for ")
    manifest = {"Series": series, "Title": title, "SourceURL": url, "Source": metadata_field(readme, "Source"),
                "Units": metadata_field(readme, "Units"), "Frequency": metadata_field(readme, "Frequency"),
                "SeasonalAdjustment": metadata_field(readme, "Seasonal Adjustment"), "Downloaded": str(date.today()),
                "VintageDateCount": len(dates), "Files": [f"vintages_{n:02d}.zip" for n in range(len(archives))]}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def download_market(as_of):
    """S&P 500 daily closes (Yahoo Finance), the NBER recession indicator and latest-vintage benchmarks (FRED)."""
    (DATA / "market").mkdir(parents=True, exist_ok=True)
    (DATA / "benchmarks").mkdir(parents=True, exist_ok=True)
    start, end = int(pd.Timestamp(START).timestamp()), int(pd.Timestamp(as_of).timestamp()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?period1={start}&period2={end}&interval=1d"
    chart = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).json()["chart"]["result"][0]
    days = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    spx = pd.Series(chart["indicators"]["quote"][0]["close"], index=days, name="SPX").dropna()
    spx[~spx.index.duplicated(keep="last")].to_csv(DATA / "market" / "spx.csv", index_label="Date")
    for series in ("USREC", *BENCHMARKS):
        frame = pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series, timeout=60).text))
        frame.columns = ["Date", series]
        frame.to_csv(DATA / ("usrec.csv" if series == "USREC" else f"benchmarks/{series}.csv"), index=False)


def read_archive(series):
    folder = DATA / "alfred" / series
    if not (folder / "manifest.json").exists():
        raise ValueError(f"No downloaded data for {series}; set REFRESH_DATA = True once.")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    frames = []
    for path in sorted(folder.glob("vintages_*.zip")):
        with zipfile.ZipFile(path) as archive:
            frames.append(pd.read_csv(archive.open([n for n in archive.namelist() if n.endswith(".csv")][0])))
    raw = pd.concat(frames, ignore_index=True).drop_duplicates()
    raw = raw.rename(columns={"period_start_date": "Period", series: "Value", "realtime_start_date": "Available"})
    raw["Value"] = pd.to_numeric(raw.Value, errors="coerce")  # "." marks a value that was not published
    raw["Period"], raw["Available"] = pd.to_datetime(raw.Period), pd.to_datetime(raw.Available)
    return raw, manifest


def derived_ratio(numerator, denominator, scale=100.):
    """Point-in-time ratio: each numerator release divided by the latest denominator value known at that moment."""
    known = denominator.sort_values(["Available", "Period"]).dropna(subset=["Value"])
    known = known[known.Period == known.groupby("Available").Period.transform("max")]  # newest period per release
    known = known.assign(Latest=known.Period.cummax())
    known = known[known.Period == known.Latest][["Available", "Value"]].rename(columns={"Value": "Denominator"})
    merged = pd.merge_asof(numerator.sort_values("Available"), known.drop_duplicates("Available", keep="last"), on="Available")
    return merged.assign(Value=scale * merged.Value / merged.Denominator).drop(columns="Denominator")


def load_events(catalog, as_of):
    """One row per published value: Series, Period (start of the reference period), Available (vintage date), Value.
    Derived series (column Derived, e.g. ICSA/COVEMP) divide each numerator release by the denominator known then."""
    events, info, raw_by_series = [], [], {}
    for row in catalog.itertuples(index=False):
        parts = str(row.Derived).split("/") if isinstance(row.Derived, str) and row.Derived else [row.Series]
        for series in parts:
            if series not in raw_by_series:
                raw, manifest = read_archive(series)
                raw = raw[(raw.Available <= as_of) & (raw.Period >= START)].drop_duplicates(["Period", "Available"])
                raw_by_series[series] = (raw, manifest)
        if len(parts) == 2:
            (num, manifest), (den, _) = raw_by_series[parts[0]], raw_by_series[parts[1]]
            raw = derived_ratio(num, den)
            manifest = {**manifest, "Title": f"{parts[0]} / {parts[1]} x 100", "Units": "% of covered employment"}
        else:
            raw, manifest = raw_by_series[row.Series]
        source_frequency = {"M": "Monthly", "W": "Weekly", "Q": "Quarterly", "D": "Daily"}[row.Frequency]
        if not manifest["Frequency"].startswith(source_frequency):
            raise ValueError(f"{row.Series}: catalog frequency {row.Frequency} but source says {manifest['Frequency']}")
        raw = raw.assign(Series=row.Series)[["Series", "Period", "Available", "Value"]]
        first = raw.groupby("Period").Available.min()  # release lag from periods first published inside the archive
        first = first[first > raw.Available.min()]
        lag = (first - first.index.to_period(FREQ[row.Frequency]).end_time.normalize()).dt.days
        revised = raw.groupby("Period").Value.nunique()
        info.append({"Series": row.Series, "OfficialTitle": manifest["Title"], "Units": manifest["Units"],
                     "SeasonalAdjustment": manifest["SeasonalAdjustment"], "Source": manifest["Source"],
                     "FirstAvailable": raw.Available.min(), "LastAvailable": raw.Available.max(), "LastPeriod": raw.Period.max(),
                     "Vintages": raw.Available.nunique(), "MedianReleaseLagDays": lag.median(),
                     "RevisedShare": (revised.loc[first.index] > 1).mean() if len(first) else np.nan})
        events.append(raw)
    return pd.concat(events, ignore_index=True), pd.DataFrame(info)


# ---- Market data and benchmarks ---------------------------------------------------------------------------------
def load_market(sessions, spx=None, spx_file=None):
    """S&P 500 closes (spx_file, else a workbook column, else the Yahoo copy) and the NBER recession indicator."""
    if spx_file:
        table = pd.read_excel(spx_file) if str(spx_file).lower().endswith((".xlsx", ".xls")) else pd.read_csv(spx_file)
        spx = table.set_index(pd.to_datetime(table["Date"]))["SPX"].astype(float).dropna()
    elif spx is None and (DATA / "market" / "spx.csv").exists():
        spx = pd.read_csv(DATA / "market" / "spx.csv", parse_dates=["Date"]).set_index("Date")["SPX"]
    usrec = pd.read_csv(DATA / "usrec.csv", parse_dates=["Date"]).set_index("Date")["USREC"] if (DATA / "usrec.csv").exists() else None
    return (spx.loc[:sessions[-1]] if spx is not None else None), usrec


def load_benchmarks():
    """Latest-vintage benchmark series (validation truth, never model inputs), monthly or quarterly as published."""
    out = {}
    for series in BENCHMARKS:
        path = DATA / "benchmarks" / f"{series}.csv"
        if path.exists():
            frame = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")[series]
            out[series] = pd.to_numeric(frame, errors="coerce").dropna()
    return out


# ---- Workbook in the Bloomberg layout ----------------------------------------------------------------------------
def frequency_of(dates):
    """D (daily, or changing at irregular intervals like a policy rate), W, M or Q from the gaps between a column's
    value changes; None if rarer than quarterly. A heuristic, used only when the Info sheet gives no Frequency."""
    gaps = np.diff(dates.values[-121:]).astype("timedelta64[D]").astype(float)
    median = np.median(gaps)
    if median <= 3:
        return "D"
    for frequency, length, top in (("W", 7, 10), ("M", 30.44, 50), ("Q", 91.31, 120)):
        if median <= top:
            ratio = gaps / length
            regular = np.mean((ratio >= .75) & (np.abs(ratio - np.rint(ratio)) <= .25))
            return frequency if regular >= .8 else "D"
    return None


def period_dated(dates, weekend_rows):
    """True if a column's changes fall where releases cannot: on weekends (in a sheet of calendar days) or, in a sheet
    of weekdays only, nearly always on the first or last weekday of a month. Such a column is dated by its reference
    period (Bloomberg's default for economic data), so each value would appear before it was published."""
    if weekend_rows:
        return (dates.weekday >= 5).mean() >= .1
    previous = dates - pd.to_timedelta(np.where(dates.weekday == 0, 3, 1), unit="D")
    following = dates + pd.to_timedelta(np.where(dates.weekday == 4, 3, 1), unit="D")
    return ((previous.month != dates.month) | (following.month != dates.month)).mean() >= .9


def trending(values):
    """A positive series whose logarithm rises steadily with time (correlation 0.8 or more) and that grows by 40% or
    more. A heuristic, used only when the Info sheet gives no Transform."""
    monthly = values.groupby(values.index.to_period("M")).last()
    if len(monthly) < 60 or (monthly <= 0).any():
        return False
    months = monthly.index.year * 12 + monthly.index.month
    return np.corrcoef(months, np.log(monthly))[0, 1] >= .8 and monthly.max() / monthly.min() >= 1.4


def release_periods(changes, frequency, lag_periods):
    """Reference periods of a release-dated column, each from its own release date only: the period lag_periods before
    the one it was published in, never earlier than one period after the previous release (no future dates used).
    When two or three periods pass between releases, the periods in between repeat the earlier value (a release that
    repeated the previous value leaves no trace) and become known at the later release; longer gaps stay missing."""
    rows, previous = [], None
    for i, (day, value) in enumerate(changes.items()):
        period = day.to_period(FREQ[frequency]) - lag_periods
        if previous is not None:
            period = max(period, previous + 1)
            gap = (period - previous).n
            if 2 <= gap <= 3:
                rows += [(previous + j, day, changes.iloc[i - 1]) for j in range(1, gap)]
        rows.append((period, day, value))
        previous = period
    frame = pd.DataFrame(rows, columns=["Period", "Available", "Value"])
    return frame.assign(Period=[p.start_time for p in frame.Period])


def read_workbook(path, sheet, as_of, spx_column):
    """A workbook in the Bloomberg layout: dates in column A, one column per variable, header = name, values carried
    forward. A change of value is a release on that row's date. Optional sheets: "Info" (Variable, Block, Direction,
    Transform, Frequency, LagPeriods, Dating, Unit, Meaning) supplies explicit metadata; "Events" (Series,
    ReferencePeriod, ReleaseDate, Value) supplies explicit release events, which then replace the inference from the
    wide sheet for those series. Without metadata, frequency and transform come from heuristics, flagged as such.
    Returns events, catalog, an audit of every column and the S&P 500 column (or None)."""
    book = pd.ExcelFile(path)
    raw = book.parse(sheet)
    raw.index = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    raw = raw[raw.index.notna() & (raw.index <= as_of)].iloc[:, 1:].sort_index()
    info = book.parse("Info") if "Info" in book.sheet_names else pd.DataFrame(columns=["Variable"])
    info = info.assign(Variable=info.Variable.astype(str).str.strip()).drop_duplicates("Variable").set_index("Variable")
    explicit = None
    if "Events" in book.sheet_names:
        explicit = book.parse("Events").rename(columns={"ReferencePeriod": "Period", "ReleaseDate": "Available"})
        explicit = explicit.assign(Series=explicit.Series.astype(str).str.strip(), Period=pd.to_datetime(explicit.Period),
                                   Available=pd.to_datetime(explicit.Available), Value=pd.to_numeric(explicit.Value, errors="coerce"))
        explicit = explicit[explicit.Available <= as_of]
    weekend_rows = bool((raw.index.weekday >= 5).any())
    events, catalog, audit, spx = [], [], [], None
    names = [str(c).strip() for c in raw.columns if not str(c).startswith("Unnamed:")]
    if explicit is not None:
        names += [s for s in explicit.Series.unique() if s not in names]
    for name in names:
        extra = info.loc[name].dropna() if name in info.index else pd.Series(dtype=object)
        given = {k: str(extra[k]).strip() for k in ("Frequency", "Transform", "Block", "Dating") if k in extra}
        if explicit is not None and name in set(explicit.Series):
            frame = explicit[explicit.Series == name][["Period", "Available", "Value"]].dropna(subset=["Value"])
            values = frame.set_index("Available").Value.sort_index()
            changes, source = values, "events"
        else:
            column = raw[[c for c in raw.columns if str(c).strip() == name][0]]
            values = pd.to_numeric(column, errors="coerce").dropna()
            values = values[~values.index.duplicated(keep="last")]
            changes, source = values[values.ne(values.shift())], "wide"
        frequency = given.get("Frequency") or (frequency_of(changes.index) if len(changes) >= 24 else None)
        dating = given.get("Dating", "").lower()
        if name == spx_column:
            spx = values[values.index.weekday < 5]
            spx, status = spx[spx.ne(spx.shift())], "outcome"  # holidays repeat the previous close
        elif len(changes) < 24:
            status = "too few values"
        elif frequency not in ("D", "W", "M", "Q"):
            status = "rarer than quarterly"
        elif source == "wide" and frequency != "D" and dating != "release" and (dating == "period" or period_dated(changes.index, weekend_rows)):
            status = "dated by reference period"
        else:
            status = "used"
        used = status == "used"
        transform = given.get("Transform") or ("growth" if used and trending(values) else "level")
        block = given.get("Block") or (MARKET if frequency == "D" else ECONOMY)
        audit.append({"Variable": name, "Status": status, "Source": source, "Frequency": frequency or "", "Changes": len(changes),
                      "WeekendShare": (changes.index.weekday >= 5).mean() if len(changes) else np.nan,
                      "First": values.index.min(), "LastChange": changes.index.max(), "Transform": transform if used else "",
                      "Block": block if used else "", "Metadata": "explicit" if {"Frequency", "Transform"} <= set(given) else "heuristic"})
        if not used:
            continue
        if source == "events":
            frame = frame.copy()
        elif frequency == "D":  # weekly snapshots: the value each Friday, known that day
            weekly = values.loc[:changes.index[-1]].resample("W-FRI").last().dropna()
            frame, frequency = pd.DataFrame({"Period": weekly.index, "Available": weekly.index, "Value": weekly.to_numpy()}), "W"
        else:
            frame = release_periods(changes, frequency, int(float(extra.get("LagPeriods", 1))))
        frame = frame[frame.Available <= as_of]
        events.append(frame.assign(Series=name)[["Series", "Period", "Available", "Value"]])
        unit = str(extra.get("Unit", ""))
        catalog.append({"Series": name, "Name": name, "Block": block, "Frequency": frequency, "Transform": transform,
                        "Direction": -1 if float(extra.get("Direction", 1)) < 0 else 1, "Role": "input", "Derived": "",
                        "MaxAgeDays": {"D": 7, "W": 21, "M": 75, "Q": 150}[frequency], "Unit": unit,
                        "Meaning": str(extra.get("Meaning", "")), "Rationale": "", "OfficialTitle": name, "Units": unit,
                        "SeasonalAdjustment": "", "Source": f"{path.name} / {sheet}", "FirstAvailable": frame.Available.min(),
                        "LastAvailable": frame.Available.max(), "LastPeriod": frame.Period.max(), "Vintages": len(changes),
                        "MedianReleaseLagDays": np.nan, "RevisedShare": np.nan, "Bloomberg": name if source == "wide" else ""})
    if not catalog:
        raise ValueError(f"No usable column in {path.name} / {sheet}; see the column checks in the README.")
    return pd.concat(events, ignore_index=True), pd.DataFrame(catalog), pd.DataFrame(audit), spx
