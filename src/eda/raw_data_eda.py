"""
src/eda/raw_data_eda.py
-----------------------
Raw data quality checks for CRSP daily OHLCV panel data.

Organised into 8 modules:
    A. Coverage & file completeness
    B. Primary key & duplicate checks
    C. Missing value checks
    D. Time axis & trading day alignment
    E. Price validity checks
    F. Volume & liquidity checks
    G. Cross-sectional structure & stability
    H. Read idempotency check

Design contract:
    - Every check function accepts a DataReader + TradingCalendar + optional date range
    - Column names (date_col, stock_id_col) are read from reader._dcfg, never hardcoded
    - Every function returns a dict:
          "summary" : pd.DataFrame  -- compact result table
          "detail"  : pd.DataFrame  -- example rows / breakdown
          "passed"  : bool          -- True if no issues found
          "message" : str           -- human-readable verdict
    - No matplotlib calls inside functions; plotting stays in notebook

Usage:
    from src.utils.config_loader import load_data_read_config
    from src.utils.data_reader import DataReader
    from src.utils.trading_calendar import TradingCalendar
    from src.eda.raw_data_eda import run_full_audit

    cfg      = load_data_read_config()
    calendar = TradingCalendar.load(cfg.calendar)
    reader   = DataReader(cfg, calendar)

    results = run_full_audit(reader, calendar, start="2010-01-01", end="2024-12-31")
    for name, r in results.items():
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {name}: {r['message']}")
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.data_reader import DataReader
from src.utils.trading_calendar import TradingCalendar

logger = logging.getLogger(__name__)

_SUMMARY = "summary"
_DETAIL  = "detail"
_PASSED  = "passed"
_MSG     = "message"


def _make_result(summary: pd.DataFrame,
                 detail: pd.DataFrame,
                 passed: bool,
                 message: str) -> dict:
    """Construct a standardised check result dict."""
    return {_SUMMARY: summary, _DETAIL: detail, _PASSED: passed, _MSG: message}


def _start_end(reader: DataReader,
               start: Optional[str],
               end: Optional[str]) -> tuple[str, str]:
    """Return (start, end) falling back to cfg values."""
    return (
        start or reader._cfg.start_date,
        end   or reader._cfg.end_date,
    )


def _date_col(reader: DataReader) -> str:
    return reader._dcfg.date_col


def _id_col(reader: DataReader) -> str:
    return reader._dcfg.stock_id_col


# ---------------------------------------------------------------------------
# A. Coverage & file completeness
# ---------------------------------------------------------------------------

def check_file_coverage(reader: DataReader,
                        calendar: TradingCalendar,
                        start: Optional[str] = None,
                        end: Optional[str] = None) -> dict:
    """
    A1 — For every trading day in [start, end], check whether its parquet
    file exists on disk. Reports counts per year.

    Summary columns: [year, expected_days, files_found, files_missing,
                      coverage_pct]
    Detail: missing trading days (up to 50).
    """
    start, end = _start_end(reader, start, end)

    trading_days = calendar.get_range(start, end)
    missing_days = []

    for day in trading_days:
        from src.utils.data_reader import _build_day_path
        if not _build_day_path(reader._dcfg, day).exists():
            missing_days.append(day)

    # Summarise by year
    all_by_year     = trading_days.groupby(trading_days.dt.year).count()
    missing_by_year = (
        pd.Series(missing_days)
          .groupby(pd.Series(missing_days).dt.year)
          .count()
        if missing_days else pd.Series(dtype=int)
    )

    rows = []
    for year, expected in all_by_year.items():
        missing = int(missing_by_year.get(year, 0))
        rows.append({
            "year":          year,
            "expected_days": int(expected),
            "files_found":   int(expected) - missing,
            "files_missing": missing,
            "coverage_pct":  round((int(expected) - missing) / int(expected) * 100, 2),
        })

    summary = pd.DataFrame(rows)
    detail  = pd.DataFrame({"missing_day": [d.date() for d in missing_days[:50]]})
    passed  = len(missing_days) == 0
    msg = "All day files present." if passed else (
        f"{len(missing_days)} day files missing across "
        f"{summary[summary['files_missing']>0]['year'].tolist()} years."
    )
    return _make_result(summary, detail, passed, msg)


def check_universe_file_coverage(reader: DataReader,
                                 start: Optional[str] = None,
                                 end: Optional[str] = None) -> dict:
    """
    A2 — Verify that all expected monthly universe parquet files exist.

    Summary columns: [year_month, file_exists, n_stocks]
    Detail: missing months.
    """
    start, end = _start_end(reader, start, end)

    s_period = pd.Period(start, freq="M")
    e_period = pd.Period(end,   freq="M")
    rows, period = [], s_period

    while period <= e_period:
        path   = (
            reader._ucfg.dir
            / f"{reader._ucfg.file_prefix}{period.year:04d}_{period.month:02d}.parquet"
        )
        exists = path.exists()
        n      = len(pd.read_parquet(path, columns=[reader._ucfg.stock_id_col])) if exists else None
        rows.append({"year_month": str(period), "file_exists": exists, "n_stocks": n})
        period += 1

    summary = pd.DataFrame(rows)
    missing = summary[~summary["file_exists"]]["year_month"].tolist()
    passed  = len(missing) == 0
    detail  = summary[~summary["file_exists"]].reset_index(drop=True)
    msg = "All universe files present." if passed else f"Missing months: {missing}"
    return _make_result(summary, detail, passed, msg)


def check_date_range_consistency(reader: DataReader,
                                 calendar: TradingCalendar,
                                 start: Optional[str] = None,
                                 end: Optional[str] = None) -> dict:
    """
    A3 — Check that the first and last available day files match the
    expected start/end from the calendar.

    Summary columns: [expected_start, expected_end, actual_start, actual_end,
                      start_match, end_match]
    """
    start, end = _start_end(reader, start, end)

    trading_days = calendar.get_range(start, end)
    from src.utils.data_reader import _build_day_path

    found = [d for d in trading_days if _build_day_path(reader._dcfg, d).exists()]

    if not found:
        summary = pd.DataFrame([{
            "expected_start": start, "expected_end": end,
            "actual_start":   None,  "actual_end":   None,
            "start_match":    False, "end_match":    False,
        }])
        return _make_result(summary, pd.DataFrame(), False, "No data files found.")

    actual_start = found[0].strftime("%Y-%m-%d")
    actual_end   = found[-1].strftime("%Y-%m-%d")
    exp_start    = trading_days.iloc[0].strftime("%Y-%m-%d")
    exp_end      = trading_days.iloc[-1].strftime("%Y-%m-%d")

    summary = pd.DataFrame([{
        "expected_start": exp_start,
        "expected_end":   exp_end,
        "actual_start":   actual_start,
        "actual_end":     actual_end,
        "start_match":    actual_start == exp_start,
        "end_match":      actual_end   == exp_end,
    }])
    passed = bool(summary["start_match"].all() and summary["end_match"].all())
    msg = "Date range matches calendar." if passed else (
        f"Mismatch — expected: {exp_start}~{exp_end}, "
        f"actual: {actual_start}~{actual_end}"
    )
    return _make_result(summary, pd.DataFrame(), passed, msg)


# ---------------------------------------------------------------------------
# B. Primary key & duplicate checks
# ---------------------------------------------------------------------------

def check_primary_keys(reader: DataReader,
                       start: Optional[str] = None,
                       end: Optional[str] = None,
                       n_examples: int = 20) -> dict:
    """
    B1 — Verify that [date_col, stock_id_col] is unique across the panel.

    Summary columns: [total_rows, n_duplicates, duplicate_pct]
    Detail: up to n_examples duplicate rows.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df    = reader.read_range(start=start, end=end, columns=[dc, ic])
    dupes = df[df.duplicated(subset=[dc, ic], keep=False)]

    summary = pd.DataFrame([{
        "total_rows":    len(df),
        "n_duplicates":  len(dupes),
        "duplicate_pct": round(len(dupes) / len(df) * 100, 4) if len(df) else 0,
    }])
    passed = len(dupes) == 0
    msg    = f"No duplicate [{dc}, {ic}] pairs." if passed else (
        f"{len(dupes)} duplicate rows found."
    )
    return _make_result(summary, dupes.head(n_examples), passed, msg)


# ---------------------------------------------------------------------------
# C. Missing value checks
# ---------------------------------------------------------------------------

def check_missing_by_column(reader: DataReader,
                             start: Optional[str] = None,
                             end: Optional[str] = None) -> dict:
    """
    C1 — Per-column missing rate across the full panel.

    Summary columns: [column, n_total, n_missing, missing_pct]
    sorted by missing_pct descending.
    """
    start, end = _start_end(reader, start, end)
    df    = reader.read_range(start=start, end=end)
    total = len(df)

    rows = [{
        "column":      col,
        "n_total":     total,
        "n_missing":   int(df[col].isnull().sum()),
        "missing_pct": round(df[col].isnull().mean() * 100, 4),
    } for col in df.columns]

    summary = (
        pd.DataFrame(rows)
          .sort_values("missing_pct", ascending=False)
          .reset_index(drop=True)
    )
    passed = bool((summary["missing_pct"] == 0).all())
    msg = "No missing values." if passed else (
        f"{(summary['missing_pct'] > 0).sum()} columns have missing values."
    )
    return _make_result(summary, pd.DataFrame(), passed, msg)


def check_missing_by_date(reader: DataReader,
                          start: Optional[str] = None,
                          end: Optional[str] = None,
                          focus_col: str = "ret") -> dict:
    """
    C2 — Per-date missing rate for focus_col (default: 'ret').

    Summary columns: [date, n_total, n_missing, missing_pct]
    Detail: dates where missing_pct > 5%.
    """
    start, end = _start_end(reader, start, end)
    dc  = _date_col(reader)
    df  = reader.read_range(start=start, end=end, columns=[dc, focus_col])

    summary = (
        df.groupby(dc)[focus_col]
          .agg(n_total="size", n_missing=lambda x: x.isnull().sum())
          .reset_index()
    )
    summary["missing_pct"] = (summary["n_missing"] / summary["n_total"] * 100).round(3)

    detail = summary[summary["missing_pct"] > 5].reset_index(drop=True)
    passed = len(detail) == 0
    msg = f"No dates with >5% missing '{focus_col}'." if passed else (
        f"{len(detail)} dates have >5% missing '{focus_col}'."
    )
    return _make_result(summary, detail, passed, msg)


def check_missing_by_stock(reader: DataReader,
                           start: Optional[str] = None,
                           end: Optional[str] = None,
                           focus_col: str = "ret",
                           threshold_pct: float = 20.0,
                           n_examples: int = 30) -> dict:
    """
    C3 — Per-stock missing rate for focus_col.

    Summary: distribution statistics of per-stock missing rates.
    Detail: top n_examples worst stocks.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df        = reader.read_range(start=start, end=end, columns=[dc, ic, focus_col])
    per_stock = (
        df.groupby(ic)[focus_col]
          .agg(n_obs="size", n_missing=lambda x: x.isnull().sum())
          .reset_index()
    )
    per_stock["missing_pct"] = (per_stock["n_missing"] / per_stock["n_obs"] * 100).round(3)

    stats         = per_stock["missing_pct"].describe().rename("value").reset_index()
    stats.columns = ["stat", "value"]
    flagged       = per_stock[per_stock["missing_pct"] > threshold_pct]
    detail        = per_stock.nlargest(n_examples, "missing_pct").reset_index(drop=True)

    passed = len(flagged) == 0
    msg = f"No stocks exceed {threshold_pct}% missing in '{focus_col}'." if passed else (
        f"{len(flagged)} stocks exceed {threshold_pct}% missing in '{focus_col}'."
    )
    return _make_result(stats, detail, passed, msg)


# ---------------------------------------------------------------------------
# D. Time axis & trading day alignment
# ---------------------------------------------------------------------------

def check_trading_day_alignment(reader: DataReader,
                                calendar: TradingCalendar,
                                start: Optional[str] = None,
                                end: Optional[str] = None) -> dict:
    """
    D1 — Check for:
        (a) dates in the data not in the trading calendar
        (b) trading days in the calendar missing from the data

    Summary columns: [check, count]
    Detail: example non-trading dates and missing trading days.
    """
    start, end = _start_end(reader, start, end)
    dc         = _date_col(reader)

    df         = reader.read_range(start=start, end=end, columns=[dc])
    data_dates = set(df[dc].unique())
    cal_set    = set(calendar.get_range(start, end))

    non_trading       = sorted(data_dates - cal_set)
    missing_from_data = sorted(cal_set - data_dates)

    summary = pd.DataFrame([
        {"check": "non_trading_days_in_data",      "count": len(non_trading)},
        {"check": "trading_days_missing_from_data", "count": len(missing_from_data)},
    ])
    detail = pd.DataFrame({
        "non_trading_days":     pd.Series([str(d.date()) for d in non_trading]),
        "missing_trading_days": pd.Series([str(d.date()) for d in missing_from_data]),
    })
    passed = len(non_trading) == 0 and len(missing_from_data) == 0
    msg = "Time axis fully aligned with trading calendar." if passed else (
        f"{len(non_trading)} non-trading dates in data; "
        f"{len(missing_from_data)} trading days missing."
    )
    return _make_result(summary, detail, passed, msg)


def check_daily_stock_count_stability(reader: DataReader,
                                      start: Optional[str] = None,
                                      end: Optional[str] = None) -> dict:
    """
    D2 — Count stocks per trading day; flag days with abnormal counts (|z|>2).

    Summary: descriptive stats of the daily stock count series.
    Detail: anomalous days.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, ic])

    daily = (
        df.groupby(dc)[ic]
          .nunique()
          .reset_index()
          .rename(columns={ic: "n_stocks"})
    )
    daily["rolling_mean"] = daily["n_stocks"].rolling(20, min_periods=5).mean()
    daily["rolling_std"]  = daily["n_stocks"].rolling(20, min_periods=5).std()
    daily["z_score"]      = (
        (daily["n_stocks"] - daily["rolling_mean"])
        / daily["rolling_std"].replace(0, np.nan)
    )

    summary       = daily["n_stocks"].describe().rename("value").reset_index()
    summary.columns = ["stat", "value"]
    detail        = daily[daily["z_score"].abs() > 2].reset_index(drop=True)
    passed        = len(detail) == 0
    msg = "Daily stock count is stable." if passed else (
        f"{len(detail)} days have abnormal stock counts (|z|>2)."
    )
    return _make_result(summary, detail, passed, msg)


# ---------------------------------------------------------------------------
# E. Price validity checks
# ---------------------------------------------------------------------------

def check_price_validity(reader: DataReader,
                         start: Optional[str] = None,
                         end: Optional[str] = None,
                         n_examples: int = 20) -> dict:
    """
    E1 — Check OHLC logical constraints:
        prc > 0, openprc > 0,
        high >= close, low <= close, high >= low.

    Summary columns: [check, n_violations, violation_pct]
    Detail: up to n_examples violating rows.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)
    price_cols = ["prc", "openprc", "askhi", "bidlo"]

    df    = reader.read_range(start=start, end=end, columns=[dc, ic] + price_cols)
    total = len(df)

    checks = {
        "prc_not_positive":     df["prc"]    <= 0,
        "openprc_not_positive": df["openprc"] <= 0,
        "high_lt_close":        df["askhi"]  <  df["prc"],
        "low_gt_close":         df["bidlo"]  >  df["prc"],
        "high_lt_low":          df["askhi"]  <  df["bidlo"],
    }

    rows, any_viol = [], pd.Series(False, index=df.index)
    for name, mask in checks.items():
        valid = mask & df[price_cols].notna().all(axis=1)
        count = int(valid.sum())
        rows.append({
            "check":         name,
            "n_violations":  count,
            "violation_pct": round(count / total * 100, 4),
        })
        any_viol = any_viol | valid

    summary = pd.DataFrame(rows)
    detail  = df[any_viol].head(n_examples).reset_index(drop=True)
    passed  = bool((summary["n_violations"] == 0).all())
    msg = "All OHLC constraints satisfied." if passed else (
        f"{any_viol.sum()} rows violate at least one OHLC constraint."
    )
    return _make_result(summary, detail, passed, msg)


def check_extreme_returns(reader: DataReader,
                          start: Optional[str] = None,
                          end: Optional[str] = None,
                          threshold: float = 0.5,
                          n_examples: int = 30) -> dict:
    """
    E2 — Identify returns with abs(ret) > threshold (default 50%).

    Summary columns: [threshold, n_extreme, extreme_pct, max_ret, min_ret]
    Detail: top n_examples extreme rows.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df      = reader.read_range(start=start, end=end,
                                columns=[dc, ic, "ret", "prc", "vol"])
    r       = df["ret"].dropna()
    extreme = df[df["ret"].abs() > threshold].copy()
    extreme["abs_ret"] = extreme["ret"].abs()
    extreme = extreme.sort_values("abs_ret", ascending=False)

    summary = pd.DataFrame([{
        "threshold":   threshold,
        "n_extreme":   len(extreme),
        "extreme_pct": round(len(extreme) / len(r) * 100, 4) if len(r) else 0,
        "max_ret":     float(r.max()) if len(r) else None,
        "min_ret":     float(r.min()) if len(r) else None,
    }])
    detail = extreme.drop(columns=["abs_ret"]).head(n_examples).reset_index(drop=True)
    passed = len(extreme) == 0
    msg = f"No returns exceed ±{threshold*100:.0f}%." if passed else (
        f"{len(extreme)} returns exceed ±{threshold*100:.0f}%."
    )
    return _make_result(summary, detail, passed, msg)


def check_return_distribution(reader: DataReader,
                               start: Optional[str] = None,
                               end: Optional[str] = None) -> dict:
    """
    E3 — Return distribution statistics year-by-year.

    Summary columns: [year, n_obs, mean, std, skew, kurt, p1, p99, pct_pos]
    """
    start, end = _start_end(reader, start, end)
    dc         = _date_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, "ret"])
    df["year"] = df[dc].dt.year

    rows = []
    for year, grp in df.groupby("year"):
        r = grp["ret"].dropna()
        rows.append({
            "year":    year,
            "n_obs":   len(r),
            "mean":    round(r.mean(), 6),
            "std":     round(r.std(),  6),
            "skew":    round(r.skew(), 4),
            "kurt":    round(r.kurt(), 4),
            "p1":      round(r.quantile(0.01), 6),
            "p99":     round(r.quantile(0.99), 6),
            "pct_pos": round((r > 0).mean() * 100, 2),
        })

    summary = pd.DataFrame(rows)
    msg = f"Return distribution computed for {len(summary)} years."
    return _make_result(summary, summary.copy(), True, msg)


def check_stale_prices(reader: DataReader,
                       start: Optional[str] = None,
                       end: Optional[str] = None,
                       max_consecutive_flat: int = 5,
                       n_examples: int = 20) -> dict:
    """
    E4 — Detect stocks with >= max_consecutive_flat identical closing prices.

    Summary columns: [n_stale_episodes, affected_stocks]
    Detail: up to n_examples episodes.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, ic, "prc"])
    df = df.sort_values([ic, dc])

    episodes = []
    for stock, grp in df.groupby(ic):
        grp    = grp.reset_index(drop=True)
        prices = grp["prc"].values
        dates  = grp[dc].values
        i = 0
        while i < len(prices):
            j = i + 1
            while j < len(prices) and prices[j] == prices[i] and not np.isnan(prices[i]):
                j += 1
            if j - i >= max_consecutive_flat:
                episodes.append({
                    ic:            stock,
                    "start_date":  pd.Timestamp(dates[i]).date(),
                    "end_date":    pd.Timestamp(dates[j-1]).date(),
                    "n_flat_days": j - i,
                    "price":       prices[i],
                })
            i = j

    detail  = (
        pd.DataFrame(episodes)
          .sort_values("n_flat_days", ascending=False)
          .head(n_examples)
          .reset_index(drop=True)
        if episodes else pd.DataFrame()
    )
    summary = pd.DataFrame([{
        "n_stale_episodes":              len(episodes),
        "affected_stocks":               len({e[ic] for e in episodes}),
        "max_consecutive_flat_threshold": max_consecutive_flat,
    }])
    passed = len(episodes) == 0
    msg = f"No stale price episodes (>={max_consecutive_flat} flat days)." if passed else (
        f"{len(episodes)} stale episodes across {summary['affected_stocks'].iloc[0]} stocks."
    )
    return _make_result(summary, detail, passed, msg)


# ---------------------------------------------------------------------------
# F. Volume & liquidity checks
# ---------------------------------------------------------------------------

def check_zero_volume(reader: DataReader,
                      start: Optional[str] = None,
                      end: Optional[str] = None) -> dict:
    """
    F1 — Monthly zero-volume rate.

    Summary columns: [year_month, n_total, n_zero_vol, zero_vol_pct]
    Detail: months where zero_vol_pct > 1%.
    """
    start, end = _start_end(reader, start, end)
    dc         = _date_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, "vol"])
    df["year_month"] = df[dc].dt.to_period("M")

    summary = (
        df.groupby("year_month")["vol"]
          .agg(n_total="size", n_zero_vol=lambda x: (x == 0).sum())
          .reset_index()
    )
    summary["zero_vol_pct"] = (summary["n_zero_vol"] / summary["n_total"] * 100).round(3)

    detail = summary[summary["zero_vol_pct"] > 1].reset_index(drop=True)
    passed = len(detail) == 0
    msg = "Zero-volume rate <1% in all months." if passed else (
        f"{len(detail)} months have >1% zero-volume rows."
    )
    return _make_result(summary, detail, passed, msg)


def check_liquidity_distribution(reader: DataReader,
                                  start: Optional[str] = None,
                                  end: Optional[str] = None) -> dict:
    """
    F2 — Annual dollar volume distribution.

    Summary columns: [year, n_obs, p10, p25, median, p75, p90, mean]
    """
    start, end = _start_end(reader, start, end)
    dc         = _date_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, "prc", "vol"])
    df["dollar_vol"] = df["prc"] * df["vol"]
    df["year"]       = df[dc].dt.year

    rows = []
    for year, grp in df.groupby("year"):
        dv = grp["dollar_vol"].dropna()
        rows.append({
            "year":   year,
            "n_obs":  len(dv),
            "p10":    round(dv.quantile(0.10), 0),
            "p25":    round(dv.quantile(0.25), 0),
            "median": round(dv.median(), 0),
            "p75":    round(dv.quantile(0.75), 0),
            "p90":    round(dv.quantile(0.90), 0),
            "mean":   round(dv.mean(), 0),
        })

    summary = pd.DataFrame(rows)
    msg = "Liquidity distribution computed. Review median column for trends."
    return _make_result(summary, summary.copy(), True, msg)


def check_turnover_anomalies(reader: DataReader,
                              start: Optional[str] = None,
                              end: Optional[str] = None,
                              max_turnover: float = 1.0,
                              n_examples: int = 20) -> dict:
    """
    F3 — Rows where turnover > max_turnover (default 100%).

    Summary columns: [n_total, n_anomalies, anomaly_pct]
    Detail: top n_examples anomalous rows.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df    = reader.read_range(start=start, end=end,
                              columns=[dc, ic, "turnover", "vol", "shrout"])
    valid = df["turnover"].dropna()
    anom  = df[df["turnover"] > max_turnover]

    summary = pd.DataFrame([{
        "n_total":     len(valid),
        "n_anomalies": len(anom),
        "anomaly_pct": round(len(anom) / len(valid) * 100, 4) if len(valid) else 0,
    }])
    detail = anom.head(n_examples).reset_index(drop=True)
    passed = len(anom) == 0
    msg = f"No turnover > {max_turnover*100:.0f}%." if passed else (
        f"{len(anom)} rows with turnover > {max_turnover*100:.0f}%."
    )
    return _make_result(summary, detail, passed, msg)


# ---------------------------------------------------------------------------
# G. Cross-sectional structure & stability
# ---------------------------------------------------------------------------

def check_cross_section_stability(reader: DataReader,
                                   start: Optional[str] = None,
                                   end: Optional[str] = None) -> dict:
    """G1 — Alias for check_daily_stock_count_stability."""
    return check_daily_stock_count_stability(reader, start, end)


def check_universe_entry_exit(reader: DataReader,
                               start: Optional[str] = None,
                               end: Optional[str] = None) -> dict:
    """
    G2 — Monthly universe entry/exit counts.

    Summary columns: [year_month, n_stocks, n_entered, n_exited, turnover_pct]
    Detail: months with turnover_pct > 20%.
    """
    start, end = _start_end(reader, start, end)
    ic         = _id_col(reader)

    univ = reader.read_universe(start=start, end=end)
    if univ.empty:
        return _make_result(pd.DataFrame(), pd.DataFrame(), False, "No universe data.")

    univ["year_month"] = pd.to_datetime(univ[reader._ucfg.date_col]).dt.to_period("M")
    months, rows, prev = sorted(univ["year_month"].unique()), [], set()

    for month in months:
        curr     = set(univ[univ["year_month"] == month][ic])
        entered  = curr - prev
        exited   = prev - curr
        rows.append({
            "year_month":   str(month),
            "n_stocks":     len(curr),
            "n_entered":    len(entered),
            "n_exited":     len(exited),
            "turnover_pct": round((len(entered) + len(exited)) / max(len(curr), 1) * 100, 2),
        })
        prev = curr

    summary = pd.DataFrame(rows)
    detail  = summary[summary["turnover_pct"] > 20].reset_index(drop=True)
    passed  = len(detail) == 0
    msg = "Universe turnover within normal bounds (<20%/month)." if passed else (
        f"{len(detail)} months have >20% universe turnover."
    )
    return _make_result(summary, detail, passed, msg)


def check_stock_coverage_per_year(reader: DataReader,
                                   start: Optional[str] = None,
                                   end: Optional[str] = None,
                                   min_coverage: float = 0.9) -> dict:
    """
    G3 — Per-stock trading day coverage fraction by year.

    Summary: distribution of coverage percentages.
    Detail: worst 30 stock-year pairs.
    """
    start, end = _start_end(reader, start, end)
    dc, ic     = _date_col(reader), _id_col(reader)

    df = reader.read_range(start=start, end=end, columns=[dc, ic])
    df["year"] = df[dc].dt.year

    rows = []
    for year, grp in df.groupby("year"):
        total = grp[dc].nunique()
        cov   = (
            grp.groupby(ic)[dc]
               .nunique()
               .reset_index()
               .rename(columns={dc: "n_days"})
        )
        cov["year"]         = year
        cov["total_days"]   = total
        cov["coverage_pct"] = cov["n_days"] / total * 100
        rows.append(cov)

    all_cov = pd.concat(rows, ignore_index=True)
    flagged = all_cov[all_cov["coverage_pct"] < min_coverage * 100]

    stats         = all_cov["coverage_pct"].describe().rename("value").reset_index()
    stats.columns = ["stat", "value"]
    detail        = all_cov.nsmallest(30, "coverage_pct").reset_index(drop=True)

    passed = len(flagged) == 0
    msg = f"All stocks have ≥{min_coverage*100:.0f}% coverage." if passed else (
        f"{len(flagged)} stock-year pairs below {min_coverage*100:.0f}% coverage."
    )
    return _make_result(stats, detail, passed, msg)


# ---------------------------------------------------------------------------
# H. Read idempotency check
# ---------------------------------------------------------------------------

def check_read_idempotency(reader: DataReader,
                           sample_dates: list[str]) -> dict:
    """
    H1 — Verify that calling read_one_day() twice for the same date
    returns identical results (row count, stock set, ret sum, vol sum).

    Summary columns: [date, rows_1, rows_2, rows_match,
                      stocks_match, ret_match, vol_match]
    Detail: dates where any check fails.
    """
    ic   = _id_col(reader)
    rows = []

    for date_str in sample_dates:
        df1 = reader.read_one_day(date_str)
        df2 = reader.read_one_day(date_str)

        ret1 = df1["ret"].sum() if "ret" in df1.columns else np.nan
        ret2 = df2["ret"].sum() if "ret" in df2.columns else np.nan
        vol1 = df1["vol"].sum() if "vol" in df1.columns else np.nan
        vol2 = df2["vol"].sum() if "vol" in df2.columns else np.nan

        rows.append({
            "date":         date_str,
            "rows_1":       len(df1),
            "rows_2":       len(df2),
            "rows_match":   len(df1) == len(df2),
            "stocks_match": set(df1[ic]) == set(df2[ic]) if ic in df1.columns else False,
            "ret_match":    abs(ret1 - ret2) < 1e-6,
            "vol_match":    abs(vol1 - vol2) < 1e-6,
        })

    summary = pd.DataFrame(rows)
    detail  = summary[
        ~(summary["rows_match"] & summary["stocks_match"] &
          summary["ret_match"]  & summary["vol_match"])
    ].reset_index(drop=True)

    passed = len(detail) == 0
    msg = "read_one_day() is idempotent across all sample dates." if passed else (
        f"{len(detail)} dates return inconsistent results across two reads."
    )
    return _make_result(summary, detail, passed, msg)


# ---------------------------------------------------------------------------
# Full audit orchestrator
# ---------------------------------------------------------------------------

def run_full_audit(reader: DataReader,
                   calendar: TradingCalendar,
                   start: Optional[str] = None,
                   end: Optional[str] = None,
                   sample_dates: Optional[list[str]] = None) -> dict[str, dict]:
    """
    Run all raw data EDA checks and return a nested dict of results.

    Args:
        reader:       DataReader instance
        calendar:     TradingCalendar instance
        start:        Start date (default: cfg.start_date)
        end:          End date   (default: cfg.end_date)
        sample_dates: Date strings for idempotency check H1

    Returns:
        dict[check_name -> result_dict]
        Each result_dict has keys: summary, detail, passed, message

    Usage:
        results = run_full_audit(reader, calendar,
                                 start="2010-01-01", end="2015-12-31")
        for name, r in results.items():
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {name}: {r['message']}")
    """
    start, end = _start_end(reader, start, end)
    results: dict[str, dict] = {}

    logger.info("=== Raw data audit: %s to %s ===", start, end)

    # A — Coverage
    results["A1_file_coverage"]         = check_file_coverage(reader, calendar, start, end)
    results["A2_universe_coverage"]     = check_universe_file_coverage(reader, start, end)
    results["A3_date_range_consistent"] = check_date_range_consistency(reader, calendar, start, end)

    # B — Primary keys
    results["B1_primary_keys"]          = check_primary_keys(reader, start, end)

    # C — Missing values
    results["C1_missing_by_column"]     = check_missing_by_column(reader, start, end)
    results["C2_missing_ret_by_date"]   = check_missing_by_date(reader, start, end)
    results["C3_missing_ret_by_stock"]  = check_missing_by_stock(reader, start, end)

    # D — Time alignment
    results["D1_trading_day_alignment"] = check_trading_day_alignment(reader, calendar, start, end)
    results["D2_stock_count_stability"] = check_daily_stock_count_stability(reader, start, end)

    # E — Price quality
    results["E1_price_validity"]         = check_price_validity(reader, start, end)
    results["E2_extreme_returns"]        = check_extreme_returns(reader, start, end)
    results["E3_return_distribution"]    = check_return_distribution(reader, start, end)
    results["E4_stale_prices"]           = check_stale_prices(reader, start, end)

    # F — Volume / liquidity
    results["F1_zero_volume"]            = check_zero_volume(reader, start, end)
    results["F2_liquidity_distribution"] = check_liquidity_distribution(reader, start, end)
    results["F3_turnover_anomalies"]     = check_turnover_anomalies(reader, start, end)

    # G — Cross-section
    results["G1_cross_section_stability"] = check_cross_section_stability(reader, start, end)
    results["G2_universe_entry_exit"]     = check_universe_entry_exit(reader, start, end)
    results["G3_stock_coverage"]          = check_stock_coverage_per_year(reader, start, end)

    # H — Idempotency
    if sample_dates:
        results["H1_read_idempotency"] = check_read_idempotency(reader, sample_dates)

    logger.info("=== Audit complete — %d checks ===", len(results))
    for name, r in results.items():
        logger.info("[%s] %s: %s", "PASS" if r[_PASSED] else "FAIL", name, r[_MSG])

    return results