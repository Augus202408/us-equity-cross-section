"""
src/analysis/signal.py
-----------------------
Stage 1: Signal Validation

Functions:
    compute_ic_series        : per-day IC and Rank IC (label_rel)
    compute_rolling_ic       : rolling window IC
    compute_yearly_ic        : year-by-year IC summary
    compute_downsampled_ic   : non-overlapping IC (every N days)
    compute_ic_decay         : IC at t+1, t+2, ... t+H horizons
    compute_group_monotonicity: quantile group mean returns

All functions return DataFrames suitable for plotting or saving.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pearson(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    if mask.sum() < 3:
        return np.nan
    return float(stats.pearsonr(a[mask], b[mask])[0])


def _spearman(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    if mask.sum() < 3:
        return np.nan
    return float(stats.spearmanr(a[mask], b[mask])[0])


# ---------------------------------------------------------------------------
# Per-day IC
# ---------------------------------------------------------------------------

def compute_ic_series(
    df:          pd.DataFrame,
    date_col:    str = "date",
    pred_col:    str = "y_pred",
    ret_col:     str = "demean_ret",
    stock_col:   str = "permno",
) -> pd.DataFrame:
    """
    Compute per-day Pearson IC and Rank IC.

    Uses demean_ret (label_rel_Nd) for IC — correct for signal validation.

    Returns DataFrame: [date, ic, rank_ic, n_stocks]
    """
    records = []
    for date, grp in df.groupby(date_col):
        pred = grp[pred_col]
        ret  = grp[ret_col]
        records.append({
            date_col:   date,
            "ic":       _pearson(pred, ret),
            "rank_ic":  _spearman(pred, ret),
            "n_stocks": grp[stock_col].nunique(),
        })

    result = pd.DataFrame(records).sort_values(date_col).reset_index(drop=True)

    ic_mean     = result["ic"].mean()
    ic_std      = result["ic"].std()
    rank_ic_mean = result["rank_ic"].mean()
    icir        = ic_mean / ic_std if ic_std > 0 else np.nan

    logger.info(
        "IC series | n_days=%d | ic_mean=%.4f | icir=%.4f | rank_ic_mean=%.4f",
        len(result), ic_mean, icir, rank_ic_mean,
    )

    return result


# ---------------------------------------------------------------------------
# Rolling IC
# ---------------------------------------------------------------------------

def compute_rolling_ic(
    ic_series:  pd.DataFrame,
    window:     int = 63,
    date_col:   str = "date",
) -> pd.DataFrame:
    """
    Rolling mean IC and Rank IC over a window of trading days.

    Returns DataFrame: [date, rolling_ic, rolling_rank_ic, rolling_icir]
    """
    df = ic_series.copy().sort_values(date_col).reset_index(drop=True)
    mp = max(1, window // 2)

    df["rolling_ic"]       = df["ic"].rolling(window, min_periods=mp).mean()
    df["rolling_rank_ic"]  = df["rank_ic"].rolling(window, min_periods=mp).mean()
    rolling_std            = df["ic"].rolling(window, min_periods=mp).std()
    df["rolling_icir"]     = df["rolling_ic"] / rolling_std.replace(0, np.nan)

    return df[[date_col, "rolling_ic", "rolling_rank_ic", "rolling_icir"]]


# ---------------------------------------------------------------------------
# Yearly IC
# ---------------------------------------------------------------------------

def compute_yearly_ic(
    ic_series: pd.DataFrame,
    date_col:  str = "date",
) -> pd.DataFrame:
    """
    Year-by-year IC summary.

    Returns DataFrame: [year, ic_mean, ic_std, icir, rank_ic_mean, n_days]
    """
    df = ic_series.copy()
    df["year"] = pd.to_datetime(df[date_col]).dt.year

    records = []
    for year, grp in df.groupby("year"):
        ic_mean  = grp["ic"].mean()
        ic_std   = grp["ic"].std()
        records.append({
            "year":         year,
            "ic_mean":      round(ic_mean, 4),
            "ic_std":       round(ic_std, 4),
            "icir":         round(ic_mean / ic_std, 4) if ic_std > 0 else np.nan,
            "rank_ic_mean": round(grp["rank_ic"].mean(), 4),
            "n_days":       len(grp),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Downsampled IC (non-overlapping)
# ---------------------------------------------------------------------------

def compute_downsampled_ic(
    df:           pd.DataFrame,
    freq:         int = 3,
    date_col:     str = "date",
    pred_col:     str = "y_pred",
    ret_col:      str = "demean_ret",
    stock_col:    str = "permno",
) -> pd.DataFrame:
    """
    Compute IC on every-N-day non-overlapping sample.
    Eliminates autocorrelation from overlapping returns.

    Strategy: sort all unique dates, take every freq-th date.

    Returns DataFrame: [date, ic, rank_ic] — fewer rows than full IC series.
    """
    all_dates = sorted(df[date_col].unique())
    sampled   = all_dates[::freq]

    sub = df[df[date_col].isin(sampled)]
    result = compute_ic_series(sub, date_col, pred_col, ret_col, stock_col)

    ic_mean  = result["ic"].mean()
    ic_std   = result["ic"].std()
    icir     = ic_mean / ic_std if ic_std > 0 else np.nan

    logger.info(
        "Downsampled IC (freq=%d) | n_days=%d | ic_mean=%.4f | icir=%.4f",
        freq, len(result), ic_mean, icir,
    )

    return result


# ---------------------------------------------------------------------------
# IC Decay
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# IC Decay (marginal)
# ---------------------------------------------------------------------------

def compute_ic_decay(
    df:              pd.DataFrame,
    marginal_dir:    Path,
    horizons:        list[int],
    date_col:        str = "date",
    pred_col:        str = "y_pred",
    stock_col:       str = "permno",
) -> pd.DataFrame:
    """
    Compute marginal IC at each forward horizon H:
        IC_decay(H) = mean over t of corr(pred_t, ret_{t+H})

    ret_{t+H} is the single-day return of the H-th trading day after t,
    loaded from data/interim/returns/marginal/marginal_YYYYMMDD.parquet.

    This is the correct IC decay definition — measures how fast the signal's
    edge on MARGINAL (not cumulative) future returns decays with horizon.

    Args:
        df:           Analysis DataFrame with [date, permno, y_pred].
        marginal_dir: Path to data/interim/returns/marginal/.
        horizons:     List of lags to evaluate, e.g. [1,2,3,4,5,7,10,15,20].
        date_col:     Date column name.
        pred_col:     Prediction column name.
        stock_col:    Stock ID column name.

    Returns:
        DataFrame: [horizon, ic_mean, ic_std, rank_ic_mean, n_days]
    """
    marginal_dir = Path(marginal_dir)
    dates        = sorted(df[date_col].unique())
    records      = []

    for h in horizons:
        col_name = f"ret_{h}d"
        ic_vals  = []
        ric_vals = []

        for date in dates:
            fpath = marginal_dir / f"marginal_{pd.Timestamp(date).strftime('%Y%m%d')}.parquet"
            if not fpath.exists():
                continue
            try:
                mdf = pd.read_parquet(fpath, columns=[stock_col, col_name])
            except Exception:
                continue

            # Merge with predictions on this date
            pred_day = df[df[date_col] == date][[stock_col, pred_col]]
            merged   = pred_day.merge(mdf, on=stock_col, how="inner")
            merged   = merged.dropna(subset=[pred_col, col_name])

            if len(merged) < 10:
                continue

            ic_vals.append(_pearson(merged[pred_col],  merged[col_name]))
            ric_vals.append(_spearman(merged[pred_col], merged[col_name]))

        ic_s  = pd.Series(ic_vals).dropna()
        ric_s = pd.Series(ric_vals).dropna()

        records.append({
            "horizon":      h,
            "ic_mean":      round(float(ic_s.mean()),  4) if len(ic_s) > 0 else float("nan"),
            "ic_std":       round(float(ic_s.std()),   4) if len(ic_s) > 0 else float("nan"),
            "rank_ic_mean": round(float(ric_s.mean()), 4) if len(ric_s) > 0 else float("nan"),
            "n_days":       len(ic_s),
        })

        logger.info(
            "IC decay | horizon=%2d | ic_mean=%.4f | rank_ic_mean=%.4f | n_days=%d",
            h,
            records[-1]["ic_mean"],
            records[-1]["rank_ic_mean"],
            records[-1]["n_days"],
        )

    return pd.DataFrame(records).sort_values("horizon").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Group monotonicity
# ---------------------------------------------------------------------------

def compute_group_returns(
    df:        pd.DataFrame,
    n_groups:  int = 5,
    date_col:  str = "date",
    pred_col:  str = "y_pred",
    ret_col:   str = "raw_ret",
) -> pd.DataFrame:
    """
    Assign stocks to quantile groups by y_pred each day,
    compute mean raw_ret per group per day, then aggregate.

    Returns DataFrame: [group, ret_mean, ret_std, ret_annualized]
    where group is 1 (lowest pred) to n_groups (highest pred).
    """
    records = []
    for date, grp in df.groupby(date_col):
        grp = grp.dropna(subset=[pred_col, ret_col])
        if len(grp) < n_groups:
            continue
        grp = grp.copy()
        grp["group"] = pd.qcut(
            grp[pred_col], q=n_groups,
            labels=range(1, n_groups + 1),
            duplicates="drop",
        )
        for g, sub in grp.groupby("group", observed = True):
            records.append({"date": date, "group": g, "ret": sub[ret_col].mean()})

    daily = pd.DataFrame(records)
    if daily.empty:
        return pd.DataFrame()

    summary = (
        daily.groupby("group")["ret"]
        .agg(ret_mean="mean", ret_std="std", n_days="count")
        .reset_index()
    )
    summary["ret_annualized"] = summary["ret_mean"] * 252

    return summary


def compute_group_cumret(
    df:        pd.DataFrame,
    n_groups:  int = 5,
    date_col:  str = "date",
    pred_col:  str = "y_pred",
    ret_col:   str = "raw_ret",
) -> pd.DataFrame:
    """
    Daily cumulative return per quantile group.

    Returns DataFrame: [date, group_1, group_2, ..., group_N]
    """
    records = []
    for date, grp in df.groupby(date_col):
        grp = grp.dropna(subset=[pred_col, ret_col]).copy()
        if len(grp) < n_groups:
            continue
        grp["group"] = pd.qcut(
            grp[pred_col], q=n_groups,
            labels=range(1, n_groups + 1),
            duplicates="drop",
        )
        row = {"date": date}
        for g, sub in grp.groupby("group", observed = True):
            row[f"group_{g}"] = sub[ret_col].mean()
        records.append(row)

    daily = pd.DataFrame(records).sort_values(date_col).reset_index(drop=True)
    group_cols = [c for c in daily.columns if c.startswith("group_")]
    daily[group_cols] = (1 + daily[group_cols]).cumprod()

    return daily