"""
src/training/metrics.py
-----------------------
Evaluation metrics for the cross-sectional return prediction pipeline.

All metrics are computed cross-sectionally (per date) and then aggregated.
Inputs are aligned prediction / label Series with a matching meta DataFrame
that carries date and stock_id information.

Public API:
    compute_metrics(y_true, y_pred, meta, cfg, date_col, stock_id_col)
        -> MetricsResult

MetricsResult contains:
    summary : dict  — scalar aggregates (ic_mean, icir, ...)
    daily   : pd.DataFrame — per-day IC / Rank IC series (for plotting)

Supported metrics (controlled by MetricsCfg in experiment yaml):
    ic                : Pearson or Spearman corr(pred, true) per day
    rank_ic           : Spearman corr(pred, true) per day
    icir              : IC mean / IC std  (rolling or full-sample)
    rank_icir         : Rank IC mean / Rank IC std
    top_bottom_return : mean(true | top q%) - mean(true | bottom q%) per day
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config_schemas import MetricsCfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MetricsResult:
    """
    Holds both scalar summary stats and per-day series.

    summary: dict with keys matching the MetricsCfg active metrics.
             Always contains n_days regardless of config.
    daily:   DataFrame with columns [date, ic, rank_ic, top_bottom_return]
             Only columns for active metrics are populated.
    """
    summary: dict = field(default_factory=dict)
    daily:   pd.DataFrame = field(default_factory=pd.DataFrame)


# ---------------------------------------------------------------------------
# Per-day helpers
# ---------------------------------------------------------------------------

def _pearson_ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Pearson correlation, returns NaN if insufficient data."""
    if len(y_true) < 3:
        return np.nan
    r, _ = stats.pearsonr(y_true, y_pred)
    return float(r)


def _spearman_ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Spearman rank correlation, returns NaN if insufficient data."""
    if len(y_true) < 3:
        return np.nan
    r, _ = stats.spearmanr(y_true, y_pred)
    return float(r)


def _top_bottom_return(
    y_true: pd.Series,
    y_pred: pd.Series,
    quantile: float,
) -> float:
    """
    Mean return of top-q% predicted stocks minus bottom-q% predicted stocks.
    Returns NaN if insufficient stocks for quantile split.
    """
    n = len(y_pred)
    k = max(1, int(np.floor(n * quantile)))
    if k * 2 >= n:
        return np.nan

    ranked = y_pred.rank(method="first")
    top    = y_true[ranked > (n - k)].mean()
    bottom = y_true[ranked <= k].mean()
    return float(top - bottom)


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true:      pd.Series,
    y_pred:      np.ndarray,
    meta:        pd.DataFrame,
    cfg:         MetricsCfg,
    date_col:    str = "date",
    stock_id_col: str = "permno",
) -> MetricsResult:
    """
    Compute all active metrics for a set of predictions.

    Args:
        y_true:       True labels, aligned with y_pred and meta.
        y_pred:       Model predictions (numpy array).
        meta:         DataFrame with [date, stock_id] columns.
        cfg:          MetricsCfg from experiment yaml.
        date_col:     Column name for date in meta.
        stock_id_col: Column name for stock id in meta.

    Returns:
        MetricsResult with summary dict and daily DataFrame.
    """
    df = meta[[date_col]].copy()
    df["y_true"] = y_true.values
    df["y_pred"] = y_pred

    ic_method = cfg.ic.method if cfg.ic.active else "pearson"

    # --- per-day computation ---
    daily_records = []

    for date, grp in df.groupby(date_col):
        rec = {date_col: date}
        yt  = grp["y_true"]
        yp  = grp["y_pred"]

        if cfg.ic.active:
            if ic_method == "spearman":
                rec["ic"] = _spearman_ic(yt, yp)
            else:
                rec["ic"] = _pearson_ic(yt, yp)

        if cfg.rank_ic.active:
            rec["rank_ic"] = _spearman_ic(yt, yp)

        if cfg.top_bottom_return.active:
            rec["top_bottom_return"] = _top_bottom_return(
                yt, yp, cfg.top_bottom_return.quantile or 0.2
            )

        daily_records.append(rec)

    daily = pd.DataFrame(daily_records)
    if date_col in daily.columns:
        daily = daily.sort_values(date_col).reset_index(drop=True)

    # --- aggregate to summary ---
    summary: dict = {"n_days": len(daily)}

    if cfg.ic.active and "ic" in daily.columns:
        ic_series = daily["ic"].dropna()
        summary["ic_mean"] = float(ic_series.mean())
        summary["ic_std"]  = float(ic_series.std())

    if cfg.rank_ic.active and "rank_ic" in daily.columns:
        ric_series = daily["rank_ic"].dropna()
        summary["rank_ic_mean"] = float(ric_series.mean())
        summary["rank_ic_std"]  = float(ric_series.std())

    if cfg.icir.active and "ic" in daily.columns:
        ic_series = daily["ic"].dropna()
        ic_std    = ic_series.std()
        summary["icir"] = float(ic_series.mean() / ic_std) if ic_std > 0 else np.nan

        # Rolling ICIR (annualised window)
        w = cfg.icir.rolling_window or 63
        rolling_mean = ic_series.rolling(w, min_periods=w // 2).mean()
        rolling_std  = ic_series.rolling(w, min_periods=w // 2).std()
        rolling_icir = rolling_mean / rolling_std.replace(0, np.nan)
        summary["icir_rolling_mean"] = float(rolling_icir.mean())

    if cfg.rank_icir.active and "rank_ic" in daily.columns:
        ric_series = daily["rank_ic"].dropna()
        ric_std    = ric_series.std()
        summary["rank_icir"] = float(ric_series.mean() / ric_std) if ric_std > 0 else np.nan

        w = cfg.rank_icir.rolling_window or 63
        rolling_mean = ric_series.rolling(w, min_periods=w // 2).mean()
        rolling_std  = ric_series.rolling(w, min_periods=w // 2).std()
        rolling_rank_icir = rolling_mean / rolling_std.replace(0, np.nan)
        summary["rank_icir_rolling_mean"] = float(rolling_rank_icir.mean())

    if cfg.top_bottom_return.active and "top_bottom_return" in daily.columns:
        tbr = daily["top_bottom_return"].dropna()
        summary["top_bottom_return_mean"]            = float(tbr.mean())
        summary["top_bottom_return_std"]             = float(tbr.std())
        summary["top_bottom_return_mean_annualized"] = float(tbr.mean() * 252)

    logger.info(
        "Metrics | n_days=%d | ic_mean=%.4f | icir=%.4f | rank_ic_mean=%.4f | rank_icir=%.4f",
        summary.get("n_days", 0),
        summary.get("ic_mean",      np.nan),
        summary.get("icir",         np.nan),
        summary.get("rank_ic_mean", np.nan),
        summary.get("rank_icir",    np.nan),
    )

    return MetricsResult(summary=summary, daily=daily)