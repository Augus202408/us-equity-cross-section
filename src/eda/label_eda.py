"""
label_eda.py
============
Label EDA utility function library.
 
Design principles:
  - compute_* : pure data computation, no plotting, returns DataFrame / Series / dict
  - plot_*    : pure plotting, accepts computed results, does not read files
  - Single-scan principle: compute_cross_section_stats computes all cross-sectional
    statistics in a single file I/O pass
 
Dependencies: pandas, numpy, matplotlib, seaborn, scipy, statsmodels
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as scipy_stats
from statsmodels.graphics.tsaplots import plot_acf

# ─────────────────────────────────────────────────────────────────────────────
# Global default parameters
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_HORIZONS: List[str] = ["1d", "3d", "5d", "10d", "20d"]
DEFAULT_LABEL_REL_COLS: List[str] = [f"label_rel_{h}" for h in DEFAULT_HORIZONS]
DEFAULT_FWD_RET_COLS: List[str] = [f"fwd_ret_{h}" for h in DEFAULT_HORIZONS]
DEFAULT_IS_CLIP_COLS: List[str] = [f"is_clip_{h}" for h in DEFAULT_HORIZONS]
DEFAULT_LABEL_RANK_COLS: List[str] = [f"label_rank_{h}" for h in DEFAULT_HORIZONS]
DEFAULT_QUANTILE_COLS: List[str] = ["quantile_3d_5g", "quantile_5d_5g"]

# Unified color palette: one color per horizon
_HORIZON_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
_HORIZON_COLOR_MAP: Dict[str, str] = dict(zip(DEFAULT_HORIZONS, _HORIZON_PALETTE))


def _date_from_path(p: Path) -> str:
    """Parse date string from filename label_YYYYMMDD.parquet."""
    return p.stem.replace("label_", "")


def _read_parquet_cols(path: Path, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Read parquet file, optionally loading only specified columns to save memory."""
    if cols is not None:
        return pd.read_parquet(path, columns=cols)
    return pd.read_parquet(path)


# =============================================================================
# Section 1: Sample Structure Check
# =============================================================================

def compute_daily_counts(files: List[Path]) -> pd.Series:
    """
    Count the number of stocks in the cross-section for each day.
 
    Parameters
    ----------
    files : list of Path
        List of parquet files sorted by date.
 
    Returns
    -------
    pd.Series
        index = date string, value = number of stocks on that day.
    """
    records = {}
    for f in files:
        df = _read_parquet_cols(f, cols=["permno"])
        records[_date_from_path(f)] = len(df)
    return pd.Series(records, name="daily_count")


def plot_daily_counts(daily_counts: pd.Series) -> None:
    """
    Plot daily stock counts: time series line chart (top) + histogram (bottom).
 
    Parameters
    ----------
    daily_counts : pd.Series
        Output of compute_daily_counts.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 7),
                             gridspec_kw={"height_ratios": [2, 1]})

    # Time series line chart
    ax0 = axes[0]
    ax0.plot(range(len(daily_counts)), daily_counts.values, linewidth=0.8,
             color="#4C72B0", alpha=0.9)
    ax0.axhline(daily_counts.mean(), color="crimson", linestyle="--",
                linewidth=1, label=f"Mean = {daily_counts.mean():.0f}")
    _set_date_xticks(ax0, daily_counts.index, n_ticks=10)
    ax0.set_title("Daily Cross-Sectional Stock Count (Time Series)", fontsize=13)
    ax0.set_ylabel("# Stocks")
    ax0.legend(fontsize=9)
    ax0.grid(axis="y", alpha=0.3)

    # Histogram
    ax1 = axes[1]
    ax1.hist(daily_counts.values, bins=40, color="#4C72B0", alpha=0.75,
             edgecolor="white", linewidth=0.4)
    ax1.set_title("Distribution of Daily Stock Count", fontsize=11)
    ax1.set_xlabel("# Stocks")
    ax1.set_ylabel("Frequency")
    ax1.grid(axis="y", alpha=0.3)

    # Descriptive statistics annotation
    desc = daily_counts.describe()
    stats_text = (f"min={desc['min']:.0f}  max={desc['max']:.0f}\n"
                  f"mean={desc['mean']:.0f}  std={desc['std']:.1f}")
    ax1.text(0.98, 0.95, stats_text, transform=ax1.transAxes,
             va="top", ha="right", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 2: Forward Return Distribution Check
# =============================================================================

def compute_fwd_ret_all(
    files: List[Path],
    horizons: List[str] = DEFAULT_HORIZONS,
) -> Dict[str, pd.Series]:
    """
    Concatenate fwd_ret across all dates to obtain the full distribution.
 
    Parameters
    ----------
    files : list of Path
    horizons : list of str
 
    Returns
    -------
    dict : {horizon -> pd.Series of all fwd_ret values}
    """
    cols = [f"fwd_ret_{h}" for h in horizons]
    buckets: Dict[str, List[pd.Series]] = {h: [] for h in horizons}

    for f in files:
        df = _read_parquet_cols(f, cols=cols)
        for h in horizons:
            buckets[h].append(df[f"fwd_ret_{h}"])

    return {h: pd.concat(buckets[h], ignore_index=True) for h in horizons}


def plot_fwd_ret_distribution(
    fwd_ret_dict: Dict[str, pd.Series],
    clip_pct: float = 0.001,
) -> None:
    """
    Histogram of fwd_ret distributions for each horizon (5 subplots side by side).
    Automatically trims clip_pct from each tail to reveal the main distribution shape.
 
    Parameters
    ----------
    fwd_ret_dict : dict
        Output of compute_fwd_ret_all.
    clip_pct : float
        Quantile to trim from each tail, default 0.1%.
    """
    horizons = list(fwd_ret_dict.keys())
    n = len(horizons)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, h in zip(axes, horizons):
        s = fwd_ret_dict[h].dropna()
        lo, hi = s.quantile(clip_pct), s.quantile(1 - clip_pct)
        s_clipped = s[(s >= lo) & (s <= hi)]
        ax.hist(s_clipped, bins=150, color=_HORIZON_COLOR_MAP.get(h, "steelblue"),
                alpha=0.8, edgecolor="none")
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"fwd_ret_{h}", fontsize=11)
        ax.set_xlabel("Return")
        ax.set_ylabel("Count" if ax == axes[0] else "")
        _annotate_desc(ax, s)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Forward Return Distributions by Horizon", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def compute_fwd_ret_quantiles(
    fwd_ret_dict: Dict[str, pd.Series],
    quantiles: List[float] = (0.99, 0.999, 0.9999, 0.0001, 0.001, 0.01),
) -> pd.DataFrame:
    """
    Compute extreme quantile statistics for each horizon to validate clip thresholds.
 
    Returns
    -------
    pd.DataFrame : rows = horizon, columns = quantiles
    """
    rows = {}
    for h, s in fwd_ret_dict.items():
        rows[h] = {str(q): s.quantile(q) for q in sorted(quantiles)}
    return pd.DataFrame(rows).T


def compute_clip_rate_series(
    files: List[Path],
    horizons: List[str] = DEFAULT_HORIZONS,
) -> Dict[str, pd.Series]:
    """
    Compute the daily clip trigger rate time series for each horizon.
 
    Returns
    -------
    dict : {horizon -> pd.Series(index=date, value=clip_rate)}
    """
    cols = [f"is_clip_{h}" for h in horizons]
    result: Dict[str, Dict[str, float]] = {h: {} for h in horizons}

    for f in files:
        date = _date_from_path(f)
        df = _read_parquet_cols(f, cols=cols)
        for h in horizons:
            col = f"is_clip_{h}"
            result[h][date] = df[col].mean()

    return {h: pd.Series(result[h], name=f"clip_rate_{h}") for h in horizons}


def plot_clip_rate_series(clip_rate_dict: Dict[str, pd.Series]) -> None:
    """
    Plot clip rate time series for all horizons overlaid on a single axes.
 
    Parameters
    ----------
    clip_rate_dict : dict
        Output of compute_clip_rate_series.
    """
    fig, ax = plt.subplots(figsize=(14, 4))

    for h, s in clip_rate_dict.items():
        ax.plot(range(len(s)), s.values * 100,
                label=f"is_clip_{h}",
                color=_HORIZON_COLOR_MAP.get(h, None),
                linewidth=0.9, alpha=0.85)

    _set_date_xticks(ax, next(iter(clip_rate_dict.values())).index, n_ticks=10)
    ax.set_title("Daily Clip Rate by Horizon (%)", fontsize=13)
    ax.set_ylabel("Clip Rate (%)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 3: label_rel Cross-Sectional Statistical Structure
# =============================================================================

def compute_cross_section_stats(
    files: List[Path],
    cols: List[str] = DEFAULT_LABEL_REL_COLS,
) -> Dict[str, Dict[str, pd.Series]]:
    """
    Scan all files once and compute daily cross-sectional mean / std / skew / kurt.
    Results are shared across Section 3 and Section 5 (ACF) to avoid redundant I/O.
 
    Parameters
    ----------
    files : list of Path
    cols : list of str
        Column names to compute statistics for. Defaults to the 5 label_rel_* columns.
 
    Returns
    -------
    dict : {col_name -> {'mean': Series, 'std': Series,
                         'skew': Series, 'kurt': Series}}
        Each Series has date strings as its index.
    """
    buffers: Dict[str, Dict[str, Dict[str, float]]] = {
        c: {"mean": {}, "std": {}, "skew": {}, "kurt": {}} for c in cols
    }

    for f in files:
        date = _date_from_path(f)
        df = _read_parquet_cols(f, cols=cols)
        for c in cols:
            s = df[c].dropna()
            buffers[c]["mean"][date] = s.mean()
            buffers[c]["std"][date] = s.std()
            buffers[c]["skew"][date] = s.skew()
            buffers[c]["kurt"][date] = s.kurt()  # excess kurtosis

    return {
        c: {stat: pd.Series(buffers[c][stat], name=f"{c}_{stat}")
            for stat in ("mean", "std", "skew", "kurt")}
        for c in cols
    }


def _plot_cs_stat(
    stats_dict: Dict[str, Dict[str, pd.Series]],
    stat_name: str,
    title: str,
    ylabel: str,
    hline: Optional[float] = None,
) -> None:
    """Generic time series plot for cross-sectional statistics (internal helper)."""
    cols = list(stats_dict.keys())
    n = len(cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.8 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        s = stats_dict[col][stat_name]
        h = col.split("_")[-1]
        color = _HORIZON_COLOR_MAP.get(h, "steelblue")
        ax.plot(range(len(s)), s.values, linewidth=0.8, color=color, alpha=0.85)
        if hline is not None:
            ax.axhline(hline, color="crimson", linestyle="--", linewidth=0.8)
        _set_date_xticks(ax, s.index, n_ticks=8)
        ax.set_ylabel(col, fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_title(title, fontsize=13)
    axes[-1].set_xlabel("Date")
    fig.text(0.02, 0.5, ylabel, va="center", rotation="vertical", fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_cs_mean_series(stats_dict: Dict[str, Dict[str, pd.Series]]) -> None:
    """Cross-sectional mean time series (should be close to 0 after demeaning)."""
    _plot_cs_stat(stats_dict, "mean",
                  title="Cross-Sectional Mean of label_rel by Horizon",
                  ylabel="Mean", hline=0.0)


def plot_cs_std_series(stats_dict: Dict[str, Dict[str, pd.Series]]) -> None:
    """Cross-sectional std time series (all horizons overlaid to compare scale)."""
    fig, ax = plt.subplots(figsize=(14, 4))
    for col, d in stats_dict.items():
        h = col.split("_")[-1]
        s = d["std"]
        ax.plot(range(len(s)), s.values,
                label=col, color=_HORIZON_COLOR_MAP.get(h, None),
                linewidth=0.9, alpha=0.85)
    _set_date_xticks(ax, next(iter(stats_dict.values()))["std"].index, n_ticks=10)
    ax.set_title("Cross-Sectional Std of label_rel by Horizon", fontsize=13)
    ax.set_ylabel("Std")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_cs_skew_series(stats_dict: Dict[str, Dict[str, pd.Series]]) -> None:
    """Cross-sectional skewness time series."""
    _plot_cs_stat(stats_dict, "skew",
                  title="Cross-Sectional Skewness of label_rel by Horizon",
                  ylabel="Skewness", hline=0.0)


def plot_cs_kurt_series(stats_dict: Dict[str, Dict[str, pd.Series]]) -> None:
    """Cross-sectional excess kurtosis time series (0 = normal distribution)."""
    _plot_cs_stat(stats_dict, "kurt",
                  title="Cross-Sectional Excess Kurtosis of label_rel by Horizon",
                  ylabel="Excess Kurtosis", hline=0.0)


# =============================================================================
# Section 4: Single-Day Cross-Sectional Distribution
# =============================================================================

def plot_single_day_distribution(
    files: List[Path],
    date_idx: Union[int, str] = 0,
    cols: List[str] = DEFAULT_LABEL_REL_COLS,
    bins: int = 80,
) -> None:
    """
    Extract a single day and display label_rel distributions for all horizons
    side by side as subplots.
 
    Parameters
    ----------
    files : list of Path
    date_idx : int or str
        int -> index into the files list; str -> date string e.g. '20100301'.
    cols : list of str
    bins : int
    """
    if isinstance(date_idx, int):
        f = files[date_idx]
    else:
        matched = [f for f in files if _date_from_path(f) == str(date_idx)]
        if not matched:
            raise ValueError(f"找不到日期 {date_idx} 对应的文件")
        f = matched[0]

    date_str = _date_from_path(f)
    df = _read_parquet_cols(f, cols=cols)

    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        h = col.split("_")[-1]
        s = df[col].dropna()
        ax.hist(s, bins=bins, color=_HORIZON_COLOR_MAP.get(h, "steelblue"),
                alpha=0.8, edgecolor="none")
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Relative Return")
        _annotate_desc(ax, s)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Count")
    fig.suptitle(f"Single Day Cross-Sectional Distribution  [{date_str}]",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 5: ACF Analysis
# =============================================================================

def plot_acf_means(
    stats_dict: Dict[str, Dict[str, pd.Series]],
    lags: int = 20,
) -> None:
    """
    ACF plots of the daily cross-sectional mean of label_rel for each horizon
    (subplots side by side). Reuses compute_cross_section_stats output — no
    additional file I/O required.
    """
    _plot_acf_grid(stats_dict, stat="mean", lags=lags,
                   suptitle="ACF of Daily Cross-Sectional Mean (label_rel)")


def plot_acf_stds(
    stats_dict: Dict[str, Dict[str, pd.Series]],
    lags: int = 20,
) -> None:
    """
    ACF plots of the daily cross-sectional std of label_rel for each horizon
    (volatility clustering check).
    """
    _plot_acf_grid(stats_dict, stat="std", lags=lags,
                   suptitle="ACF of Daily Cross-Sectional Std (label_rel) — Volatility Clustering")


def _plot_acf_grid(
    stats_dict: Dict[str, Dict[str, pd.Series]],
    stat: str,
    lags: int,
    suptitle: str,
) -> None:
    """Generic ACF subplot grid plot (internal helper)."""
    cols = list(stats_dict.keys())
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        s = stats_dict[col][stat].dropna()
        plot_acf(s, lags=lags, ax=ax, alpha=0.05, title=col)
        ax.set_xlabel("Lag")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(suptitle, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 6: label_rank Uniformity Check
# =============================================================================

def plot_rank_distribution(
    files: List[Path],
    rank_cols: List[str] = DEFAULT_LABEL_RANK_COLS,
    sample_every: int = 5,
    bins: int = 50,
) -> None:
    """
    Sample a subset of days and plot histograms of label_rank distributions
    (expected to approximate Uniform[0, 1]).
 
    Parameters
    ----------
    files : list of Path
    rank_cols : list of str
    sample_every : int
        Take every sample_every-th file to reduce memory usage.
    bins : int
    """
    sampled = files[::sample_every]
    frames = [_read_parquet_cols(f, cols=rank_cols) for f in sampled]
    combined = pd.concat(frames, ignore_index=True)

    n = len(rank_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, rank_cols):
        h = col.split("_")[-1]  # e.g. '1d'
        ax.hist(combined[col].dropna(), bins=bins,
                color=_HORIZON_COLOR_MAP.get(h, "steelblue"),
                alpha=0.8, edgecolor="none", density=True)
        ax.axhline(1.0, color="crimson", linestyle="--", linewidth=1,
                   label="Uniform density=1")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Density" if ax == axes[0] else "")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("label_rank Distribution (expect Uniform[0,1])", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def compute_rank_ks_test(
    files: List[Path],
    rank_cols: List[str] = DEFAULT_LABEL_RANK_COLS,
    sample_every: int = 5,
) -> pd.DataFrame:
    """
    Run a KS test on each label_rank column against Uniform[0, 1].
 
    Returns
    -------
    pd.DataFrame : columns = [ks_statistic, p_value], index = rank_col
    """
    sampled = files[::sample_every]
    frames = [_read_parquet_cols(f, cols=rank_cols) for f in sampled]
    combined = pd.concat(frames, ignore_index=True)

    rows = []
    for col in rank_cols:
        s = combined[col].dropna().values
        ks_stat, p_val = scipy_stats.kstest(s, "uniform")
        rows.append({"col": col, "ks_statistic": ks_stat, "p_value": p_val})

    return pd.DataFrame(rows).set_index("col")


def compute_rank_correlation_matrix(
    files: List[Path],
    rank_cols: List[str] = DEFAULT_LABEL_RANK_COLS,
    sample_every: int = 5,
) -> pd.DataFrame:
    """
    Compute the Spearman correlation matrix across label_rank columns
    (concatenated across all sampled days).
 
    Returns
    -------
    pd.DataFrame : Spearman correlation matrix
    """
    sampled = files[::sample_every]
    frames = [_read_parquet_cols(f, cols=rank_cols) for f in sampled]
    combined = pd.concat(frames, ignore_index=True)
    return combined[rank_cols].corr(method="spearman")


def plot_rank_correlation_heatmap(corr_matrix: pd.DataFrame) -> None:
    """
    Plot the cross-horizon Spearman correlation heatmap for label_rank.
 
    Parameters
    ----------
    corr_matrix : pd.DataFrame
        Output of compute_rank_correlation_matrix.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1) 
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True, fmt=".3f",
        cmap="RdYlGn", vmin=0, vmax=1,
        linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("label_rank Cross-Horizon Spearman Correlation", fontsize=13)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 7: Quantile Label Balance Check
# =============================================================================

def compute_quantile_distribution(
    files: List[Path],
    quantile_cols: List[str] = DEFAULT_QUANTILE_COLS,
) -> Dict[str, pd.Series]:
    """
    Compute the global frequency distribution of quantile labels (proportion per group).
 
    Returns
    -------
    dict : {col -> pd.Series(index=0..4, value=proportion)}
    """
    frames = [_read_parquet_cols(f, cols=quantile_cols) for f in files]
    combined = pd.concat(frames, ignore_index=True)

    result = {}
    for col in quantile_cols:
        vc = combined[col].value_counts(normalize=True).sort_index()
        result[col] = vc
    return result


def plot_quantile_distribution(dist_dict: Dict[str, pd.Series]) -> None:
    """
    Bar chart showing the proportion of each quantile group for each column.
    Expected proportion per group is 20%.
 
    Parameters
    ----------
    dist_dict : dict
        Output of compute_quantile_distribution.
    """
    cols = list(dist_dict.keys())
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        s = dist_dict[col]
        bars = ax.bar(s.index.astype(str), s.values * 100,
                      color=_HORIZON_PALETTE[:len(s)], alpha=0.8, edgecolor="white")
        ax.axhline(20, color="crimson", linestyle="--", linewidth=1,
                   label="Expected 20%")
        ax.set_title(col, fontsize=11)
        ax.set_xlabel("Quantile Group")
        ax.set_ylabel("Proportion (%)" if ax == axes[0] else "")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 30)
        # 标注比例数值
        for bar, val in zip(bars, s.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{val*100:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Quantile Label Distribution (Global)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def compute_quantile_daily_balance(
    files: List[Path],
    quantile_cols: List[str] = DEFAULT_QUANTILE_COLS,
) -> Dict[str, pd.DataFrame]:
    """
    Compute the daily proportion time series for each quantile group.
 
    Returns
    -------
    dict : {col -> DataFrame(index=date, columns=0..4, values=proportion)}
    """
    result: Dict[str, Dict[str, pd.Series]] = {c: {} for c in quantile_cols}

    for f in files:
        date = _date_from_path(f)
        df = _read_parquet_cols(f, cols=quantile_cols)
        for col in quantile_cols:
            vc = df[col].value_counts(normalize=True).sort_index()
            result[col][date] = vc

    return {
        col: pd.DataFrame(result[col]).T.sort_index().fillna(0)
        for col in quantile_cols
    }


def plot_quantile_daily_balance(daily_balance_dict: Dict[str, pd.DataFrame]) -> None:
    """
    Stacked area chart showing the daily proportion time series for each quantile
    group (stability check).
 
    Parameters
    ----------
    daily_balance_dict : dict
        Output of compute_quantile_daily_balance.
    """
    cols = list(daily_balance_dict.keys())
    n = len(cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        df = daily_balance_dict[col]
        x = np.arange(len(df))
        labels = [str(c) for c in df.columns]
        ax.stackplot(x, [df[c].values * 100 for c in df.columns],
                     labels=labels, colors=_HORIZON_PALETTE[:len(df.columns)],
                     alpha=0.8)
        ax.axhline(20, color="white", linestyle="--", linewidth=0.8)
        ax.axhline(40, color="white", linestyle="--", linewidth=0.8)
        ax.axhline(60, color="white", linestyle="--", linewidth=0.8)
        ax.axhline(80, color="white", linestyle="--", linewidth=0.8)
        _set_date_xticks(ax, df.index, n_ticks=10)
        ax.set_title(f"{col} — Daily Group Balance", fontsize=11)
        ax.set_ylabel("Proportion (%)")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper right", fontsize=8, ncol=5)
        ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.show()


def compute_quantile_confusion_matrix(
    files: List[Path],
    col_a: str = "quantile_3d_5g",
    col_b: str = "quantile_5d_5g",
) -> pd.DataFrame:
    """
    Compute the row-normalized confusion matrix between quantile_3d_5g and
    quantile_5d_5g (i.e. conditional probability).
 
    Returns
    -------
    pd.DataFrame : row-normalized confusion matrix
    """
    frames = [_read_parquet_cols(f, cols=[col_a, col_b]) for f in files]
    combined = pd.concat(frames, ignore_index=True).dropna()

    confusion = pd.crosstab(
        combined[col_a].astype(int),
        combined[col_b].astype(int),
        normalize="index",
    )
    confusion.index.name = col_a
    confusion.columns.name = col_b
    return confusion


def plot_quantile_confusion_matrix(confusion_df: pd.DataFrame) -> None:
    """
    Plot the row-normalized confusion matrix as a heatmap.
 
    Parameters
    ----------
    confusion_df : pd.DataFrame
        Output of compute_quantile_confusion_matrix.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion_df,
        annot=True, fmt=".2f",
        cmap="Blues", vmin=0, vmax=1,
        linewidths=0.5, ax=ax,
        cbar_kws={"label": "Row-normalized proportion"},
    )
    row_name = confusion_df.index.name or "quantile_A"
    col_name = confusion_df.columns.name or "quantile_B"
    ax.set_title(f"Confusion Matrix: {row_name} vs {col_name}\n(row-normalized)",
                 fontsize=12)
    ax.set_xlabel(col_name)
    ax.set_ylabel(row_name)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Section 8: Cross-Horizon Correlation Analysis
# =============================================================================

def compute_cross_horizon_correlation(
    files: List[Path],
    col_groups: Optional[Dict[str, List[str]]] = None,
    sample_every: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Compute Spearman correlation matrices for label_rel and label_rank across horizons.
 
    Parameters
    ----------
    files : list of Path
    col_groups : dict, optional
        {group_name -> [col1, col2, ...]}
        Defaults to label_rel and label_rank groups.
    sample_every : int
        Sampling interval to reduce computation cost.
 
    Returns
    -------
    dict : {group_name -> Spearman correlation matrix DataFrame}
    """
    if col_groups is None:
        col_groups = {
            "label_rel": DEFAULT_LABEL_REL_COLS,
            "label_rank": DEFAULT_LABEL_RANK_COLS,
        }

    all_cols = list({c for grp in col_groups.values() for c in grp})
    sampled = files[::sample_every]
    frames = [_read_parquet_cols(f, cols=all_cols) for f in sampled]
    combined = pd.concat(frames, ignore_index=True)

    return {
        name: combined[cols].corr(method="spearman")
        for name, cols in col_groups.items()
    }


def plot_cross_horizon_heatmaps(corr_dict: Dict[str, pd.DataFrame]) -> None:
    """
    Display cross-horizon Spearman correlation heatmaps for label_rel and
    label_rank side by side.
 
    Parameters
    ----------
    corr_dict : dict
        Output of compute_cross_horizon_correlation.
    """
    n = len(corr_dict)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, corr_df) in zip(axes, corr_dict.items()):
        short_labels = [c.split("_")[-1] for c in corr_df.columns]
        corr_display = corr_df.copy()
        corr_display.columns = short_labels
        corr_display.index = short_labels

        sns.heatmap(
            corr_display,
            annot=True, fmt=".3f",
            cmap="RdYlGn", vmin=-1, vmax=1,
            linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8},
            square=True,
        )
        ax.set_title(f"{name}\nCross-Horizon Spearman Correlation", fontsize=12)

    fig.suptitle("Cross-Horizon Correlation Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()


# =============================================================================
# Internal helper functions
# =============================================================================

def _set_date_xticks(
    ax: plt.Axes,
    index: pd.Index,
    n_ticks: int = 10,
) -> None:
    """
    Set evenly spaced date tick labels on the x-axis to avoid crowding.
 
    Parameters
    ----------
    ax : matplotlib Axes
    index : pd.Index
        Sequence of date strings (e.g. '20100301').
    n_ticks : int
        Target number of ticks to display.
    """
    total = len(index)
    if total == 0:
        return
    step = max(1, total // n_ticks)
    tick_pos = list(range(0, total, step))
    tick_labels = [str(index[i]) for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)


def _annotate_desc(ax: plt.Axes, s: pd.Series) -> None:
    """
    Add a brief statistics annotation in the top-right corner of the axes
    (mean / std / skew / kurt).
 
    Parameters
    ----------
    ax : matplotlib Axes
    s : pd.Series
    """
    text = (f"n={len(s):,}\n"
            f"μ={s.mean():.4f}\n"
            f"σ={s.std():.4f}\n"
            f"skew={s.skew():.2f}\n"
            f"kurt={s.kurt():.2f}")
    ax.text(0.97, 0.97, text,
            transform=ax.transAxes,
            va="top", ha="right", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75))