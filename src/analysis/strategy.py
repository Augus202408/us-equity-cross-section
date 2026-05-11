"""
src/analysis/strategy.py
-------------------------
Stage 2 & 3: Portfolio Simulation and Performance Attribution

Stage 2 - Overlapping (daily rebalance, fwd_ret_1d):
    - Signal expression, turnover, PnL shape
    - Sharpe NOT reliable due to autocorrelation

Stage 3 - Non-overlapping (every-N-day rebalance, fwd_ret_Nd):
    - True Sharpe, drawdown, annualized return
    - Phase sensitivity test (t, t+1, t+2 starting days)

Both stages output:
    - Long-short cumulative return
    - N-group cumulative return curves
    - Summary statistics
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _max_drawdown(cum_ret: pd.Series) -> float:
    """Maximum drawdown from cumulative return series (starting at 1.0)."""
    roll_max = cum_ret.cummax()
    drawdown = (cum_ret - roll_max) / roll_max
    return float(drawdown.min())


def _sharpe(daily_ret: pd.Series, annualize: bool = True) -> float:
    mu  = daily_ret.mean()
    sig = daily_ret.std()
    if sig == 0 or np.isnan(sig):
        return np.nan
    sr = mu / sig
    return float(sr * np.sqrt(252)) if annualize else float(sr)


def _apply_cost(ret: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Subtract one-way transaction cost from returns."""
    cost = turnover * cost_bps / 10000
    return ret - cost


# ---------------------------------------------------------------------------
# Portfolio construction helpers
# ---------------------------------------------------------------------------

def _build_weights(
    grp:        pd.DataFrame,
    pred_col:   str,
    top_pct:    float,
    bottom_pct: float,
    stock_col:  str = "permno",
) -> pd.Series:
    """
    Equal-weight long top_pct, short bottom_pct by pred score.
    Returns weight Series indexed by permno.
    """
    grp = grp.dropna(subset=[pred_col]).copy()
    n   = len(grp)
    if n < 10:
        return pd.Series(dtype=float)

    k_top = max(1, int(np.floor(n * top_pct)))
    k_bot = max(1, int(np.floor(n * bottom_pct)))

    sorted_grp = grp.sort_values(pred_col)
    bottom_ids = sorted_grp[stock_col].iloc[:k_bot].values
    top_ids    = sorted_grp[stock_col].iloc[-k_top:].values

    weights = pd.Series(0.0, index=grp[stock_col].values)
    weights[top_ids]    =  1.0 / k_top
    weights[bottom_ids] = -1.0 / k_bot

    return weights


def _compute_turnover(
    weights_prev: pd.Series,
    weights_curr: pd.Series,
) -> float:
    """One-way turnover: sum of absolute weight changes / 2."""
    all_stocks = weights_prev.index.union(weights_curr.index)
    w_prev = weights_prev.reindex(all_stocks, fill_value=0.0)
    w_curr = weights_curr.reindex(all_stocks, fill_value=0.0)
    return float((w_curr - w_prev).abs().sum() / 2)


# ---------------------------------------------------------------------------
# Stage 2: Overlapping simulation (daily rebalance)
# ---------------------------------------------------------------------------

def run_simulation(
    df:         pd.DataFrame,
    ret_col:    str   = "fwd_ret_1d",
    pred_col:   str   = "y_pred",
    stock_col:  str   = "permno",
    date_col:   str   = "date",
    top_pct:    float = 0.2,
    bottom_pct: float = 0.2,
    n_groups:   int   = 5,
    cost_bps:   float = 10.0,
) -> dict:
    """
    Stage 2: Daily rebalance overlapping simulation.
    Uses fwd_ret_1d as realized return.

    Returns dict with:
        daily_ls      : DataFrame [date, ls_ret, turnover, ls_ret_net]
        cumret_ls     : Series (cumulative long-short net return)
        cumret_groups : DataFrame [date, group_1..N] (cumulative)
        summary       : dict of stats (note: Sharpe unreliable)
    """
    dates       = sorted(df[date_col].unique())
    daily_ls    = []
    group_daily = []
    prev_w      = pd.Series(dtype=float)

    for date in dates:
        grp = df[df[date_col] == date].copy()
        grp = grp.dropna(subset=[pred_col, ret_col])
        if len(grp) < 10:
            continue

        # Long-short weights
        weights = _build_weights(grp, pred_col, top_pct, bottom_pct, stock_col)
        if weights.empty:
            continue

        # Realized return
        ret_map = grp.set_index(stock_col)[ret_col]
        ls_ret  = float((weights * ret_map.reindex(weights.index, fill_value=0)).sum())

        # Turnover
        to = _compute_turnover(prev_w, weights)
        prev_w = weights

        daily_ls.append({
            date_col:   date,
            "ls_ret":   ls_ret,
            "turnover": to,
            "ls_ret_net": ls_ret - to * cost_bps / 10000,
        })

        # Group returns
        n = len(grp)
        k = max(1, n // n_groups)
        grp_sorted = grp.sort_values(pred_col).reset_index(drop=True)
        row = {date_col: date}
        for g in range(1, n_groups + 1):
            start = (g - 1) * k
            end   = g * k if g < n_groups else n
            row[f"group_{g}"] = grp_sorted[ret_col].iloc[start:end].mean()
        group_daily.append(row)

    daily_df  = pd.DataFrame(daily_ls).sort_values(date_col).reset_index(drop=True)
    group_df  = pd.DataFrame(group_daily).sort_values(date_col).reset_index(drop=True)

    # Cumulative returns
    cum_ls = (1 + daily_df["ls_ret_net"]).cumprod()
    cum_ls.index = daily_df[date_col]

    group_cols = [f"group_{g}" for g in range(1, n_groups + 1)]
    for col in group_cols:
        if col in group_df.columns:
            group_df[col] = (1 + group_df[col]).cumprod()

    summary = {
        "ann_return":  float(daily_df["ls_ret_net"].mean() * 252),
        "ann_vol":     float(daily_df["ls_ret_net"].std() * np.sqrt(252)),
        "sharpe_NOTE": "NOT reliable — overlapping returns inflate Sharpe",
        "sharpe":      _sharpe(daily_df["ls_ret_net"]),
        "max_drawdown": _max_drawdown(cum_ls),
        "avg_turnover": float(daily_df["turnover"].mean()),
        "avg_turnover_pct": float(daily_df["turnover"].mean() * 100),
    }

    logger.info(
        "Simulation | ann_ret=%.2f%% | avg_turnover=%.1f%% | "
        "WARNING: Sharpe=%.2f is unreliable (overlapping)",
        summary["ann_return"] * 100,
        summary["avg_turnover_pct"],
        summary["sharpe"],
    )

    return {
        "daily_ls":      daily_df,
        "cumret_ls":     cum_ls,
        "cumret_groups": group_df,
        "summary":       summary,
    }


# ---------------------------------------------------------------------------
# Stage 3: Non-overlapping performance attribution
# ---------------------------------------------------------------------------

def run_performance(
    df:           pd.DataFrame,
    ret_col:      str   = "fwd_ret_3d",
    pred_col:     str   = "y_pred",
    stock_col:    str   = "permno",
    date_col:     str   = "date",
    rebalance_freq: int = 3,
    top_pct:      float = 0.2,
    bottom_pct:   float = 0.2,
    cost_bps:     float = 10.0,
    phase_test:   bool  = True,
) -> dict:
    """
    Stage 3: Non-overlapping performance attribution.
    Rebalance every rebalance_freq days, use fwd_ret_Nd as realized return.

    Returns dict with:
        daily_ls      : DataFrame per rebalance date
        cumret_ls     : cumulative long-short return
        summary       : true Sharpe, drawdown, annualized return
        phase_results : list of summary dicts for phases 0,1,...,freq-1
    """
    all_dates = sorted(df[date_col].unique())

    def _run_phase(phase_offset: int) -> tuple[pd.DataFrame, dict]:
        """Run non-overlapping backtest starting at phase_offset."""
        rebal_dates = all_dates[phase_offset::rebalance_freq]
        records = []
        prev_w  = pd.Series(dtype=float)

        for date in rebal_dates:
            grp = df[df[date_col] == date].copy()
            grp = grp.dropna(subset=[pred_col, ret_col])
            if len(grp) < 10:
                continue

            weights = _build_weights(grp, pred_col, top_pct, bottom_pct, stock_col)
            if weights.empty:
                continue

            ret_map = grp.set_index(stock_col)[ret_col]
            ls_ret  = float((weights * ret_map.reindex(weights.index, fill_value=0)).sum())
            to      = _compute_turnover(prev_w, weights)
            prev_w  = weights

            records.append({
                date_col:     date,
                "ls_ret":     ls_ret,
                "turnover":   to,
                "ls_ret_net": ls_ret - to * cost_bps / 10000,
            })

        if not records:
            return pd.DataFrame(), {}

        daily = pd.DataFrame(records).sort_values(date_col).reset_index(drop=True)

        # Annualize: each period is rebalance_freq days
        periods_per_year = 252 / rebalance_freq
        cum = (1 + daily["ls_ret_net"]).cumprod()
        cum.index = daily[date_col]

        ann_ret = float(daily["ls_ret_net"].mean() * periods_per_year)
        ann_vol = float(daily["ls_ret_net"].std() * np.sqrt(periods_per_year))
        sharpe  = ann_ret / ann_vol if ann_vol > 0 else np.nan

        summary = {
            "phase":        phase_offset,
            "n_periods":    len(daily),
            "ann_return":   ann_ret,
            "ann_vol":      ann_vol,
            "sharpe":       sharpe,
            "max_drawdown": _max_drawdown(cum),
            "avg_turnover": float(daily["turnover"].mean()),
        }

        return daily, summary

    # Phase 0 is the main result
    main_daily, main_summary = _run_phase(0)

    cum_ls = pd.Series(dtype=float)
    if not main_daily.empty:
        cum_ls = (1 + main_daily["ls_ret_net"]).cumprod()
        cum_ls.index = main_daily[date_col]

    logger.info(
        "Performance (phase=0) | ann_ret=%.2f%% | sharpe=%.2f | max_dd=%.2f%%",
        main_summary.get("ann_return", np.nan) * 100,
        main_summary.get("sharpe", np.nan),
        main_summary.get("max_drawdown", np.nan) * 100,
    )

    # Phase sensitivity test
    phase_results = [main_summary]
    if phase_test and rebalance_freq > 1:
        for p in range(1, rebalance_freq):
            _, ps = _run_phase(p)
            if ps:
                phase_results.append(ps)
                logger.info(
                    "Performance (phase=%d) | ann_ret=%.2f%% | sharpe=%.2f",
                    p,
                    ps.get("ann_return", np.nan) * 100,
                    ps.get("sharpe", np.nan),
                )

    return {
        "daily_ls":     main_daily,
        "cumret_ls":    cum_ls,
        "summary":      main_summary,
        "phase_results": phase_results,
    }