"""
src/features/groups/momentum.py
--------------------------------
Momentum & Trend features (mt__*).
All rolling computed via numpy for maximum speed.

panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register

EPS = 1e-12


def _min_periods(w: int, min_frac: float) -> int:
    return max(1, int(np.ceil(w * min_frac)))


def _rolling_sum_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    """Sum of last w rows of x (T, N). Returns (N,). NaN if < mp valid."""
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0)
    s     = np.where(valid, xw, 0.0).sum(axis=0)
    return np.where(n >= mp, s, np.nan)


def _rolling_mean_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    """Mean of last w rows. Returns (N,)."""
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0).astype(np.float64)
    s     = np.where(valid, xw, 0.0).sum(axis=0)
    return np.where(n >= mp, s / np.where(n > 0, n, np.nan), np.nan)


def _rolling_sum_series(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    """Rolling sum for every row (T, N). Returns (T, N)."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in range(T):
        start = max(0, t - w + 1)
        xw    = x[start : t + 1]
        valid = np.isfinite(xw)
        n     = valid.sum(axis=0)
        s     = np.where(valid, xw, 0.0).sum(axis=0)
        out[t] = np.where(n >= mp, s, np.nan)
    return out


def _smooth_last(series: np.ndarray, sw: int, msw: int) -> np.ndarray:
    """SMA of last sw rows of series (T, N). Returns (N,)."""
    return _rolling_mean_last(series, sw, msw)


@register
class MtMomentum(BaseFeature):
    """
    All mt__* momentum and trend features, computed with numpy rolling.

    yaml params:
        w_mom_short : int   (default 5)
        w_mom_long  : int   (default 20)
        smooth_w    : int   (default 3)
        min_frac    : float (default 0.6)
    """

    name          = "mt_momentum"
    required_cols = ["ret"]
    group         = "momentum"

    def __init__(
        self,
        w_mom_short: int   = 5,
        w_mom_long:  int   = 20,
        smooth_w:    int   = 3,
        min_frac:    float = 0.6,
    ) -> None:
        self.w5       = int(w_mom_short)
        self.w20      = int(w_mom_long)
        self.smooth_w = int(smooth_w)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + self.smooth_w + 1

    def compute(self, panels, date_t):
        stocks = panels["ret"].columns
        ret    = panels["ret"].values.astype(np.float64)   # (T, N)
        T, N   = ret.shape

        w5   = self.w5
        w20  = self.w20
        sw   = self.smooth_w
        mp5  = _min_periods(w5,  self.min_frac)
        mp20 = _min_periods(w20, self.min_frac)
        msw  = max(1, sw // 2)

        # --- log1p return ---
        log1p = np.log1p(np.clip(ret, -0.999999, None))

        # --- cumulative returns: log-sum then expm1 ---
        logsum5_full  = _rolling_sum_series(log1p, w5,  mp5)
        logsum20_full = _rolling_sum_series(log1p, w20, mp20)
        ret5d_full    = np.expm1(logsum5_full)
        ret20d_full   = np.expm1(logsum20_full)

        ret5d_last  = ret5d_full[-1]
        ret20d_last = ret20d_full[-1]

        # --- acceleration 5d - 20d ---
        acc_5_20 = ret5d_full - ret20d_full
        acc_5_20_last        = acc_5_20[-1]
        acc_5_20_smooth_last = _smooth_last(acc_5_20, sw, msw)

        # --- mean5 for reversal signal ---
        mean5_full = _rolling_sum_series(ret, w5, mp5)
        # mean5_full here is sum; compute mean properly
        # reuse: mean = sum / n_valid
        mean5_arr = np.full((T, N), np.nan)
        for t in range(T):
            start = max(0, t - w5 + 1)
            xw    = ret[start : t + 1]
            valid = np.isfinite(xw)
            n     = valid.sum(axis=0).astype(np.float64)
            s     = np.where(valid, xw, 0.0).sum(axis=0)
            mean5_arr[t] = np.where(n >= mp5, s / np.where(n > 0, n, np.nan), np.nan)

        acc_1_5 = ret - mean5_arr
        acc_1_5_last        = acc_1_5[-1]
        acc_1_5_smooth_last = _smooth_last(acc_1_5, sw, msw)

        # --- up-day counts ---
        up    = (ret > 0).astype(np.float64)
        up[~np.isfinite(ret)] = np.nan
        up5d_last  = _rolling_sum_last(up, w5,  mp5)
        up20d_last = _rolling_sum_last(up, w20, mp20)

        # --- trend consistency: |sum(ret)| / sum(|ret|) ---
        sum_ret20    = _rolling_sum_last(ret,       w20, mp20)
        sum_absret20 = _rolling_sum_last(np.abs(ret), w20, mp20)
        trend_cons   = np.abs(sum_ret20) / (sum_absret20 + EPS)

        return pd.DataFrame({
            "mt__ret_5d_lvl":                      pd.Series(ret5d_last,           index=stocks),
            "mt__ret_20d_lvl":                     pd.Series(ret20d_last,          index=stocks),
            "mt__ret_5d_minus_20d_acc":            pd.Series(acc_5_20_last,        index=stocks),
            "mt__ret_5d_minus_20d_acc_smooth3":    pd.Series(acc_5_20_smooth_last, index=stocks),
            "mt__ret_1d_minus_mean5d_acc":         pd.Series(acc_1_5_last,         index=stocks),
            "mt__ret_1d_minus_mean5d_acc_smooth3": pd.Series(acc_1_5_smooth_last,  index=stocks),
            "mt__up_days_5d_shape":                pd.Series(up5d_last,            index=stocks),
            "mt__up_days_20d_shape":               pd.Series(up20d_last,           index=stocks),
            "mt__trend_consistency_20d":           pd.Series(trend_cons,           index=stocks),
        }, index=stocks)

    def output_cols(self):
        return [
            "mt__ret_5d_lvl", "mt__ret_20d_lvl",
            "mt__ret_5d_minus_20d_acc", "mt__ret_5d_minus_20d_acc_smooth3",
            "mt__ret_1d_minus_mean5d_acc", "mt__ret_1d_minus_mean5d_acc_smooth3",
            "mt__up_days_5d_shape", "mt__up_days_20d_shape",
            "mt__trend_consistency_20d",
        ]