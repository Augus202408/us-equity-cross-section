"""
src/features/groups/volatility.py
----------------------------------
Volatility state features (vol__*). All rolling via numpy.
panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register


def _min_periods(w: int, min_frac: float) -> int:
    return max(1, int(np.ceil(w * min_frac)))


def _rolling_mean_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0).astype(np.float64)
    s     = np.where(valid, xw, 0.0).sum(axis=0)
    return np.where(n >= mp, s / np.where(n > 0, n, np.nan), np.nan)


def _rolling_mean_series(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    T, N = x.shape
    out  = np.full((T, N), np.nan)
    for t in range(T):
        xw    = x[max(0, t - w + 1) : t + 1]
        valid = np.isfinite(xw)
        n     = valid.sum(axis=0).astype(np.float64)
        s     = np.where(valid, xw, 0.0).sum(axis=0)
        out[t] = np.where(n >= mp, s / np.where(n > 0, n, np.nan), np.nan)
    return out


def _rolling_std_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    """Std of last w rows using E[x²] - E[x]²."""
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0).astype(np.float64)
    xw_m  = np.where(valid, xw, 0.0)
    mean  = xw_m.sum(axis=0) / np.where(n > 0, n, np.nan)
    mean2 = (xw_m ** 2).sum(axis=0) / np.where(n > 0, n, np.nan)
    var   = np.maximum(mean2 - mean ** 2, 0.0)
    # Bessel correction
    var   = var * n / np.where(n > 1, n - 1, np.nan)
    return np.where(n >= mp, np.sqrt(var), np.nan)


def _rolling_std_series(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    T, N = x.shape
    out  = np.full((T, N), np.nan)
    for t in range(T):
        xw    = x[max(0, t - w + 1) : t + 1]
        valid = np.isfinite(xw)
        n     = valid.sum(axis=0).astype(np.float64)
        xw_m  = np.where(valid, xw, 0.0)
        mean  = xw_m.sum(axis=0) / np.where(n > 0, n, np.nan)
        mean2 = (xw_m ** 2).sum(axis=0) / np.where(n > 0, n, np.nan)
        var   = np.maximum(mean2 - mean ** 2, 0.0) * n / np.where(n > 1, n - 1, np.nan)
        out[t] = np.where(n >= mp, np.sqrt(var), np.nan)
    return out


def _rolling_sum_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0)
    s     = np.where(valid, xw, 0.0).sum(axis=0)
    return np.where(n >= mp, s, np.nan)


@register
class VolRvLvl(BaseFeature):
    name          = "vol_rv_lvl"
    required_cols = ["askhi", "bidlo", "prc"]
    group         = "volatility"

    def __init__(self, w_vol_short: int = 5, w_vol_long: int = 20, min_frac: float = 0.6) -> None:
        self.w5       = int(w_vol_short)
        self.w20      = int(w_vol_long)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + 1

    def compute(self, panels, date_t):
        stocks = panels["prc"].columns
        hi  = panels["askhi"].values.astype(np.float64)
        lo  = panels["bidlo"].values.astype(np.float64)
        prc = panels["prc"].values.astype(np.float64)
        mp5  = _min_periods(self.w5,  self.min_frac)
        mp20 = _min_periods(self.w20, self.min_frac)

        prc_safe = np.where(prc > 0, prc, np.nan)
        rv       = np.clip((hi - lo) / prc_safe, 0.0, None)
        log_rv   = np.log1p(rv)

        rv20_full = _rolling_mean_series(log_rv, self.w20, mp20)
        rv5_last  = _rolling_mean_last(log_rv, self.w5,  mp5)
        rv20_last = rv20_full[-1]
        acc       = np.clip(rv5_last - rv20_last, -3.0, 3.0)

        return pd.DataFrame({
            "vol__rv_20d_lvl":          pd.Series(rv20_last, index=stocks),
            "vol__rv_5d_minus_20d_acc": pd.Series(acc,       index=stocks),
        }, index=stocks)

    def output_cols(self): return ["vol__rv_20d_lvl", "vol__rv_5d_minus_20d_acc"]


@register
class VolTailCnt(BaseFeature):
    name          = "vol_tail_cnt"
    required_cols = ["ret"]
    group         = "volatility"

    def __init__(self, w_vol_long: int = 20, min_frac: float = 0.6) -> None:
        self.w20      = int(w_vol_long)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + 1

    def compute(self, panels, date_t):
        stocks = panels["ret"].columns
        ret    = panels["ret"].values.astype(np.float64)
        mp20   = _min_periods(self.w20, self.min_frac)

        std20_series = _rolling_std_series(ret, self.w20, mp20)
        tail_flag    = (np.abs(ret) > (2.0 * std20_series)).astype(np.float64)
        tail_flag[~np.isfinite(ret)] = np.nan

        tail_cnt = _rolling_sum_last(tail_flag, self.w20, mp20)
        return pd.DataFrame({"vol__tail_cnt_20d": pd.Series(tail_cnt, index=stocks)}, index=stocks)

    def output_cols(self): return ["vol__tail_cnt_20d"]