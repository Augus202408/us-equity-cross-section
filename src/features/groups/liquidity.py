"""
src/features/groups/liquidity.py
---------------------------------
Liquidity & Activity features (liq__*).
All rolling computed via numpy.

panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register

EPS = 1e-12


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
    """Rolling mean for every row. Returns (T, N)."""
    T, N = x.shape
    out  = np.full((T, N), np.nan)
    for t in range(T):
        xw    = x[max(0, t - w + 1) : t + 1]
        valid = np.isfinite(xw)
        n     = valid.sum(axis=0).astype(np.float64)
        s     = np.where(valid, xw, 0.0).sum(axis=0)
        out[t] = np.where(n >= mp, s / np.where(n > 0, n, np.nan), np.nan)
    return out


@register
class LiqVolRatioLvl(BaseFeature):
    name          = "liq_vol_ratio_lvl"
    required_cols = ["turnover"]
    group         = "liquidity"

    def __init__(self, w_mom_long: int = 20, min_frac: float = 0.6) -> None:
        self.w20      = int(w_mom_long)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + 1

    def compute(self, panels, date_t):
        stocks = panels["turnover"].columns
        to     = panels["turnover"].fillna(0.0).clip(0.0, 50.0).values.astype(np.float64)
        mp20   = _min_periods(self.w20, self.min_frac)
        log_to = np.log1p(to)
        return pd.DataFrame({
            "liq__vol_ratio_1d_lvl":  pd.Series(log_to[-1],                                   index=stocks),
            "liq__vol_ratio_20d_lvl": pd.Series(_rolling_mean_last(log_to, self.w20, mp20),   index=stocks),
        }, index=stocks)

    def output_cols(self): return ["liq__vol_ratio_1d_lvl", "liq__vol_ratio_20d_lvl"]


@register
class LiqVolSurge(BaseFeature):
    name          = "liq_vol_surge"
    required_cols = ["turnover"]
    group         = "liquidity"

    def __init__(self, w_mom_short: int = 5, w_mom_long: int = 20, smooth_w: int = 3, min_frac: float = 0.6) -> None:
        self.w5       = int(w_mom_short)
        self.w20      = int(w_mom_long)
        self.smooth_w = int(smooth_w)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + self.smooth_w + 1

    def compute(self, panels, date_t):
        stocks = panels["turnover"].columns
        to     = panels["turnover"].fillna(0.0).clip(0.0, 50.0).values.astype(np.float64)
        mp5    = _min_periods(self.w5,  self.min_frac)
        mp20   = _min_periods(self.w20, self.min_frac)
        msw    = max(1, self.smooth_w // 2)

        mean5_full  = _rolling_mean_series(to, self.w5,  mp5)
        mean20_full = _rolling_mean_series(to, self.w20, mp20)
        surge       = (to / (mean5_full + EPS)) - (mean5_full / (mean20_full + EPS))

        surge_last        = surge[-1]
        surge_smooth_last = _rolling_mean_last(surge, self.smooth_w, msw)

        return pd.DataFrame({
            "liq__vol_surge_acc":         pd.Series(surge_last,        index=stocks),
            "liq__vol_surge_acc_smooth3": pd.Series(surge_smooth_last, index=stocks),
        }, index=stocks)

    def output_cols(self): return ["liq__vol_surge_acc", "liq__vol_surge_acc_smooth3"]


@register
class LiqRetVolInteract(BaseFeature):
    name          = "liq_ret_vol_interact"
    required_cols = ["ret", "turnover"]
    group         = "liquidity"

    def __init__(self) -> None:
        self.lookback = 1

    def compute(self, panels, date_t):
        stocks    = panels["ret"].columns
        today_ret = panels["ret"].values[-1].astype(np.float64)
        today_to  = np.clip(panels["turnover"].fillna(0.0).values[-1].astype(np.float64), 0.0, 50.0)
        interact  = np.clip(today_ret * np.log1p(today_to), -5.0, 5.0)
        return pd.DataFrame({"liq__ret_x_log_volratio": pd.Series(interact, index=stocks)}, index=stocks)

    def output_cols(self): return ["liq__ret_x_log_volratio"]