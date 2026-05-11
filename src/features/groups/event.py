"""
src/features/groups/event.py
------------------------------
Event proxy features (evn__*). All rolling via numpy.
panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register

EPS = 1e-8


def _min_periods(w: int, min_frac: float) -> int:
    return max(1, int(np.ceil(w * min_frac)))


def _rolling_max_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    T = x.shape[0]
    xw    = x[max(0, T - w):]
    valid = np.isfinite(xw)
    n     = valid.sum(axis=0)
    xw_m  = np.where(valid, xw, -np.inf)
    mx    = xw_m.max(axis=0)
    return np.where(n >= mp, mx, np.nan)


def _rolling_median_last(x: np.ndarray, w: int, mp: int) -> np.ndarray:
    """Median of last w rows per stock. Returns (N,)."""
    T, N = x.shape
    xw   = x[max(0, T - w):]
    out  = np.full(N, np.nan)
    for n in range(N):
        col   = xw[:, n]
        valid = col[np.isfinite(col)]
        if len(valid) >= mp:
            out[n] = np.median(valid)
    return out


@register
class EvnNewHigh(BaseFeature):
    name          = "evn_new_high"
    required_cols = ["prc", "askhi", "cfacpr"]
    group         = "event"

    def __init__(self, w_event: int = 20, min_frac: float = 0.6) -> None:
        self.w        = int(w_event)
        self.min_frac = float(min_frac)
        self.lookback = self.w + 1

    def compute(self, panels, date_t):
        stocks = panels["prc"].columns
        prc    = panels["prc"].values.astype(np.float64)
        askhi  = panels["askhi"].values.astype(np.float64)
        cfacpr = panels["cfacpr"].values.astype(np.float64)
        mp     = _min_periods(self.w, self.min_frac)

        cfacpr_safe = np.where(cfacpr > 0, cfacpr, np.nan)
        adj_close   = prc   / cfacpr_safe
        adj_high    = askhi / cfacpr_safe

        roll_max    = _rolling_max_last(adj_high, self.w, mp)
        today_high  = adj_high[-1]
        today_close = adj_close[-1]

        is_new_high = ((today_high >= roll_max) & np.isfinite(roll_max)).astype(float)
        dist        = today_close / (roll_max + EPS) - 1.0

        return pd.DataFrame({
            "evn__is_new_high_20d":  pd.Series(is_new_high, index=stocks),
            "evn__dist_to_high_20d": pd.Series(dist,        index=stocks),
        }, index=stocks)

    def output_cols(self): return ["evn__is_new_high_20d", "evn__dist_to_high_20d"]


@register
class EvnVolSpike(BaseFeature):
    name          = "evn_vol_spike"
    required_cols = ["turnover"]
    group         = "event"

    def __init__(self, w_event: int = 20, spike_k: float = 3.0, min_frac: float = 0.6) -> None:
        self.w        = int(w_event)
        self.spike_k  = float(spike_k)
        self.min_frac = float(min_frac)
        self.lookback = self.w + 1

    def compute(self, panels, date_t):
        stocks = panels["turnover"].columns
        to     = np.clip(panels["turnover"].fillna(0.0).values.astype(np.float64), 0.0, 50.0)
        mp     = _min_periods(self.w, self.min_frac)

        vr_med    = _rolling_median_last(to, self.w, mp)   # (N,)
        today_to  = to[-1]
        log_spike = np.clip(np.log((today_to + EPS) / (vr_med + EPS)), -5.0, 5.0)

        return pd.DataFrame({
            "evn__vol_spike_ratio_20d":    pd.Series(log_spike,                                      index=stocks),
            "evn__abnormal_vol_spike_20d": pd.Series((log_spike > np.log(self.spike_k)).astype(float), index=stocks),
        }, index=stocks)

    def output_cols(self): return ["evn__vol_spike_ratio_20d", "evn__abnormal_vol_spike_20d"]