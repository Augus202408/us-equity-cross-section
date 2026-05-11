"""
src/features/groups/correlation.py
------------------------------------
Price-volume correlation features (cor__*).

Field mapping from daily_base:
    ret, turnover

panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register


def _min_periods(w: int, min_frac: float) -> int:
    return max(1, int(np.ceil(w * min_frac)))


def _rolling_corr_last(
    x: np.ndarray,
    y: np.ndarray,
    w: int,
    min_periods: int,
) -> np.ndarray:
    """
    Compute correlation of the last w rows of x and y for all N stocks.
    Uses numpy only — no pandas rolling overhead.
    Returns shape (N,).

    corr(x,y) = (E[xy] - E[x]*E[y]) / sqrt(Var[x]*Var[y])
    """
    T = x.shape[0]
    start = max(0, T - w)
    xw = x[start:]   # (<=w, N)
    yw = y[start:]

    valid   = np.isfinite(xw) & np.isfinite(yw)
    n_valid = valid.sum(axis=0).astype(np.float64)
    n_safe  = np.where(n_valid >= min_periods, n_valid, np.nan)

    xw_m = np.where(valid, xw, 0.0)
    yw_m = np.where(valid, yw, 0.0)

    mean_x  = xw_m.sum(axis=0) / n_safe
    mean_y  = yw_m.sum(axis=0) / n_safe
    mean_xy = (xw_m * yw_m).sum(axis=0) / n_safe
    mean_x2 = (xw_m ** 2).sum(axis=0) / n_safe
    mean_y2 = (yw_m ** 2).sum(axis=0) / n_safe

    cov   = mean_xy - mean_x * mean_y
    denom = np.sqrt(np.maximum((mean_x2 - mean_x**2) * (mean_y2 - mean_y**2), 0.0))
    denom = np.where(denom > 1e-12, denom, np.nan)

    return cov / denom


@register
class CorRetVolCorr(BaseFeature):
    """
    Rolling correlation between daily return and Δlog(turnover).
    Uses numpy sliding-window for maximum speed — no pandas rolling.

    yaml params:
        w_corr_short : int   (default 10)
        w_corr_long  : int   (default 20)
        min_frac     : float (default 0.6)
    """

    name          = "cor_ret_vol_corr"
    required_cols = ["ret", "turnover"]
    group         = "correlation"

    def __init__(
        self,
        w_corr_short: int   = 10,
        w_corr_long:  int   = 20,
        min_frac:     float = 0.6,
    ) -> None:
        self.w10      = int(w_corr_short)
        self.w20      = int(w_corr_long)
        self.min_frac = float(min_frac)
        self.lookback = self.w20 + 2

    def compute(self, panels, date_t):
        stocks   = panels["ret"].columns
        ret_np   = panels["ret"].values.astype(np.float64)
        to_np    = panels["turnover"].fillna(0.0).clip(0.0, 50.0).values.astype(np.float64)

        log_to = np.log1p(to_np)
        # Δlog_to: first difference along time axis
        volchg       = np.empty_like(log_to)
        volchg[0, :] = np.nan
        volchg[1:, :] = np.diff(log_to, axis=0)

        result = {}
        for w, col in [
            (self.w10, "cor__ret_volchg_corr_10d"),
            (self.w20, "cor__ret_volchg_corr_20d"),
        ]:
            mp = _min_periods(w, self.min_frac)
            result[col] = pd.Series(
                _rolling_corr_last(ret_np, volchg, w, mp),
                index=stocks,
            )

        return pd.DataFrame(result, index=stocks)

    def output_cols(self):
        return ["cor__ret_volchg_corr_10d", "cor__ret_volchg_corr_20d"]