"""
src/features/groups/calendar.py
---------------------------------
Calendar features (cyc__*).
panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register


@register
class CycDow(BaseFeature):
    name          = "cyc_dow"
    required_cols = ["ret"]
    group         = "calendar"

    def __init__(self) -> None:
        self.lookback = 1

    def compute(self, panels, date_t):
        stocks      = panels["ret"].columns
        dow         = float(date_t.dayofweek)
        is_week_end = float(dow >= 4)
        return pd.DataFrame({
            "cyc__dow":         pd.Series(dow,         index=stocks),
            "cyc__is_week_end": pd.Series(is_week_end, index=stocks),
        }, index=stocks)

    def output_cols(self): return ["cyc__dow", "cyc__is_week_end"]


@register
class CycMonthEnd(BaseFeature):
    name          = "cyc_month_end"
    required_cols = ["ret"]
    group         = "calendar"

    def __init__(self) -> None:
        self.lookback = 25

    def compute(self, panels, date_t):
        stocks     = panels["ret"].columns
        slice_idx  = panels["ret"].index
        same_month = [d for d in slice_idx
                      if d.year == date_t.year and d.month == date_t.month]
        is_month_end = float(date_t == max(same_month)) if same_month else 0.0
        return pd.DataFrame({
            "cyc__is_month_end": pd.Series(is_month_end, index=stocks),
        }, index=stocks)

    def output_cols(self): return ["cyc__is_month_end"]