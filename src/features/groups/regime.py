"""
src/features/groups/regime.py
-------------------------------
Market regime features (reg__*).
Per-date cross-sectional statistics broadcast to all stocks.
panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register


@register
class RegMarket(BaseFeature):
    name          = "reg_market"
    required_cols = ["ret", "askhi", "bidlo", "prc"]
    group         = "regime"

    def __init__(self) -> None:
        self.lookback = 1

    def compute(self, panels, date_t):
        today_ret = panels["ret"].iloc[-1]
        rv_proxy  = ((panels["askhi"] - panels["bidlo"]) / panels["prc"].replace(0, np.nan)).iloc[-1].clip(lower=0.0)
        stocks    = today_ret.index
        return pd.DataFrame({
            "reg__mkt_ret":    pd.Series(float(today_ret.median()),  index=stocks),
            "reg__mkt_rv":     pd.Series(float(rv_proxy.median()),   index=stocks),
            "reg__dispersion": pd.Series(float(today_ret.std()),     index=stocks),
        }, index=stocks)

    def output_cols(self): return ["reg__mkt_ret", "reg__mkt_rv", "reg__dispersion"]