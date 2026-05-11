"""
src/features/groups/cross_section.py
--------------------------------------
Cross-sectional rank features (rel__*).
panels convention: pre-sliced, iloc[-1] = today.
"""

import numpy as np
import pandas as pd

from src.features.base import BaseFeature
from src.features.registry import register


@register
class RelRanks(BaseFeature):
    name          = "rel_ranks"
    required_cols = ["ret", "askhi", "bidlo", "prc", "turnover"]
    group         = "cross_section"

    def __init__(self) -> None:
        self.lookback = 1

    def compute(self, panels, date_t):
        today_ret = panels["ret"].iloc[-1]
        today_rv  = ((panels["askhi"] - panels["bidlo"]) / panels["prc"].replace(0, np.nan)).iloc[-1].clip(lower=0.0)
        today_to  = panels["turnover"].iloc[-1]
        stocks    = today_ret.index

        def _rank(s): return s.rank(pct=True, method="average")

        return pd.DataFrame({
            "rel__ret_rank_1d":   _rank(today_ret),
            "rel__rv_rank":       _rank(today_rv),
            "rel__volratio_rank": _rank(today_to),
        }, index=stocks)

    def output_cols(self): return ["rel__ret_rank_1d", "rel__rv_rank", "rel__volratio_rank"]