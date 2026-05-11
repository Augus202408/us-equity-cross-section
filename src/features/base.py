"""
src/features/base.py
--------------------
Abstract base class for all feature (factor) implementations.

Design contract:
    Every feature class must inherit from BaseFeature and implement compute().
    The pipeline calls compute() without knowing the feature's internal params —
    all configuration is injected at instantiation time from features.yaml.

Panel dict convention:
    compute() receives a dict of wide-format DataFrames, one per raw column:
        panels = {
            "ret":     pd.DataFrame(index=dates, columns=permnos),
            "vol":     pd.DataFrame(index=dates, columns=permnos),
            "prc":     pd.DataFrame(index=dates, columns=permnos),
            ...
        }
    Each panel is pre-sliced to [date_t - max_lookback : date_t] by the
    pipeline before being passed to compute(). Features only see history,
    never future data.

Output contract:
    compute() returns a pd.DataFrame with:
        - index   : permno (stock identifiers), same as panel columns
        - columns : output factor column names  (e.g. "mom_ret_5d")
        - values  : float cross-sectional factor values
        - NaN     : stocks with insufficient data get NaN (never raise)

Metadata contract (class-level attributes):
    name          : str   — unique identifier, used as group name in output
    required_cols : list  — raw columns needed from the panel dict
    group         : str   — feature group name (matches features.yaml key)

Lookback contract (instance-level attribute):
    self.lookback : int   — maximum history in trading days needed by this
                           instance. Set in __init__ based on params.
                           dependency_resolver uses this to determine how
                           far back the panel must be loaded.

Inputs:
    panels  : dict[str, pd.DataFrame]  — pre-sliced wide panels
    date_t  : pd.Timestamp             — the date for which to compute factors

Outputs:
    pd.DataFrame with index=[date_t], columns=[factor_names], one row.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseFeature(ABC):
    """
    Abstract base class for all factor implementations.

    Subclasses must:
        1. Define class attributes: name, required_cols, group
        2. Implement __init__ to accept yaml params and set self.lookback
        3. Implement compute(panels, date_t) -> pd.DataFrame

    Example subclass skeleton:
        class MyFactor(BaseFeature):
            name          = "my_factor"
            required_cols = ["ret", "vol"]
            group         = "liquidity"

            def __init__(self, window: int = 20):
                self.window   = window
                self.lookback = window          # history needed

            def compute(self, panels, date_t):
                ret = panels["ret"].loc[:date_t].tail(self.window)
                vol = panels["vol"].loc[:date_t].tail(self.window)
                result = ...                    # cross-sectional Series
                return pd.DataFrame(
                    {"my_factor_20d": result},
                    index=[date_t]
                )
    """

    # ------------------------------------------------------------------
    # Class-level metadata — must be overridden by every subclass
    # ------------------------------------------------------------------

    #: Unique identifier for this feature class.
    #: Used as a prefix/key in the registry and output column names.
    name: str = ""

    #: Raw data columns this feature needs from the panel dict.
    #: dependency_resolver reads this to determine what to load.
    required_cols: list[str] = []

    #: Feature group this class belongs to (matches features.yaml key).
    group: str = ""

    # ------------------------------------------------------------------
    # Instance-level attribute — must be set in subclass __init__
    # ------------------------------------------------------------------

    #: Maximum trading-day history needed by this instance.
    #: Set in __init__ based on the actual params (e.g. max(windows)).
    lookback: int = 1

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def compute(
        self,
        panels: dict[str, pd.DataFrame],
        date_t: pd.Timestamp,
    ) -> pd.DataFrame:
        """
        Compute cross-sectional factor values for date_t.

        Args:
            panels:  Dict of wide DataFrames {col_name: (dates x permnos)}.
                     Each panel is pre-sliced to cover at least self.lookback
                     trading days ending at date_t (inclusive).
            date_t:  The date for which factors are computed.
                     panels.index[-1] == date_t is guaranteed by the pipeline.

        Returns:
            pd.DataFrame with:
                index   = permno (stock identifiers)
                columns = output column names
                values  = float, NaN for stocks with insufficient data

        Must never raise — use NaN for any error or insufficient data case.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Helpers available to all subclasses
    # ------------------------------------------------------------------

    def _slice(
        self,
        panels: dict[str, pd.DataFrame],
        col: str,
        date_t: pd.Timestamp,
        n: int,
    ) -> pd.DataFrame:
        """
        Convenience method: return the last n rows of panels[col] up to
        and including date_t.

        Args:
            panels: Panel dict passed to compute()
            col:    Column name to slice (must be in required_cols)
            date_t: End date (inclusive)
            n:      Number of trading days to return

        Returns:
            pd.DataFrame of shape (<=n, n_stocks).
            May have fewer than n rows near the start of the panel.
        """
        panel = panels[col]
        loc   = panel.index.get_loc(date_t)
        return panel.iloc[max(0, loc - n + 1) : loc + 1]

    def _today(
        self,
        panels: dict[str, pd.DataFrame],
        col: str,
        date_t: pd.Timestamp,
    ) -> pd.Series:
        """
        Convenience method: return the cross-sectional Series for date_t.

        Args:
            panels: Panel dict passed to compute()
            col:    Column name
            date_t: Target date

        Returns:
            pd.Series indexed by stock_id, values are floats.
        """
        return panels[col].loc[date_t]

    def output_cols(self) -> list[str]:
        """
        Return the list of output column names this instance will produce.
        Default implementation returns [self.name].
        Override in subclasses that produce multiple columns.
        """
        return [self.name]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lookback={self.lookback})"