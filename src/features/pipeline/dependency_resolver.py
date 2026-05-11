"""
src/features/pipeline/dependency_resolver.py
---------------------------------------------
Resolves data dependencies for a list of active BaseFeature instances.

Responsibilities:
    1. Collect all raw columns needed across all active features (required_cols)
    2. Determine the maximum lookback needed across all features
    3. Build the panel dict from a DataReader, loading only required columns
    4. Pre-slice the panel dict to [warmup_start : date_t] for each date_t
    5. Manage an in-memory cache for intermediate computations shared across
       multiple features (e.g. rolling mean of ret used by several factors)

Panel dict format:
    {
        "ret": pd.DataFrame(index=dates, columns=permnos),  # wide format
        "vol": pd.DataFrame(index=dates, columns=permnos),
        ...
    }
    Each DataFrame covers [warmup_start, end_date] inclusive.
    The pipeline slices [:date_t] before passing to feature.compute().

Cache format:
    {
        ("ret", "rolling_mean", 20): pd.DataFrame(...),   # key = (col, op, param)
        ("ret", "rolling_std",  20): pd.DataFrame(...),
    }
    Features can read from and write to the cache via helper methods.
    Cache is populated lazily — only computed when first requested.

Usage:
    from src.features.pipeline.dependency_resolver import DependencyResolver

    resolver = DependencyResolver(features, reader, cfg)
    resolver.build_panels(start, end)   # loads all required columns once

    for date_t in trading_days:
        panels = resolver.slice_panels(date_t)   # in-memory slice, no I/O
        cache  = resolver.get_cache()
        for feature in features:
            result = feature.compute(panels, date_t)
"""

import logging
from typing import Optional

import pandas as pd

from src.features.base import BaseFeature
from src.utils.data_reader import DataReader
from src.utils.config_schemas import FeatureCfg

logger = logging.getLogger(__name__)


class DependencyResolver:
    """
    Manages data loading and panel slicing for the feature pipeline.

    Instantiate once per pipeline run. Call build_panels() to load all
    required columns into memory, then call slice_panels() inside the
    date loop to get a pre-sliced panel dict for each trading day.
    """

    def __init__(
        self,
        features: list[BaseFeature],
        reader: DataReader,
        cfg: FeatureCfg,
    ) -> None:
        """
        Args:
            features: List of active BaseFeature instances from the registry.
            reader:   DataReader for loading raw daily data.
            cfg:      FeatureCfg from load_feature_config().
        """
        self._features   = features
        self._reader     = reader
        self._cfg        = cfg

        # Derived from features at init time
        self._required_cols: list[str] = self._resolve_required_cols()
        self._max_lookback:  int       = self._resolve_max_lookback()

        # Populated by build_panels()
        self._panels: dict[str, pd.DataFrame] = {}

        # Shared intermediate computation cache
        # key: (col_name, operation, param) -> pd.DataFrame (wide, all dates)
        self._cache: dict[tuple, pd.DataFrame] = {}

        logger.info(
            "DependencyResolver: %d features, required_cols=%s, max_lookback=%d",
            len(features), self._required_cols, self._max_lookback,
        )

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    def _resolve_required_cols(self) -> list[str]:
        """Collect and deduplicate all raw columns needed by active features."""
        cols: set[str] = set()
        for f in self._features:
            cols.update(f.required_cols)
        return sorted(cols)

    def _resolve_max_lookback(self) -> int:
        """Max lookback across all features — determines warmup period."""
        if not self._features:
            return 0
        return max(f.lookback for f in self._features)

    @property
    def required_cols(self) -> list[str]:
        return self._required_cols

    @property
    def max_lookback(self) -> int:
        return self._max_lookback

    # ------------------------------------------------------------------
    # Panel building (called once before the date loop)
    # ------------------------------------------------------------------

    def build_panels(self, start: str, end: str) -> None:
        """
        Load all required columns from disk and pivot each into a wide
        DataFrame (index=date, columns=stock_id). Stored in self._panels.

        The actual data loaded starts max_lookback trading days before
        `start` to provide warmup history for the first label date.
        This is handled by the pipeline passing an adjusted start date.

        Args:
            start: First date to load (already adjusted for warmup by pipeline)
            end:   Last date to load
        """
        if not self._required_cols:
            logger.warning("No required columns — nothing to load.")
            return

        date_col = self._reader._dcfg.date_col
        id_col   = self._cfg.data.stock_id_col

        logger.info(
            "Building panels: cols=%s, %s to %s",
            self._required_cols, start, end
        )

        cols_to_load = [date_col, id_col] + self._required_cols

        df = self._reader.read_range(
            start   = start,
            end     = end,
            columns = cols_to_load,
        )

        if df.empty:
            raise ValueError(f"No data loaded for {start} to {end}.")

        # Pivot each required column into its own wide DataFrame
        for col in self._required_cols:
            wide = df.pivot(index=date_col, columns=id_col, values=col)
            wide.index   = pd.to_datetime(wide.index)
            wide.columns = wide.columns.astype(int)   # permno as int
            self._panels[col] = wide.sort_index()
            logger.debug(
                "Panel '%s': %d dates x %d stocks",
                col, len(wide), len(wide.columns)
            )

        logger.info("Panels built: %d columns loaded.", len(self._panels))

    # ------------------------------------------------------------------
    # Panel slicing (called inside the date loop)
    # ------------------------------------------------------------------

    def slice_panels(
        self,
        date_t: pd.Timestamp,
        extra_rows: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """
        Return a sliced view of each panel up to and including date_t.
        The slice covers [date_t - max_lookback : date_t] so every feature
        has exactly the history it needs without seeing future data.

        This is a pure index operation — no copying, no I/O.

        Args:
            date_t:     The current computation date.
            extra_rows: Additional rows before max_lookback (rarely needed).

        Returns:
            Dict of sliced wide DataFrames, same keys as self._panels.
        """
        if not self._panels:
            raise RuntimeError("build_panels() must be called before slice_panels().")

        sliced: dict[str, pd.DataFrame] = {}
        for col, panel in self._panels.items():
            if date_t not in panel.index:
                logger.debug("date_t %s not in panel '%s'", date_t.date(), col)
                sliced[col] = panel.iloc[0:0]   # empty DataFrame, same cols
                continue

            pos   = panel.index.get_loc(date_t)
            start = max(0, pos - self._max_lookback - extra_rows + 1)
            sliced[col] = panel.iloc[start : pos + 1]

        return sliced

    # ------------------------------------------------------------------
    # Shared intermediate cache
    # ------------------------------------------------------------------

    def get_cache(self) -> dict[tuple, pd.DataFrame]:
        """
        Return the shared computation cache for use inside feature.compute().

        Cache keys follow the convention: (col_name, operation, *params)
        Examples:
            ("ret", "rolling_mean", 20)
            ("ret", "rolling_std",  20)
            ("vol", "rolling_mean", 5)

        Features check the cache before computing, and write results back
        after computing. The pipeline passes the same cache dict to all
        features on the same date_t, so shared intermediates are computed
        only once per date.

        The cache is NOT cleared between dates — intermediate results that
        are stable across dates (e.g. a full rolling mean panel pre-computed
        once) can be stored here for the lifetime of the pipeline run.

        Returns:
            The shared cache dict (mutable, passed by reference).
        """
        return self._cache

    def precompute(
        self,
        col: str,
        operation: str,
        param: int,
        sliced_panels: dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Compute and cache a common intermediate result if not already cached.
        Returns the cached result immediately if the key exists.

        Supported operations:
            "rolling_mean" : rolling(param).mean() along date axis
            "rolling_std"  : rolling(param).std()  along date axis
            "rolling_sum"  : rolling(param).sum()  along date axis

        Args:
            col:           Raw column name (key in panels)
            operation:     One of the supported operation strings
            param:         Window size
            sliced_panels: Current sliced panel dict (from slice_panels())

        Returns:
            pd.DataFrame with same shape as sliced_panels[col].
        """
        key = (col, operation, param)
        if key in self._cache:
            return self._cache[key]

        panel = sliced_panels.get(col)
        if panel is None or panel.empty:
            return pd.DataFrame()

        if operation == "rolling_mean":
            result = panel.rolling(param, min_periods=1).mean()
        elif operation == "rolling_std":
            result = panel.rolling(param, min_periods=2).std()
        elif operation == "rolling_sum":
            result = panel.rolling(param, min_periods=1).sum()
        else:
            raise ValueError(
                f"Unsupported cache operation '{operation}'. "
                "Supported: rolling_mean, rolling_std, rolling_sum."
            )

        self._cache[key] = result
        return result

    def clear_cache(self) -> None:
        """Clear the intermediate computation cache."""
        self._cache.clear()
        logger.debug("Cache cleared.")

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a summary dict for logging at pipeline startup."""
        return {
            "n_features":     len(self._features),
            "required_cols":  self._required_cols,
            "max_lookback":   self._max_lookback,
            "panels_loaded":  list(self._panels.keys()),
            "panel_shape":    {
                col: (len(p), len(p.columns))
                for col, p in self._panels.items()
            },
        }