"""
src/features/pipeline/feature_pipeline.py
------------------------------------------
Feature engineering pipeline.

Orchestrates the full feature computation workflow:
    1. Load active features from the registry (driven by features.yaml)
    2. Resolve dependencies (required columns, max lookback)
    3. Load the full panel into memory once (warmup period included)
    4. Iterate over trading days, slicing the panel in-memory per date
    5. Call each feature's compute(panels, date_t) and merge results
    6. Save one parquet file per trading day

Cache strategy:
    A shared cache dict is passed to all features on each date_t.
    Features that share intermediate computations (e.g. rolling mean of ret)
    check the cache before computing and store results for others to reuse.
    The cache persists across dates for pre-computed full-panel intermediates.

Panel dict format passed to feature.compute():
    {
        "ret":  pd.DataFrame(index=dates[-lookback:date_t], columns=permnos),
        "vol":  pd.DataFrame(index=dates[-lookback:date_t], columns=permnos),
        ...
    }
    Sliced to [date_t - max_lookback, date_t] inclusive.

Output:
    data/interim/features_interday/features_YYYYMMDD.parquet
    Columns: [stock_id_col, feature_col_1, feature_col_2, ...]
    One file per trading day. Index is reset (no MultiIndex).

Usage:
    python -m src.features.pipeline.feature_pipeline
    python -m src.features.pipeline.feature_pipeline --start 2020-01-01 --end 2020-12-31
    python -m src.features.pipeline.feature_pipeline --overwrite
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.features.registry import build_active_features
from src.features.pipeline.dependency_resolver import DependencyResolver
from src.utils.config_loader import load_feature_config, load_data_read_config, FeatureCfg
from src.utils.data_reader import DataReader
from src.utils.trading_calendar import TradingCalendar

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _feature_path(date: pd.Timestamp, cfg: FeatureCfg) -> Path:
    """Return the output parquet path for features on trading day t."""
    filename = f"{cfg.output.file_prefix}{date.strftime('%Y%m%d')}.parquet"
    return cfg.output.features_dir / filename


# ---------------------------------------------------------------------------
# Warmup start date
# ---------------------------------------------------------------------------

def _warmup_start(
    start: str,
    max_lookback: int,
    calendar: TradingCalendar,
) -> str:
    """
    Return the date that is max_lookback trading days before start.
    This ensures the first label date has full history for all features.

    If shifting back exceeds the calendar, returns the earliest available date.
    """
    try:
        warmup = calendar.shift(pd.Timestamp(start), -max_lookback)
        return warmup.strftime("%Y-%m-%d")
    except IndexError:
        return calendar[0].strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Per-day computation
# ---------------------------------------------------------------------------

def process_one_day(
    date_t: pd.Timestamp,
    resolver: DependencyResolver,
    cfg: FeatureCfg,
    features: list,
    overwrite: bool = False,
    profile: bool = False,
) -> bool:
    """
    Compute all active features for a single trading day and save to parquet.

    Args:
        date_t:    Target trading day
        resolver:  DependencyResolver with panels already built
        cfg:       FeatureCfg
        features:  List of active BaseFeature instances
        overwrite: Re-compute even if output file already exists
        profile:   If True, log per-feature timing (use for debugging slowness)

    Returns:
        True if a file was written, False if skipped.
    """
    import time

    out_path = _feature_path(date_t, cfg)

    if out_path.exists() and not overwrite:
        logger.debug("Already exists, skipping: %s", out_path.name)
        return False

    t0 = time.perf_counter()

    # Slice panels in memory — no I/O
    panels = resolver.slice_panels(date_t)

    if not panels or all(p.empty for p in panels.values()):
        logger.debug("Empty panels for %s — skipping", date_t.date())
        return False

    t_slice = time.perf_counter()

    # Shared cache for intermediate computations across features
    cache = resolver.get_cache()

    # Compute each feature and collect results.
    frames: list[pd.DataFrame] = []
    timings: dict[str, float] = {}

    for feature in features:
        t_feat = time.perf_counter()
        try:
            result = feature.compute(panels, date_t)
            if result is not None and not result.empty:
                frames.append(result)
        except Exception as exc:
            logger.warning(
                "Feature '%s' failed on %s: %s",
                feature.name, date_t.date(), exc
            )
        timings[feature.name] = time.perf_counter() - t_feat

    if profile:
        total = sum(timings.values())
        for name, t in sorted(timings.items(), key=lambda x: -x[1]):
            logger.info("  [profile] %-30s %.3fs  (%.0f%%)", name, t, t / total * 100)

    if not frames:
        logger.debug("No feature results for %s — skipping", date_t.date())
        return False

    t_compute = time.perf_counter()

    # Merge all feature DataFrames column-wise on permno index
    merged = pd.concat(frames, axis=1)

    # Reset index so permno becomes a regular column
    id_col = cfg.data.stock_id_col
    output = merged.reset_index().rename(columns={"index": id_col})
    output.index.name = None

    t_merge = time.perf_counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(out_path, compression=cfg.output.compression, index=False)

    t_end = time.perf_counter()

    if profile:
        logger.info(
            "  [profile] slice=%.3fs compute=%.3fs merge=%.3fs io=%.3fs total=%.3fs",
            t_slice - t0,
            t_compute - t_slice,
            t_merge - t_compute,
            t_end - t_merge,
            t_end - t0,
        )

    logger.debug(
        "Saved %s (%d stocks, %d features)",
        out_path.name, len(output), len(output.columns) - 1
    )
    return True


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_feature_pipeline(
    cfg: FeatureCfg,
    reader: DataReader,
    calendar: TradingCalendar,
    start: Optional[str] = None,
    end: Optional[str] = None,
    overwrite: bool = False,
) -> None:
    """
    Run the full feature engineering pipeline.

    Steps:
        1. Instantiate active features from registry
        2. Resolve dependencies (required cols, max lookback)
        3. Load full panel into memory (with warmup period)
        4. Iterate over trading days in [start, end]
        5. For each day: slice panel, compute features, save parquet

    Args:
        cfg:       FeatureCfg from load_feature_config()
        reader:    DataReader (for raw data loading)
        calendar:  TradingCalendar
        start:     Override start date (default: cfg.start_date)
        end:       Override end date   (default: cfg.end_date)
        overwrite: Re-compute existing files
    """
    start = start or cfg.start_date
    end   = end   or cfg.end_date

    # Step 1: instantiate active features
    features = build_active_features(cfg.feature_groups)
    if not features:
        logger.error("No active features found — check features.yaml.")
        return

    logger.info(
        "Feature pipeline: %d active features, %s to %s",
        len(features), start, end
    )

    # Step 2: resolve dependencies
    resolver = DependencyResolver(features, reader, cfg)

    logger.info("Summary: %s", resolver.summary())

    # Step 3: load full panel (with warmup period)
    warmup_start = _warmup_start(start, resolver.max_lookback, calendar)
    logger.info(
        "Loading panel with warmup: %s to %s (max_lookback=%d)",
        warmup_start, end, resolver.max_lookback
    )
    resolver.build_panels(warmup_start, end)

    # Step 4: iterate over trading days in the actual [start, end] range
    # (warmup days are in the panel but we don't compute features for them)
    trading_days = calendar.get_range(start, end)
    if trading_days.empty:
        logger.error("No trading days in range %s to %s", start, end)
        return

    cfg.output.features_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped = 0
    n_failed  = 0

    for i, date_t in enumerate(trading_days, 1):
        try:
            written = process_one_day(
                date_t    = date_t,
                resolver  = resolver,
                cfg       = cfg,
                features  = features,
                overwrite = overwrite,
                profile   = (i <= 3),   # profile first 3 days only
            )
            if written:
                n_written += 1
            else:
                n_skipped += 1
        except Exception as exc:
            logger.error("Failed on %s: %s", date_t.date(), exc)
            n_failed += 1

        if i % 250 == 0:
            logger.info(
                "[%d/%d] written=%d skipped=%d failed=%d",
                i, len(trading_days), n_written, n_skipped, n_failed
            )

    logger.info(
        "Feature pipeline complete — written: %d | skipped: %d | failed: %d",
        n_written, n_skipped, n_failed
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Run the feature engineering pipeline"
    )
    parser.add_argument("--start",     default=None, help="Override start date YYYY-MM-DD")
    parser.add_argument("--end",       default=None, help="Override end date   YYYY-MM-DD")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute even if output files already exist")
    args = parser.parse_args()

    feat_cfg = load_feature_config()
    dr_cfg   = load_data_read_config()
    calendar = TradingCalendar.load(dr_cfg.calendar)
    reader   = DataReader(dr_cfg, calendar)

    run_feature_pipeline(
        cfg      = feat_cfg,
        reader   = reader,
        calendar = calendar,
        start    = args.start,
        end      = args.end,
        overwrite = args.overwrite,
    )