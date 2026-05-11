"""
src/labels/label_pipeline.py
-----------------------------
Label generation pipeline for the quant research project.

Computes all configured label types for every trading day in the configured
date range. Output is one parquet file per trading day stored under
data/interim/labels/.

Supported label types (controlled by labels.yaml -> active):
    forward_return  : H-day cumulative return using CRSP ret field.
                      Per-horizon clip thresholds (clip_by_horizon).
                      Optional cross-sectional demeaning (demean_by_date).
                      Optional is_clip flag column (save_is_clip).

    quantile_group  : Cross-sectional quantile bucket integer (0 = lowest,
                      N-1 = highest). Based on demeaned or raw forward return.
                      Requires forward_return to be active.

    rank_label      : Cross-sectional normalised rank in [0, 1].
                      rank_norm = (rank - 1) / (n_valid - 1)
                      0 = lowest return stock, 1 = highest return stock.
                      Comparable across days with different universe sizes.
                      Requires forward_return to be active.

Return computation (forward_return):
    fwd_ret_Hd = (1+ret_{t+1}) * (1+ret_{t+2}) * ... * (1+ret_{t+H}) - 1
    CRSP ret already includes dividends and split adjustments —
    equivalent to a backward-adjusted holding period return.

Design:
    The full ret panel is loaded into memory once at the start of the pipeline.
    All forward return computations are pure in-memory slicing — no per-day
    file I/O inside the main loop. Calendar boundary handling is done by
    checking whether future dates exist in the panel index, not via try/except.

Output columns per active label (H = horizon, N = n_groups):
    fwd_ret_{H}d          raw cumulative return        (forward_return)
    label_rel_{H}d        cross-sectionally demeaned   (forward_return)
    is_clip_{H}d          1 if clipped, else 0         (forward_return)
    quantile_{H}d_{N}g    integer group 0..N-1         (quantile_group)
    label_rank_{H}d       normalised rank in [0, 1]    (rank_label)

Inputs:
    - configs/labels.yaml                    (via LabelCfg)
    - data/interim/daily_base/YYYY/MM/       (per-day parquet files)
    - data/interim/trading_calendar.parquet

Outputs:
    - data/interim/labels/label_YYYYMMDD.parquet
      Columns: [stock_id_col, <label columns>]
      One file per trading day t; labels describe the future from t.

Usage:
    python -m src.labels.label_pipeline
    python -m src.labels.label_pipeline --overwrite
    python -m src.labels.label_pipeline --start 2020-01-01 --end 2020-12-31
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config_loader import (
    load_label_config, load_data_read_config,
    LabelCfg, ForwardReturnCfg, QuantileGroupCfg, RankLabelCfg,
)
from src.utils.data_reader import DataReader
from src.utils.trading_calendar import TradingCalendar

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _label_path(date: pd.Timestamp, cfg: LabelCfg) -> Path:
    """Return the output parquet path for labels on trading day t."""
    filename = f"{cfg.output.file_prefix}{date.strftime('%Y%m%d')}.parquet"
    return cfg.output.labels_dir / filename


# ---------------------------------------------------------------------------
# Panel loading
# ---------------------------------------------------------------------------

def load_ret_panel(cfg: LabelCfg,
                   reader: DataReader,
                   start: str,
                   end: str) -> pd.DataFrame:
    """
    Load the full ret column into memory as a wide DataFrame:
        rows  = pd.Timestamp trading dates
        cols  = stock identifiers (permno)
        values = daily holding period return (CRSP ret)

    This panel is loaded once and reused for all trading days and all horizons,
    eliminating per-day file I/O inside the main loop.

    Returns:
        DataFrame with shape (n_dates, n_stocks), index=date, columns=stock_id.
        Missing values are NaN (stock not in universe on that date).
    """
    id_col  = cfg.data.stock_id_col
    ret_col = cfg.data.ret_col
    date_col = reader._dcfg.date_col

    logger.info("Loading ret panel into memory: %s to %s", start, end)

    # Load long-format panel then pivot to wide
    df = reader.read_range(
        start   = start,
        end     = end,
        columns = [date_col, id_col, ret_col],
    )

    if df.empty:
        raise ValueError(f"No daily data found for {start} to {end}.")

    wide = df.pivot(index=date_col, columns=id_col, values=ret_col)
    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()

    logger.info(
        "Ret panel loaded: %d dates x %d stocks",
        len(wide), len(wide.columns)
    )
    return wide


# ---------------------------------------------------------------------------
# Forward return computation (in-memory)
# ---------------------------------------------------------------------------

def compute_forward_returns(
        date_t: pd.Timestamp,
        ret_panel: pd.DataFrame,
        cfg: LabelCfg,
        fr_cfg: ForwardReturnCfg,
) -> Optional[pd.DataFrame]:
    """
    Compute H-day forward cumulative returns for all horizons, using the
    pre-loaded ret panel. All operations are purely in-memory.

    For horizon H on date t:
        fwd_ret_Hd = (1+ret_{t+1}) * ... * (1+ret_{t+H}) - 1

    Future dates are located by position in the panel index — no calendar.shift()
    calls, no try/except for boundary handling. If fewer than H future dates
    exist in the panel, that horizon gets NaN for all stocks.

    Args:
        date_t:    Base trading day
        ret_panel: Wide DataFrame (index=date, columns=stock_id)
        cfg:       LabelCfg
        fr_cfg:    ForwardReturnCfg

    Returns:
        DataFrame with columns [stock_id_col, label columns] for date_t.
        Returns None if date_t is not in the panel.
    """
    id_col = cfg.data.stock_id_col

    if date_t not in ret_panel.index:
        return None

    # Position of date_t in the panel
    pos   = ret_panel.index.get_loc(date_t)
    max_h = max(fr_cfg.horizons)

    # Slice future rows: positions pos+1 .. pos+max_H
    future_slice = ret_panel.iloc[pos + 1 : pos + max_h + 1]  # shape: (<=max_h, n_stocks)

    # Stocks present on date_t (use as universe)
    stocks_t = ret_panel.loc[date_t].dropna().index
    result   = pd.DataFrame({id_col: stocks_t})
    result   = result.set_index(id_col)

    for h in fr_cfg.horizons:
        window = future_slice.iloc[:h]   # first h future rows

        if len(window) < h:
            # Not enough future dates — calendar boundary
            result[fr_cfg.raw_col(h)]   = np.nan
            result[fr_cfg.label_col(h)] = np.nan
            if fr_cfg.save_is_clip:
                result[fr_cfg.clip_col(h)] = np.nan
            continue

        # Cumulative product along time axis (axis=0), per stock
        # skipna=False: any NaN in the window propagates to NaN result
        cum_ret = (1 + window).prod(axis=0, skipna=False) - 1

        # Align to date_t universe (stocks not in future get NaN)
        cum_ret = cum_ret.reindex(stocks_t)

        if fr_cfg.return_type == "log":
            cum_ret = np.log1p(cum_ret)

        raw = cum_ret.copy()

        # Per-horizon clip
        is_clip  = pd.Series(0, index=raw.index)
        clip_val = fr_cfg.clip_for(h)
        if clip_val is not None:
            is_clip = ((raw > clip_val) | (raw < -clip_val)).astype(int)
            raw     = raw.clip(lower=-clip_val, upper=clip_val)

        # Cross-sectional demeaning
        if fr_cfg.demean_by_date:
            valid_count = raw.notna().sum()
            if valid_count >= fr_cfg.min_universe:
                label = raw - raw.mean()
            else:
                logger.debug(
                    "Too few stocks on %s (h=%d): %d < min_universe %d",
                    date_t.date(), h, valid_count, fr_cfg.min_universe
                )
                label = pd.Series(np.nan, index=raw.index)
        else:
            label = raw.copy()

        if fr_cfg.save_raw:
            result[fr_cfg.raw_col(h)]   = raw.values
        result[fr_cfg.label_col(h)]     = label.values
        if fr_cfg.save_is_clip:
            result[fr_cfg.clip_col(h)]  = is_clip.values

    return result.reset_index()


# ---------------------------------------------------------------------------
# Quantile group computation
# ---------------------------------------------------------------------------

def compute_quantile_groups(
        forward_result: pd.DataFrame,
        cfg: LabelCfg,
        qg_cfg: QuantileGroupCfg,
        fr_cfg: ForwardReturnCfg,
) -> pd.DataFrame:
    """
    For each horizon in qg_cfg.horizons, assign each stock to a quantile
    bucket (0 = lowest, N-1 = highest) based on its forward return.

    Args:
        forward_result: Output of compute_forward_returns()
        cfg:            LabelCfg
        qg_cfg:         QuantileGroupCfg
        fr_cfg:         ForwardReturnCfg (for source column name resolution)

    Returns:
        forward_result with quantile columns appended.
    """
    result = forward_result.copy()

    for h in qg_cfg.horizons:
        src_col = fr_cfg.label_col(h) if qg_cfg.base_on_demean else fr_cfg.raw_col(h)

        if src_col not in result.columns:
            logger.warning(
                "Source column '%s' not found for quantile grouping (h=%d) — skipping",
                src_col, h
            )
            result[qg_cfg.group_col(h)] = np.nan
            continue

        src         = result[src_col]
        valid_count = src.notna().sum()

        if valid_count < qg_cfg.min_universe:
            result[qg_cfg.group_col(h)] = np.nan
            continue

        try:
            groups = pd.qcut(
                src,
                q=qg_cfg.n_groups,
                labels=False,
                duplicates="drop",
            ).astype("Int64")
        except ValueError:
            groups = pd.Series(pd.NA, index=src.index, dtype="Int64")

        result[qg_cfg.group_col(h)] = groups.values

    return result


# ---------------------------------------------------------------------------
# Rank label computation
# ---------------------------------------------------------------------------

def compute_rank_labels(
        forward_result: pd.DataFrame,
        cfg: LabelCfg,
        rl_cfg: RankLabelCfg,
        fr_cfg: ForwardReturnCfg,
) -> pd.DataFrame:
    """
    For each horizon in rl_cfg.horizons, compute the normalised cross-sectional
    rank of each stock's forward return within the day's universe.

    Normalisation: rank_norm = (rank - 1) / (n_valid - 1)
        0 = lowest return stock, 1 = highest return stock.

    Args:
        forward_result: Output of compute_forward_returns()
        cfg:            LabelCfg
        rl_cfg:         RankLabelCfg
        fr_cfg:         ForwardReturnCfg (for source column name resolution)

    Returns:
        forward_result with rank columns appended.
    """
    result = forward_result.copy()

    for h in rl_cfg.horizons:
        src_col = fr_cfg.label_col(h) if rl_cfg.base_on_demean else fr_cfg.raw_col(h)

        if src_col not in result.columns:
            logger.warning(
                "Source column '%s' not found for rank label (h=%d) — skipping",
                src_col, h
            )
            result[rl_cfg.rank_col(h)] = np.nan
            continue

        src         = result[src_col].astype(float)
        valid_mask  = src.notna()
        valid_count = valid_mask.sum()

        if valid_count < rl_cfg.min_universe:
            result[rl_cfg.rank_col(h)] = np.nan
            continue

        ranks       = src[valid_mask].rank(method="average", ascending=True)
        rank_norm   = (ranks - 1) / (valid_count - 1)
        rank_series = pd.Series(np.nan, index=src.index)
        rank_series[valid_mask] = rank_norm.values
        result[rl_cfg.rank_col(h)] = rank_series.values

    return result


# ---------------------------------------------------------------------------
# Per-day orchestration
# ---------------------------------------------------------------------------

def process_one_day(
        date_t: pd.Timestamp,
        ret_panel: pd.DataFrame,
        cfg: LabelCfg,
        overwrite: bool = False,
) -> bool:
    """
    Compute all active labels for a single trading day and save to parquet.

    Args:
        date_t:    Base trading day
        ret_panel: Pre-loaded wide ret panel (index=date, columns=stock_id)
        cfg:       LabelCfg
        overwrite: Re-compute even if output file already exists

    Returns:
        True if a file was written, False if skipped.
    """
    out_path = _label_path(date_t, cfg)

    if out_path.exists() and not overwrite:
        logger.debug("Already exists, skipping: %s", out_path.name)
        return False

    result: Optional[pd.DataFrame] = None

    # --- Label A: forward return ---
    if cfg.forward_return is not None:
        fr_result = compute_forward_returns(date_t, ret_panel, cfg, cfg.forward_return)
        if fr_result is None or fr_result.empty:
            logger.debug("No forward return data for %s — skipping", date_t.date())
            return False
        result = fr_result

    # --- Label B: quantile group ---
    if cfg.quantile_group is not None:
        if result is None:
            logger.warning(
                "quantile_group requires forward_return to be active. "
                "Skipping for %s", date_t.date()
            )
        else:
            result = compute_quantile_groups(
                result, cfg, cfg.quantile_group, cfg.forward_return
            )

    # --- Label C: rank label ---
    if cfg.rank_label is not None:
        if result is None:
            logger.warning(
                "rank_label requires forward_return to be active. "
                "Skipping for %s", date_t.date()
            )
        else:
            result = compute_rank_labels(
                result, cfg, cfg.rank_label, cfg.forward_return
            )

    if result is None or result.empty:
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_path, compression=cfg.output.compression, index=False)
    logger.debug("Saved %s (%d rows, %d cols)",
                 out_path.name, len(result), len(result.columns))
    return True


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_label_pipeline(cfg: LabelCfg,
                       reader: DataReader,
                       start: Optional[str] = None,
                       end: Optional[str] = None,
                       overwrite: bool = False) -> None:
    """
    Run label generation for all trading days in [start, end].

    Loads the full ret panel into memory once, then iterates over trading
    days performing purely in-memory label computations.

    Args:
        cfg:       LabelCfg from load_label_config()
        reader:    DataReader (provides read_range for panel loading)
        start:     Override start date (default: cfg.start_date)
        end:       Override end date   (default: cfg.end_date)
        overwrite: Re-compute existing files
    """
    start = start or cfg.start_date
    end   = end   or cfg.end_date

    cfg.output.labels_dir.mkdir(parents=True, exist_ok=True)

    # Load full ret panel once — all label computation is in-memory from here
    ret_panel = load_ret_panel(cfg, reader, start, end)

    trading_days = ret_panel.index
    logger.info(
        "Label pipeline: %s to %s (%d trading days), active=%s",
        start, end, len(trading_days), cfg.active
    )

    n_written = 0
    n_skipped = 0
    n_failed  = 0

    for i, date_t in enumerate(trading_days, 1):
        try:
            written = process_one_day(date_t, ret_panel, cfg, overwrite=overwrite)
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
        "Label pipeline complete — written: %d | skipped: %d | failed: %d",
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
        description="Generate forward return and quantile group labels"
    )
    parser.add_argument("--start",     default=None, help="Override start date YYYY-MM-DD")
    parser.add_argument("--end",       default=None, help="Override end date   YYYY-MM-DD")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute even if output files already exist")
    args = parser.parse_args()

    label_cfg = load_label_config()
    dr_cfg    = load_data_read_config()
    calendar  = TradingCalendar.load(dr_cfg.calendar)
    reader    = DataReader(dr_cfg, calendar)

    run_label_pipeline(
        cfg       = label_cfg,
        reader    = reader,
        start     = args.start,
        end       = args.end,
        overwrite = args.overwrite,
    )