"""
scripts/build_marginal_returns.py
----------------------------------
Build marginal return files for IC decay analysis.

For each trading day t, stores the single-day return at each lag H:
    ret_Hd = ret of the H-th trading day after t

This gives the "marginal" return at each horizon, used to compute:
    IC_decay(H) = corr(pred_t, ret_{t+H})

Sampled lags: [1, 2, 3, 4, 5, 7, 10, 15, 20]
Covers short (1-5d), medium (7-10d), long (15-20d) horizons.

Output:
    data/interim/returns/marginal/marginal_YYYYMMDD.parquet
    Columns: [permno, ret_1d, ret_2d, ret_3d, ret_4d, ret_5d,
                       ret_7d, ret_10d, ret_15d, ret_20d]
    One file per date t. NaN if the target date is beyond the calendar end.

Usage:
    python scripts/build_marginal_returns.py
    python scripts/build_marginal_returns.py --start 2015-01-01 --end 2022-12-31
    python scripts/build_marginal_returns.py --overwrite
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Make project root importable when run as a script
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_data_read_config
from src.utils.data_reader import DataReader
from src.utils.trading_calendar import TradingCalendar

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Sampled lags (trading days after t)
LAGS = [1, 2, 3, 4, 5, 7, 10, 15, 20]

# ---------------------------------------------------------------------------

def build_marginal_returns(
    start:     str,
    end:       str,
    out_dir:   Path,
    reader:    DataReader,
    calendar:  TradingCalendar,
    overwrite: bool = False,
) -> None:

    out_dir.mkdir(parents=True, exist_ok=True)

    dates     = calendar.get_range(start, end)
    all_dates = calendar.get_range(
        calendar[0].strftime("%Y-%m-%d"),
        calendar[-1].strftime("%Y-%m-%d"),
    )
    # Build a date -> integer index map for fast lag lookup
    all_dates_list = list(all_dates)
    date_to_idx    = {d: i for i, d in enumerate(all_dates_list)}
    idx_to_date    = {i: d for d, i in date_to_idx.items()}
    max_idx        = len(all_dates_list) - 1

    n_written  = 0
    n_skipped  = 0

    for t in dates:
        out_path = out_dir / f"marginal_{pd.Timestamp(t).strftime('%Y%m%d')}.parquet"

        if out_path.exists() and not overwrite:
            n_skipped += 1
            continue

        t_idx = date_to_idx.get(pd.Timestamp(t))
        if t_idx is None:
            continue

        # For each lag, read ret from the target date
        lag_series = {}
        for h in LAGS:
            target_idx = t_idx + h
            if target_idx > max_idx:
                lag_series[f"ret_{h}d"] = None
                continue

            target_date = idx_to_date[target_idx]
            try:
                day_df = reader.read_one_day(
                    target_date.strftime("%Y-%m-%d"),
                    columns=["permno", "ret"],
                )
                if day_df is None or day_df.empty:
                    lag_series[f"ret_{h}d"] = None
                    continue
                s = day_df.set_index("permno")["ret"].rename(f"ret_{h}d")
                lag_series[f"ret_{h}d"] = s
            except Exception as e:
                logger.warning("Failed to read %s for lag %d: %s", target_date, h, e)
                lag_series[f"ret_{h}d"] = None

        # Base universe from date t
        try:
            base_df = reader.read_one_day(
                pd.Timestamp(t).strftime("%Y-%m-%d"),
                columns=["permno"],
            )
        except Exception:
            continue
        if base_df is None or base_df.empty:
            continue

        result = base_df[["permno"]].copy()
        for col, s in lag_series.items():
            if s is None:
                result[col] = float("nan")
            else:
                result = result.merge(
                    s.reset_index().rename(columns={"permno": "permno"}),
                    on="permno", how="left",
                )

        result.to_parquet(out_path, index=False, compression="snappy")
        n_written += 1

        if n_written % 100 == 0:
            logger.info("Progress: %d written, %d skipped", n_written, n_skipped)

    logger.info(
        "Done. written=%d | skipped=%d | lags=%s",
        n_written, n_skipped, LAGS,
    )


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build marginal return files.")
    parser.add_argument("--start",     default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",       default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    dr_cfg   = load_data_read_config()
    calendar = TradingCalendar.load(dr_cfg.calendar)
    reader   = DataReader(dr_cfg, calendar)

    out_dir = PROJECT_ROOT / "data" / "interim" / "returns" / "marginal"

    start = args.start or calendar[0].strftime("%Y-%m-%d")
    end   = args.end   or calendar[-1].strftime("%Y-%m-%d")

    logger.info(
        "Building marginal returns | %s -> %s | lags=%s | out=%s",
        start, end, LAGS, out_dir,
    )

    build_marginal_returns(
        start     = start,
        end       = end,
        out_dir   = out_dir,
        reader    = reader,
        calendar  = calendar,
        overwrite = args.overwrite,
    )


if __name__ == "__main__":
    main()