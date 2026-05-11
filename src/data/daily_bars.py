"""
src/data/daily_bars.py
----------------------
Downloads daily OHLCV + adjustment factors from CRSP daily stock file (dsf)
for the point-in-time universe constructed by universe.py.

Design principles:
    - Fetches data from WRDS in yearly chunks (avoids query timeouts)
    - Stores one parquet per trading day: daily_base/YYYY/MM/daily_YYYYMMDD.parquet
    - Includes raw prices AND adjustment factors for downstream use
    - Joins against universe to enforce point-in-time membership (no survivorship bias)

Inputs:
    - configs/base.yaml + configs/data_load.yaml  (via DataLoadCfg)
    - data/interim/universe/universe_YYYY_MM.parquet  (built by universe.py)

Outputs:
    - data/interim/daily_base/YYYY/MM/daily_YYYYMMDD.parquet
      One file per trading day, columns:
        [date, permno, prc, openprc, askhi, bidlo, vol,
         shrout, cfacpr, cfacshr, ret, turnover]

Usage:
    python -m src.data.daily_bars                  # all years
    python -m src.data.daily_bars --year 2023       # single year
    python -m src.data.daily_bars --overwrite       # force re-download
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import wrds

from src.utils.config_loader import DataLoadCfg, load_data_load_config
from src.data.universe import connect_wrds

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _day_path(date: pd.Timestamp, cfg: DataLoadCfg) -> Path:
    """
    Return the parquet path for a single trading day.
    Layout: <daily_dir>/YYYY/MM/daily_YYYYMMDD.parquet
    """
    return (
        cfg.storage.daily_dir
        / f"{date.year:04d}"
        / f"{date.month:02d}"
        / f"daily_{date.strftime('%Y%m%d')}.parquet"
    )


def _day_dir(date: pd.Timestamp, cfg: DataLoadCfg) -> Path:
    """Return the sub-directory for a given trading day."""
    return cfg.storage.daily_dir / f"{date.year:04d}" / f"{date.month:02d}"


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def fetch_daily_for_year(db: wrds.Connection,
                         year: int,
                         permnos: list[int],
                         cfg: DataLoadCfg) -> pd.DataFrame:
    """
    Query CRSP dsf for all trading days in a given year.
    Fetching is done yearly to balance query size vs WRDS timeout risk.

    Returns dataframe with columns:
        [date, permno, prc, openprc, askhi, bidlo, vol,
         shrout, cfacpr, cfacshr, ret]
    """
    permno_list = ", ".join(str(p) for p in permnos)
    query = f"""
        SELECT
            date, permno,
            prc, openprc, askhi, bidlo,
            vol, shrout,
            cfacpr, cfacshr, ret
        FROM
            {cfg.crsp.library}.{cfg.crsp.dsf}
        WHERE
            permno IN ({permno_list})
            AND date BETWEEN '{year}-01-01' AND '{year}-12-31'
        ORDER BY
            date, permno
    """
    logger.info("Fetching CRSP dsf for year %d (%d permnos)", year, len(permnos))
    return db.raw_sql(query, date_cols=["date"])


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    CRSP stores prices as negative when they are bid/ask midpoints.
    Take absolute value and drop rows where prc is null.
    """
    df = df.copy()
    df["prc"]     = df["prc"].abs()
    df["openprc"] = df["openprc"].abs()
    return df.dropna(subset=["prc"])


def add_turnover(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily turnover = vol / (shrout * 1000).
    shrout is in thousands in CRSP.
    """
    df = df.copy()
    shares = df["shrout"] * 1000
    df["turnover"] = df["vol"] / shares.replace(0, float("nan"))
    return df


# ---------------------------------------------------------------------------
# Universe filtering (point-in-time)
# ---------------------------------------------------------------------------

def filter_to_universe(df: pd.DataFrame, cfg: DataLoadCfg) -> pd.DataFrame:
    """
    Keep only rows whose (date, permno) pair appears in the monthly universe.
    Enforces point-in-time membership — no survivorship bias.
    """
    if df.empty:
        return df

    year_months = df["date"].dt.to_period("M").unique()
    universe_frames = []

    for ym in year_months:
        path = (
            cfg.storage.universe_dir
            / f"universe_{ym.year:04d}_{ym.month:02d}.parquet"
        )
        if path.exists():
            snap = pd.read_parquet(path, columns=["permno"])
            snap["period"] = ym
            universe_frames.append(snap)
        else:
            logger.debug("No universe file for %s — skipping filter", ym)

    if not universe_frames:
        logger.warning("No universe files found — returning unfiltered data")
        return df

    universe = pd.concat(universe_frames, ignore_index=True)
    df = df.copy()
    df["period"] = df["date"].dt.to_period("M")
    filtered = df.merge(universe, on=["period", "permno"], how="inner")
    filtered = filtered.drop(columns=["period"])

    logger.info(
        "Universe filter: %d → %d rows (%.1f%% retained)",
        len(df), len(filtered), len(filtered) / len(df) * 100
    )
    return filtered


# ---------------------------------------------------------------------------
# Storage helpers — per-day
# ---------------------------------------------------------------------------

def save_daily_one_day(day_df: pd.DataFrame,
                       date: pd.Timestamp,
                       cfg: DataLoadCfg) -> Path:
    """
    Save one trading day's data to its parquet file.
    Creates the YYYY/MM sub-directory if it does not exist.
    Returns the path written.
    """
    directory = _day_dir(date, cfg)
    directory.mkdir(parents=True, exist_ok=True)
    path = _day_path(date, cfg)
    day_df.to_parquet(path, compression=cfg.storage.compression, index=False)
    logger.debug("Saved %s (%d rows)", path.name, len(day_df))
    return path


def save_daily_by_day(df: pd.DataFrame, cfg: DataLoadCfg) -> list[Path]:
    """
    Split a multi-day DataFrame by date and save each day as its own parquet.
    Returns a list of paths written.

    This is the primary storage function — all data ends up as per-day files.
    """
    paths = []
    for date, day_df in df.groupby("date"):
        path = save_daily_one_day(day_df, pd.Timestamp(date), cfg)
        paths.append(path)
    logger.info("Saved %d daily files", len(paths))
    return paths


# ---------------------------------------------------------------------------
# Top-level: build daily data for one year
# ---------------------------------------------------------------------------

def build_daily_for_year(db: wrds.Connection,
                         year: int,
                         cfg: DataLoadCfg,
                         overwrite: bool = False) -> int:
    """
    Full pipeline for a single year:
        1. Collect permnos from monthly universe snapshots
        2. Fetch raw CRSP dsf rows for those permnos
        3. Clean prices and add turnover
        4. Filter to point-in-time universe membership
        5. Split by date and save one parquet per trading day

    Args:
        db:        WRDS connection
        year:      Calendar year to process
        cfg:       DataLoadCfg
        overwrite: If False, skip days whose parquet already exists

    Returns:
        Number of day files written.
    """
    # Collect permnos from all universe months in this year
    permnos: set[int] = set()
    for month in range(1, 13):
        path = (
            cfg.storage.universe_dir
            / f"universe_{year:04d}_{month:02d}.parquet"
        )
        if path.exists():
            snap = pd.read_parquet(path, columns=["permno"])
            permnos.update(snap["permno"].tolist())

    if not permnos:
        logger.warning("No universe files for year %d — skipping", year)
        return 0

    raw      = fetch_daily_for_year(db, year, list(permnos), cfg)
    cleaned  = clean_prices(raw)
    with_to  = add_turnover(cleaned)
    filtered = filter_to_universe(with_to, cfg)

    if filtered.empty:
        logger.warning("No data after filtering for year %d", year)
        return 0

    # Write each trading day as a separate parquet
    n_written = 0
    for date, day_df in filtered.groupby("date"):
        ts   = pd.Timestamp(date)
        path = _day_path(ts, cfg)
        if path.exists() and not overwrite:
            logger.debug("Exists, skipping: %s", path.name)
            continue
        save_daily_one_day(day_df, ts, cfg)
        n_written += 1

    logger.info("Year %d: wrote %d day files", year, n_written)
    return n_written


# ---------------------------------------------------------------------------
# Full pipeline: all years in configured range
# ---------------------------------------------------------------------------

def build_all_years(db: wrds.Connection,
                    cfg: DataLoadCfg,
                    overwrite: bool = False) -> None:
    """
    Process every year in the configured date range.
    Days whose files already exist are skipped unless overwrite=True.
    """
    start_year = int(cfg.start_date[:4])
    end_year   = int(cfg.end_date[:4])

    for year in range(start_year, end_year + 1):
        logger.info("Processing year %d", year)
        build_daily_for_year(db, year, cfg, overwrite=overwrite)

    logger.info("Daily data build complete for %d–%d", start_year, end_year)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Download CRSP daily OHLCV, stored as one parquet per trading day"
    )
    parser.add_argument(
        "--year", type=int, default=None,
        help="Process a single year only (default: all years in config range)"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-download and overwrite existing day files"
    )
    args = parser.parse_args()

    cfg = load_data_load_config()
    db  = connect_wrds(cfg)

    try:
        if args.year:
            build_daily_for_year(db, args.year, cfg, overwrite=args.overwrite)
        else:
            build_all_years(db, cfg, overwrite=args.overwrite)
    finally:
        db.close()