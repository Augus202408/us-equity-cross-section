"""
src/utils/data_reader.py
------------------------
Unified data reader for the quant research pipeline.

Storage layout (per-day partition):
    data/interim/daily_base/YYYY/MM/daily_YYYYMMDD.parquet
    One file per trading day, all stocks for that day in one file.

Public methods on DataReader:

    read_one_day(date)
        Read a single trading day. Returns ~3000 rows.

    read_range(start, end)
        Read all trading days in [start, end] and concatenate.
        Primary method for feature engineering and rolling training.

    load_panel(start, end)
        Same as read_range but returns a MultiIndex (date, stock_id) DataFrame,
        ready for in-memory window slicing without further I/O.

    update(calendar, d)
        Rolling update: drop the oldest d trading days from disk,
        append the latest d trading days from a provided DataFrame.
        Used to keep a live window without re-downloading the full history.

    read_universe(start, end)
        Load monthly universe snapshots for a date range.

All methods return standardised DataFrames:
    - date column parsed as pd.Timestamp
    - sorted by [date_col, stock_id_col]  (from config)
    - dtypes enforced from config
    - only requested columns loaded (columns= parameter)

Configuration:
    All paths, column names, dtypes, and layout rules come from
    configs/data_read.yaml via DataReadCfg.  Nothing is hardcoded here.

Usage:
    from src.utils.config_loader import load_data_read_config
    from src.utils.data_reader import DataReader

    cfg    = load_data_read_config()
    tc     = TradingCalendar.load(cfg.calendar)        # load from cache
    reader = DataReader(cfg, tc)

    # Single day
    df = reader.read_one_day("2023-06-15")

    # Date range (for feature engineering)
    df = reader.read_range("2020-01-01", "2022-12-31")

    # Panel for rolling training (in-memory MultiIndex)
    panel = reader.load_panel("2018-01-01", "2022-12-31",
                              columns=["ret", "vol", "prc"])

    # Rolling update: drop oldest 5 days, add new 5 days
    reader.update(d=5, new_data=latest_df)
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.config_loader import DataReadCfg, DailyReadCfg, UniverseReadCfg
from src.utils.trading_calendar import TradingCalendar

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standardisation helpers
# ---------------------------------------------------------------------------

def _apply_dtypes(df: pd.DataFrame, dtype_map: dict[str, str]) -> pd.DataFrame:
    """Cast columns to canonical dtypes where they exist in df."""
    for col, dtype in dtype_map.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype, errors="ignore")
    return df


def _parse_date_col(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Ensure the date column is datetime64[ns]."""
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    return df


def _sort(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Sort by keys that exist in df, reset index."""
    sort_by = [k for k in keys if k in df.columns]
    return df.sort_values(sort_by).reset_index(drop=True)


def _filter_date_range(df: pd.DataFrame,
                       date_col: str,
                       start: Optional[str],
                       end: Optional[str]) -> pd.DataFrame:
    """Filter df to rows in [start, end] on date_col."""
    if date_col not in df.columns:
        return df
    if start:
        df = df[df[date_col] >= pd.Timestamp(start)]
    if end:
        df = df[df[date_col] <= pd.Timestamp(end)]
    return df


def _standardise(df: pd.DataFrame,
                 dcfg: DailyReadCfg,
                 start: Optional[str] = None,
                 end: Optional[str] = None) -> pd.DataFrame:
    """
    Full standardisation pipeline driven entirely by DailyReadCfg:
        parse date -> filter range -> cast dtypes -> sort
    """
    df = _parse_date_col(df, dcfg.date_col)
    df = _filter_date_range(df, dcfg.date_col, start, end)
    df = _apply_dtypes(df, dcfg.dtypes)
    df = _sort(df, dcfg.sort_keys)
    return df


# ---------------------------------------------------------------------------
# Path helpers — all path logic centralised here, driven by DailyReadCfg
# ---------------------------------------------------------------------------

def _build_day_path(dcfg: DailyReadCfg, date: pd.Timestamp) -> Path:
    """
    Build the parquet path for a single trading day from DailyReadCfg.

    Layout controlled by dcfg.day_subdir_layout:
        "YYYY/MM"  ->  <dir>/YYYY/MM/<prefix>YYYYMMDD.parquet
        "flat"     ->  <dir>/<prefix>YYYYMMDD.parquet
    """
    date_key = date.strftime("%Y%m%d")
    filename = f"{dcfg.day_file_prefix}{date_key}.parquet"

    if dcfg.day_subdir_layout == "YYYY/MM":
        return dcfg.dir / f"{date.year:04d}" / f"{date.month:02d}" / filename
    elif dcfg.day_subdir_layout == "flat":
        return dcfg.dir / filename
    else:
        raise ValueError(
            f"Unknown day_subdir_layout '{dcfg.day_subdir_layout}'. "
            "Supported: 'YYYY/MM', 'flat'."
        )


# ---------------------------------------------------------------------------
# Low-level single-day reader
# ---------------------------------------------------------------------------

def _read_one_day_raw(dcfg: DailyReadCfg,
                      date: pd.Timestamp,
                      columns: Optional[list[str]] = None) -> pd.DataFrame:
    """
    Read a single day's parquet file.
    Returns empty DataFrame (with a warning) if the file does not exist.
    """
    path = _build_day_path(dcfg, date)
    if not path.exists():
        logger.warning("Day file not found: %s", path)
        return pd.DataFrame()
    df = pd.read_parquet(path, columns=columns)
    logger.debug("Loaded %s (%d rows)", path.name, len(df))
    return df


# ---------------------------------------------------------------------------
# DataReader — public interface
# ---------------------------------------------------------------------------

class DataReader:
    """
    Unified reader for all datasets in the pipeline.

    Instantiate once per session with a DataReadCfg and a TradingCalendar.
    All read methods use the calendar to enumerate trading days — no filesystem
    scanning, no guessing which dates exist.

    Args:
        cfg:      DataReadCfg from load_data_read_config()
        calendar: TradingCalendar instance (from TradingCalendar.load(cfg.calendar))
    """

    def __init__(self, cfg: DataReadCfg, calendar: TradingCalendar) -> None:
        self._cfg      = cfg
        self._dcfg     = cfg.daily      # DailyReadCfg
        self._ucfg     = cfg.universe   # UniverseReadCfg
        self._calendar = calendar       # TradingCalendar

    # ------------------------------------------------------------------
    # 1. Read a single trading day
    # ------------------------------------------------------------------

    def read_one_day(self,
                     date: str,
                     columns: Optional[list[str]] = None,
                     stock_ids: Optional[list] = None) -> pd.DataFrame:
        """
        Read all stocks for exactly one trading date.

        Args:
            date:      Trading date "YYYY-MM-DD"
            columns:   Column subset to load (None = all columns)
            stock_ids: Optional filter on cfg.daily.stock_id_col

        Returns:
            Standardised DataFrame (~3000 rows for a full universe day).
        """
        ts = pd.Timestamp(date)
        df = _read_one_day_raw(self._dcfg, ts, columns)
        if df.empty:
            return df

        df = _standardise(df, self._dcfg, date, date)

        if stock_ids is not None:
            df = df[df[self._dcfg.stock_id_col].isin(stock_ids)]

        return df

    # ------------------------------------------------------------------
    # 2. Read a contiguous date range
    # ------------------------------------------------------------------

    def read_range(self,
                   start: Optional[str] = None,
                   end: Optional[str] = None,
                   columns: Optional[list[str]] = None,
                   stock_ids: Optional[list] = None) -> pd.DataFrame:
        """
        Read all trading days in [start, end] and concatenate into one DataFrame.

        Trading days are enumerated from the TradingCalendar — not by scanning
        the filesystem. Days in the calendar that have no parquet file on disk
        (e.g. not yet downloaded) are silently skipped with a warning.

        Args:
            start:     Start date "YYYY-MM-DD" (default: cfg.start_date)
            end:       End date   "YYYY-MM-DD" (default: cfg.end_date)
            columns:   Column subset to load
            stock_ids: Optional stock identifier filter

        Returns:
            Concatenated and standardised DataFrame sorted by [date, stock_id].
        """
        start = start or self._cfg.start_date
        end   = end   or self._cfg.end_date

        # Get trading days from calendar — authoritative source
        trading_days = self._calendar.get_range(start, end)

        if trading_days.empty:
            logger.warning("No trading days in calendar between %s and %s", start, end)
            return pd.DataFrame()

        frames = []
        missing = []
        for day in trading_days:
            df = _read_one_day_raw(self._dcfg, day, columns)
            if df.empty:
                missing.append(day.strftime("%Y-%m-%d"))
            else:
                frames.append(df)

        if missing:
            logger.warning(
                "%d trading days had no data on disk: %s%s",
                len(missing),
                ", ".join(missing[:5]),
                f" ... (+{len(missing)-5} more)" if len(missing) > 5 else "",
            )

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        df = _standardise(df, self._dcfg, start, end)

        if stock_ids is not None:
            df = df[df[self._dcfg.stock_id_col].isin(stock_ids)]

        logger.info(
            "read_range: %s to %s -> %d rows, %d stocks, %d/%d trading days loaded",
            start, end, len(df),
            df[self._dcfg.stock_id_col].nunique()
            if self._dcfg.stock_id_col in df.columns else 0,
            len(frames),
            len(trading_days),
        )
        return df

    # ------------------------------------------------------------------
    # 3. Load full panel into memory (for rolling training)
    # ------------------------------------------------------------------

    def load_panel(self,
                   start: Optional[str] = None,
                   end: Optional[str] = None,
                   columns: Optional[list[str]] = None,
                   stock_ids: Optional[list] = None) -> pd.DataFrame:
        """
        Load a date range into memory as a MultiIndex (date, stock_id) DataFrame.

        After this call all rolling window slicing happens in memory via .loc[],
        with zero additional disk I/O per window. Intended for rolling training
        where the same data is accessed many times with different window boundaries.

        Memory estimate:
            3000 stocks × 252 days/year × 12 cols × 8 bytes ≈ 73MB per year
            15 years ≈ 1.1GB — fits comfortably on a standard laptop.

        Args:
            start:     Start date (default: cfg.start_date)
            end:       End date   (default: cfg.end_date)
            columns:   Column subset (reduces memory footprint)
            stock_ids: Optional stock filter

        Returns:
            DataFrame with MultiIndex [date_col, stock_id_col], sorted for
            fast .loc[start:end] slicing.

        Example:
            panel = reader.load_panel("2015-01-01", "2022-12-31",
                                      columns=["ret", "prc", "vol"])
            # Slice a rolling window — pure in-memory, no I/O
            window = panel.loc["2018-01-01":"2020-12-31"]
        """
        df = self.read_range(start=start, end=end,
                             columns=columns, stock_ids=stock_ids)
        if df.empty:
            return df

        idx_cols = [c for c in self._dcfg.sort_keys if c in df.columns]
        df = df.set_index(idx_cols).sort_index()

        logger.info(
            "load_panel: %d rows in memory, index levels: %s",
            len(df), idx_cols
        )
        return df

    # ------------------------------------------------------------------
    # 4. Rolling update — drop oldest d days, append newest d days
    # ------------------------------------------------------------------

    def update(self,
               d: int,
               new_data: pd.DataFrame,
               cfg_compression: Optional[str] = None) -> None:
        """
        Rolling window update for live/incremental use:
            1. Identify the oldest d trading days from self._calendar
               that have files on disk
            2. Delete those files (and their empty parent directories)
            3. Write the d newest days from new_data as new parquet files

        Args:
            d:               Number of days to drop from the start and add at the end
            new_data:        DataFrame containing the d newest days to write.
                             Must have the date_col column.
            cfg_compression: Parquet compression codec (default: snappy).

        Raises:
            ValueError: if new_data does not contain date_col,
                        or if d > number of days in the calendar.
        """
        date_col    = self._dcfg.date_col
        compression = cfg_compression or "snappy"

        if date_col not in new_data.columns:
            raise ValueError(
                f"new_data must contain the date column '{date_col}'."
            )

        # Step 1: find oldest d days from calendar that have files on disk
        all_days = self._calendar.dates
        existing_days = [
            d_ for d_ in all_days
            if _build_day_path(self._dcfg, d_).exists()
        ]

        if len(existing_days) < d:
            raise ValueError(
                f"Requested to drop {d} days but only "
                f"{len(existing_days)} day files exist on disk."
            )

        days_to_drop = sorted(existing_days)[:d]

        # Step 2: delete the oldest d day files
        for day in days_to_drop:
            path = _build_day_path(self._dcfg, day)
            if path.exists():
                path.unlink()
                logger.debug("Deleted: %s", path)
            # Clean up empty YYYY/MM sub-directories
            parent = path.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
                logger.debug("Removed empty directory: %s", parent)
                grandparent = parent.parent
                if grandparent.exists() and not any(grandparent.iterdir()):
                    grandparent.rmdir()
                    logger.debug("Removed empty directory: %s", grandparent)

        logger.info("Dropped %d oldest day files (%s to %s)",
                    d,
                    days_to_drop[0].strftime("%Y-%m-%d"),
                    days_to_drop[-1].strftime("%Y-%m-%d"))

        # Step 3: write new days from new_data
        new_data = new_data.copy()
        new_data[date_col] = pd.to_datetime(new_data[date_col])
        new_dates = sorted(new_data[date_col].unique())

        if len(new_dates) != d:
            logger.warning(
                "new_data contains %d distinct dates but d=%d. "
                "Writing all %d dates.",
                len(new_dates), d, len(new_dates)
            )

        for date_ts in new_dates:
            day_df    = new_data[new_data[date_col] == date_ts].copy()
            day_df    = _standardise(day_df, self._dcfg)
            path      = _build_day_path(self._dcfg, date_ts)
            path.parent.mkdir(parents=True, exist_ok=True)
            day_df.to_parquet(path, compression=compression, index=False)
            logger.debug("Wrote: %s (%d rows)", path.name, len(day_df))

        logger.info(
            "Added %d new day files (%s to %s)",
            len(new_dates),
            new_dates[0].strftime("%Y-%m-%d"),
            new_dates[-1].strftime("%Y-%m-%d"),
        )

    # ------------------------------------------------------------------
    # Universe snapshots
    # ------------------------------------------------------------------

    def read_universe(self,
                      start: Optional[str] = None,
                      end: Optional[str] = None) -> pd.DataFrame:
        """
        Load and concatenate monthly universe snapshots for a date range.
        File paths are built from cfg.universe (UniverseReadCfg).

        Returns DataFrame sorted by cfg.universe.sort_keys.
        """
        start = start or self._cfg.start_date
        end   = end   or self._cfg.end_date

        s_period = pd.Period(start, freq="M")
        e_period = pd.Period(end,   freq="M")

        frames = []
        period = s_period
        while period <= e_period:
            filename = (
                f"{self._ucfg.file_prefix}"
                f"{period.year:04d}_{period.month:02d}.parquet"
            )
            path = self._ucfg.dir / filename
            if path.exists():
                frames.append(pd.read_parquet(path))
            else:
                logger.debug("Universe file missing: %s", filename)
            period += 1

        if not frames:
            logger.warning("No universe files found for %s to %s", start, end)
            return pd.DataFrame()

        df      = pd.concat(frames, ignore_index=True)
        df      = _parse_date_col(df, self._ucfg.date_col)
        sort_by = [k for k in self._ucfg.sort_keys if k in df.columns]
        return df.sort_values(sort_by).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    def list_available_days(self) -> pd.Series:
        """
        Return all trading days in the calendar as a sorted Series.
        Note: these are days the calendar knows about, not necessarily
        all downloaded. Use read_one_day() to check if a specific file exists.
        """
        return self._calendar.dates

    def list_available_universe_months(self) -> list[str]:
        """Return sorted list of 'YYYY_MM' strings for existing universe files."""
        pattern    = f"{self._ucfg.file_prefix}*.parquet"
        files      = sorted(self._ucfg.dir.glob(pattern))
        prefix_len = len(self._ucfg.file_prefix)
        return [f.stem[prefix_len:] for f in files]

    def describe(self) -> dict:
        """
        Return a summary of what data is currently available.
        Useful as the first cell in any notebook.
        """
        months = self.list_available_universe_months()
        cal    = self._calendar
        return {
            "calendar_days":          len(cal),
            "calendar_start":         cal[0].date()  if len(cal) else None,
            "calendar_end":           cal[-1].date() if len(cal) else None,
            "universe_months":        months,
            "universe_month_count":   len(months),
            "daily_dir":              str(self._dcfg.dir),
            "universe_dir":           str(self._ucfg.dir),
            "date_col":               self._dcfg.date_col,
            "stock_id_col":           self._dcfg.stock_id_col,
            "sort_keys":              self._dcfg.sort_keys,
            "day_subdir_layout":      self._dcfg.day_subdir_layout,
        }