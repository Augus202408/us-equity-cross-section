"""
src/utils/trading_calendar.py
-----------------------------
Trading calendar derived from the filenames of downloaded daily parquet files.

Design principle:
    The calendar is the set of dates for which a daily parquet file exists
    on disk. No external library, no separate build step, no fallback logic.
    If the file is there, the date is a trading day.

Inputs:
    - data/interim/daily_base/YYYY/MM/daily_YYYYMMDD.parquet  (existing files)
    - CalendarCfg (base.yaml -> calendar:)  for path and date_col settings

Outputs:
    - data/interim/trading_calendar.parquet  (cached, rebuilt on demand)
      Columns: [<date_col>]  one row per trading day, sorted ascending

Public interface — TradingCalendar class:
    tc = TradingCalendar.build(cfg.calendar, cfg.daily.dir)
         Build from filenames and save to disk.

    tc = TradingCalendar.load(cfg.calendar)
         Load from cached parquet.

    tc.dates                      pd.Series of all trading days
    tc.get_range(start, end)      pd.Series of days in [start, end]
    tc.is_trading_day(dt)         bool
    tc.shift(dt, n)               Timestamp n trading days from dt
    tc.count_between(start, end)  int, exclusive of endpoints
    tc.month_end_days(start, end) pd.Series of last trading day per month
    tc[i]                         Timestamp at integer position i

Usage:
    from src.utils.config_loader import load_data_read_config
    from src.utils.trading_calendar import TradingCalendar

    cfg = load_data_read_config()

    # First time: build from filenames and cache to disk
    tc = TradingCalendar.build(cfg.calendar, cfg.daily.dir)

    # Subsequent uses: load from cache
    tc = TradingCalendar.load(cfg.calendar)

    days  = tc.get_range("2020-01-01", "2022-12-31")
    t_plus_3 = tc.shift("2023-06-15", 3)
"""

import logging
from pathlib import Path

import pandas as pd

from src.utils.config_schemas import CalendarCfg, DailyReadCfg

logger = logging.getLogger(__name__)


class TradingCalendar:
    """
    Immutable sorted list of US equity trading days, derived from
    the filenames of downloaded daily parquet files.

    All query methods accept str ("YYYY-MM-DD") or pd.Timestamp.
    """

    def __init__(self, dates: pd.Series) -> None:
        self._dates   = pd.to_datetime(dates).sort_values().reset_index(drop=True)
        self._date_set: set[pd.Timestamp] = set(self._dates)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(cls,
              ccfg: CalendarCfg,
              daily_dir: Path,
              day_file_prefix: str = "daily_") -> "TradingCalendar":
        """
        Scan all parquet filenames under daily_dir, parse the 8-digit date
        from each filename, and save the unique sorted dates to ccfg.path.

        Args:
            ccfg:            CalendarCfg (path and date_col from base.yaml)
            daily_dir:       Root of per-day parquet files
                             (e.g. data/interim/daily_base/)
            day_file_prefix: Filename prefix to strip when parsing the date
                             (e.g. "daily_" -> daily_20100104.parquet -> 20100104)

        Raises:
            FileNotFoundError if no parquet files are found under daily_dir.
        """
        files = sorted(daily_dir.glob("**/*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"No parquet files found in {daily_dir}. "
                "Run downloader.py first."
            )

        prefix_len = len(day_file_prefix)
        dates: list[pd.Timestamp] = []
        for f in files:
            date_str = f.stem[prefix_len:]   # e.g. "daily_20100104" -> "20100104"
            try:
                dates.append(pd.Timestamp(date_str))
            except Exception:
                logger.debug("Skipping unrecognised filename: %s", f.name)

        if not dates:
            raise FileNotFoundError(
                "No parseable date filenames found. "
                f"Expected format: {day_file_prefix}YYYYMMDD.parquet"
            )

        unique_dates = pd.Series(sorted(set(dates)), name=ccfg.date_col)
        tc = cls(unique_dates)
        tc._save(ccfg)
        logger.info(
            "Built trading calendar from %d files: %d trading days (%s to %s)",
            len(files), len(tc), tc[0].date(), tc[-1].date()
        )
        return tc

    @classmethod
    def load(cls, ccfg: CalendarCfg) -> "TradingCalendar":
        """
        Load the trading calendar from the cached parquet file.

        Raises:
            FileNotFoundError if not yet built — call build() first.
        """
        if not ccfg.path.exists():
            raise FileNotFoundError(
                f"Trading calendar not found: {ccfg.path}. "
                "Call TradingCalendar.build() first."
            )
        df    = pd.read_parquet(ccfg.path)
        dates = pd.to_datetime(df[ccfg.date_col])
        logger.info(
            "Loaded trading calendar: %d days (%s to %s)",
            len(dates), dates.iloc[0].date(), dates.iloc[-1].date()
        )
        return cls(dates)

    def _save(self, ccfg: CalendarCfg) -> None:
        """Persist dates to ccfg.path as parquet."""
        ccfg.path.parent.mkdir(parents=True, exist_ok=True)
        self._dates.to_frame(name=ccfg.date_col).to_parquet(
            ccfg.path, index=False
        )
        logger.info("Saved trading calendar -> %s (%d days)", ccfg.path, len(self))

    # ------------------------------------------------------------------
    # Core properties
    # ------------------------------------------------------------------

    @property
    def dates(self) -> pd.Series:
        """All trading days as a sorted pd.Series of pd.Timestamp."""
        return self._dates.copy()

    def __len__(self) -> int:
        return len(self._dates)

    def __getitem__(self, i: int) -> pd.Timestamp:
        """Access the i-th trading day by integer position (0-based)."""
        return self._dates.iloc[i]

    def __repr__(self) -> str:
        if not len(self):
            return "TradingCalendar(empty)"
        return (
            f"TradingCalendar({len(self)} days, "
            f"{self[0].date()} to {self[-1].date()})"
        )

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def _ts(self, dt) -> pd.Timestamp:
        """Normalise input to a tz-naive pd.Timestamp."""
        return pd.Timestamp(dt).normalize()

    def is_trading_day(self, dt) -> bool:
        """Return True if dt is a trading day in this calendar."""
        return self._ts(dt) in self._date_set

    def get_range(self, start, end) -> pd.Series:
        """
        Return all trading days in [start, end] (inclusive) as a sorted Series.
        Used by DataReader.read_range() to enumerate files to load.
        """
        s    = self._ts(start)
        e    = self._ts(end)
        mask = (self._dates >= s) & (self._dates <= e)
        return self._dates[mask].reset_index(drop=True)

    def shift(self, dt, n: int) -> pd.Timestamp:
        """
        Return the trading day n positions after (n>0) or before (n<0) dt.
        dt does not need to be a trading day — the nearest on-or-after is used
        as the base.

        Raises IndexError if the shift goes outside the calendar range.
        """
        ts      = self._ts(dt)
        on_or_after = self._dates[self._dates >= ts]
        if on_or_after.empty:
            raise IndexError(f"{dt} is after the end of the calendar.")
        base_idx   = on_or_after.index[0]
        target_idx = base_idx + n
        if target_idx < 0 or target_idx >= len(self._dates):
            raise IndexError(
                f"Shift of {n} days from {dt} is outside the calendar range."
            )
        return self._dates.iloc[target_idx]

    def count_between(self, start, end) -> int:
        """
        Count trading days strictly between start and end (both exclusive).
        Useful for verifying T+N label construction gaps.
        """
        s    = self._ts(start)
        e    = self._ts(end)
        mask = (self._dates > s) & (self._dates < e)
        return int(mask.sum())

    def month_end_days(self, start, end) -> pd.Series:
        """
        Return the last trading day of each calendar month in [start, end].
        Useful for universe rebalancing and monthly signal construction.
        """
        in_range = self.get_range(start, end)
        return (
            in_range.to_frame(name="date")
                    .assign(ym=lambda df: df["date"].dt.to_period("M"))
                    .groupby("ym")["date"]
                    .last()
                    .reset_index(drop=True)
        )