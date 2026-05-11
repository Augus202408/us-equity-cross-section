"""
scripts/build_calendar.py
-------------------------
One-time script to build and save the trading calendar.
Run this once after data download is complete.

Usage:
    python -m scripts.build_calendar
"""

from src.utils.config_loader import load_data_read_config
from src.utils.trading_calendar import TradingCalendar

cfg = load_data_read_config()

tc = TradingCalendar.build(
    ccfg            = cfg.calendar,
    daily_dir       = cfg.daily.dir,
    day_file_prefix = cfg.daily.day_file_prefix,
)

print(tc)