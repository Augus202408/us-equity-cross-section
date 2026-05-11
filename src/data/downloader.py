"""
src/data/downloader.py
----------------------
Main orchestration script for the WRDS data pipeline.

Responsibilities:
    1. Load unified config from configs/base.yaml + configs/data_load.yaml
    2. Build (or reload) the point-in-time stock universe from CRSP msf
    3. Download CRSP daily OHLCV for every year in the configured range
    4. Track progress and support resume / selective rebuilds

Inputs:
    - configs/base.yaml + configs/data_load.yaml  (via DataLoadCfg)
    - WRDS credentials via env var WRDS_USERNAME or interactive prompt

Outputs:
    - data/interim/universe/universe_YYYY_MM.parquet
    - data/interim/daily_base/daily_YYYY.parquet
    - data/interim/logs/pipeline.log

Usage:
    python -m src.data.downloader                        # full run
    python -m src.data.downloader --resume               # skip completed years
    python -m src.data.downloader --rebuild-universe     # force universe rebuild
    python -m src.data.downloader --year 2023            # single year
"""

import argparse
import logging
from datetime import date

from src.utils.config_loader import DataLoadCfg, load_data_load_config
from src.data.universe import connect_wrds, build_and_save_universe
from src.data.daily_bars import build_daily_for_year, build_all_years, _daily_path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_pipeline(cfg: DataLoadCfg,
                 resume: bool = False,
                 rebuild_universe: bool = False,
                 single_year: int = None) -> None:
    """
    Top-level pipeline runner.

    Args:
        cfg:               Fully loaded DataLoadCfg
        resume:            Skip years whose parquet files already exist
        rebuild_universe:  Re-fetch universe from CRSP even if files exist
        single_year:       If set, download only this year (ignores resume)
    """
    cfg.storage.logs_dir.mkdir(parents=True, exist_ok=True)

    db = connect_wrds(cfg)
    logger.info("Connected to WRDS as '%s'", cfg.wrds.username or "<interactive>")

    try:
        # Step 1: Build universe if needed
        first_universe = (
            cfg.storage.universe_dir
            / f"universe_{cfg.start_date[:4]}_{cfg.start_date[5:7]}.parquet"
        )
        if rebuild_universe or not first_universe.exists():
            logger.info("Building point-in-time universe from CRSP...")
            build_and_save_universe(db, cfg)
        else:
            logger.info(
                "Universe files found — skipping "
                "(pass --rebuild-universe to force)"
            )

        # Step 2: Download daily OHLCV
        if single_year:
            path = _daily_path(single_year, cfg)
            if path.exists() and resume:
                logger.info(
                    "daily_%d.parquet already exists — skipping (--resume)",
                    single_year
                )
            else:
                build_daily_for_year(db, single_year, cfg)
        else:
            start_year = int(cfg.start_date[:4])
            end_year   = int(cfg.end_date[:4])

            for year in range(start_year, end_year + 1):
                path = _daily_path(year, cfg)
                if path.exists() and resume:
                    logger.info(
                        "daily_%d.parquet exists — skipping (--resume)", year
                    )
                    continue
                logger.info("Processing year %d", year)
                build_daily_for_year(db, year, cfg)

        logger.info("Pipeline complete.")

    finally:
        db.close()
        logger.info("WRDS connection closed")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="WRDS CRSP daily OHLCV downloader (survivorship-bias-free)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip years whose parquet files already exist"
    )
    parser.add_argument(
        "--rebuild-universe", action="store_true",
        help="Re-fetch universe from CRSP even if files already exist"
    )
    parser.add_argument(
        "--year", type=int, default=None,
        help="Download a single year only"
    )
    return parser.parse_args()


if __name__ == "__main__":
    cfg  = load_data_load_config()
    args = _parse_args()

    # Create logs_dir BEFORE FileHandler opens the log file
    cfg.storage.logs_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                cfg.storage.logs_dir / "pipeline.log", mode="a"
            ),
        ],
    )

    run_pipeline(
        cfg               = cfg,
        resume            = args.resume,
        rebuild_universe  = args.rebuild_universe,
        single_year       = args.year,
    )