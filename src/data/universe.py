"""
src/data/universe.py
--------------------
Builds a point-in-time daily stock universe from CRSP to avoid survivorship bias.

Design principle:
    Uses CRSP Monthly Stock File (msf) + Name/Exchange history (msenames) to determine
    which stocks were *actually* listed on each date. Stocks that were delisted before
    a given date are excluded — we never look forward in the construction.

Inputs:
    - configs/base.yaml + configs/data_load.yaml  (via DataLoadCfg)
    - WRDS database connection

Outputs:
    - data/interim/universe/universe_YYYY_MM.parquet
      Columns: [date, permno, ticker, cusip, exchange_code, share_code, price, volume]

Usage:
    python -m src.data.universe          # build and save full universe
    from src.data.universe import load_universe_for_date, get_permnos_for_date
"""

import logging
from datetime import date
from pathlib import Path

import pandas as pd
import wrds

from src.utils.config_loader import DataLoadCfg, load_data_load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# WRDS connection
# ---------------------------------------------------------------------------

def connect_wrds(cfg: DataLoadCfg) -> wrds.Connection:
    """
    Open and return a WRDS database connection using credentials from cfg.
    If cfg.wrds.username is empty, WRDS will prompt interactively.
    """
    return wrds.Connection(wrds_username=cfg.wrds.username or None)


# ---------------------------------------------------------------------------
# CRSP raw data fetching
# ---------------------------------------------------------------------------

def fetch_crsp_universe(db: wrds.Connection, cfg: DataLoadCfg) -> pd.DataFrame:
    """
    Query CRSP monthly stock file joined with name history to get
    point-in-time exchange and share-code information.

    Uses cfg.crsp for table names and cfg.start_date / cfg.end_date for range.

    Returns raw dataframe with columns:
        [date, permno, ticker, cusip, exchange_code, share_code, price, volume]
    """
    query = f"""
        SELECT
            a.date,
            a.permno,
            b.ticker,
            b.cusip,
            b.exchcd   AS exchange_code,
            b.shrcd    AS share_code,
            ABS(a.prc) AS price,
            a.vol      AS volume
        FROM
            {cfg.crsp.library}.{cfg.crsp.msf} AS a
        JOIN
            {cfg.crsp.library}.{cfg.crsp.msenames} AS b
            ON  a.permno  = b.permno
            AND b.namedt  <= a.date       -- name record was active on this date
            AND b.nameendt >= a.date      -- name record had not yet expired
        WHERE
            a.date BETWEEN '{cfg.start_date}' AND '{cfg.end_date}'
        ORDER BY
            a.date, a.permno
    """
    logger.info("Fetching CRSP universe %s → %s", cfg.start_date, cfg.end_date)
    return db.raw_sql(query, date_cols=["date"])


# ---------------------------------------------------------------------------
# Universe filtering and ranking
# ---------------------------------------------------------------------------

def apply_universe_filters(df: pd.DataFrame, cfg: DataLoadCfg) -> pd.DataFrame:
    """
    Apply point-in-time eligibility filters to the raw CRSP data.

    Filters applied (all sourced from cfg.universe):
        - Share code in valid_share_codes  (ordinary common shares: 10, 11)
        - Exchange code in valid_exchange_codes  (NYSE=1, AMEX=2, NASDAQ=3)
        - Price >= min_price  (removes penny stocks)
    """
    u = cfg.universe
    mask = (
        df["share_code"].isin(u.valid_share_codes) &
        df["exchange_code"].isin(u.valid_exchange_codes) &
        df["price"].ge(u.min_price)
    )
    filtered = df.loc[mask].copy()
    logger.info("Universe filter: %d → %d rows", len(df), len(filtered))
    return filtered


def compute_dollar_volume(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a trailing-12-month average dollar volume column per permno.
    Used to rank stocks by liquidity for universe selection.

    Adds column: avg_dv_12m
    Returns the dataframe sorted by [permno, date].
    """
    df = df.sort_values(["permno", "date"]).copy()
    df["dollar_volume"] = df["price"] * df["volume"]

    # 12-month rolling mean of dollar volume, minimum 3 observations
    df["avg_dv_12m"] = (
        df.groupby("permno")["dollar_volume"]
          .transform(lambda s: s.rolling(12, min_periods=3).mean())
    )
    return df


def select_top_n_by_liquidity(df: pd.DataFrame, cfg: DataLoadCfg) -> pd.DataFrame:
    """
    For each month-end date, keep only the top target_size stocks ranked
    by trailing average dollar volume. Stocks without enough history are
    excluded (avg_dv_12m is NaN).

    This mirrors how institutional index providers construct investable universes.
    """
    n = cfg.universe.target_size

    def _top_n(group: pd.DataFrame) -> pd.DataFrame:
        return group.dropna(subset=["avg_dv_12m"]).nlargest(n, "avg_dv_12m")

    result = df.groupby("date", group_keys=False).apply(_top_n)
    logger.info(
        "Selected top-%d stocks per month-end across %d dates",
        n, result["date"].nunique()
    )
    return result


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------

def _universe_path(cfg: DataLoadCfg, year: int, month: int) -> Path:
    """Return the parquet path for a given year-month universe snapshot."""
    return cfg.storage.universe_dir / f"universe_{year:04d}_{month:02d}.parquet"


def save_universe_month(df: pd.DataFrame,
                        year: int,
                        month: int,
                        cfg: DataLoadCfg) -> Path:
    """
    Save the universe snapshot for a single year-month to parquet.
    Creates the directory if it does not exist.
    Returns the path written.
    """
    cfg.storage.universe_dir.mkdir(parents=True, exist_ok=True)
    path = _universe_path(cfg, year, month)
    df.to_parquet(path, compression=cfg.storage.compression, index=False)
    logger.info("Saved universe → %s (%d rows)", path, len(df))
    return path


def load_universe_for_date(target_date: date, cfg: DataLoadCfg) -> pd.DataFrame:
    """
    Load the universe parquet corresponding to target_date's year-month.
    Returns a dataframe of eligible permnos active in that month.

    Raises FileNotFoundError if the universe file has not been built yet.
    """
    path = _universe_path(cfg, target_date.year, target_date.month)
    if not path.exists():
        raise FileNotFoundError(
            f"Universe file not found: {path}. Run universe.py first."
        )
    return pd.read_parquet(path)


def get_permnos_for_date(target_date: date, cfg: DataLoadCfg) -> list[int]:
    """
    Convenience wrapper — return a list of permno integers for target_date's month.
    """
    df = load_universe_for_date(target_date, cfg)
    return df["permno"].tolist()


# ---------------------------------------------------------------------------
# CRSP–TAQ ticker link table
# ---------------------------------------------------------------------------

def load_crsp_taq_link(db: wrds.Connection) -> pd.DataFrame:
    """
    Load the WRDS CRSP–TAQ linking table.
    Maps permno → sym_root (TAQ ticker) with point-in-time date bounds,
    preventing errors from ticker symbols being reused by different companies.

    Returns dataframe with columns: [permno, sym_root, sdate, edate]
    """
    query = """
        SELECT permno, sym_root, sdate, edate
        FROM wrdsapps.wrds_crsp_taqm
        ORDER BY permno, sdate
    """
    logger.info("Fetching CRSP-TAQ link table")
    return db.raw_sql(query, date_cols=["sdate", "edate"])


def get_tickers_for_permnos_on_date(link_df: pd.DataFrame,
                                    permnos: list[int],
                                    target_date: date) -> dict[int, str]:
    """
    Return a {permno: sym_root} mapping that is valid on target_date.
    Filters the link table to rows where sdate <= target_date <= edate.

    Handles ticker recycling — a sym_root may map to different permnos
    at different points in time, and this function respects that.
    """
    td = pd.Timestamp(target_date)
    mask = (
        link_df["permno"].isin(permnos) &
        link_df["sdate"].le(td) &
        link_df["edate"].ge(td)
    )
    subset = link_df.loc[mask]
    return dict(zip(subset["permno"], subset["sym_root"]))


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def build_and_save_universe(db: wrds.Connection, cfg: DataLoadCfg) -> None:
    """
    Full pipeline to construct and persist the point-in-time universe:
        1. Fetch raw CRSP data for the configured date range
        2. Apply share code / exchange / price filters
        3. Compute trailing 12-month average dollar volume
        4. Select top-N stocks per month by liquidity
        5. Save one parquet file per year-month
    """
    raw      = fetch_crsp_universe(db, cfg)
    filtered = apply_universe_filters(raw, cfg)
    ranked   = compute_dollar_volume(filtered)
    universe = select_top_n_by_liquidity(ranked, cfg)

    for (year, month), group in universe.groupby(
            [universe["date"].dt.year, universe["date"].dt.month]):
        save_universe_month(group, int(year), int(month), cfg)

    logger.info("Universe build complete.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    cfg = load_data_load_config()
    db  = connect_wrds(cfg)
    try:
        build_and_save_universe(db, cfg)
    finally:
        db.close()