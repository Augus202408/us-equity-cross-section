"""
src/analysis/loader.py
-----------------------
Load and assemble data needed for analysis from trial output files.

Responsibilities:
    1. Load all per-window prediction parquets from a trial directory
    2. Merge overlapping windows by (date, permno) -> mean(y_pred), first(y_true)
    3. Load corresponding label columns (raw_ret, demean_ret) from labels_dir
    4. Return a unified analysis DataFrame

Output DataFrame columns:
    date, permno, y_pred, y_true (label_rank),
    raw_ret (fwd_ret_Nd), demean_ret (label_rel_Nd)
"""

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_trial_predictions(trial_dir: Path) -> pd.DataFrame:
    """
    Load all pred_*.parquet files from a trial directory.
    Merge overlapping (date, permno) by averaging y_pred, keeping first y_true.

    Returns DataFrame with columns: [date, permno, y_pred, y_true]
    """
    trial_dir = Path(trial_dir)
    pred_files = sorted(trial_dir.glob("pred_*.parquet"))

    if not pred_files:
        raise FileNotFoundError(f"No pred_*.parquet files found in {trial_dir}")

    parts = [pd.read_parquet(f) for f in pred_files]
    raw = pd.concat(parts, ignore_index=True)

    logger.info(
        "Loaded %d prediction files | %d rows before dedup",
        len(pred_files), len(raw),
    )

    # Resolve overlapping windows: group by (date, permno), avg y_pred
    agg_dict = {"y_pred": ("y_pred", "mean")}
    if "y_true" in raw.columns:
        agg_dict["y_true"] = ("y_true", "first")

    merged = (
        raw.groupby(["date", "permno"], as_index=False)
        .agg(**agg_dict)
    )
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values(["date", "permno"]).reset_index(drop=True)

    logger.info(
        "After dedup: %d rows | %d unique dates | %d unique stocks",
        len(merged),
        merged["date"].nunique(),
        merged["permno"].nunique(),
    )

    return merged


def load_labels(
    dates:          list[pd.Timestamp],
    labels_dir:     Path,
    raw_ret_col:    str,
    demean_ret_col: str,
    stock_id_col:   str = "permno",
) -> pd.DataFrame:
    """
    Load raw return and demean return columns from per-day label parquets.

    Args:
        dates:          List of dates to load.
        labels_dir:     Path to labels directory.
        raw_ret_col:    e.g. "fwd_ret_3d"
        demean_ret_col: e.g. "label_rel_3d"
        stock_id_col:   stock identifier column

    Returns:
        DataFrame with columns: [date, permno, raw_ret, demean_ret]
    """
    labels_dir = Path(labels_dir)
    parts = []

    for date in dates:
        fpath = labels_dir / f"label_{date.strftime('%Y%m%d')}.parquet"
        if not fpath.exists():
            continue
        try:
            df = pd.read_parquet(
                fpath,
                columns=[stock_id_col, raw_ret_col, demean_ret_col],
            )
            df["date"] = date
            df = df.rename(columns={
                raw_ret_col:    "raw_ret",
                demean_ret_col: "demean_ret",
            })
            parts.append(df)
        except Exception as e:
            logger.warning("Failed to load label file %s: %s", fpath.name, e)

    if not parts:
        raise RuntimeError(f"No label files loaded for {len(dates)} dates.")

    labels = pd.concat(parts, ignore_index=True)
    labels["date"] = pd.to_datetime(labels["date"])
    return labels.sort_values(["date", stock_id_col]).reset_index(drop=True)


def build_analysis_df(
    trial_dir:      Path,
    labels_dir:     Path,
    raw_ret_col:    str = "fwd_ret_3d",
    demean_ret_col: str = "label_rel_3d",
    stock_id_col:   str = "permno",
) -> pd.DataFrame:
    """
    Main loader: combine predictions with label return columns.

    Returns unified DataFrame with columns:
        date, permno, y_pred, y_true, raw_ret, demean_ret
    """
    preds = load_trial_predictions(trial_dir)
    dates = list(preds["date"].unique())

    labels = load_labels(
        dates          = dates,
        labels_dir     = labels_dir,
        raw_ret_col    = raw_ret_col,
        demean_ret_col = demean_ret_col,
        stock_id_col   = stock_id_col,
    )

    df = preds.merge(labels, on=["date", stock_id_col], how="left")

    n_missing = df["raw_ret"].isna().sum()
    if n_missing > 0:
        logger.warning("%d rows missing raw_ret after merge", n_missing)

    logger.info(
        "Analysis DataFrame ready | %d rows | %d dates",
        len(df), df["date"].nunique(),
    )

    return df


def load_meta(exp_dir: Path) -> dict:
    """Load meta.json from experiment directory."""
    meta_path = Path(exp_dir) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found in {exp_dir}")
    return json.loads(meta_path.read_text())


def load_window_dates(trial_dir: Path) -> list[dict]:
    """
    Infer window date ranges from pred_*.parquet filenames.
    Returns list of dicts: [{window_id, val_start, val_end}, ...]
    """
    trial_dir = Path(trial_dir)
    windows = []
    for i, f in enumerate(sorted(trial_dir.glob("pred_*.parquet")), start=1):
        stem = f.stem  # pred_YYYYMMDD_YYYYMMDD
        parts = stem.split("_")
        windows.append({
            "window_id": i,
            "val_start": pd.Timestamp(parts[1]),
            "val_end":   pd.Timestamp(parts[2]),
        })
    return windows