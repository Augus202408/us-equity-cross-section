"""
src/analysis/importance.py
---------------------------
Feature importance analysis over rolling windows.

For LGBM:
    - Load each window's saved booster (.txt)
    - Extract gain and split importance
    - Output 2 chart types per importance_type:
        1. Group absolute sum over windows
        2. Group absolute mean (÷ n_features in group) over windows

For Ridge:
    - Load each window's saved model (.joblib)
    - Extract |coef|
    - Output 4 chart types:
        1. Group algebraic sum
        2. Group absolute sum
        3. Group algebraic mean
        4. Group absolute mean

x-axis: window index (val_start date)
y-axis: importance value per group
Each line = one feature group (mt, vol, liq, ...)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Group name extraction
# ---------------------------------------------------------------------------

def _get_group(col: str) -> str:
    """Extract group prefix from feature name. e.g. 'mt__ret_5d' -> 'mt'"""
    return col.split("__")[0] if "__" in col else "other"


# ---------------------------------------------------------------------------
# LGBM importance loader
# ---------------------------------------------------------------------------

def load_lgbm_importance(
    models_dir:       Path,
    window_dates:     list[dict],
    importance_types: list[str] = ["gain", "split"],
) -> dict[str, pd.DataFrame]:
    """
    Load LGBM importance for each window, aggregate by feature group.

    Args:
        models_dir:       Path to trial's models/ directory.
        window_dates:     List of {window_id, val_start, val_end} dicts.
        importance_types: ["gain", "split"]

    Returns:
        dict: importance_type -> DataFrame [val_start, group_X, group_Y, ...]
              (raw per-feature importance per window, before group aggregation)
    """
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm not installed.")

    results = {imp_type: [] for imp_type in importance_types}

    for w in window_dates:
        wid      = w["window_id"]
        val_start = w["val_start"]
        model_path = models_dir / f"window_{wid:03d}.txt"

        if not model_path.exists():
            logger.warning("Model file not found: %s", model_path)
            continue

        booster = lgb.Booster(model_file=str(model_path))
        names   = booster.feature_name()

        for imp_type in importance_types:
            imp_vals = booster.feature_importance(importance_type=imp_type)
            row = {"val_start": val_start}
            for name, val in zip(names, imp_vals):
                row[name] = float(val)
            results[imp_type].append(row)

    return {
        imp_type: pd.DataFrame(rows).sort_values("val_start").reset_index(drop=True)
        for imp_type, rows in results.items()
        if rows
    }


# ---------------------------------------------------------------------------
# Ridge importance loader
# ---------------------------------------------------------------------------

def load_ridge_importance(
    models_dir:   Path,
    window_dates: list[dict],
) -> pd.DataFrame:
    """
    Load Ridge coefficients for each window.

    Returns DataFrame [val_start, feature_1, feature_2, ...]
    with signed coefficient values.
    """
    try:
        import joblib
    except ImportError:
        raise ImportError("joblib not installed.")

    rows = []
    for w in window_dates:
        wid        = w["window_id"]
        val_start  = w["val_start"]
        model_path = models_dir / f"window_{wid:03d}.joblib"

        if not model_path.exists():
            logger.warning("Model file not found: %s", model_path)
            continue

        obj   = joblib.load(model_path)
        model = obj["model"]
        names = obj.get("feature_names", [])

        row = {"val_start": val_start}
        for name, coef in zip(names, model.coef_):
            row[name] = float(coef)
        rows.append(row)

    return pd.DataFrame(rows).sort_values("val_start").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Group aggregation
# ---------------------------------------------------------------------------

def aggregate_by_group(
    df:         pd.DataFrame,
    date_col:   str  = "val_start",
    signed:     bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Aggregate per-feature importance to group level.

    For each window (row in df), compute per-group:
        abs_sum  : sum of |feature values|
        abs_mean : mean of |feature values| (÷ n_features in group)
        sum      : sum of feature values        (only if signed=True)
        mean     : mean of feature values       (only if signed=True)

    Returns dict: aggregation_type -> DataFrame [val_start, group_A, group_B, ...]
    """
    feature_cols = [c for c in df.columns if c != date_col]

    # Map each feature to its group
    groups: dict[str, list[str]] = {}
    for col in feature_cols:
        g = _get_group(col)
        groups.setdefault(g, []).append(col)

    # Decide which aggregation types to compute
    agg_types = ["abs_sum", "abs_mean"]
    if signed:
        agg_types = ["sum", "abs_sum", "mean", "abs_mean"]

    result: dict[str, list[dict]] = {t: [] for t in agg_types}

    for _, row in df.iterrows():
        row_sum     = {date_col: row[date_col]}
        row_abssum  = {date_col: row[date_col]}
        row_mean    = {date_col: row[date_col]}
        row_absmean = {date_col: row[date_col]}

        for g, cols in groups.items():
            vals = pd.Series(
                [row[c] for c in cols if c in row.index],
                dtype=float,
            )
            n = len(vals)
            row_abssum[g]  = float(vals.abs().sum())
            row_absmean[g] = float(vals.abs().mean()) if n > 0 else np.nan
            if signed:
                row_sum[g]  = float(vals.sum())
                row_mean[g] = float(vals.mean()) if n > 0 else np.nan

        result["abs_sum"].append(row_abssum)
        result["abs_mean"].append(row_absmean)
        if signed:
            result["sum"].append(row_sum)
            result["mean"].append(row_mean)

    return {
        t: pd.DataFrame(rows).sort_values(date_col).reset_index(drop=True)
        for t, rows in result.items()
        if rows
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_importance(
    models_dir:       Path,
    window_dates:     list[dict],
    model_type:       str,
    importance_types: list[str] = ["gain", "split"],
) -> dict:
    """
    Compute feature group importance over rolling windows.

    Args:
        models_dir:       Path to trial models/ directory.
        window_dates:     List of {window_id, val_start, val_end}.
        model_type:       "lgbm" or "ridge".
        importance_types: For lgbm only: ["gain", "split"].

    Returns:
        dict with structure:
            {
              "lgbm": {
                  "gain":  {"abs_sum": df, "abs_mean": df},
                  "split": {"abs_sum": df, "abs_mean": df},
              }
              OR
              "ridge": {
                  "coef": {"sum": df, "abs_sum": df, "mean": df, "abs_mean": df}
              }
            }
    """
    models_dir = Path(models_dir)

    if model_type.lower() == "lgbm":
        raw = load_lgbm_importance(models_dir, window_dates, importance_types)
        out = {}
        for imp_type, df in raw.items():
            # LGBM importance is non-negative, only abs versions needed
            agg = aggregate_by_group(df, signed=False)
            out[imp_type] = {k: v for k, v in agg.items() if k in ["abs_sum", "abs_mean"]}
        return {"lgbm": out}

    elif model_type.lower() == "ridge":
        raw = load_ridge_importance(models_dir, window_dates)
        agg = aggregate_by_group(raw, signed=True)
        return {"ridge": {"coef": agg}}

    else:
        raise ValueError(f"Unknown model_type: {model_type}")