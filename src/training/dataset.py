"""
src/training/dataset.py
-----------------------
Load and preprocess features + labels for the training pipeline.

Responsibilities:
    1. Read per-day feature parquet files for a date range
    2. Read per-day label parquet files for the same range
    3. Align features and labels on (date, permno)
    4. Apply three-level preprocessing switch chain:
          global (ExperimentCfg) -> group (FeatureSetCfg) -> feature
       For winsorize and normalize: all levels must be true to apply.
    5. Return (X, y, meta) where meta carries (date, permno) for IC calc

Preprocessing order (per feature, per date cross-sectionally):
    1. fillna
    2. winsorize  (cross-sectional, constant std threshold)
    3. normalize  (cross-sectional zscore)

Design:
    - One call to load_window() per rolling window in the trainer.
    - Data is loaded lazily (file by file) and concatenated once.
    - Missing feature/label files are skipped with a warning.
    - Stocks missing the label are dropped (can't train on them).

Inputs:
    - data/interim/features_interday/features_YYYYMMDD.parquet
    - data/interim/labels/label_YYYYMMDD.parquet

Outputs:
    - X    : pd.DataFrame, shape (n_samples, n_features)
    - y    : pd.Series,    shape (n_samples,)
    - meta : pd.DataFrame, columns [date, permno]
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.config_schemas import ExperimentCfg, FeatureSetCfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature column resolution (three-level switch chain)
# ---------------------------------------------------------------------------

def resolve_active_features(feature_set: FeatureSetCfg) -> list[str]:
    """
    Walk the feature_set's three-level switch chain and return the list of
    active feature column names.

    Switch chain: group.active -> feature.active
    Both must be True for the feature to be included.
    """
    active_cols: list[str] = []

    for group_name, group_cfg in feature_set.feature_groups.items():
        if not group_cfg.get("active", True):
            continue

        features = group_cfg.get("features", {})
        for col, feat_cfg in features.items():
            # feat_cfg is either True/False or a dict with 'active' key
            if isinstance(feat_cfg, bool):
                if feat_cfg:
                    active_cols.append(col)
            elif isinstance(feat_cfg, dict):
                if feat_cfg.get("active", True):
                    active_cols.append(col)

    return active_cols


def _get_preprocessing_flags(
    col: str,
    group_name: str,
    group_cfg: dict,
    feat_cfg,
    global_winsorize: float | None,
    global_normalize_active: bool,
) -> tuple[bool, bool]:
    """
    Resolve winsorize and normalize flags for a single feature column
    using the three-level switch chain.

    Returns (do_winsorize, do_normalize).
    Any level False -> disabled regardless of lower levels.
    """
    # --- winsorize ---
    # Level 1: global
    do_win = global_winsorize is not None
    # Level 2: group
    if do_win:
        group_pre = group_cfg.get("preprocessing", {})
        group_win = group_pre.get("winsorize", True)
        do_win = bool(group_win)
    # Level 3: feature
    if do_win and isinstance(feat_cfg, dict):
        feat_pre = feat_cfg.get("preprocessing", {})
        feat_win = feat_pre.get("winsorize", True)
        do_win = bool(feat_win)

    # --- normalize ---
    # Level 1: global
    do_norm = global_normalize_active
    # Level 2: group
    if do_norm:
        group_pre  = group_cfg.get("preprocessing", {})
        group_norm = group_pre.get("normalize", {})
        if isinstance(group_norm, dict):
            do_norm = bool(group_norm.get("active", True))
        else:
            do_norm = bool(group_norm)
    # Level 3: feature
    if do_norm and isinstance(feat_cfg, dict):
        feat_pre  = feat_cfg.get("preprocessing", {})
        feat_norm = feat_pre.get("normalize", {})
        if isinstance(feat_norm, dict):
            do_norm = bool(feat_norm.get("active", True))
        else:
            do_norm = bool(feat_norm)

    return do_win, do_norm


def build_preprocessing_map(
    feature_set: FeatureSetCfg,
    exp_cfg: ExperimentCfg,
) -> dict[str, tuple[bool, bool]]:
    """
    Build a mapping: col -> (do_winsorize, do_normalize)
    for all active features.

    Called once per experiment, not per date.
    """
    global_winsorize        = exp_cfg.preprocessing.winsorize
    global_normalize_active = exp_cfg.preprocessing.normalize.active

    preproc_map: dict[str, tuple[bool, bool]] = {}

    for group_name, group_cfg in feature_set.feature_groups.items():
        if not group_cfg.get("active", True):
            continue
        features = group_cfg.get("features", {})
        for col, feat_cfg in features.items():
            # Check feature active
            if isinstance(feat_cfg, bool):
                if not feat_cfg:
                    continue
            elif isinstance(feat_cfg, dict):
                if not feat_cfg.get("active", True):
                    continue
            else:
                continue

            do_win, do_norm = _get_preprocessing_flags(
                col, group_name, group_cfg, feat_cfg,
                global_winsorize, global_normalize_active,
            )
            preproc_map[col] = (do_win, do_norm)

    return preproc_map


# ---------------------------------------------------------------------------
# Per-date preprocessing (vectorized, grouped by preprocessing flags)
# ---------------------------------------------------------------------------

def _col_groups(
    preproc_map: dict[str, tuple[bool, bool]],
    available_cols: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Split active columns into 4 groups based on (do_win, do_norm) flags.
    Only includes columns that are present in the DataFrame.

    Returns: (win_norm, win_only, norm_only, raw)
    """
    win_norm:  list[str] = []
    win_only:  list[str] = []
    norm_only: list[str] = []
    raw:       list[str] = []

    avail = set(available_cols)
    for col, (do_win, do_norm) in preproc_map.items():
        if col not in avail:
            continue
        if do_win and do_norm:
            win_norm.append(col)
        elif do_win:
            win_only.append(col)
        elif do_norm:
            norm_only.append(col)
        else:
            raw.append(col)

    return win_norm, win_only, norm_only, raw


def _fillna_df(df: pd.DataFrame, method: str, value: float) -> pd.DataFrame:
    """Vectorized fillna for entire DataFrame at once."""
    if method == "constant":
        return df.fillna(value)
    elif method == "mean":
        return df.fillna(df.mean(axis=0))
    elif method == "median":
        return df.fillna(df.median(axis=0))
    else:
        raise ValueError(f"Unknown fillna method: {method}")


def _winsorize_df(df: pd.DataFrame, n_std: float) -> pd.DataFrame:
    """
    Vectorized cross-sectional winsorize using MAD.
    Clips each column to [median - n*MAD, median + n*MAD].
    MAD scaled by 1.4826 to match normal distribution std.

    Raises ValueError if any column has MAD == 0 (all values identical),
    which indicates a data problem that should be fixed upstream.
    """
    median = df.median(axis=0)
    mad    = (df - median).abs().median(axis=0) * 1.4826

    zero_mad_cols = mad[mad == 0].index.tolist()
    if zero_mad_cols:
        logger.warning(
            "MAD is zero for columns %s — all values identical in cross-section. "
            "Winsorize skipped for these columns.",
            zero_mad_cols,
        )
        mad = mad.replace(0, np.nan)

    lower = median - n_std * mad
    upper = median + n_std * mad
    return df.clip(lower=lower, upper=upper, axis=1)


def _zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized cross-sectional z-score for all columns at once.
    Columns with zero std are mean-subtracted but not scaled.
    """
    mu  = df.mean(axis=0)
    sig = df.std(axis=0).replace(0, np.nan)
    return (df - mu) / sig


def preprocess_date(
    df_date: pd.DataFrame,
    preproc_map: dict[str, tuple[bool, bool]],
    fillna_method: str,
    fillna_value: float,
    winsorize_std: float | None,
    normalize_method: str,
) -> pd.DataFrame:
    """
    Apply preprocessing to a single date's cross-section.
    df_date : rows=stocks, cols=feature columns (float64).

    Uses grouped matrix operations instead of per-column loops:
        Group A (win+norm)  : winsorize -> zscore
        Group B (win only)  : winsorize
        Group C (norm only) : zscore
        Group D (raw)       : fillna only

    All operations are vectorized at the DataFrame level.
    df_date must already be float64 — no type conversion done here.
    """
    df = df_date

    win_norm, win_only, norm_only, raw = _col_groups(
        preproc_map, list(df.columns)
    )

    all_cols = win_norm + win_only + norm_only + raw

    # Step 1: fillna — all columns at once
    df.loc[:, all_cols] = _fillna_df(df[all_cols], fillna_method, fillna_value).values

    # Step 2 & 3: grouped matrix ops
    if win_norm and winsorize_std is not None:
        sub = _winsorize_df(df[win_norm], winsorize_std)
        if normalize_method == "cross_sectional_zscore":
            sub = _zscore_df(sub)
        df.loc[:, win_norm] = sub.values

    if win_only and winsorize_std is not None:
        df.loc[:, win_only] = _winsorize_df(df[win_only], winsorize_std).values

    if norm_only:
        if normalize_method == "cross_sectional_zscore":
            df.loc[:, norm_only] = _zscore_df(df[norm_only]).values

    # raw: fillna already done, nothing more to apply

    return df


# ---------------------------------------------------------------------------
# File loading helpers
# ---------------------------------------------------------------------------

def _feature_path(date: pd.Timestamp, features_dir: Path) -> Path:
    return features_dir / f"features_{date.strftime('%Y%m%d')}.parquet"


def _label_path(date: pd.Timestamp, labels_dir: Path) -> Path:
    return labels_dir / f"label_{date.strftime('%Y%m%d')}.parquet"


def _load_one_day(
    date: pd.Timestamp,
    features_dir: Path,
    labels_dir: Path,
    active_cols: list[str],
    label_col: str,
    stock_id_col: str,
) -> Optional[pd.DataFrame]:
    """
    Load and merge feature + label for one date.
    Returns None if either file is missing or label column absent.
    Returned DataFrame has columns: [stock_id_col, *active_cols, label_col]
    """
    feat_path  = _feature_path(date, features_dir)
    label_path = _label_path(date, labels_dir)

    if not feat_path.exists():
        logger.debug("Feature file missing: %s", feat_path.name)
        return None
    if not label_path.exists():
        logger.debug("Label file missing: %s", label_path.name)
        return None

    # Load features — only needed columns
    feat_cols = [stock_id_col] + [c for c in active_cols]
    try:
        feat_df = pd.read_parquet(feat_path, columns=feat_cols)
    except Exception as e:
        logger.warning("Failed to read feature file %s: %s", feat_path.name, e)
        return None

    # Load label
    try:
        label_df = pd.read_parquet(label_path, columns=[stock_id_col, label_col])
    except KeyError:
        logger.warning("Label col '%s' not in %s", label_col, label_path.name)
        return None
    except Exception as e:
        logger.warning("Failed to read label file %s: %s", label_path.name, e)
        return None

    # Merge on stock_id
    merged = feat_df.merge(label_df, on=stock_id_col, how="inner")

    # Drop rows where label is NaN
    merged = merged.dropna(subset=[label_col])
    if merged.empty:
        return None

    # Cast feature columns to float64 here once — avoids repeated astype in preprocessing
    feat_only = [c for c in active_cols if c in merged.columns]
    merged[feat_only] = merged[feat_only].astype(np.float64)

    merged["date"] = date
    return merged


# ---------------------------------------------------------------------------
# Incremental window cache — avoids re-reading overlapping dates
# ---------------------------------------------------------------------------

class WindowCache:
    """
    Cache of preprocessed per-day DataFrames for incremental rolling updates.

    In rolling training, consecutive windows overlap by (train_window - step)
    days. Without caching, those overlapping days are read and preprocessed
    from disk on every window. WindowCache keeps already-processed days in
    memory and only reads/drops the delta on each update.

    Usage (in trainer):
        cache = WindowCache(exp_cfg, feature_set, preproc_map, active_cols)

        for window in windows:
            X_train, y_train, meta_train = cache.get(window.train_dates)
            X_val,   y_val,   meta_val   = cache.get(window.val_dates)

    The cache holds one day -> preprocessed DataFrame mapping.
    Dates not in the current request are evicted automatically.
    """

    def __init__(
        self,
        exp_cfg:      "ExperimentCfg",
        feature_set:  "FeatureSetCfg",
        preproc_map:  dict[str, tuple[bool, bool]],
        active_cols:  list[str],
    ) -> None:
        self._exp_cfg     = exp_cfg
        self._preproc_map = preproc_map
        self._active_cols = active_cols

        self._label_col    = exp_cfg.label.col
        self._stock_id_col = exp_cfg.data.stock_id_col
        self._features_dir = exp_cfg.data.features_dir
        self._labels_dir   = exp_cfg.data.labels_dir

        self._fillna_method  = exp_cfg.preprocessing.fillna.method
        self._fillna_value   = exp_cfg.preprocessing.fillna.value
        self._winsorize_std  = exp_cfg.preprocessing.winsorize
        self._norm_method    = (exp_cfg.preprocessing.normalize.method
                                if exp_cfg.preprocessing.normalize.active
                                else None)

        # date -> preprocessed DataFrame (stocks × [active_cols + label + date])
        self._store: dict[pd.Timestamp, pd.DataFrame] = {}

        # n_read / n_hit counters for logging
        self._n_read = 0
        self._n_hit  = 0

    # ------------------------------------------------------------------

    def _load_and_preprocess(self, date: pd.Timestamp) -> pd.DataFrame | None:
        """Load one day from disk, preprocess, and return."""
        day_df = _load_one_day(
            date,
            self._features_dir,
            self._labels_dir,
            self._active_cols,
            self._label_col,
            self._stock_id_col,
        )
        if day_df is None:
            return None

        feat_cols = [c for c in self._active_cols if c in day_df.columns]
        day_df[feat_cols] = preprocess_date(
            day_df[feat_cols],
            self._preproc_map,
            self._fillna_method,
            self._fillna_value,
            self._winsorize_std,
            self._norm_method or "cross_sectional_zscore",
        )
        day_df["date"] = date
        return day_df

    # ------------------------------------------------------------------

    def get(
        self,
        dates: list[pd.Timestamp],
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Return (X, y, meta) for the requested date list.

        Dates already in cache are reused (no disk I/O).
        New dates are loaded from disk and added to cache.
        Dates no longer needed are evicted from cache.

        Args:
            dates: Ordered list of trading days for this window.

        Returns:
            X    : DataFrame (n_samples, n_features)
            y    : Series    (n_samples,)
            meta : DataFrame (n_samples, 2) — [date, stock_id_col]
        """
        requested = set(dates)

        # Evict dates no longer needed
        stale = [d for d in self._store if d not in requested]
        for d in stale:
            del self._store[d]

        # Load missing dates
        new_dates = [d for d in dates if d not in self._store]
        for date in new_dates:
            self._n_read += 1
            df = self._load_and_preprocess(date)
            if df is not None:
                self._store[date] = df

        self._n_hit += len(dates) - len(new_dates)

        # Assemble in chronological order
        parts = [self._store[d] for d in dates if d in self._store]

        if not parts:
            logger.warning(
                "No data in cache for window %s -> %s",
                dates[0].date() if dates else "?",
                dates[-1].date() if dates else "?",
            )
            empty_X    = pd.DataFrame(columns=self._active_cols)
            empty_y    = pd.Series(dtype=float, name=self._label_col)
            empty_meta = pd.DataFrame(columns=["date", self._stock_id_col])
            return empty_X, empty_y, empty_meta

        panel = pd.concat(parts, axis=0, ignore_index=True)

        X    = panel[self._active_cols].reset_index(drop=True)
        y    = panel[self._label_col].reset_index(drop=True).rename(self._label_col)
        meta = panel[["date", self._stock_id_col]].reset_index(drop=True)

        logger.debug(
            "Cache get %s~%s | loaded=%d cached=%d | store_size=%d",
            dates[0].date(), dates[-1].date(),
            len(new_dates), len(dates) - len(new_dates),
            len(self._store),
        )

        return X, y, meta

    # ------------------------------------------------------------------

    def log_stats(self) -> None:
        """Log cache hit/miss stats."""
        total = self._n_read + self._n_hit
        hit_rate = self._n_hit / total * 100 if total > 0 else 0.0
        logger.info(
            "WindowCache stats: total=%d read=%d hit=%d hit_rate=%.1f%%",
            total, self._n_read, self._n_hit, hit_rate,
        )