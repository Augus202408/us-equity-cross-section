# src/features/feature_eda.py
# ============================================================
# Feature EDA — Engineering-grade implementation
#
# Module structure:
#   SamplingSchedule     — Sampling calendar management
#   DataLoader           — Data loading and feature/label joining
#   DistributionAnalyzer — Cross-sectional distribution health checks
#   ICAnalyzer           — IC / RankIC analysis
#   QuantileAnalyzer     — Quantile return analysis
#   CorrelationAnalyzer  — Correlation matrix + VIF analysis
#   AuditBuilder         — Consolidated audit table construction
#   run_eda_pipeline     — Unified entry point (supports checkpoint resume)
#
# Usage (in notebook):
#   from feature_eda import run_eda_pipeline, SamplingSchedule, ...
#   run_eda_pipeline(cfg)
# ============================================================

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# Constants
# ============================================================

# Feature group prefixes (double-underscore separated)
SPECIAL_CYC_COLS = ["cyc__dow", "cyc__is_week_end", "cyc__is_month_end"]
SPECIAL_REG_PREFIX = "reg__"

# Label horizons used in IC analysis
IC_LABEL_COLS = [
    "label_rank_1d",
    "label_rank_3d",
    "label_rank_5d",
    "label_rank_10d",
    "label_rank_20d",
]
IC_PRIMARY_LABEL = "label_rank_5d"  # primary label

# Label used for quantile return analysis (preserves economic magnitude)
QUANTILE_LABEL_COL = "label_rel_5d"

# Distribution anomaly flag thresholds
MAD_RATIO_THRESH = 15.0
EXTREME_VS_STD_THRESH = 8.0
NEEDS_CLIP_RATE_THRESH = 0.30
CLIP_RATE_THRESH = 0.05

# High-correlation threshold
HIGH_CORR_THRESH = 0.70

# Audit drop rules
DROP_N_FLAGS = 3       # n_flags >= this value
DROP_ICIR_ABS = 0.02   # AND |icir| < this value → marked as DROP


# ============================================================
# Configuration
# ============================================================

@dataclass
class EDAConfig:
    """Global EDA configuration. Only this object needs to be edited in the notebook."""

    # Data paths
    feature_dir: Path = Path("data/interim/features_interday")
    label_dir: Path = Path("data/interim/labels")
    output_dir: Path = Path("outputs/eda")

    # Sampling strategy (first / mid / last trading day of each month, by index)
    sample_positions: Tuple[str, ...] = ("first", "mid", "last")

    # Feature columns (None = auto-infer from first file, excluding permno and special columns)
    feature_cols: Optional[List[str]] = None

    # IC analysis
    ic_label_cols: List[str] = field(default_factory=lambda: IC_LABEL_COLS)
    ic_primary_label: str = IC_PRIMARY_LABEL

    # Quantile bins
    n_quantile: int = 5
    quantile_label_col: str = QUANTILE_LABEL_COL

    # VIF
    vif_window_days: int = 20
    vif_step_days: int = 5
    vif_mad_k: float = 7.5

    # Checkpoint resume: set True to force recompute all steps
    force_rerun: bool = False

    def __post_init__(self):
        self.feature_dir = Path(self.feature_dir)
        self.label_dir = Path(self.label_dir)
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# Utility functions
# ============================================================

def _parse_date_from_filename(fp: Path) -> Optional[int]:
    """Parse date integer from filename. Supports features_20100301.parquet and 20100301.parquet."""
    stem = fp.stem
    # Find the last 8-digit numeric segment
    import re
    m = re.search(r"(\d{8})", stem)
    return int(m.group(1)) if m else None


def _mad_clip_1d(arr: np.ndarray, k: float = 15.0, eps: float = 1e-12) -> np.ndarray:
    x = arr.astype("float64", copy=True)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    mad = max(mad, eps)
    np.clip(x, med - k * mad, med + k * mad, out=x)
    return x


def _zscore_1d(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = arr.astype("float64", copy=True)
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    return (x - mu) / max(sd, eps)


def _daily_preprocess(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    mad_k: float = 7.5,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Single-day cross-section: NaN fill → MAD clip → z-score."""
    x = df.loc[:, list(feature_cols)].copy()
    for c in feature_cols:
        col = x[c].to_numpy(dtype="float64", copy=False)
        med = np.nanmedian(col)
        if not np.isfinite(med):
            col = np.zeros_like(col, dtype="float64")
        else:
            col = np.where(np.isfinite(col), col, med)
        col = _mad_clip_1d(col, k=mad_k, eps=eps)
        col = _zscore_1d(col, eps=eps)
        col = np.where(np.isfinite(col), col, 0.0)
        x[c] = col
    return x


def _nw_tstat(ic_series: pd.Series, max_lag: Optional[int] = None) -> float:
    """Newey-West t-statistic."""
    x = ic_series.dropna().values
    n = len(x)
    if n < 5:
        return np.nan
    if max_lag is None:
        max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    mu = x.mean()
    resid = x - mu
    var = np.dot(resid, resid) / n
    for lag in range(1, max_lag + 1):
        w = 1 - lag / (max_lag + 1)
        gamma = np.dot(resid[lag:], resid[:-lag]) / n
        var += 2 * w * gamma
    se = np.sqrt(max(var, 1e-12) / n)
    return float(mu / se)


def _log(msg: str, t0: Optional[float] = None) -> float:
    """Simple timed logger. Returns current timestamp."""
    now = time.time()
    elapsed = f"  [{now - t0:.1f}s]" if t0 is not None else ""
    print(f"[EDA] {msg}{elapsed}")
    return now


# ============================================================
# 1. SamplingSchedule — Sampling calendar management
# ============================================================

class SamplingSchedule:
    """
    Selects first / mid / last trading day of each month from the feature directory.

    Attributes
    ----------
    all_dates      : List[int]  All available trading days (YYYYMMDD integers, sorted)
    sampled_dates  : List[int]  Dates selected by the sampling rule
    missing_labels : List[int]  Dates that have a feature file but no label file (skipped)
    """

    def __init__(self, cfg: EDAConfig):
        self.cfg = cfg
        self.all_dates: List[int] = []
        self.sampled_dates: List[int] = []
        self.missing_labels: List[int] = []
        self._build()

    def _build(self):
        # 1) Scan feature directory and parse all dates
        fps = sorted(self.cfg.feature_dir.glob("*.parquet"))
        if not fps:
            raise FileNotFoundError(
                f"No parquet files found in feature_dir: {self.cfg.feature_dir.resolve()}"
            )
        dates = []
        for fp in fps:
            d = _parse_date_from_filename(fp)
            if d is not None:
                dates.append(d)
        self.all_dates = sorted(set(dates))

        # 2) Group by month, select first / mid / last
        date_series = pd.Series(self.all_dates)
        date_dt = pd.to_datetime(date_series.astype(str), format="%Y%m%d")
        df_cal = pd.DataFrame({"date_int": self.all_dates, "date_dt": date_dt})
        df_cal["ym"] = df_cal["date_dt"].dt.to_period("M")

        sampled = []
        for ym, grp in df_cal.groupby("ym"):
            idx_list = grp.index.tolist()
            n = len(idx_list)
            positions = set()
            for pos in self.cfg.sample_positions:
                if pos == "first":
                    positions.add(idx_list[0])
                elif pos == "last":
                    positions.add(idx_list[-1])
                elif pos == "mid":
                    positions.add(idx_list[n // 2])
            sampled.extend(grp.loc[list(positions), "date_int"].tolist())

        sampled = sorted(set(sampled))

        # 3) Align with label files: skip dates with no matching label file
        valid, missing = [], []
        for d in sampled:
            label_fp = self._label_path(d)
            if label_fp.exists():
                valid.append(d)
            else:
                missing.append(d)

        if missing:
            warnings.warn(
                f"{len(missing)} sampled date(s) have no matching label file and will be skipped: "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''}",
                UserWarning,
            )

        self.sampled_dates = valid
        self.missing_labels = missing

    def _label_path(self, date_int: int) -> Path:
        return self.cfg.label_dir / f"label_{date_int}.parquet"

    def _feature_path(self, date_int: int) -> Path:
        # Supports both features_YYYYMMDD.parquet and YYYYMMDD.parquet naming conventions
        for pattern in [f"features_{date_int}.parquet", f"{date_int}.parquet"]:
            fp = self.cfg.feature_dir / pattern
            if fp.exists():
                return fp
        raise FileNotFoundError(
            f"No feature file found for date {date_int} in: {self.cfg.feature_dir}"
        )

    def summary_table(self) -> pd.DataFrame:
        """
        Returns a year × month pivot table of sampled dates.
        Each cell lists the sampled dates for that month. Call display() on it in the notebook.
        """
        rows = []
        for d in self.sampled_dates:
            dt = pd.to_datetime(str(d), format="%Y%m%d")
            rows.append({"year": dt.year, "month": dt.month, "date": d})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        pivot = (
            df.groupby(["year", "month"])["date"]
            .apply(lambda x: ", ".join(str(v) for v in sorted(x)))
            .unstack("month")
        )
        pivot.columns = [f"M{m:02d}" for m in pivot.columns]
        return pivot


# ============================================================
# Feature type constants
# ============================================================

# Type A — continuous, unbounded or softly bounded; full MAD/clip analysis applies
FTYPE_A = "A_continuous"

# Type B — binary 0/1; use event_rate analysis, skip MAD
FTYPE_B = "B_binary"

# Type C — sparse low-cardinality integer; partial MAD (clip flags only), add concentration metrics
FTYPE_C = "C_sparse_count"

# Type D — cross-sectional rank / percentile [0,1]; skip MAD, check uniformity
FTYPE_D = "D_rank"

# Special — market-level broadcast variables (reg__) or calendar (cyc__dow); no cross-sectional signal
FTYPE_SPECIAL = "SPECIAL"

# Hard-coded type assignments based on feature construction knowledge
_HARDCODED_TYPE_B: set = {
    "evn__is_new_high_20d",
    "evn__abnormal_vol_spike_20d",
    "cyc__is_week_end",
    "cyc__is_month_end",
}
_HARDCODED_TYPE_C: set = {
    "mt__up_days_5d_shape",
    "mt__up_days_20d_shape",
    "vol__tail_cnt_20d",
}
_HARDCODED_TYPE_D: set = {
    "rel__ret_rank_1d",
    "rel__rv_rank",
    "rel__volratio_rank",
}
# Mapping from D-type rank feature → its corresponding raw A-type feature (for ICIR comparison)
RANK_TO_RAW: Dict[str, str] = {
    "rel__ret_rank_1d":    "mt__ret_5d_lvl",
    "rel__rv_rank":        "vol__rv_20d_lvl",
    "rel__volratio_rank":  "liq__vol_ratio_1d_lvl",
}

# ============================================================
# 2. DataLoader — Data loading and feature/label joining
# ============================================================

class DataLoader:
    """
    Loads feature + label files for one or more sampled dates and joins them on permno.
    Auto-infers feature_cols and classifies them into cyc__ / reg__ / normal groups,
    and further into feature types A / B / C / D / SPECIAL.
    """

    def __init__(self, cfg: EDAConfig, schedule: SamplingSchedule):
        self.cfg = cfg
        self.schedule = schedule
        self._feature_cols: Optional[List[str]] = None
        self._cyc_cols: Optional[List[str]] = None
        self._reg_cols: Optional[List[str]] = None
        self._normal_cols: Optional[List[str]] = None
        self._feature_type_map: Optional[Dict[str, str]] = None

    def _infer_feature_cols(self, df_feat: pd.DataFrame) -> List[str]:
        """Infer feature columns from a feature file (excludes permno, date, ukey)."""
        exclude = {"permno", "date", "ukey"}
        return [c for c in df_feat.columns if c not in exclude]

    def _classify_cols(self, feature_cols: List[str]):
        cyc = [c for c in feature_cols if c in SPECIAL_CYC_COLS]
        reg = [c for c in feature_cols if c.startswith(SPECIAL_REG_PREFIX)]
        normal = [c for c in feature_cols if c not in cyc and c not in reg]
        return cyc, reg, normal

    def classify_feature_types(
        self, df_sample: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Assign a feature type (A/B/C/D/SPECIAL) to every feature column.

        Classification is purely hardcode-driven — no auto-detection from data.
        Any column not explicitly listed in the hardcoded sets defaults to A_continuous.
        This is intentional: the feature set is fixed and has known construction logic;
        data-driven heuristics (e.g. nunique on a single sample day) are unreliable
        because sparse data or precision effects can make continuous features appear binary.

        Priority order:
          1. SPECIAL : reg__ prefix or cyc__dow (market-level broadcast, no cross-sectional signal)
          2. B       : _HARDCODED_TYPE_B (known 0/1 event flags)
          3. C       : _HARDCODED_TYPE_C (known sparse low-cardinality integers)
          4. D       : _HARDCODED_TYPE_D (known cross-sectional rank / percentile features)
          5. Default : A_continuous (all other features)
        """
        type_map: Dict[str, str] = {}
        for col in self.feature_cols:
            if col.startswith(SPECIAL_REG_PREFIX) or col == "cyc__dow":
                type_map[col] = FTYPE_SPECIAL
            elif col in _HARDCODED_TYPE_B:
                type_map[col] = FTYPE_B
            elif col in _HARDCODED_TYPE_C:
                type_map[col] = FTYPE_C
            elif col in _HARDCODED_TYPE_D:
                type_map[col] = FTYPE_D
            else:
                type_map[col] = FTYPE_A   # default: treat as continuous
        return type_map

    @property
    def feature_cols(self) -> List[str]:
        if self._feature_cols is None:
            self._load_meta()
        return self._feature_cols

    @property
    def cyc_cols(self) -> List[str]:
        if self._cyc_cols is None:
            self._load_meta()
        return self._cyc_cols

    @property
    def reg_cols(self) -> List[str]:
        if self._reg_cols is None:
            self._load_meta()
        return self._reg_cols

    @property
    def normal_cols(self) -> List[str]:
        if self._normal_cols is None:
            self._load_meta()
        return self._normal_cols

    @property
    def feature_type_map(self) -> Dict[str, str]:
        if self._feature_type_map is None:
            self._load_meta()
        return self._feature_type_map

    def cols_by_type(self, ftype: str) -> List[str]:
        """Return all feature columns of a given type."""
        return [c for c, t in self.feature_type_map.items() if t == ftype]

    def _load_meta(self):
        """Read the first sampled date to infer column metadata."""
        d = self.schedule.sampled_dates[0]
        df_feat = pd.read_parquet(self.schedule._feature_path(d))
        all_feat = (
            self.cfg.feature_cols
            if self.cfg.feature_cols is not None
            else self._infer_feature_cols(df_feat)
        )
        self._feature_cols = all_feat
        self._cyc_cols, self._reg_cols, self._normal_cols = self._classify_cols(all_feat)
        self._feature_type_map = self.classify_feature_types(df_feat)

    def load_one(self, date_int: int) -> pd.DataFrame:
        """
        Load a single day's feature + label files and inner-join on permno.
        Returns columns: permno + all feature_cols + all IC_LABEL_COLS + QUANTILE_LABEL_COL.
        """
        feat_fp = self.schedule._feature_path(date_int)
        label_fp = self.schedule._label_path(date_int)

        df_feat = pd.read_parquet(feat_fp)
        df_label = pd.read_parquet(label_fp)

        # Retain only the needed label columns
        label_keep = ["permno"] + [
            c for c in self.cfg.ic_label_cols + [self.cfg.quantile_label_col]
            if c in df_label.columns
        ]
        df_label = df_label[label_keep]

        merged = df_feat.merge(df_label, on="permno", how="inner")
        merged["date"] = date_int
        return merged

    def load_panel(
        self,
        dates: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Load multiple days of data and return a long-format DataFrame with a date column.
        Used by CorrelationAnalyzer and VIF computation.
        """
        if dates is None:
            dates = self.schedule.sampled_dates
        blocks = []
        for d in dates:
            try:
                df = self.load_one(d)
                blocks.append(df)
                if verbose:
                    print(f"  loaded {d}: {len(df)} rows")
            except Exception as e:
                warnings.warn(f"Failed to load {d}: {e}", UserWarning)
        if not blocks:
            raise RuntimeError("No dates loaded successfully.")
        return pd.concat(blocks, axis=0, ignore_index=True)

    def prefix_groups(self) -> Dict[str, List[str]]:
        """Return a dict mapping prefix → [feature_cols]."""
        groups: Dict[str, List[str]] = {}
        for col in self.feature_cols:
            prefix = col.split("__")[0] if "__" in col else col.split("_")[0]
            groups.setdefault(prefix, []).append(col)
        return groups


# ============================================================
# 3. DistributionAnalyzer — Cross-sectional distribution health checks
# ============================================================

class DistributionAnalyzer:
    """
    Computes cross-sectional distribution statistics for each sampled date,
    aggregates across dates, and scores each feature with anomaly flags.

    Output files:
        dist_daily.parquet   — rows: (factor, date),  cols: single-day distribution metrics
        dist_summary.parquet — rows: factor,           cols: cross-date aggregates + n_flags
    """

    CLIP_K = 15.0  # MAD clip threshold (consistent with training pipeline)

    def __init__(self, cfg: EDAConfig, loader: DataLoader):
        self.cfg = cfg
        self.loader = loader
        self._daily_fp = cfg.output_dir / "dist_daily.parquet"
        self._summary_fp = cfg.output_dir / "dist_summary.parquet"

    def run(self, schedule: SamplingSchedule) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Main entry point. Supports checkpoint resume: loads from cache if both output files exist.
        Returns (dist_daily, dist_summary).
        """
        if (
            not self.cfg.force_rerun
            and self._daily_fp.exists()
            and self._summary_fp.exists()
        ):
            _log("DistributionAnalyzer: output files found, loading from cache.")
            return (
                pd.read_parquet(self._daily_fp),
                pd.read_parquet(self._summary_fp),
            )

        t0 = _log("DistributionAnalyzer: starting computation...")
        all_cols = self.loader.feature_cols  # includes cyc / reg / normal

        daily_rows = []
        total = len(schedule.sampled_dates)
        for i, d in enumerate(schedule.sampled_dates):
            if (i + 1) % 50 == 0:
                _log(f"  progress {i+1}/{total}", t0)
            try:
                df = self.loader.load_one(d)
                rows = self._single_day_stats(df, all_cols, d)
                daily_rows.extend(rows)
            except Exception as e:
                warnings.warn(f"DistributionAnalyzer: failed on date {d}: {e}", UserWarning)

        dist_daily = pd.DataFrame(daily_rows)
        dist_daily.to_parquet(self._daily_fp, index=False)

        dist_summary = self._aggregate(dist_daily)
        dist_summary.to_parquet(self._summary_fp)

        _log("DistributionAnalyzer: done.", t0)
        return dist_daily, dist_summary

    def _single_day_stats(
        self, df: pd.DataFrame, cols: List[str], date_int: int
    ) -> List[dict]:
        rows = []
        type_map = self.loader.feature_type_map

        for col in cols:
            if col not in df.columns:
                continue
            s = df[col]
            x = s.dropna()
            n = int(len(x))
            n_total = int(len(s))
            valid_ratio = float(n / n_total) if n_total > 0 else np.nan
            ftype = type_map.get(col, FTYPE_A)

            # Base row — fields populated depend on feature type
            row: dict = {
                "factor":      col,
                "date":        date_int,
                "feature_type": ftype,
                "n_obs":       n,
                "valid_ratio": valid_ratio,
                # Type A fields
                "std_cs":      np.nan,
                "mad_ratio":   np.nan,
                "needs_clip":  False,
                "clip_rate":   np.nan,
                "p01":         np.nan,
                "p99":         np.nan,
                # Type B fields
                "event_rate":  np.nan,
                # Type C fields
                "zero_rate":         np.nan,
                "top3_concentration": np.nan,
                "effective_nunique":  np.nan,
                # Type D fields
                "uniformity_ks": np.nan,
            }

            if n < 20:
                rows.append(row)
                continue

            xv = x.values.astype("float64")

            # ----------------------------------------------------------
            # Type A: continuous — full MAD / clip / percentile analysis
            # ----------------------------------------------------------
            if ftype == FTYPE_A:
                row["std_cs"] = float(np.std(xv, ddof=1))

                median_val = float(np.median(xv))
                mad = float(np.median(np.abs(xv - median_val)))
                mad_safe = max(mad, 1e-12)

                max_dist = max(float(xv.max()) - median_val,
                               median_val - float(xv.min()))
                mad_ratio  = max_dist / mad_safe
                needs_clip = bool(mad_ratio > self.CLIP_K)

                upper = median_val + self.CLIP_K / 2.0 * mad_safe
                lower = median_val - self.CLIP_K / 2.0 * mad_safe
                clip_rate = float(np.mean((xv > upper) | (xv < lower)))

                p01, p99 = float(np.percentile(xv, 1)), float(np.percentile(xv, 99))

                row.update({
                    "mad_ratio":  mad_ratio,
                    "needs_clip": needs_clip,
                    "clip_rate":  clip_rate,
                    "p01":        p01,
                    "p99":        p99,
                })

            # ----------------------------------------------------------
            # Type B: binary — event_rate only, skip all MAD logic
            # ----------------------------------------------------------
            elif ftype == FTYPE_B:
                row["event_rate"] = float(np.mean(xv > 0.5))

            # ----------------------------------------------------------
            # Type C: sparse count — clip flags only + concentration metrics
            # ----------------------------------------------------------
            elif ftype == FTYPE_C:
                row["std_cs"] = float(np.std(xv, ddof=1))

                # Keep clip flags (still meaningful for outlier detection)
                median_val = float(np.median(xv))
                mad        = float(np.median(np.abs(xv - median_val)))
                mad_safe   = max(mad, 1e-12)
                upper      = median_val + self.CLIP_K / 2.0 * mad_safe
                lower      = median_val - self.CLIP_K / 2.0 * mad_safe
                needs_clip = bool((xv > upper).any() or (xv < lower).any())
                clip_rate  = float(np.mean((xv > upper) | (xv < lower)))

                # Concentration metrics
                zero_rate   = float(np.mean(xv == 0))
                vals_int    = xv.round(0).astype(int)
                counts      = pd.Series(vals_int).value_counts(normalize=True)
                top3_conc   = float(counts.head(3).sum())
                eff_nunique = float(len(counts))

                row.update({
                    "needs_clip":          needs_clip,
                    "clip_rate":           clip_rate,
                    "zero_rate":           zero_rate,
                    "top3_concentration":  top3_conc,
                    "effective_nunique":   eff_nunique,
                })

            # ----------------------------------------------------------
            # Type D: rank/percentile — uniformity check only
            # ----------------------------------------------------------
            elif ftype == FTYPE_D:
                # KS distance from U[0,1]: max |empirical_CDF - uniform_CDF|
                sorted_x = np.sort(xv)
                n_d = len(sorted_x)
                uniform_cdf = np.arange(1, n_d + 1) / n_d
                empirical_cdf = np.searchsorted(sorted_x, sorted_x, side="right") / n_d
                ks_stat = float(np.max(np.abs(empirical_cdf - uniform_cdf)))
                row["uniformity_ks"] = ks_stat

            # SPECIAL: no metrics beyond valid_ratio (already set in base row)

            rows.append(row)
        return rows

    def _aggregate(self, dist_daily: pd.DataFrame) -> pd.DataFrame:
        """Cross-date aggregation with type-aware flag scoring."""
        g = dist_daily.groupby("factor")

        def q(col, qq):
            return g[col].quantile(qq)

        # ── Core metrics (all types) ──────────────────────────────────
        agg = pd.DataFrame({
            "n_days":       g["date"].count(),
            "feature_type": g["feature_type"].first(),
            "valid_mean":   g["valid_ratio"].mean(),
            "valid_p50":    g["valid_ratio"].median(),
            "valid_p10":    q("valid_ratio", 0.10),
            "nobs_mean":    g["n_obs"].mean(),
            "nobs_p10":     q("n_obs", 0.10),
        })

        # ── Type A metrics ────────────────────────────────────────────
        agg["std_mean"]        = g["std_cs"].mean()
        agg["std_p90"]         = q("std_cs", 0.90)
        agg["std_max"]         = g["std_cs"].max()
        agg["p01_min"]         = g["p01"].min()
        agg["p99_max"]         = g["p99"].max()
        agg["mad_ratio_mean"]  = g["mad_ratio"].mean()
        agg["mad_ratio_p90"]   = q("mad_ratio", 0.90)
        agg["mad_ratio_max"]   = g["mad_ratio"].max()
        agg["needs_clip_rate"] = g["needs_clip"].mean()
        agg["clip_rate_mean"]  = g["clip_rate"].mean()
        agg["clip_rate_p90"]   = q("clip_rate", 0.90)

        # tail_span (A only, but stored for all — NaN for others)
        tmp = dist_daily.copy()
        tmp["tail_span"] = tmp["p99"] - tmp["p01"]
        gt = tmp.groupby("factor")["tail_span"]
        agg["tail_span_mean"] = gt.mean()
        agg["tail_span_p90"]  = gt.quantile(0.90)
        agg["tail_span_max"]  = gt.max()

        eps = 1e-12
        agg["p_abs_max"]      = np.maximum(agg["p01_min"].abs(), agg["p99_max"].abs())
        agg["extreme_vs_std"] = agg["p_abs_max"] / (agg["std_p90"] + eps)

        # ── Type B metrics ────────────────────────────────────────────
        agg["event_rate_mean"] = g["event_rate"].mean()
        agg["event_rate_std"]  = g["event_rate"].std()
        agg["event_rate_min"]  = g["event_rate"].min()
        agg["event_rate_max"]  = g["event_rate"].max()
        # Coefficient of variation: stability of event rate across time
        agg["event_rate_cv"]   = agg["event_rate_std"] / (agg["event_rate_mean"] + eps)

        # ── Type C metrics ────────────────────────────────────────────
        agg["zero_rate_mean"]          = g["zero_rate"].mean()
        agg["top3_concentration_mean"] = g["top3_concentration"].mean()
        agg["effective_nunique_mean"]  = g["effective_nunique"].mean()
        # Reuse clip flags for C (they are still stored in dist_daily for C rows)
        agg["c_needs_clip_rate"] = g["needs_clip"].mean()
        agg["c_clip_rate_mean"]  = g["clip_rate"].mean()

        # ── Type D metrics ────────────────────────────────────────────
        agg["uniformity_ks_mean"] = g["uniformity_ks"].mean()
        agg["uniformity_ks_max"]  = g["uniformity_ks"].max()

        # ── Flags — only meaningful for their respective types ────────
        is_A = agg["feature_type"] == FTYPE_A
        is_C = agg["feature_type"] == FTYPE_C

        agg["flag_mad"] = is_A & (agg["mad_ratio_p90"] > MAD_RATIO_THRESH)
        agg["flag_extreme"] = is_A & (agg["extreme_vs_std"] > EXTREME_VS_STD_THRESH)
        agg["flag_needs_clip"] = (
            (is_A & (agg["needs_clip_rate"] > NEEDS_CLIP_RATE_THRESH)) |
            (is_C & (agg["c_needs_clip_rate"] > NEEDS_CLIP_RATE_THRESH))
        )
        agg["flag_clip_freq"] = (
            (is_A & (agg["clip_rate_mean"] > CLIP_RATE_THRESH)) |
            (is_C & (agg["c_clip_rate_mean"] > CLIP_RATE_THRESH))
        )

        # n_flags: only A and C can accumulate flags; B/D/SPECIAL always 0
        flag_cols = ["flag_mad", "flag_extreme", "flag_needs_clip", "flag_clip_freq"]
        agg["n_flags"] = agg[flag_cols].sum(axis=1).astype(int)
        # Zero out flags for types where they are meaningless
        non_flaggable = ~(is_A | is_C)
        agg.loc[non_flaggable, "n_flags"] = 0
        for fc in flag_cols:
            agg.loc[non_flaggable, fc] = False

        return agg


# ============================================================
# 4. ICAnalyzer — IC / RankIC analysis
# ============================================================

class ICAnalyzer:
    """
    Computes cross-sectional Rank IC (Spearman) for each sampled date × label horizon.
    Aggregates across dates: mean_ic / ICIR / NW-tstat.
    Aggregates by month: ic_monthly, used for time-series stability plots.
    reg__ features are automatically skipped (cross-sectional variance ≈ 0, IC undefined).

    Output files:
        ic_daily.parquet   — rows: (factor, date, label),   cols: ic, n_obs
        ic_summary.parquet — rows: (factor, label),          cols: mean_ic, icir, nw_tstat, n_days
        ic_monthly.parquet — rows: (factor, label, year_month), cols: monthly_ic
    """

    def __init__(self, cfg: EDAConfig, loader: DataLoader):
        self.cfg = cfg
        self.loader = loader
        self._daily_fp = cfg.output_dir / "ic_daily.parquet"
        self._summary_fp = cfg.output_dir / "ic_summary.parquet"
        self._monthly_fp = cfg.output_dir / "ic_monthly.parquet"

    def run(self, schedule: SamplingSchedule) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Returns (ic_daily, ic_summary, ic_monthly).
        """
        if (
            not self.cfg.force_rerun
            and self._daily_fp.exists()
            and self._summary_fp.exists()
            and self._monthly_fp.exists()
        ):
            _log("ICAnalyzer: output files found, loading from cache.")
            return (
                pd.read_parquet(self._daily_fp),
                pd.read_parquet(self._summary_fp),
                pd.read_parquet(self._monthly_fp),
            )

        t0 = _log("ICAnalyzer: starting computation...")

        # Skip reg__ columns; compute IC for all others
        skip_set = set(self.loader.reg_cols)
        calc_cols = [c for c in self.loader.feature_cols if c not in skip_set]
        label_cols = [c for c in self.cfg.ic_label_cols]

        daily_rows = []
        total = len(schedule.sampled_dates)
        for i, d in enumerate(schedule.sampled_dates):
            if (i + 1) % 50 == 0:
                _log(f"  progress {i+1}/{total}", t0)
            try:
                df = self.loader.load_one(d)
                rows = self._single_day_ic(df, calc_cols, label_cols, d)
                daily_rows.extend(rows)
            except Exception as e:
                warnings.warn(f"ICAnalyzer: failed on date {d}: {e}", UserWarning)

        ic_daily = pd.DataFrame(daily_rows)
        ic_daily.to_parquet(self._daily_fp, index=False)

        ic_summary = self._aggregate_summary(ic_daily)
        ic_summary.to_parquet(self._summary_fp)

        ic_monthly = self._aggregate_monthly(ic_daily)
        ic_monthly.to_parquet(self._monthly_fp)

        _log("ICAnalyzer: done.", t0)
        return ic_daily, ic_summary, ic_monthly

    def _single_day_ic(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        label_cols: List[str],
        date_int: int,
    ) -> List[dict]:
        rows = []
        for label in label_cols:
            if label not in df.columns:
                continue
            y = df[label]
            for col in feature_cols:
                if col not in df.columns:
                    continue
                x = df[col]
                mask = x.notna() & y.notna()
                n = int(mask.sum())
                if n < 10:
                    ic = np.nan
                else:
                    xx, yy = x[mask], y[mask]
                    if xx.nunique() <= 1 or yy.nunique() <= 1:
                        ic = np.nan
                    else:
                        ic = float(xx.corr(yy, method="spearman"))
                rows.append(
                    {"factor": col, "date": date_int, "label": label, "ic": ic, "n_obs": n}
                )
        return rows

    def _aggregate_summary(self, ic_daily: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (factor, label), grp in ic_daily.groupby(["factor", "label"]):
            ic_ser = grp["ic"].dropna()
            n = len(ic_ser)
            if n == 0:
                continue
            mean_ic = float(ic_ser.mean())
            icir = float(mean_ic / ic_ser.std()) if ic_ser.std() > 1e-12 else np.nan
            nw_t = _nw_tstat(ic_ser)
            rows.append(
                {
                    "factor": factor,
                    "label": label,
                    "mean_ic": mean_ic,
                    "icir": icir,
                    "nw_tstat": nw_t,
                    "n_days": n,
                    "ic_positive_rate": float((ic_ser > 0).mean()),
                }
            )
        return pd.DataFrame(rows).set_index(["factor", "label"])

    def _aggregate_monthly(self, ic_daily: pd.DataFrame) -> pd.DataFrame:
        df = ic_daily.copy()
        df["year_month"] = pd.to_datetime(
            df["date"].astype(str), format="%Y%m%d"
        ).dt.to_period("M").astype(str)
        monthly = (
            df.groupby(["factor", "label", "year_month"])["ic"]
            .mean()
            .reset_index()
            .rename(columns={"ic": "monthly_ic"})
        )
        return monthly


# ============================================================
# 5. QuantileAnalyzer — Quantile return analysis
# ============================================================

class QuantileAnalyzer:
    """
    Computes n-quantile mean returns for each sampled date, then aggregates across dates.

    Output files:
        quantile_cumret.parquet — rows: (factor, quantile, date), cols: q_mean
        quantile_spread.parquet — rows: (factor, date),           cols: spread (Q_last - Q_first)
    """

    def __init__(self, cfg: EDAConfig, loader: DataLoader):
        self.cfg = cfg
        self.loader = loader
        self._cumret_fp = cfg.output_dir / "quantile_cumret.parquet"
        self._spread_fp = cfg.output_dir / "quantile_spread.parquet"

    def run(self, schedule: SamplingSchedule) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if (
            not self.cfg.force_rerun
            and self._cumret_fp.exists()
            and self._spread_fp.exists()
        ):
            _log("QuantileAnalyzer: output files found, loading from cache.")
            return (
                pd.read_parquet(self._cumret_fp),
                pd.read_parquet(self._spread_fp),
            )

        t0 = _log("QuantileAnalyzer: starting computation...")

        # Only compute quantile returns for normal columns (exclude cyc / reg)
        calc_cols = self.loader.normal_cols
        label_col = self.cfg.quantile_label_col
        n_q = self.cfg.n_quantile

        all_rows = []
        total = len(schedule.sampled_dates)
        for i, d in enumerate(schedule.sampled_dates):
            if (i + 1) % 50 == 0:
                _log(f"  progress {i+1}/{total}", t0)
            try:
                df = self.loader.load_one(d)
                if label_col not in df.columns:
                    continue
                rows = self._single_day_quantile(df, calc_cols, label_col, d, n_q)
                all_rows.extend(rows)
            except Exception as e:
                warnings.warn(f"QuantileAnalyzer: failed on date {d}: {e}", UserWarning)

        q_df = pd.DataFrame(all_rows)
        q_df.to_parquet(self._cumret_fp, index=False)

        # spread = Q_last - Q_first
        q_max = n_q - 1
        q_hi = q_df[q_df["quantile"] == q_max][["factor", "date", "q_mean"]].rename(
            columns={"q_mean": "q_hi"}
        )
        q_lo = q_df[q_df["quantile"] == 0][["factor", "date", "q_mean"]].rename(
            columns={"q_mean": "q_lo"}
        )
        spread_df = q_hi.merge(q_lo, on=["factor", "date"], how="inner")
        spread_df["spread"] = spread_df["q_hi"] - spread_df["q_lo"]
        spread_df = spread_df[["factor", "date", "spread"]]
        spread_df.to_parquet(self._spread_fp, index=False)

        _log("QuantileAnalyzer: done.", t0)
        return q_df, spread_df

    def _single_day_quantile(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        label_col: str,
        date_int: int,
        n_q: int,
    ) -> List[dict]:
        rows = []
        y = df[label_col]
        for col in feature_cols:
            if col not in df.columns:
                continue
            x = df[col]
            mask = x.notna() & y.notna()
            if mask.sum() < n_q * 5:
                continue
            xx, yy = x[mask], y[mask]
            try:
                q_labels = pd.qcut(xx, n_q, labels=False, duplicates="drop")
            except Exception:
                continue
            tmp = pd.DataFrame({"q": q_labels.values, "y": yy.values})
            q_mean = tmp.groupby("q")["y"].mean()
            for qq in range(n_q):
                rows.append(
                    {
                        "factor": col,
                        "date": date_int,
                        "quantile": qq,
                        "q_mean": float(q_mean.get(qq, np.nan)),
                    }
                )
        return rows


# ============================================================
# 6. CorrelationAnalyzer — Correlation matrix + VIF analysis
# ============================================================

class CorrelationAnalyzer:
    """
    Computes mean Spearman correlation matrix across sampled dates,
    extracts high-correlation pairs, and runs rolling VIF analysis.

    Output files:
        corr_mean.parquet   — full feature correlation matrix (cross-date mean)
        high_corr_pairs.csv — pairs with |corr| above threshold
        vif_summary.parquet — VIF summary (mean / p50 / p90 / max)
    """

    def __init__(self, cfg: EDAConfig, loader: DataLoader):
        self.cfg = cfg
        self.loader = loader
        self._corr_fp = cfg.output_dir / "corr_mean.parquet"
        self._pairs_fp = cfg.output_dir / "high_corr_pairs.csv"
        self._vif_fp = cfg.output_dir / "vif_summary.parquet"

    def run(
        self, schedule: SamplingSchedule, ic_summary: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Returns (corr_mean, high_corr_pairs, vif_summary).
        ic_summary is optional; when provided, ICIR is attached to each high-correlation pair.
        """
        if (
            not self.cfg.force_rerun
            and self._corr_fp.exists()
            and self._pairs_fp.exists()
            and self._vif_fp.exists()
        ):
            _log("CorrelationAnalyzer: output files found, loading from cache.")
            return (
                pd.read_parquet(self._corr_fp),
                pd.read_csv(self._pairs_fp),
                pd.read_parquet(self._vif_fp),
            )

        t0 = _log("CorrelationAnalyzer: starting computation...")

        # Only compute correlation for normal columns (exclude cyc / reg)
        calc_cols = self.loader.normal_cols
        panel = self.loader.load_panel(schedule.sampled_dates, verbose=False)

        # ----- Correlation matrix (cross-date mean) -----
        _log("  computing Spearman correlation matrix...", t0)
        corr_mean = self._compute_mean_corr(panel, calc_cols)
        corr_mean.to_parquet(self._corr_fp)

        # ----- High-correlation pairs -----
        pairs = self._extract_high_corr_pairs(corr_mean, ic_summary)
        pairs.to_csv(self._pairs_fp, index=False)

        # ----- VIF -----
        _log("  computing VIF...", t0)
        vif_summary = self._compute_vif(panel, calc_cols, schedule.sampled_dates)
        vif_summary.to_parquet(self._vif_fp)

        _log("CorrelationAnalyzer: done.", t0)
        return corr_mean, pairs, vif_summary

    def _compute_mean_corr(
        self, panel: pd.DataFrame, feature_cols: List[str]
    ) -> pd.DataFrame:
        """Compute Spearman correlation matrix per sampled date, then take the cross-date mean."""
        available = [c for c in feature_cols if c in panel.columns]
        dates = panel["date"].unique()
        corr_list = []
        for d in dates:
            day = panel[panel["date"] == d][available].dropna(how="all")
            if len(day) < 10:
                continue
            # Spearman = Pearson of ranks
            ranked = day.rank(method="average")
            corr_list.append(ranked.corr(method="pearson"))

        if not corr_list:
            return pd.DataFrame(index=available, columns=available, dtype=float)

        # Element-wise mean (ignoring NaN)
        corr_arr = np.stack([c.values for c in corr_list], axis=0)
        mean_arr = np.nanmean(corr_arr, axis=0)
        return pd.DataFrame(mean_arr, index=available, columns=available)

    def _extract_high_corr_pairs(
        self,
        corr_mean: pd.DataFrame,
        ic_summary: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """Extract pairs with |corr| > HIGH_CORR_THRESH and attach ICIR for each factor."""
        rows = []
        cols = corr_mean.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c = float(corr_mean.iloc[i, j])
                if abs(c) > HIGH_CORR_THRESH:
                    rows.append({"factor_a": cols[i], "factor_b": cols[j], "corr": c})

        pairs = pd.DataFrame(rows)
        if pairs.empty:
            return pairs

        # Attach ICIR from the primary label
        if ic_summary is not None and not ic_summary.empty:
            primary = self.cfg.ic_primary_label
            if "label" in ic_summary.index.names:
                icir_ser = (
                    ic_summary.xs(primary, level="label")["icir"]
                    if primary in ic_summary.index.get_level_values("label")
                    else pd.Series(dtype=float)
                )
            else:
                icir_ser = pd.Series(dtype=float)

            pairs["icir_a"] = pairs["factor_a"].map(icir_ser)
            pairs["icir_b"] = pairs["factor_b"].map(icir_ser)
            # Recommend keeping the factor with higher |ICIR|
            pairs["keep"] = pairs.apply(
                lambda r: r["factor_a"]
                if abs(r.get("icir_a", 0) or 0) >= abs(r.get("icir_b", 0) or 0)
                else r["factor_b"],
                axis=1,
            )

        return pairs.sort_values("corr", key=abs, ascending=False)

    # ---------- VIF ----------

    def _compute_vif(
        self,
        panel: pd.DataFrame,
        feature_cols: List[str],
        all_dates: List[int],
    ) -> pd.DataFrame:
        """
        Rolling VIF: compute VIF on consecutive windows of sampled dates
        (window_days length, step_days stride). Returns mean / p50 / p90 / max.
        """
        available = [c for c in feature_cols if c in panel.columns]
        if len(available) < 2:
            return pd.DataFrame()

        w = self.cfg.vif_window_days
        s = self.cfg.vif_step_days
        uniq_dates = sorted(panel["date"].unique().tolist())

        # Pre-process each day: clip + z-score
        panel_proc = panel[["date"] + available].copy()
        for d in uniq_dates:
            mask = panel_proc["date"] == d
            day_x = panel_proc.loc[mask, available]
            panel_proc.loc[mask, available] = _daily_preprocess(
                day_x, available, mad_k=self.cfg.vif_mad_k
            ).values

        vif_records = []
        for start in range(0, len(uniq_dates) - w + 1, s):
            win_dates = uniq_dates[start: start + w]
            chunk = panel_proc[panel_proc["date"].isin(win_dates)]
            X = chunk[available].to_numpy(dtype="float64")
            v = _compute_vif_matrix(X, available)
            for factor, vif_val in zip(available, v):
                vif_records.append(
                    {
                        "factor": factor,
                        "vif": vif_val,
                        "win_start": win_dates[0],
                        "win_end": win_dates[-1],
                    }
                )

        if not vif_records:
            return pd.DataFrame()

        vif_all = pd.DataFrame(vif_records)
        g = vif_all.groupby("factor")["vif"]
        out = pd.DataFrame(
            {
                "mean_vif": g.mean(),
                "p50_vif": g.median(),
                "p90_vif": g.quantile(0.90),
                "max_vif": g.max(),
                "n_windows": g.count(),
            }
        )
        return out.sort_values("mean_vif", ascending=False)


def _compute_vif_matrix(X: np.ndarray, feature_cols: List[str], eps: float = 1e-12) -> np.ndarray:
    """Compute VIF for each column of X using the OLS R² method."""
    n, k = X.shape
    if k < 2:
        return np.full((k,), np.nan)
    Xc = X - X.mean(axis=0, keepdims=True)
    vifs = np.full((k,), np.nan, dtype="float64")
    for j in range(k):
        y = Xc[:, j]
        A = np.delete(Xc, j, axis=1)
        try:
            beta, *_ = np.linalg.lstsq(A, y, rcond=None)
            y_hat = A @ beta
        except Exception:
            continue
        resid = y - y_hat
        sse = float(np.dot(resid, resid))
        sst = float(np.dot(y - y.mean(), y - y.mean()))
        if sst <= eps:
            continue
        r2 = min(max(1.0 - sse / sst, 0.0), 0.999999)
        vifs[j] = 1.0 / (1.0 - r2)
    return vifs


# ============================================================
# 7. AuditBuilder — Consolidated audit table construction
# ============================================================

class AuditBuilder:
    """
    Merges all analysis results into two tables:
    - audit_main   : compact 9-column view, readable at a glance, with three-colour decision labels
    - audit_detail : full distribution columns for features with n_flags >= 2 only

    Output files:
        audit_main.parquet
        audit_detail.parquet
        final_selected_factors.csv
    """

    def __init__(self, cfg: EDAConfig, loader: DataLoader):
        self.cfg = cfg
        self.loader = loader
        self._main_fp = cfg.output_dir / "audit_main.parquet"
        self._detail_fp = cfg.output_dir / "audit_detail.parquet"
        self._selected_fp = cfg.output_dir / "final_selected_factors.csv"

    def run(
        self,
        dist_summary: pd.DataFrame,
        ic_summary: pd.DataFrame,
        vif_summary: pd.DataFrame,
        high_corr_pairs: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns (audit_main, audit_detail).
        """
        if (
            not self.cfg.force_rerun
            and self._main_fp.exists()
            and self._detail_fp.exists()
        ):
            _log("AuditBuilder: output files found, loading from cache.")
            return (
                pd.read_parquet(self._main_fp),
                pd.read_parquet(self._detail_fp),
            )

        t0 = _log("AuditBuilder: building audit tables...")

        # Feature group mapping
        prefix_groups = self.loader.prefix_groups()
        factor_to_group = {
            f: grp for grp, factors in prefix_groups.items() for f in factors
        }

        # Slice IC summary to primary label only
        primary = self.cfg.ic_primary_label
        if "label" in ic_summary.index.names:
            ic_primary = (
                ic_summary.xs(primary, level="label")[["mean_ic", "icir", "nw_tstat", "n_days", "ic_positive_rate"]]
                if primary in ic_summary.index.get_level_values("label")
                else pd.DataFrame()
            )
        else:
            ic_primary = ic_summary[["mean_ic", "icir", "nw_tstat", "n_days"]]

        # Mark features that appear in a high-corr pair but are not the recommended keep
        redundant_set = set()
        if not high_corr_pairs.empty and "keep" in high_corr_pairs.columns:
            for _, row in high_corr_pairs.iterrows():
                drop = row["factor_b"] if row["keep"] == row["factor_a"] else row["factor_a"]
                redundant_set.add(drop)

        # ---- Build main table ----
        all_factors = self.loader.feature_cols
        type_map = self.loader.feature_type_map
        main_rows = []
        for f in all_factors:
            row = {
                "factor":       f,
                "group":        factor_to_group.get(f, "UNK"),
                "feature_type": type_map.get(f, FTYPE_A),
                "is_special":   type_map.get(f) == FTYPE_SPECIAL,
            }

            # Distribution metrics — pull ALL columns from dist_summary for this factor.
            # Each feature type has its own set of meaningful columns; we store everything
            # and let the notebook decide which to display per type.
            if f in dist_summary.index:
                ds = dist_summary.loc[f]
                # Core (all types)
                row["n_flags"]    = int(ds.get("n_flags", 0))
                row["valid_mean"] = ds.get("valid_mean")
                row["valid_p50"]  = ds.get("valid_p50")
                row["valid_p10"]  = ds.get("valid_p10")
                row["nobs_mean"]  = ds.get("nobs_mean")
                # Type A
                row["std_mean"]         = ds.get("std_mean")
                row["std_p90"]          = ds.get("std_p90")
                row["mad_ratio_mean"]   = ds.get("mad_ratio_mean")
                row["mad_ratio_p90"]    = ds.get("mad_ratio_p90")
                row["mad_ratio_max"]    = ds.get("mad_ratio_max")
                row["extreme_vs_std"]   = ds.get("extreme_vs_std")
                row["needs_clip_rate"]  = ds.get("needs_clip_rate")
                row["clip_rate_mean"]   = ds.get("clip_rate_mean")
                row["clip_rate_p90"]    = ds.get("clip_rate_p90")
                row["tail_span_mean"]   = ds.get("tail_span_mean")
                row["tail_span_p90"]    = ds.get("tail_span_p90")
                row["p01_min"]          = ds.get("p01_min")
                row["p99_max"]          = ds.get("p99_max")
                # Type B
                row["event_rate_mean"]  = ds.get("event_rate_mean")
                row["event_rate_std"]   = ds.get("event_rate_std")
                row["event_rate_min"]   = ds.get("event_rate_min")
                row["event_rate_max"]   = ds.get("event_rate_max")
                row["event_rate_cv"]    = ds.get("event_rate_cv")
                # Type C
                row["zero_rate_mean"]           = ds.get("zero_rate_mean")
                row["top3_concentration_mean"]  = ds.get("top3_concentration_mean")
                row["effective_nunique_mean"]   = ds.get("effective_nunique_mean")
                row["c_needs_clip_rate"]        = ds.get("c_needs_clip_rate")
                row["c_clip_rate_mean"]         = ds.get("c_clip_rate_mean")
                # Type D
                row["uniformity_ks_mean"] = ds.get("uniformity_ks_mean")
                row["uniformity_ks_max"]  = ds.get("uniformity_ks_max")
                # Flag
                row["flag_mad"]  = ds.get("flag_mad")
                row["flag_extreme"]  = ds.get("flag_extreme")
                row["flag_needs_clip"]  = ds.get("flag_needs_clip")
                row["flag_clip_freq"]  = ds.get("flag_clip_freq")
            else:
                row["n_flags"] = 0

            # IC metrics
            if not ic_primary.empty and f in ic_primary.index:
                ic_row = ic_primary.loc[f]
                row.update(
                    {
                        "mean_ic": ic_row.get("mean_ic"),
                        "icir": ic_row.get("icir"),
                        "nw_tstat": ic_row.get("nw_tstat"),
                        "ic_positive_rate": ic_row.get("ic_positive_rate"),
                    }
                )
            else:
                row.update(
                    {"mean_ic": np.nan, "icir": np.nan, "nw_tstat": np.nan, "ic_positive_rate": np.nan}
                )

            # VIF
            if not vif_summary.empty and f in vif_summary.index:
                row["mean_vif"] = vif_summary.loc[f, "mean_vif"]
                row["p90_vif"] = vif_summary.loc[f, "p90_vif"]
            else:
                row["mean_vif"] = np.nan
                row["p90_vif"] = np.nan

            # High-correlation redundancy flag
            row["high_corr_redundant"] = f in redundant_set

            # Three-colour decision
            row["decision"] = self._decide(row)

            main_rows.append(row)

        audit_main = pd.DataFrame(main_rows).set_index("factor")

        # Column order for notebook display — ALL metrics from all types.
        # The notebook uses feature_type to filter which columns are meaningful per row.
        main_display_cols = [
            # Identity
            "group", "feature_type", "is_special", "decision",
            # IC (all types except SPECIAL)
            "n_flags", "icir", "mean_ic", "ic_positive_rate", "nw_tstat",
            # Validity (all types)
            "valid_mean", "valid_p50", "valid_p10", "nobs_mean",
            # VIF (A + C, normal cols only)
            "mean_vif", "p90_vif",
            # Correlation
            "high_corr_redundant",
            # Type A — distribution health
            "std_mean", "std_p90",
            "mad_ratio_mean", "mad_ratio_p90", "mad_ratio_max",
            "extreme_vs_std",
            "needs_clip_rate", "clip_rate_mean", "clip_rate_p90",
            "tail_span_mean", "tail_span_p90",
            "p01_min", "p99_max",
            # Type B — event rate
            "event_rate_mean", "event_rate_std",
            "event_rate_min", "event_rate_max", "event_rate_cv",
            # Type C — concentration
            "zero_rate_mean", "top3_concentration_mean",
            "effective_nunique_mean",
            "c_needs_clip_rate", "c_clip_rate_mean",
            # Type D — uniformity
            "uniformity_ks_mean", "uniformity_ks_max",
            # Flag 
            "flag_mad", "flag_extreme", "flag_needs_clip", "flag_clip_freq",
        ]
        audit_main = audit_main[[c for c in main_display_cols if c in audit_main.columns]]
        audit_main.to_parquet(self._main_fp)

        # ---- Build detail table (features with n_flags >= 2, full distribution columns) ----
        detail_factors = audit_main[audit_main["n_flags"] >= 2].index.tolist()
        if detail_factors and not dist_summary.empty:
            audit_detail = dist_summary.loc[
                [f for f in detail_factors if f in dist_summary.index]
            ].copy()
        else:
            audit_detail = pd.DataFrame()
        audit_detail.to_parquet(self._detail_fp)

        # ---- final_selected_factors ----
        # RED rule only applies to A/C types; B/D/SPECIAL are never auto-dropped by MAD flags
        is_flaggable = audit_main["feature_type"].isin([FTYPE_A, FTYPE_C])
        drop_mask = (
            is_flaggable
            & (audit_main["n_flags"] >= DROP_N_FLAGS)
            & (audit_main["icir"].abs() < DROP_ICIR_ABS)
        )
        selected = audit_main[~drop_mask].index.tolist()
        pd.Series(selected, name="factor").to_csv(self._selected_fp, index=False)

        _log(
            f"AuditBuilder: done — total {len(all_factors)} features, "
            f"{drop_mask.sum()} marked DROP, {len(selected)} retained.",
            t0,
        )
        return audit_main, audit_detail

    def _decide(self, row: dict) -> str:
        """
        Three-colour decision rules, type-aware:

            SPECIAL — reg__ / cyc__dow: market-level broadcast variables, no cross-sectional scoring
            RED     — Type A/C only: n_flags >= 3 AND |icir| < 0.02
            YELLOW  — Type A/C: n_flags >= 1 OR high_corr_redundant
                    — Type B:   event_rate_mean < 0.01 (too rare to be useful)
                    — Type D:   uniformity_ks_mean > 0.10 (distribution far from uniform)
                    — any type: high_corr_redundant
            GREEN   — all others
        """
        ftype = row.get("feature_type", FTYPE_A)

        if ftype == FTYPE_SPECIAL:
            return "SPECIAL"

        icir = row.get("icir") or 0.0
        hcr  = bool(row.get("high_corr_redundant", False))

        if ftype in (FTYPE_A, FTYPE_C):
            n_flags = int(row.get("n_flags", 0))
            if n_flags >= DROP_N_FLAGS and abs(icir) < DROP_ICIR_ABS:
                return "RED"
            if n_flags >= 1 or hcr:
                return "YELLOW"

        elif ftype == FTYPE_B:
            event_rate = row.get("event_rate_mean") or 0.0
            if event_rate < 0.01 or hcr:
                return "YELLOW"

        elif ftype == FTYPE_D:
            ks = row.get("uniformity_ks_mean") or 0.0
            if ks > 0.10 or hcr:
                return "YELLOW"

        else:
            if hcr:
                return "YELLOW"

        return "GREEN"


# ============================================================
# 8. run_eda_pipeline — Unified entry point
# ============================================================

def run_eda_pipeline(cfg: EDAConfig) -> Dict:
    """
    Runs the full EDA pipeline in sequence. Supports checkpoint resume.

    Returns a dict of all intermediate results for direct use in the notebook:
        results = run_eda_pipeline(cfg)
        ic_summary = results['ic_summary']
        audit_main = results['audit_main']
        ...
    """
    total_t0 = _log("=" * 50)
    _log("EDA Pipeline starting")
    _log(f"  feature_dir : {cfg.feature_dir}")
    _log(f"  label_dir   : {cfg.label_dir}")
    _log(f"  output_dir  : {cfg.output_dir}")
    _log(f"  force_rerun : {cfg.force_rerun}")

    # Step 0: Sampling calendar
    t0 = _log("\n[Step 0] Building sampling calendar...")
    schedule = SamplingSchedule(cfg)
    _log(
        f"  sampled dates: {len(schedule.sampled_dates)} "
        f"(skipped {len(schedule.missing_labels)} dates with no label file)",
        t0,
    )

    # Step 1: DataLoader (infer column metadata)
    _log("\n[Step 1] Initialising DataLoader...")
    loader = DataLoader(cfg, schedule)
    _ = loader.feature_cols  # trigger lazy inference
    type_map = loader.feature_type_map
    from collections import Counter
    type_counts = Counter(type_map.values())
    _log(
        f"  feature_cols: {len(loader.feature_cols)} total  "
        f"A={type_counts.get(FTYPE_A,0)}  "
        f"B={type_counts.get(FTYPE_B,0)}  "
        f"C={type_counts.get(FTYPE_C,0)}  "
        f"D={type_counts.get(FTYPE_D,0)}  "
        f"SPECIAL={type_counts.get(FTYPE_SPECIAL,0)}"
    )

    # Step 2: Distribution analysis
    _log("\n[Step 2] Distribution health checks...")
    dist_analyzer = DistributionAnalyzer(cfg, loader)
    dist_daily, dist_summary = dist_analyzer.run(schedule)

    # Step 3: IC analysis
    _log("\n[Step 3] IC analysis...")
    ic_analyzer = ICAnalyzer(cfg, loader)
    ic_daily, ic_summary, ic_monthly = ic_analyzer.run(schedule)

    # Step 4: Quantile returns
    _log("\n[Step 4] Quantile return analysis...")
    q_analyzer = QuantileAnalyzer(cfg, loader)
    quantile_cumret, quantile_spread = q_analyzer.run(schedule)

    # Step 5: Correlation + VIF
    _log("\n[Step 5] Correlation & VIF analysis...")
    corr_analyzer = CorrelationAnalyzer(cfg, loader)
    corr_mean, high_corr_pairs, vif_summary = corr_analyzer.run(schedule, ic_summary)

    # Step 6: Audit
    _log("\n[Step 6] Building audit tables...")
    audit_builder = AuditBuilder(cfg, loader)
    audit_main, audit_detail = audit_builder.run(
        dist_summary, ic_summary, vif_summary, high_corr_pairs
    )

    _log(f"\n{'=' * 50}")
    _log("Pipeline complete. Output files:")
    for fp in sorted(cfg.output_dir.glob("*.parquet")) + sorted(cfg.output_dir.glob("*.csv")):
        size_kb = fp.stat().st_size / 1024
        _log(f"  {fp.name:<40} {size_kb:>8.1f} KB")

    return {
        "schedule": schedule,
        "loader": loader,
        "dist_daily": dist_daily,
        "dist_summary": dist_summary,
        "ic_daily": ic_daily,
        "ic_summary": ic_summary,
        "ic_monthly": ic_monthly,
        "quantile_cumret": quantile_cumret,
        "quantile_spread": quantile_spread,
        "corr_mean": corr_mean,
        "high_corr_pairs": high_corr_pairs,
        "vif_summary": vif_summary,
        "audit_main": audit_main,
        "audit_detail": audit_detail,
    }
