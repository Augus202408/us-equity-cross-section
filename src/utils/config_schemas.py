"""
src/utils/config_schemas.py
---------------------------
Typed dataclass definitions for all pipeline configuration sections.

Each dataclass corresponds to one logical section in a YAML config file.
The from_dict() classmethod handles type coercion and path resolution.

This module has no knowledge of how YAML files are loaded or merged.
That logic lives in _config_io.py and config_loader.py.

Dependency:
    - _config_io.PROJECT_ROOT  (for resolving relative paths to absolute)

Consumed by:
    - config_loader.py  (assembles dataclasses from merged dicts)
    - Any module that needs type annotations (e.g. def foo(cfg: DataReadCfg))
"""

from dataclasses import dataclass
from pathlib import Path

from src.utils._config_io import PROJECT_ROOT


# ---------------------------------------------------------------------------
# Shared by DataLoadCfg
# ---------------------------------------------------------------------------

@dataclass
class StorageCfg:
    """
    Global storage paths from base.yaml -> storage:

    Attributes:
        data_root:    absolute path to the interim data root
        universe_dir: monthly universe parquet snapshots
        daily_dir:    daily OHLCV parquet files (one per year)
        logs_dir:     pipeline progress and download logs
        compression:  parquet compression codec (e.g. "snappy")
    """
    data_root:    Path
    universe_dir: Path
    daily_dir:    Path
    logs_dir:     Path
    compression:  str

    @classmethod
    def from_dict(cls, d: dict) -> "StorageCfg":
        return cls(
            data_root    = PROJECT_ROOT / d["data_root"],
            universe_dir = PROJECT_ROOT / d["universe_dir"],
            daily_dir    = PROJECT_ROOT / d["daily_dir"],
            logs_dir     = PROJECT_ROOT / d["logs_dir"],
            compression  = d.get("compression", "snappy"),
        )


@dataclass
class WrdsCfg:
    """WRDS connection settings from data_load.yaml -> wrds:"""
    username:        str
    sql_fetch_chunk: int
    max_retries:     int
    retry_delay_sec: int

    @classmethod
    def from_dict(cls, d: dict) -> "WrdsCfg":
        return cls(
            username        = d.get("username", ""),
            sql_fetch_chunk = int(d.get("sql_fetch_chunk", 500_000)),
            max_retries     = int(d.get("max_retries", 3)),
            retry_delay_sec = int(d.get("retry_delay_sec", 5)),
        )


@dataclass
class UniverseCfg:
    """Stock universe construction params from data_load.yaml -> universe:"""
    target_size:           int
    min_price:             float
    min_avg_dollar_volume: float
    valid_share_codes:     list[int]
    valid_exchange_codes:  list[int]

    @classmethod
    def from_dict(cls, d: dict) -> "UniverseCfg":
        return cls(
            target_size           = int(d["target_size"]),
            min_price             = float(d["min_price"]),
            min_avg_dollar_volume = float(d["min_avg_dollar_volume"]),
            valid_share_codes     = list(d["valid_share_codes"]),
            valid_exchange_codes  = list(d["valid_exchange_codes"]),
        )


@dataclass
class CrspCfg:
    """CRSP table names from data_load.yaml -> crsp:"""
    library:  str   # e.g. "crsp"
    msf:      str   # monthly stock file  -- universe construction
    dsf:      str   # daily stock file    -- OHLCV download
    msenames: str   # name/exchange history -- point-in-time join key

    @classmethod
    def from_dict(cls, d: dict) -> "CrspCfg":
        return cls(
            library  = d["library"],
            msf      = d["msf"],
            dsf      = d["dsf"],
            msenames = d["msenames"],
        )


@dataclass
class DataLoadCfg:
    """
    Fully assembled config for the data loading pipeline.
    Produced by merging base.yaml + data_load.yaml.
    Consumed by: universe.py, daily_bars.py, downloader.py
    """
    start_date: str
    end_date:   str
    storage:    StorageCfg
    wrds:       WrdsCfg
    universe:   UniverseCfg
    crsp:       CrspCfg


# ---------------------------------------------------------------------------
# Shared by DataReadCfg
# ---------------------------------------------------------------------------

@dataclass
class DailyReadCfg:
    """
    Reading contract for the daily OHLCV dataset.
    Built from data_read.yaml -> daily:

    Attributes:
        dir:               absolute path to the daily parquet directory
        day_subdir_layout: sub-directory structure for day-partition files
                           "flat"    ->  <dir>/daily_YYYYMMDD.parquet
                           "YYYY/MM" ->  <dir>/YYYY/MM/daily_YYYYMMDD.parquet
        day_file_prefix:   prefix for day-partition files
        date_col:          name of the date column in parquet files
        stock_id_col:      name of the stock identifier column (e.g. "permno")
        sort_keys:         columns to sort by after loading
        dtypes:            canonical dtype map enforced on every read
    """
    dir:               Path
    day_subdir_layout: str
    day_file_prefix:   str
    date_col:          str
    stock_id_col:      str
    sort_keys:         list[str]
    dtypes:            dict[str, str]

    @classmethod
    def from_dict(cls, d: dict) -> "DailyReadCfg":
        return cls(
            dir               = PROJECT_ROOT / d["dir"],
            day_subdir_layout = d["day_subdir_layout"],
            day_file_prefix   = d["day_file_prefix"],
            date_col          = d["date_col"],
            stock_id_col      = d["stock_id_col"],
            sort_keys         = list(d["sort_keys"]),
            dtypes            = dict(d["dtypes"]),
        )


@dataclass
class UniverseReadCfg:
    """
    Reading contract for the universe snapshot dataset.
    Built from data_read.yaml -> universe_read:
    """
    dir:          Path
    file_prefix:  str
    date_col:     str
    stock_id_col: str
    sort_keys:    list[str]

    @classmethod
    def from_dict(cls, d: dict) -> "UniverseReadCfg":
        return cls(
            dir          = PROJECT_ROOT / d["dir"],
            file_prefix  = d["file_prefix"],
            date_col     = d["date_col"],
            stock_id_col = d["stock_id_col"],
            sort_keys    = list(d["sort_keys"]),
        )


@dataclass
class CalendarCfg:
    """
    Trading calendar settings from base.yaml -> calendar:
 
    Attributes:
        path:     absolute path to the trading_calendar.parquet file
        date_col: name of the date column inside the parquet
    """
    path:     Path
    date_col: str
 
    @classmethod
    def from_dict(cls, d: dict) -> "CalendarCfg":
        return cls(
            path     = PROJECT_ROOT / d["path"],
            date_col = d["date_col"],
        )
 
 
@dataclass
class DataReadCfg:
    """
    Fully assembled config for data_reader.py.
    Produced by merging base.yaml + data_read.yaml.
    Consumed by: DataReader, TradingCalendar, all EDA modules.
    """
    start_date: str
    end_date:   str
    daily:      DailyReadCfg
    universe:   UniverseReadCfg
    calendar:   CalendarCfg


# ---------------------------------------------------------------------------
# FeatureCfg — for feature engineering pipeline
# ---------------------------------------------------------------------------
 
@dataclass
class FeatureDataCfg:
    """Data source settings from features.yaml -> data:"""
    daily_dir:    Path
    universe_dir: Path
    stock_id_col: str
 
    @classmethod
    def from_dict(cls, d: dict) -> "FeatureDataCfg":
        return cls(
            daily_dir    = PROJECT_ROOT / d["daily_dir"],
            universe_dir = PROJECT_ROOT / d["universe_dir"],
            stock_id_col = d["stock_id_col"],
        )
 
 
@dataclass
class FeatureOutputCfg:
    """Output settings from features.yaml -> output:"""
    features_dir: Path
    compression:  str
    file_prefix:  str
 
    @classmethod
    def from_dict(cls, d: dict) -> "FeatureOutputCfg":
        return cls(
            features_dir = PROJECT_ROOT / d["features_dir"],
            compression  = d["compression"],
            file_prefix  = d["file_prefix"],
        )
 
 
@dataclass
class FeatureCfg:
    """
    Fully assembled config for the feature engineering pipeline.
    Produced by expanding features.yaml.
    Consumed by: src/features/pipeline/feature_pipeline.py
 
    feature_groups is the raw dict from features.yaml -> feature_groups:,
    passed directly to registry.build_active_features() for instantiation.
    The pipeline never interprets this dict — the registry owns that logic.
    """
    start_date:     str
    end_date:       str
    calendar:       CalendarCfg
    data:           FeatureDataCfg
    output:         FeatureOutputCfg
    feature_groups: dict   # raw yaml dict, passed to registry as-is
 

# ---------------------------------------------------------------------------
# LabelCfg — for label generation pipeline
# ---------------------------------------------------------------------------
 
@dataclass
class LabelDataCfg:
    """Data source settings from labels.yaml -> data:"""
    daily_dir:    Path
    stock_id_col: str
    ret_col:      str
 
    @classmethod
    def from_dict(cls, d: dict) -> "LabelDataCfg":
        return cls(
            daily_dir    = PROJECT_ROOT / d["daily_dir"],
            stock_id_col = d["stock_id_col"],
            ret_col      = d["ret_col"],
        )
 
 
@dataclass
class LabelOutputCfg:
    """Output settings from labels.yaml -> output:"""
    labels_dir:  Path
    compression: str
    file_prefix: str
 
    @classmethod
    def from_dict(cls, d: dict) -> "LabelOutputCfg":
        return cls(
            labels_dir  = PROJECT_ROOT / d["labels_dir"],
            compression = d["compression"],
            file_prefix = d["file_prefix"],
        )
 
 
@dataclass
class ForwardReturnCfg:
    """
    Forward cumulative return label settings from labels.yaml -> forward_return:
 
    Column naming at runtime (H = horizon integer):
        col_prefix_raw_{H}d   : cumulative return
        col_prefix_label_{H}d : cross-sectionally demeaned return
        col_prefix_clip_{H}d  : 1 if clipped, 0 otherwise
    """
    horizons:         list[int]
    return_type:      str
    demean_by_date:   bool
    clip_by_horizon:  dict[int, float | None]   # per-horizon clip threshold
    min_universe:     int
    save_raw:         bool
    save_is_clip:     bool
    col_prefix_raw:   str
    col_prefix_label: str
    col_prefix_clip:  str
 
    def raw_col(self, h: int) -> str:
        return f"{self.col_prefix_raw}_{h}d"
 
    def label_col(self, h: int) -> str:
        return f"{self.col_prefix_label}_{h}d"
 
    def clip_col(self, h: int) -> str:
        return f"{self.col_prefix_clip}_{h}d"
 
    def clip_for(self, h: int) -> float | None:
        """Return the clip threshold for horizon h, or None if not set."""
        return self.clip_by_horizon.get(h, None)
 
    @classmethod
    def from_dict(cls, d: dict) -> "ForwardReturnCfg":
        raw_clip = d.get("clip_by_horizon", {})
        clip_by_horizon = {
            int(k): (float(v) if v is not None else None)
            for k, v in raw_clip.items()
        }
        return cls(
            horizons         = [int(h) for h in d["horizons"]],
            return_type      = d["return_type"],
            demean_by_date   = bool(d["demean_by_date"]),
            clip_by_horizon  = clip_by_horizon,
            min_universe     = int(d["min_universe"]),
            save_raw         = bool(d["save_raw"]),
            save_is_clip     = bool(d["save_is_clip"]),
            col_prefix_raw   = d["col_prefix_raw"],
            col_prefix_label = d["col_prefix_label"],
            col_prefix_clip  = d["col_prefix_clip"],
        )
 
 
@dataclass
class QuantileGroupCfg:
    """
    Quantile group label settings from labels.yaml -> quantile_group:
 
    Column naming at runtime (H = horizon, N = n_groups):
        col_prefix_{H}d_{N}g : integer group 0..N-1
    """
    horizons:       list[int]
    n_groups:       int
    base_on_demean: bool
    min_universe:   int
    col_prefix:     str
 
    def group_col(self, h: int) -> str:
        return f"{self.col_prefix}_{h}d_{self.n_groups}g"
 
    @classmethod
    def from_dict(cls, d: dict) -> "QuantileGroupCfg":
        return cls(
            horizons       = [int(h) for h in d["horizons"]],
            n_groups       = int(d["n_groups"]),
            base_on_demean = bool(d["base_on_demean"]),
            min_universe   = int(d["min_universe"]),
            col_prefix     = d["col_prefix"],
        )
 
 
@dataclass
class RankLabelCfg:
    """
    Cross-sectional normalised rank label from labels.yaml -> rank_label:
 
    For each horizon H, stocks are ranked by forward return within the
    day's cross-section and normalised to [0, 1]:
        rank_norm = (rank - 1) / (n_valid - 1)
        0 = lowest return, 1 = highest return
 
    Column naming at runtime (H = horizon integer):
        col_prefix_{H}d : float in [0, 1]
    """
    horizons:       list[int]
    base_on_demean: bool
    min_universe:   int
    col_prefix:     str
 
    def rank_col(self, h: int) -> str:
        return f"{self.col_prefix}_{h}d"
 
    @classmethod
    def from_dict(cls, d: dict) -> "RankLabelCfg":
        return cls(
            horizons       = [int(h) for h in d["horizons"]],
            base_on_demean = bool(d["base_on_demean"]),
            min_universe   = int(d["min_universe"]),
            col_prefix     = d["col_prefix"],
        )
 
 
@dataclass
class LabelCfg:
    """
    Fully assembled config for the label generation pipeline.
    Produced by expanding labels.yaml.
    Consumed by: src/labels/label_pipeline.py
 
    forward_return, quantile_group, rank_label are None when not in active.
    """
    start_date:     str
    end_date:       str
    calendar:       CalendarCfg
    data:           LabelDataCfg
    output:         LabelOutputCfg
    active:         list[str]
    forward_return: ForwardReturnCfg | None
    quantile_group: QuantileGroupCfg | None
    rank_label:     RankLabelCfg     | None
 

 # ---------------------------------------------------------------------------
# ExperimentCfg — for training pipeline
# ---------------------------------------------------------------------------

@dataclass
class FillnaCfg:
    method: str        # "constant" | "mean" | "median"
    value:  float      # used when method="constant"

    @classmethod
    def from_dict(cls, d: dict) -> "FillnaCfg":
        return cls(
            method = d["method"],
            value  = float(d.get("value", 0)),
        )


@dataclass
class NormalizeCfg:
    active: bool
    method: str   # "cross_sectional_zscore"

    @classmethod
    def from_dict(cls, d: dict) -> "NormalizeCfg":
        return cls(
            active = bool(d.get("active", False)),
            method = d.get("method", "cross_sectional_zscore"),
        )


@dataclass
class PreprocessingCfg:
    fillna:    FillnaCfg
    winsorize: float | None   # None means disabled
    normalize: NormalizeCfg

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingCfg":
        return cls(
            fillna    = FillnaCfg.from_dict(d["fillna"]),
            winsorize = float(d["winsorize"]) if d.get("winsorize") else None,
            normalize = NormalizeCfg.from_dict(d.get("normalize", {"active": False, "method": "cross_sectional_zscore"})),
        )


@dataclass
class ExpRollingCfg:
    train_window_days: int
    val_window_days:   int
    step_days:         int
    purge_days:        int

    @classmethod
    def from_dict(cls, d: dict) -> "ExpRollingCfg":
        return cls(
            train_window_days = int(d["train_window_days"]),
            val_window_days   = int(d["val_window_days"]),
            step_days         = int(d["step_days"]),
            purge_days        = int(d["purge_days"]),
        )


@dataclass
class ExpTimeCfg:
    train_start: str
    test_start:  str
    test_end:    str

    @classmethod
    def from_dict(cls, d: dict) -> "ExpTimeCfg":
        return cls(
            train_start = d["train_start"],
            test_start  = d["test_start"],
            test_end    = d["test_end"],
        )


@dataclass
class ExpDataCfg:
    features_dir: Path
    labels_dir:   Path
    stock_id_col: str
    date_col:     str

    @classmethod
    def from_dict(cls, d: dict) -> "ExpDataCfg":
        return cls(
            features_dir = PROJECT_ROOT / d["features_dir"],
            labels_dir   = PROJECT_ROOT / d["labels_dir"],
            stock_id_col = d["stock_id_col"],
            date_col     = d["date_col"],
        )


@dataclass
class ExpLabelCfg:
    col:     str
    horizon: int

    @classmethod
    def from_dict(cls, d: dict) -> "ExpLabelCfg":
        return cls(
            col     = d["col"],
            horizon = int(d["horizon"]),
        )


@dataclass
class MetricCfg:
    active:         bool
    method:         str | None        # for ic: "pearson" | "spearman"
    rolling_window: int | None        # for icir / rank_icir
    quantile:       float | None      # for top_bottom_return

    @classmethod
    def from_dict(cls, d: dict) -> "MetricCfg":
        return cls(
            active         = bool(d.get("active", True)),
            method         = d.get("method", None),
            rolling_window = int(d["rolling_window"]) if "rolling_window" in d else None,
            quantile       = float(d["quantile"]) if "quantile" in d else None,
        )


@dataclass
class MetricsCfg:
    ic:               MetricCfg
    rank_ic:          MetricCfg
    icir:             MetricCfg
    rank_icir:        MetricCfg
    top_bottom_return: MetricCfg

    @classmethod
    def from_dict(cls, d: dict) -> "MetricsCfg":
        return cls(
            ic                = MetricCfg.from_dict(d.get("ic",               {"active": False})),
            rank_ic           = MetricCfg.from_dict(d.get("rank_ic",          {"active": False})),
            icir              = MetricCfg.from_dict(d.get("icir",             {"active": False})),
            rank_icir         = MetricCfg.from_dict(d.get("rank_icir",        {"active": False})),
            top_bottom_return = MetricCfg.from_dict(d.get("top_bottom_return",{"active": False})),
        )


@dataclass
class ExpOutputCfg:
    base_dir:   Path
    save_model: bool

    # derived paths (computed from base_dir)
    @property
    def predictions_dir(self) -> Path:
        return self.base_dir

    @property
    def models_dir(self) -> Path:
        return self.base_dir

    @classmethod
    def from_dict(cls, d: dict) -> "ExpOutputCfg":
        return cls(
            base_dir   = PROJECT_ROOT / d["base_dir"],
            save_model = bool(d.get("save_model", True)),
        )


@dataclass
class OosCfg:
    active:            bool
    retrain_freq:      int
    train_window_days: int
    purge_days:        int
    output_subdir:     str

    @classmethod
    def from_dict(cls, d: dict) -> "OosCfg":
        return cls(
            active            = bool(d.get("active", False)),
            retrain_freq      = int(d.get("retrain_freq", 63)),
            train_window_days = int(d.get("train_window_days", 756)),
            purge_days        = int(d.get("purge_days", 5)),
            output_subdir     = str(d.get("output_subdir", "oos")),
        )


@dataclass
class ExperimentCfg:
    """
    Fully assembled config for the training pipeline.
    Produced by load_experiment(name).
    Consumed by: src/training/trainer.py
    """
    name:            str              # experiment name, e.g. "lgbm_v1"
    experiment_mode: str              # "tune_params" | "tune_rolling" | "full"
    data:            ExpDataCfg
    time:            ExpTimeCfg
    rolling_base:    ExpRollingCfg
    rolling_trials:  list[dict]       # raw dicts, merged with base in trainer
    feature_set:     str              # name only, loaded separately
    label:           ExpLabelCfg
    preprocessing:   PreprocessingCfg
    model_type:      str              # "lgbm" | "ridge"
    model_params:    dict             # base params
    model_training:  dict             # early_stopping_rounds etc, raw dict
    param_trials:    list[dict]       # raw dicts, merged with model_params in trainer
    random_seed:     int
    metrics:         MetricsCfg
    oos:             OosCfg
    output:          ExpOutputCfg



@dataclass
class FeatureSetCfg:
    """
    Feature set configuration from configs/experiments/feature_sets/*.yaml.
    feature_groups is kept as raw dict — dataset.py interprets the
    three-level switch chain (global -> group -> feature).
    """
    name:           str
    feature_groups: dict   # raw yaml dict, interpreted by dataset.py

