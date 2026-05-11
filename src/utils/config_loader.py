"""
src/utils/config_loader.py
--------------------------
Public entry point for all configuration loading in the pipeline.

Loading principle:
    Each module yaml (e.g. data_read.yaml) is self-contained.
    It declares every parameter it needs, referencing base.yaml values
    via ${base.<key>} placeholders where needed.

    The loader:
        1. Reads base.yaml (used only for placeholder resolution)
        2. Reads the module yaml
        3. Expands all ${base.*} and ${ENV_VAR} placeholders
        4. Builds the typed dataclass from the module yaml alone

    There is NO dict merge between base and module.
    If a parameter is missing from the module yaml, it raises a KeyError —
    which is the correct behaviour: the module yaml is incomplete.

Internal implementation:
    _config_io.py      -- YAML I/O, placeholder expansion
    config_schemas.py  -- dataclass definitions and from_dict()

Usage:
    from src.utils.config_loader import load_data_load_config, load_data_read_config
    from src.utils.config_loader import DataLoadCfg, DataReadCfg

    cfg    = load_data_load_config()
    dr_cfg = load_data_read_config()
"""

from src.utils._config_io import (
    load_yaml_raw,
    load_and_expand,
    expand,
)

from src.utils.config_schemas import (
    StorageCfg,
    WrdsCfg,
    UniverseCfg,
    CrspCfg,
    DataLoadCfg,
    DailyReadCfg,
    UniverseReadCfg,
    CalendarCfg,
    DataReadCfg,
    LabelDataCfg,
    LabelOutputCfg,
    ForwardReturnCfg,
    QuantileGroupCfg,
    LabelCfg,
    RankLabelCfg,
    FeatureCfg,
    FeatureOutputCfg,
    FeatureDataCfg,
    FillnaCfg,
    NormalizeCfg,
    PreprocessingCfg,
    ExpRollingCfg,
    ExpTimeCfg,
    ExpDataCfg,
    ExpLabelCfg,
    MetricCfg,
    MetricsCfg,
    ExpOutputCfg,
    ExperimentCfg,
    FeatureSetCfg,
    OosCfg
)


# ---------------------------------------------------------------------------
# Internal loader — expand only, no merge
# ---------------------------------------------------------------------------

def _load_expanded(name: str) -> dict:
    """
    Load a module yaml file and expand all placeholders against base.yaml.
    base.yaml is used ONLY as a reference for ${base.*} resolution —
    its keys are NOT merged into the result.

    Args:
        name: Config file name without .yaml extension (e.g. "data_load")

    Returns:
        The module yaml dict with all placeholders resolved.
        KeyError if the module yaml is missing a required field.
    """
    base_raw = load_yaml_raw("base")
    return load_and_expand(name, base_raw)


# ---------------------------------------------------------------------------
# Public load functions — one per pipeline stage
# ---------------------------------------------------------------------------

def load_data_load_config() -> DataLoadCfg:
    """
    Load config for the data loading pipeline from configs/data_load.yaml.
    All required fields must be present in data_load.yaml (with ${base.*}
    placeholders for values inherited from base.yaml).

    Consumed by: universe.py, daily_bars.py, downloader.py
    """
    d = _load_expanded("data_load")
    return DataLoadCfg(
        start_date = d["start_date"],
        end_date   = d["end_date"],
        storage    = StorageCfg.from_dict(d["storage"]),
        wrds       = WrdsCfg.from_dict(d["wrds"]),
        universe   = UniverseCfg.from_dict(d["universe"]),
        crsp       = CrspCfg.from_dict(d["crsp"]),
    )


def load_data_read_config() -> DataReadCfg:
    """
    Load config for the data reader and all EDA modules from configs/data_read.yaml.
    All required fields must be present in data_read.yaml.

    Consumed by: DataReader, TradingCalendar, raw_data_eda.py
    """
    d = _load_expanded("data_read")
    return DataReadCfg(
        start_date = d["start_date"],
        end_date   = d["end_date"],
        daily      = DailyReadCfg.from_dict(d["daily"]),
        universe   = UniverseReadCfg.from_dict(d["universe_read"]),
        calendar   = CalendarCfg.from_dict(d["calendar"]),
    )


def load_label_config() -> LabelCfg:
    """
    Load config for the label generation pipeline from configs/labels.yaml.
    All required fields must be present in labels.yaml.
 
    forward_return and quantile_group are set to None when not in active list.
 
    Consumed by: src/labels/label_pipeline.py
    """
    d      = _load_expanded("labels")
    active = list(d["active"])
 
    return LabelCfg(
        start_date     = d["start_date"],
        end_date       = d["end_date"],
        calendar       = CalendarCfg.from_dict(d["calendar"]),
        data           = LabelDataCfg.from_dict(d["data"]),
        output         = LabelOutputCfg.from_dict(d["output"]),
        active         = active,
        forward_return = (
            ForwardReturnCfg.from_dict(d["forward_return"])
            if "forward_return" in active else None
        ),
        quantile_group = (
            QuantileGroupCfg.from_dict(d["quantile_group"])
            if "quantile_group" in active else None
        ),
        rank_label     = (
            RankLabelCfg.from_dict(d["rank_label"])
            if "rank_label" in active else None
        ),
    )


def load_feature_config() -> FeatureCfg:
    """
    Load config for the feature engineering pipeline from configs/features.yaml.
    All required fields must be present in features.yaml.
 
    feature_groups is passed as a raw dict to the registry — the loader
    does not interpret its contents.
 
    Consumed by: src/features/pipeline/feature_pipeline.py
    """
    d = _load_expanded("features")
    return FeatureCfg(
        start_date     = d["start_date"],
        end_date       = d["end_date"],
        calendar       = CalendarCfg.from_dict(d["calendar"]),
        data           = FeatureDataCfg.from_dict(d["data"]),
        output         = FeatureOutputCfg.from_dict(d["output"]),
        feature_groups = dict(d["feature_groups"]),
    )


def load_experiment(name: str) -> ExperimentCfg:
    """
    Load an experiment config from configs/experiments/{name}.yaml.
    Consumed by: src/training/train_pipeline.py
    """
    d = _load_expanded(f"experiments/{name}")
    return ExperimentCfg(
        name            = name,
        experiment_mode = d["experiment_mode"],
        data            = ExpDataCfg.from_dict(d["data"]),
        time            = ExpTimeCfg.from_dict(d["time"]),
        rolling_base    = ExpRollingCfg.from_dict(d["rolling"]["base"]),
        rolling_trials  = list(d.get("rolling", {}).get("trials", [])),
        feature_set     = d["feature_set"],
        label           = ExpLabelCfg.from_dict(d["label"]),
        preprocessing   = PreprocessingCfg.from_dict(d["preprocessing"]),
        model_type      = d["model"]["type"],
        model_params    = dict(d["model"]["params"]),
        model_training  = dict(d.get("training", {})),
        param_trials    = list(d.get("tuning", {}).get("param_trials", [])),
        random_seed     = int(d["model"].get("random_seed", 42)),
        metrics         = MetricsCfg.from_dict(d.get("metrics", {})),
        oos             = OosCfg.from_dict(d.get("oos", {})),
        output          = ExpOutputCfg.from_dict(d["output"]),
    )


def load_feature_set(name: str) -> FeatureSetCfg:
    """
    Load a feature set from configs/experiments/feature_sets/{name}.yaml.
    Consumed by: src/training/dataset.py
    """
    d = _load_expanded(f"experiments/feature_sets/{name}")
    return FeatureSetCfg(
        name           = name,
        feature_groups = dict(d["feature_groups"]),
    )


def load_raw(name: str) -> dict:
    """
    Low-level loader: return the expanded module yaml as a plain dict,
    without building a typed dataclass. base.yaml is used only for
    placeholder resolution, not merged into the result.

    Use this for config sections that do not yet have a typed dataclass.

    Example:
        raw = load_raw("features_inter")
        windows = raw["momentum"]["windows"]
    """
    return _load_expanded(name)