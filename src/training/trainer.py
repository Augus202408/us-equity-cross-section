"""
src/training/trainer.py
-----------------------
Rolling training main loop.

Responsibilities:
    1. Build experiment queue based on experiment_mode:
           tune_params  -> rolling=base,   params=param_trials
           tune_rolling -> rolling=trials, params=base_params
           full         -> rolling=trials x params (cross product)
    2. For each trial:
           a. Generate rolling windows (splitter)
           b. For each window: load data (WindowCache), fit, predict val
           c. Compute metrics on val predictions
           d. Save predictions + metrics per window
    3. After all windows: aggregate metrics, write trials_summary

Output structure (per experiment):
    predictions_dir/
        trial_001/
            params.json
            metrics.json
            daily_metrics.parquet        <- per-day IC series
            pred_YYYYMMDD_YYYYMMDD.parquet  <- val predictions per window
        trial_002/
            ...
        trials_summary.parquet           <- one row per trial, all metrics
        trials_summary.csv               <- human-readable version

Model files (if save_model=True):
    models_dir/
        trial_001/
            window_001.txt   (lgbm) or window_001.joblib (ridge)
        ...
"""

import json
import logging
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config_schemas import ExperimentCfg, FeatureSetCfg, ExpRollingCfg, ExpTimeCfg
from src.utils.trading_calendar import TradingCalendar
from src.training.dataset import (
    WindowCache,
    resolve_active_features,
    build_preprocessing_map,
)
from src.training.splitter import (
    WindowSpec,
    generate_windows,
    get_test_dates,
    merge_rolling_cfg,
)
from src.training.metrics import compute_metrics, MetricsResult
from src.models.base import BaseModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def _build_model(exp_cfg: ExperimentCfg, params: dict) -> BaseModel:
    """Instantiate the correct model class from experiment config."""
    model_type = exp_cfg.model_type.lower()
    if model_type == "lgbm":
        from src.models.lgbm import LGBMModel
        return LGBMModel(
            params       = params,
            training_cfg = exp_cfg.model_training,
            random_seed  = exp_cfg.random_seed,
        )
    elif model_type == "ridge":
        from src.models.ridge import RidgeModel
        return RidgeModel(
            params      = params,
            random_seed = exp_cfg.random_seed,
        )
    else:
        raise ValueError(f"Unknown model type: '{model_type}'. Supported: lgbm, ridge")


# ---------------------------------------------------------------------------
# Experiment queue generation
# ---------------------------------------------------------------------------

def _build_queue(exp_cfg: ExperimentCfg) -> list[dict]:
    """
    Build the list of (params, rolling_cfg) combinations to run,
    based on experiment_mode.

    Returns list of dicts:
        {
            "trial_id":    "001",
            "params":      dict,       # merged model params
            "rolling_cfg": ExpRollingCfg,
        }
    """
    mode        = exp_cfg.experiment_mode
    base_params = exp_cfg.model_params
    base_rolling = exp_cfg.rolling_base

    # Resolve param trials (each inherits base_params)
    param_trials = []
    raw_trials = exp_cfg.param_trials if exp_cfg.param_trials else [{}]
    # 去重：多个 {} 只保留一个
    seen = []
    for override in raw_trials:
        merged = {**base_params, **(override or {})}
        if merged not in seen:
            seen.append(merged)
    param_trials = seen

    # Resolve rolling trials (base is always first in tune_rolling / full)
    rolling_trials = [base_rolling]
    for trial_dict in exp_cfg.rolling_trials:
        merged = merge_rolling_cfg(base_rolling, trial_dict or {})
        if merged != base_rolling:        # 和 base 相同就跳过
            rolling_trials.append(merged)

    # Build queue
    queue = []
    if mode == "tune_params":
        for params in param_trials:
            queue.append({"params": params, "rolling_cfg": base_rolling})
    elif mode == "tune_rolling":
        for rolling_cfg in rolling_trials:
            queue.append({"params": base_params, "rolling_cfg": rolling_cfg})
    elif mode == "full":
        for params, rolling_cfg in product(param_trials, rolling_trials):
            queue.append({"params": params, "rolling_cfg": rolling_cfg})
    else:
        raise ValueError(
            f"Unknown experiment_mode: '{mode}'. "
            "Supported: tune_params, tune_rolling, full"
        )

    # Assign trial IDs
    for i, item in enumerate(queue, start=1):
        item["trial_id"] = f"{i:03d}"

    logger.info(
        "Experiment queue: mode=%s | %d trial(s)",
        mode, len(queue),
    )
    return queue


# ---------------------------------------------------------------------------
# Per-trial runner
# ---------------------------------------------------------------------------

def _run_trial(
    trial_id:    str,
    params:      dict,
    rolling_cfg,
    exp_cfg:     ExperimentCfg,
    feature_set: FeatureSetCfg,
    active_cols: list[str],
    preproc_map: dict,
    calendar:    TradingCalendar,
) -> dict:
    """
    Run one trial: generate windows, fit, predict val, compute metrics.

    Returns the summary metrics dict for this trial.
    """
    trial_dir = Path(exp_cfg.output.base_dir) / f"trial_{trial_id}"
    model_dir = trial_dir / "models"
    trial_dir.mkdir(parents=True, exist_ok=True)

    # Save params for reproducibility
    (trial_dir / "params.json").write_text(
        json.dumps(params, indent=2, default=str)
    )

    # Generate windows for this rolling config
    windows = generate_windows(rolling_cfg, exp_cfg.time, calendar)
    if not windows:
        logger.warning("Trial %s: no windows generated, skipping.", trial_id)
        return {"trial_id": trial_id, "n_windows": 0}

    # One cache per trial (incremental date loading)
    cache = WindowCache(exp_cfg, feature_set, preproc_map, active_cols)

    all_val_preds: list[pd.DataFrame] = []
    all_daily:     list[pd.DataFrame] = []

    for window in windows:
        logger.info(
            "Trial %s | Window %d/%d | train %s~%s | val %s~%s",
            trial_id, window.window_id, len(windows),
            window.train_start.date(), window.train_end.date(),
            window.val_start.date(),   window.val_end.date(),
        )

        # Load data
        X_train, y_train, meta_train = cache.get(window.train_dates)
        X_val,   y_val,   meta_val   = cache.get(window.val_dates)

        if X_train.empty or X_val.empty:
            logger.warning(
                "Trial %s | Window %d: empty data, skipping.",
                trial_id, window.window_id,
            )
            continue

        # Fit
        model = _build_model(exp_cfg, params)
        model.fit(X_train, y_train, X_val, y_val)

        # Save model
        if exp_cfg.output.save_model:
            ext = "txt" if exp_cfg.model_type == "lgbm" else "joblib"
            model_path = model_dir / f"window_{window.window_id:03d}.{ext}"
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_path)

        # Predict on val
        val_preds = model.predict(X_val)

        # Save per-window val predictions
        pred_df = meta_val.copy()
        pred_df["y_pred"] = val_preds
        pred_df["y_true"] = y_val.values
        window_pred_path = (
            trial_dir /
            f"pred_{window.val_start.strftime('%Y%m%d')}"
            f"_{window.val_end.strftime('%Y%m%d')}.parquet"
        )
        pred_df.to_parquet(window_pred_path, index=False)

        all_val_preds.append(pred_df)

        # Per-window metrics (for logging)
        result = compute_metrics(
            y_true       = y_val,
            y_pred       = val_preds,
            meta         = meta_val,
            cfg          = exp_cfg.metrics,
            date_col     = exp_cfg.data.date_col,
            stock_id_col = exp_cfg.data.stock_id_col,
        )
        all_daily.append(result.daily)

    cache.log_stats()

    if not all_val_preds:
        logger.warning("Trial %s: no val predictions produced.", trial_id)
        return {"trial_id": trial_id, "n_windows": len(windows)}

    # Aggregate metrics across all windows
    full_pred = pd.concat(all_val_preds, ignore_index=True)
    full_result = compute_metrics(
        y_true       = pd.Series(full_pred["y_true"]),
        y_pred       = full_pred["y_pred"].values,
        meta         = full_pred[[exp_cfg.data.date_col, exp_cfg.data.stock_id_col]],
        cfg          = exp_cfg.metrics,
        date_col     = exp_cfg.data.date_col,
        stock_id_col = exp_cfg.data.stock_id_col,
    )

    # Save aggregated metrics
    (trial_dir / "metrics.json").write_text(
        json.dumps(full_result.summary, indent=2, default=str)
    )

    # Save daily IC series
    if all_daily:
        daily_all = pd.concat(all_daily, ignore_index=True)
        daily_all = daily_all.sort_values(exp_cfg.data.date_col).reset_index(drop=True)
        daily_all.to_parquet(trial_dir / "daily_metrics.parquet", index=False)

    summary = {"trial_id": trial_id, "n_windows": len(windows), **full_result.summary}

    logger.info(
        "Trial %s complete | ic_mean=%.4f | icir=%.4f | rank_ic_mean=%.4f | rank_icir=%.4f",
        trial_id,
        summary.get("ic_mean",      np.nan),
        summary.get("icir",         np.nan),
        summary.get("rank_ic_mean", np.nan),
        summary.get("rank_icir",    np.nan),
    )

    return summary


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_training(
    exp_cfg:     ExperimentCfg,
    feature_set: FeatureSetCfg,
    calendar:    TradingCalendar,
) -> None:
    """
    Run the full training pipeline for one experiment config.

    Args:
        exp_cfg:     Loaded ExperimentCfg (from load_experiment).
        feature_set: Loaded FeatureSetCfg (from load_feature_set).
        calendar:    TradingCalendar instance.
    """
    logger.info(
        "Starting experiment: %s | mode=%s | model=%s",
        exp_cfg.name, exp_cfg.experiment_mode, exp_cfg.model_type,
    )

    # Resolve features and preprocessing once (shared across all trials)
    active_cols = resolve_active_features(feature_set)
    preproc_map = build_preprocessing_map(feature_set, exp_cfg)

    logger.info(
        "Feature set: %d active features from %s",
        len(active_cols), feature_set.name,
    )

    # Build experiment queue
    queue = _build_queue(exp_cfg)

    # Write meta.json at experiment level
    out_dir = Path(exp_cfg.output.base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "experiment":      exp_cfg.name,
        "model_type":      exp_cfg.model_type,
        "experiment_mode": exp_cfg.experiment_mode,
        "feature_set":     exp_cfg.feature_set,
        "label": {
            "col":     exp_cfg.label.col,
            "horizon": exp_cfg.label.horizon,
        },
        "rolling": {
            "train_window_days": exp_cfg.rolling_base.train_window_days,
            "val_window_days":   exp_cfg.rolling_base.val_window_days,
            "step_days":         exp_cfg.rolling_base.step_days,
            "purge_days":        exp_cfg.rolling_base.purge_days,
        },
        "time": {
            "train_start": exp_cfg.time.train_start,
            "test_start":  exp_cfg.time.test_start,
            "test_end":    exp_cfg.time.test_end,
        },
        "preprocessing": {
            "fillna":    {"method": exp_cfg.preprocessing.fillna.method,
                          "value":  exp_cfg.preprocessing.fillna.value},
            "winsorize": exp_cfg.preprocessing.winsorize,
            "normalize": {"active": exp_cfg.preprocessing.normalize.active,
                          "method": exp_cfg.preprocessing.normalize.method},
        },
        "n_active_features": len(active_cols),
        "active_features":   active_cols,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    logger.info("meta.json written to %s", out_dir)

    # Run all trials
    trial_summaries: list[dict] = []
    for item in queue:
        summary = _run_trial(
            trial_id    = item["trial_id"],
            params      = item["params"],
            rolling_cfg = item["rolling_cfg"],
            exp_cfg     = exp_cfg,
            feature_set = feature_set,
            active_cols = active_cols,
            preproc_map = preproc_map,
            calendar    = calendar,
        )
        trial_summaries.append(summary)

    # Write trials_summary
    summary_df = pd.DataFrame(trial_summaries)
    out_dir    = Path(exp_cfg.output.base_dir)

    summary_df.to_parquet(out_dir / "trials_summary.parquet", index=False)
    summary_df.to_csv(out_dir    / "trials_summary.csv",      index=False)

    logger.info(
        "Experiment %s complete | %d trial(s) | summary -> %s",
        exp_cfg.name, len(trial_summaries),
        out_dir / "trials_summary.parquet",
    )

    # Print summary table to console
    print("\n" + "=" * 60)
    print(f"Experiment: {exp_cfg.name}")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print("=" * 60 + "\n")


def run_oos(
    exp_cfg:     ExperimentCfg,
    feature_set: FeatureSetCfg,
    calendar:    TradingCalendar,
    trial_id:    str,
) -> None:
    """
    Run OOS rolling prediction on the test period using the params
    from the specified trial.

    Rolling window: same structure as val training, but on test period.
    Each window:
        train: [test_date - train_window_days - purge : test_date - purge]
        pred:  [test_date : test_date + retrain_freq]

    Args:
        exp_cfg:    ExperimentCfg with oos section configured.
        feature_set: FeatureSetCfg.
        calendar:   TradingCalendar.
        trial_id:   Trial ID string e.g. "001", used to load params.json.
    """
    oos_cfg   = exp_cfg.oos
    trial_dir = Path(exp_cfg.output.base_dir) / f"trial_{trial_id}"
    oos_dir   = trial_dir / oos_cfg.output_subdir
    model_dir = oos_dir / "models"
    oos_dir.mkdir(parents=True, exist_ok=True)

    # Load params from the selected trial
    params_path = trial_dir / "params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"params.json not found: {params_path}")
    params = json.loads(params_path.read_text())

    logger.info(
        "Starting OOS | exp=%s | trial=%s | test=%s~%s",
        exp_cfg.name, trial_id,
        exp_cfg.time.test_start, exp_cfg.time.test_end,
    )

    active_cols = resolve_active_features(feature_set)
    preproc_map = build_preprocessing_map(feature_set, exp_cfg)

    # Build rolling windows on test period using oos rolling config
    oos_rolling = ExpRollingCfg(
        train_window_days = oos_cfg.train_window_days,
        val_window_days   = oos_cfg.retrain_freq,
        step_days         = oos_cfg.retrain_freq,
        purge_days        = oos_cfg.purge_days,
    )

    # Shift time config to test period
    from dataclasses import replace
    oos_time = ExpTimeCfg(
        train_start = exp_cfg.time.train_start,   # used to bound calendar
        test_start  = exp_cfg.time.test_start,
        test_end    = exp_cfg.time.test_end,
    )

    windows = generate_windows(oos_rolling, oos_time, calendar)
    if not windows:
        logger.warning("No OOS windows generated. Check test period and rolling config.")
        return

    cache = WindowCache(exp_cfg, feature_set, preproc_map, active_cols)

    for window in windows:
        logger.info(
            "OOS | Window %d/%d | train %s~%s | pred %s~%s",
            window.window_id, len(windows),
            window.train_start.date(), window.train_end.date(),
            window.val_start.date(),   window.val_end.date(),
        )

        X_train, y_train, _ = cache.get(window.train_dates)
        X_pred,  _,       meta_pred = cache.get(window.val_dates)

        if X_train.empty or X_pred.empty:
            logger.warning("OOS Window %d: empty data, skipping.", window.window_id)
            continue

        model = _build_model(exp_cfg, params)
        model.fit(X_train, y_train)

        if exp_cfg.output.save_model:
            ext        = "txt" if exp_cfg.model_type == "lgbm" else "joblib"
            model_path = model_dir / f"window_{window.window_id:03d}.{ext}"
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save(model_path)

        preds = model.predict(X_pred)

        pred_df = meta_pred.copy()
        pred_df["y_pred"] = preds
        out_path = (
            oos_dir /
            f"pred_{window.val_start.strftime('%Y%m%d')}"
            f"_{window.val_end.strftime('%Y%m%d')}.parquet"
        )
        pred_df.to_parquet(out_path, index=False)

    cache.log_stats()
    logger.info("OOS complete -> %s", oos_dir)