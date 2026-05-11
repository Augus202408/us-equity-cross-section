"""
src/training/train_pipeline.py
-------------------------------
CLI entry point for the training pipeline.

Usage:
    python -m src.training.train_pipeline --exp lgbm_v1
    python -m src.training.train_pipeline --exp ridge_v1

The experiment name corresponds to a yaml file in:
    configs/experiments/{name}.yaml

Which in turn references a feature set in:
    configs/experiments/feature_sets/{feature_set}.yaml
"""

import argparse
import logging

from src.utils.config_loader import load_experiment, load_feature_set
from src.utils.data_reader import DataReader
from src.utils.trading_calendar import TradingCalendar
from src.utils.config_loader import load_data_read_config
from src.training.trainer import run_training, run_oos


def main() -> None:
    logging.basicConfig(
        level  = logging.INFO,
        format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Run the training pipeline.")
    parser.add_argument(
        "--exp",
        required = True,
        help     = "Experiment name (e.g. lgbm_v1). "
                   "Loads configs/experiments/{name}.yaml.",
    )
    parser.add_argument("--oos",   action="store_true", help="Run OOS prediction.")
    parser.add_argument("--trial", default=None,        help="Trial ID for OOS, e.g. 001")
    args = parser.parse_args()

    # Load configs
    logger.info("Loading experiment config: %s", args.exp)
    exp_cfg     = load_experiment(args.exp)
    feature_set = load_feature_set(exp_cfg.feature_set)

    logger.info(
        "Experiment: %s | model: %s | mode: %s | feature_set: %s | label: %s",
        exp_cfg.name,
        exp_cfg.model_type,
        exp_cfg.experiment_mode,
        exp_cfg.feature_set,
        exp_cfg.label.col,
    )

    # Load calendar (reuse data_read config for calendar path)
    dr_cfg   = load_data_read_config()
    calendar = TradingCalendar.load(dr_cfg.calendar)

    # Run
    if args.oos:
        if not args.trial:
            raise ValueError("--trial is required when --oos is specified.")
        run_oos(
            exp_cfg     = exp_cfg,
            feature_set = feature_set,
            calendar    = calendar,
            trial_id    = args.trial,
        )
    else:
        run_training(
            exp_cfg     = exp_cfg,
            feature_set = feature_set,
            calendar    = calendar,
        )


if __name__ == "__main__":
    main()