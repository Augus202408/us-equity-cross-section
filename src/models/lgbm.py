"""
src/models/lgbm.py
------------------
LightGBM model wrapper for the training pipeline.

Uses the native lgb.train() API (not sklearn) to retain full access to:
    - Early stopping with a validation set
    - booster.feature_importance(importance_type='gain' | 'split')
    - booster.feature_name()
    - Custom callbacks and eval metrics

Saved model is a LightGBM text file (.txt). To inspect feature importance
after training:

    import lightgbm as lgb
    booster = lgb.Booster(model_file="path/to/model.txt")
    importance = booster.feature_importance(importance_type="gain")
    names      = booster.feature_name()

Model params (from experiment yaml model.params):
    num_leaves, learning_rate, n_estimators, subsample,
    colsample_bytree, min_child_samples, ...

Training params (from experiment yaml training):
    early_stopping_rounds, eval_metric, verbose
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class LGBMModel(BaseModel):

    def __init__(
        self,
        params:       dict,
        training_cfg: dict,
        random_seed:  int = 42,
    ) -> None:
        """
        Args:
            params:       model.params from experiment yaml
            training_cfg: training section from experiment yaml
                          (early_stopping_rounds, eval_metric, verbose)
            random_seed:  model.random_seed from experiment yaml
        """
        try:
            import lightgbm as lgb
            self._lgb = lgb
        except ImportError:
            raise ImportError("lightgbm is not installed. Run: pip install lightgbm")

        # Build lgb params dict
        self._params = {
            "verbosity":   int(training_cfg.get("verbose", -1)),
            "seed":        int(random_seed),
            "metric":      training_cfg.get("eval_metric", "l2"),
            **{k: v for k, v in params.items() if k != "n_estimators"},
        }
        self._n_estimators          = int(params.get("n_estimators", 500))
        self._early_stopping_rounds = training_cfg.get("early_stopping_rounds", None)

        self._booster: "lgb.Booster | None" = None

    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame | None = None,
        y_val:   pd.Series    | None = None,
    ) -> None:
        lgb = self._lgb

        dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=True)

        valid_sets  = [dtrain]
        valid_names = ["train"]
        callbacks   = []

        if X_val is not None and y_val is not None:
            dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, free_raw_data=True)
            valid_sets.append(dval)
            valid_names.append("val")

            if self._early_stopping_rounds is not None:
                callbacks.append(
                    lgb.early_stopping(
                        stopping_rounds=int(self._early_stopping_rounds),
                        verbose=False,
                    )
                )

        callbacks.append(lgb.log_evaluation(period=-1))   # suppress per-round output

        self._booster = lgb.train(
            params      = self._params,
            train_set   = dtrain,
            num_boost_round = self._n_estimators,
            valid_sets  = valid_sets,
            valid_names = valid_names,
            callbacks   = callbacks,
        )

        best = self._booster.best_iteration
        logger.info(
            "LGBMModel fitted | best_iteration=%d | n_estimators=%d",
            best if best > 0 else self._n_estimators,
            self._n_estimators,
        )

    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self._booster.predict(
            X,
            num_iteration=self._booster.best_iteration or -1,
        )

    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        if self._booster is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._booster.save_model(str(path))
        logger.info("LGBMModel saved to %s", path)

    def load(self, path: Path) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        self._booster = self._lgb.Booster(model_file=str(path))
        logger.info("LGBMModel loaded from %s", path)