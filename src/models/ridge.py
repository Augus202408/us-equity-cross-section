"""
src/models/ridge.py
-------------------
Ridge regression wrapper for the training pipeline.

Uses sklearn Ridge. Saved via joblib (.joblib file).

Feature weights (proxy for feature importance) are available via coef_
after fitting or after loading a saved model:

    import joblib
    model = joblib.load("path/to/model.joblib")
    coef  = pd.Series(model.coef_, index=feature_names)

Model params (from experiment yaml model.params):
    alpha, fit_intercept

Training params (from experiment yaml training):
    (none used for ridge — validation set is evaluated externally
     by the trainer using metrics.py, not used to control fitting)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseModel

logger = logging.getLogger(__name__)


class RidgeModel(BaseModel):

    def __init__(
        self,
        params:      dict,
        random_seed: int = 42,
    ) -> None:
        """
        Args:
            params:      model.params from experiment yaml (alpha, fit_intercept)
            random_seed: unused for ridge, kept for interface consistency
        """
        try:
            from sklearn.linear_model import Ridge
            self._Ridge = Ridge
        except ImportError:
            raise ImportError("scikit-learn is not installed. Run: pip install scikit-learn")

        self._alpha         = float(params.get("alpha", 1.0))
        self._fit_intercept = bool(params.get("fit_intercept", True))
        self._model: "Ridge | None" = None
        self._feature_names: list[str] = []

    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame | None = None,
        y_val:   pd.Series    | None = None,
    ) -> None:
        # X_val / y_val are ignored for fitting — ridge has no early stopping.
        # Validation metrics are computed externally by the trainer.
        self._feature_names = list(X_train.columns)
        self._model = self._Ridge(
            alpha         = self._alpha,
            fit_intercept = self._fit_intercept,
        )
        self._model.fit(X_train.values, y_train.values)
        logger.info(
            "RidgeModel fitted | alpha=%.4f | n_features=%d | n_samples=%d",
            self._alpha, X_train.shape[1], X_train.shape[0],
        )

    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self._model.predict(X.values)

    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        if self._model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is not installed. Run: pip install joblib")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save model + feature names together so coef_ is interpretable
        joblib.dump({"model": self._model, "feature_names": self._feature_names}, path)
        logger.info("RidgeModel saved to %s", path)

    def load(self, path: Path) -> None:
        try:
            import joblib
        except ImportError:
            raise ImportError("joblib is not installed. Run: pip install joblib")

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        obj = joblib.load(path)
        self._model         = obj["model"]
        self._feature_names = obj.get("feature_names", [])
        logger.info("RidgeModel loaded from %s", path)

    # ------------------------------------------------------------------

    @property
    def coef(self) -> pd.Series:
        """
        Return model coefficients as a named Series.
        Useful as a proxy for feature importance in linear models.
        """
        if self._model is None:
            raise RuntimeError("Model is not fitted.")
        return pd.Series(self._model.coef_, index=self._feature_names, name="coef")