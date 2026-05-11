"""
src/models/base.py
------------------
Minimal abstract base class for all models in the training pipeline.

Intentionally kept small — only the methods that the trainer actually
calls are defined here. Model-specific methods (feature_importance,
coef_, etc.) are accessed directly on the concrete class or by loading
the saved model file, not through this interface.

Concrete implementations:
    lgbm.py  -> LGBMModel  (wraps lgb.train, saves booster)
    ridge.py -> RidgeModel (wraps sklearn Ridge, saves via joblib)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class BaseModel(ABC):

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame | None = None,
        y_val:   pd.Series    | None = None,
    ) -> None:
        """
        Fit the model on training data.
        Validation data is optional — used for early stopping (lgbm)
        or ignored (ridge).
        """

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return predictions as a 1-D numpy array aligned with X.
        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """
        Persist the fitted model to disk.
        File format is model-specific (lgbm: .txt, ridge: .joblib).
        """

    @abstractmethod
    def load(self, path: Path) -> None:
        """
        Load a previously saved model from disk.
        """