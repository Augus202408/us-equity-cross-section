"""
src/features/registry.py
------------------------
Central registry that maps feature names (from features.yaml) to their
corresponding BaseFeature subclasses, and instantiates them with the
correct parameters from the yaml config.

Design:
    - Feature classes register themselves via the @register decorator.
    - The registry is a simple dict: {feature_name: FeatureClass}.
    - build_active_features() reads features.yaml config and returns a list
      of fully instantiated BaseFeature objects, one per active feature.
    - The pipeline only interacts with this list — it never imports feature
      classes directly.

Registration:
    In each feature file (e.g. groups/momentum.py), decorate the class:

        from src.features.registry import register

        @register
        class MomRet(BaseFeature):
            name = "mom_ret"
            ...

    The decorator uses the class's name attribute as the registry key.
    Importing the module is enough to trigger registration — the pipeline
    imports all group modules at startup to populate the registry.

Inputs:
    - features.yaml config dict (via load_feature_config or raw dict)

Outputs:
    - list[BaseFeature]: instantiated, ready-to-call feature objects
"""

from __future__ import annotations

import logging
from typing import Type

from src.features.base import BaseFeature

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global registry — populated by @register at import time
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, Type[BaseFeature]] = {}


def register(cls: Type[BaseFeature]) -> Type[BaseFeature]:
    """
    Class decorator that registers a BaseFeature subclass in the global registry.

    Usage:
        @register
        class MomRet(BaseFeature):
            name = "mom_ret"
            ...

    Raises:
        ValueError if a feature with the same name is already registered
        (prevents silent overwrites from duplicate names).
    """
    if not cls.name:
        raise ValueError(
            f"Feature class {cls.__name__} must define a non-empty 'name' attribute."
        )
    if cls.name in _REGISTRY:
        raise ValueError(
            f"Feature name '{cls.name}' is already registered by "
            f"{_REGISTRY[cls.name].__name__}. Each feature must have a unique name."
        )
    _REGISTRY[cls.name] = cls
    logger.debug("Registered feature: '%s' -> %s", cls.name, cls.__name__)
    return cls


def get_registered() -> dict[str, Type[BaseFeature]]:
    """Return a copy of the current registry (name -> class)."""
    return dict(_REGISTRY)


# ---------------------------------------------------------------------------
# Factory: instantiate features from yaml config
# ---------------------------------------------------------------------------

def build_active_features(feature_groups_cfg: dict) -> list[BaseFeature]:
    """
    Read the feature_groups section of features.yaml and return a list of
    fully instantiated, active BaseFeature objects.

    Instantiation rules per feature entry:
        - If active: false at the group level  -> skip entire group
        - If active: false at the feature level -> skip that feature
        - Remaining params (windows, spans, window, etc.) are passed as
          keyword arguments to the feature class __init__

    Args:
        feature_groups_cfg: The dict under features.yaml -> feature_groups:

    Returns:
        List of instantiated BaseFeature objects for all active features.

    Raises:
        KeyError if an active feature name is not found in the registry.
            This means either the class is not decorated with @register,
            or the corresponding group module was not imported.
    """
    _import_all_groups()   # ensure all group modules are loaded

    active_features: list[BaseFeature] = []

    for group_name, group_cfg in feature_groups_cfg.items():

        # Skip inactive groups
        if not group_cfg.get("active", True):
            logger.debug("Feature group '%s' is inactive — skipping", group_name)
            continue

        features_cfg = group_cfg.get("features", {})

        for feature_name, feature_cfg in features_cfg.items():

            # Skip inactive features
            if not feature_cfg.get("active", True):
                logger.debug(
                    "Feature '%s.%s' is inactive — skipping",
                    group_name, feature_name
                )
                continue

            # Look up the class in the registry
            if feature_name not in _REGISTRY:
                raise KeyError(
                    f"Feature '{feature_name}' (group '{group_name}') is active "
                    f"in features.yaml but not found in the registry. "
                    f"Make sure the class is decorated with @register and its "
                    f"module is imported. Registered features: {list(_REGISTRY)}"
                )

            cls = _REGISTRY[feature_name]

            # Build init kwargs: everything except 'active'
            init_kwargs = {
                k: v for k, v in feature_cfg.items()
                if k != "active"
            }

            try:
                instance = cls(**init_kwargs)
            except TypeError as exc:
                raise TypeError(
                    f"Failed to instantiate feature '{feature_name}' with "
                    f"params {init_kwargs}: {exc}"
                ) from exc

            active_features.append(instance)
            logger.debug(
                "Instantiated feature '%s' with params %s (lookback=%d)",
                feature_name, init_kwargs, instance.lookback
            )

    logger.info(
        "Registry: %d active features across %d groups",
        len(active_features),
        len({f.group for f in active_features}),
    )
    return active_features


# ---------------------------------------------------------------------------
# Dependency resolution helpers
# ---------------------------------------------------------------------------

def resolve_required_cols(features: list[BaseFeature]) -> list[str]:
    """
    Collect and deduplicate all raw columns needed by the given features.
    The pipeline uses this to load only the necessary columns from disk.

    Args:
        features: List of instantiated BaseFeature objects

    Returns:
        Sorted list of unique column names.
    """
    cols: set[str] = set()
    for f in features:
        cols.update(f.required_cols)
    return sorted(cols)


def resolve_max_lookback(features: list[BaseFeature]) -> int:
    """
    Return the maximum lookback (in trading days) across all features.
    The pipeline must load at least this many days of history before
    the first label date to ensure all features have sufficient warmup.

    Args:
        features: List of instantiated BaseFeature objects

    Returns:
        Maximum lookback as an integer.
    """
    if not features:
        return 0
    return max(f.lookback for f in features)


# ---------------------------------------------------------------------------
# Auto-import all group modules to populate the registry
# ---------------------------------------------------------------------------

def _import_all_groups() -> None:
    """
    Import all feature group modules so their @register decorators fire.
    Called once at the start of build_active_features().

    Add new group modules here as they are created.
    """
    import importlib

    _GROUP_MODULES = [
        "src.features.groups.momentum",
        "src.features.groups.liquidity",
        "src.features.groups.volatility",
        "src.features.groups.correlation",
        "src.features.groups.event",
        "src.features.groups.calendar",
        "src.features.groups.regime",
        "src.features.groups.cross_section",
    ]

    for module_path in _GROUP_MODULES:
        try:
            importlib.import_module(module_path)
        except ModuleNotFoundError:
            logger.debug("Group module not yet created, skipping: %s", module_path)