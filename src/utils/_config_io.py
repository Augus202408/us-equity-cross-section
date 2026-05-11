"""
src/utils/_config_io.py
-----------------------
Private implementation module for YAML configuration I/O.

Responsibilities:
    - Locate the project root directory
    - Load raw YAML files
    - Deep-merge two config dicts
    - Expand two kinds of placeholders in string values:
        1. ${base.section.key}  -- cross-file reference resolved from base dict
        2. ${ENV_VAR_NAME}      -- environment variable resolved from os.environ

This module is internal to the config system.
External code should never import from here directly.
Import from src.utils.config_loader instead.

Inputs:  None (pure functions, stateless)
Outputs: dict (raw merged config data, unexpanded or expanded)
"""

import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------

def find_project_root() -> Path:
    """
    Walk up from this file's location until we find the directory that
    contains a 'configs/' folder. Makes imports work regardless of cwd.

    Raises RuntimeError if configs/ cannot be found within 6 levels up.
    """
    current = Path(__file__).resolve().parent
    for _ in range(6):
        if (current / "configs").is_dir():
            return current
        current = current.parent
    raise RuntimeError(
        "Could not locate configs/ directory. "
        "Make sure the project root contains a configs/ folder."
    )


# Resolved once at import time — stable for the lifetime of the process
PROJECT_ROOT = find_project_root()
CONFIGS_DIR  = PROJECT_ROOT / "configs"


# ---------------------------------------------------------------------------
# Placeholder resolution
# ---------------------------------------------------------------------------

def _resolve_cross_ref(value: str, base: dict) -> str:
    """
    Expand ${base.section.key} placeholders by walking the base config dict.

    Example:
        value = "${base.storage.daily_dir}"
        base  = {"storage": {"daily_dir": "data/interim/daily_base"}}
        ->  "data/interim/daily_base"

    Only expands placeholders whose first segment is "base".
    Leaves other patterns untouched (they are handled by _resolve_env_var).
    Logs a warning if the key path is not found in base.
    """
    def _walk(keys: list[str], node: Any) -> Any:
        if not keys:
            return node
        if not isinstance(node, dict) or keys[0] not in node:
            return None
        return _walk(keys[1:], node[keys[0]])

    def _replacer(m: re.Match) -> str:
        placeholder = m.group(0)   # e.g. "${base.storage.daily_dir}"
        ref         = m.group(1)   # e.g. "base.storage.daily_dir"
        parts       = ref.split(".")

        if parts[0] != "base":
            return placeholder     # not a cross-ref, leave for env-var pass

        result = _walk(parts[1:], base)
        if result is None:
            logger.warning("Cross-ref placeholder not resolved: %s", placeholder)
            return placeholder
        return str(result)

    return re.sub(r"\$\{([^}]+)\}", _replacer, value)


def _resolve_env_var(value: str) -> str:
    """
    Expand ${UPPER_CASE} placeholders from os.environ.
    Skips placeholders containing dots (those are cross-file refs).
    Logs a warning if the env var is not set.
    """
    def _replacer(m: re.Match) -> str:
        placeholder = m.group(0)
        key         = m.group(1)
        if "." in key:
            return placeholder   # cross-ref, already handled
        val = os.environ.get(key)
        if val is None:
            logger.warning("Env var not set, leaving placeholder: %s", placeholder)
            return placeholder
        return val

    return re.sub(r"\$\{([^}]+)\}", _replacer, value)


def expand(value: Any, base: dict) -> Any:
    """
    Recursively expand all placeholders in a value (str, dict, or list).

    Resolution order (applied per string):
        Pass 1: cross-file references  ${base.*}
        Pass 2: environment variables  ${UPPER_CASE}

    Non-string values (int, bool, list, dict) are traversed recursively;
    leaf scalars other than str are returned unchanged.
    """
    if isinstance(value, str):
        value = _resolve_cross_ref(value, base)
        value = _resolve_env_var(value)
        return value
    if isinstance(value, dict):
        return {k: expand(v, base) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, base) for v in value]
    return value


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def load_yaml_raw(name: str) -> dict:
    """
    Load a YAML file from configs/ by name (without .yaml extension).
    Returns the raw dict without any placeholder expansion.

    Raises FileNotFoundError if the file does not exist.
    """
    path = CONFIGS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------------------
# Dict merging
# ---------------------------------------------------------------------------

def merge(base: dict, override: dict) -> dict:
    """
    Deep-merge two dicts. Keys in override win over base.
    Nested dicts are merged recursively rather than replaced wholesale.

    Example:
        base     = {"a": {"x": 1, "y": 2}}
        override = {"a": {"y": 99, "z": 3}}
        ->         {"a": {"x": 1, "y": 99, "z": 3}}
    """
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = merge(result[key], val)
        else:
            result[key] = val
    return result


# ---------------------------------------------------------------------------
# Composite helper used by config_loader.py
# ---------------------------------------------------------------------------

def load_and_expand(name: str, base_raw: dict) -> dict:
    """
    Load a named YAML file and expand all placeholders against base_raw.

    Args:
        name:     Config file name without .yaml extension
        base_raw: Already-loaded (but unexpanded) base.yaml dict,
                  used to resolve ${base.*} cross-references

    Returns:
        Fully expanded dict ready for dataclass construction.
    """
    raw = load_yaml_raw(name)
    return expand(raw, base_raw)