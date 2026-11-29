"""Declarative configuration of analysis objects.

Every estimator of mvtsa (and any scikit-learn estimator) can be written to
a plain dictionary -- class path plus parameters, nested objects included --
and rebuilt from it. Configurations are stored as JSON (or YAML when PyYAML
is installed), versioned with the model and logged with every experiment,
which makes analyses reproducible and reviewable.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np

__all__ = ["to_config", "from_config", "save_config", "load_config"]


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return {"__ndarray__": v.tolist()}
    if isinstance(v, tuple):
        return {"__tuple__": [_jsonable(x) for x in v]}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if hasattr(v, "get_params") and not isinstance(v, type):
        return to_config(v)
    if v is None or isinstance(v, str | int | float | bool):
        return v
    if callable(v):
        mod, name = getattr(v, "__module__", None), getattr(v, "__qualname__", None)
        if mod and name and "<" not in name:
            return {"__callable__": f"{mod}:{name}"}
    raise TypeError(f"cannot serialize parameter of type {type(v).__name__}")


def to_config(obj) -> dict:
    """Dictionary ``{"class": "module.Class", "params": {...}}`` of an estimator.

    Examples
    --------
    >>> from mvtsa.segmentation import PCASegmenter
    >>> to_config(PCASegmenter(n_segments=4))["class"]
    'mvtsa.segmentation.latent.PCASegmenter'
    """
    cls = type(obj)
    params = obj.get_params(deep=False) if hasattr(obj, "get_params") else dict(vars(obj))
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "params": {k: _jsonable(v) for k, v in params.items()}}


def _decode(v):
    if isinstance(v, dict):
        if "class" in v and "params" in v and len(v) == 2:
            return from_config(v)
        if "__ndarray__" in v:
            return np.asarray(v["__ndarray__"])
        if "__tuple__" in v:
            return tuple(_decode(x) for x in v["__tuple__"])
        if "__callable__" in v:
            mod, name = v["__callable__"].split(":")
            obj = importlib.import_module(mod)
            for part in name.split("."):
                obj = getattr(obj, part)
            return obj
        return {k: _decode(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_decode(x) for x in v]
    return v


def from_config(cfg: dict):
    """Rebuild an estimator from :func:`to_config` output."""
    path = cfg["class"]
    mod, _, name = path.rpartition(".")
    cls = getattr(importlib.import_module(mod), name)
    return cls(**{k: _decode(v) for k, v in cfg.get("params", {}).items()})


def save_config(obj_or_cfg, path) -> Path:
    """Write a configuration (or the configuration of an object) to JSON or YAML."""
    cfg = obj_or_cfg if isinstance(obj_or_cfg, dict) else to_config(obj_or_cfg)
    p = Path(path)
    if p.suffix in (".yml", ".yaml"):
        import yaml  # optional dependency

        p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    else:
        p.write_text(json.dumps(cfg, indent=2))
    return p


def load_config(path) -> dict:
    """Read a JSON or YAML configuration file."""
    p = Path(path)
    if p.suffix in (".yml", ".yaml"):
        import yaml

        return yaml.safe_load(p.read_text())
    return json.loads(p.read_text())
