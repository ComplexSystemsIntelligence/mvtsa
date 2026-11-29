"""Persistence, versioning and experiment tracking.

* :func:`save_model` / :func:`load_model` -- a model directory with the
  pickled object (joblib), its configuration, a metadata file (package and
  library versions, creation time, data fingerprint, metrics, tags) and an
  integrity hash that is verified on loading;
* :class:`ModelRegistry` -- a local, file-based registry with versions and
  stages (``"staging"``, ``"production"``, ``"archived"``);
* :class:`ExperimentTracker` -- runs with parameters, metrics and artifacts,
  logged to local JSON files and mirrored to MLflow when it is installed.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import shutil
import uuid
from pathlib import Path

import numpy as np

__all__ = ["data_fingerprint", "save_model", "load_model", "ModelRegistry", "ExperimentTracker"]


def data_fingerprint(data) -> str:
    """SHA-256 fingerprint of an array or collection (shape and values)."""
    h = hashlib.sha256()
    items = data if isinstance(data, list | tuple) else [data]
    for x in items:
        a = np.ascontiguousarray(np.asarray(x, dtype=float))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _versions() -> dict:
    import scipy
    import sklearn

    from .. import __version__

    return {"mvtsa": __version__, "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "python": platform.python_version()}


def save_model(model, path, data=None, metrics: dict | None = None, tags: dict | None = None,
               overwrite: bool = False) -> Path:
    """Save a model directory (``model.joblib``, ``config.json``,
    ``metadata.json``)."""
    import joblib

    from .config import to_config

    p = Path(path)
    if p.exists():
        if not overwrite:
            raise FileExistsError(f"{p} exists (use overwrite=True)")
        shutil.rmtree(p)
    p.mkdir(parents=True)
    joblib.dump(model, p / "model.joblib")
    blob = (p / "model.joblib").read_bytes()
    try:
        cfg = to_config(model)
        (p / "config.json").write_text(json.dumps(cfg, indent=2))
    except Exception:  # noqa: BLE001 - objects without get_params are saved without a config
        cfg = None
    meta = {
        "id": uuid.uuid4().hex,
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "versions": _versions(),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "data_fingerprint": data_fingerprint(data) if data is not None else None,
        "metrics": {k: float(v) for k, v in (metrics or {}).items()},
        "tags": dict(tags or {}),
        "has_config": cfg is not None,
    }
    (p / "metadata.json").write_text(json.dumps(meta, indent=2))
    return p


def load_model(path, verify: bool = True):
    """Load a model saved by :func:`save_model`; with ``verify`` the file hash
    is checked and a warning is raised if the package version differs."""
    import warnings

    import joblib

    from .. import __version__

    p = Path(path)
    meta = json.loads((p / "metadata.json").read_text())
    if verify:
        digest = hashlib.sha256((p / "model.joblib").read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError("model file does not match its recorded hash")
        if meta["versions"].get("mvtsa") != __version__:
            warnings.warn(f"model saved with mvtsa {meta['versions'].get('mvtsa')}, loaded with {__version__}",
                          stacklevel=2)
    return joblib.load(p / "model.joblib")


class ModelRegistry:
    """File-based model registry.

    Layout: ``root/<name>/v<k>/`` (model directories) and ``root/index.json``.

    Examples
    --------
    >>> import tempfile
    >>> from mvtsa.segmentation import PELT
    >>> reg = ModelRegistry(tempfile.mkdtemp())
    >>> reg.register("line3", PELT("l2"), metrics={"f1": 0.9})
    1
    >>> reg.latest("line3")["version"]
    1
    """

    def __init__(self, root="mvtsa_registry"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = self.root / "index.json"
        if not self._index.exists():
            self._index.write_text("{}")

    def _read(self) -> dict:
        return json.loads(self._index.read_text())

    def _write(self, idx):
        self._index.write_text(json.dumps(idx, indent=2))

    def register(self, name: str, model, data=None, metrics=None, tags=None, stage: str = "staging") -> int:
        """Store a new version; returns its number."""
        idx = self._read()
        versions = idx.setdefault(name, [])
        v = 1 + max((e["version"] for e in versions), default=0)
        path = save_model(model, self.root / name / f"v{v}", data=data, metrics=metrics, tags=tags)
        meta = json.loads((path / "metadata.json").read_text())
        versions.append({"version": v, "path": str(path), "stage": stage, "created": meta["created"],
                         "metrics": meta["metrics"], "tags": meta["tags"]})
        self._write(idx)
        return v

    def list(self, name: str | None = None):
        """Registered versions as a pandas DataFrame."""
        import pandas as pd

        idx = self._read()
        rows = [{"name": n, **{k: v for k, v in e.items() if k != "metrics"}, **e["metrics"]}
                for n, vs in idx.items() if name in (None, n) for e in vs]
        return pd.DataFrame(rows)

    def latest(self, name: str, stage: str | None = None) -> dict:
        vs = [e for e in self._read()[name] if stage in (None, e["stage"])]
        if not vs:
            raise KeyError(f"no version of {name!r} in stage {stage!r}")
        return max(vs, key=lambda e: e["version"])

    def load(self, name: str, version: int | None = None, stage: str | None = None):
        e = self.latest(name, stage) if version is None else next(x for x in self._read()[name] if x["version"] == version)
        return load_model(e["path"])

    def promote(self, name: str, version: int, stage: str = "production"):
        """Move a version to a stage; a previous production version is archived."""
        idx = self._read()
        for e in idx[name]:
            if stage == "production" and e["stage"] == "production":
                e["stage"] = "archived"
            if e["version"] == version:
                e["stage"] = stage
        self._write(idx)


class ExperimentTracker:
    """Experiment tracking with a local backend and optional MLflow mirroring.

    Usage::

        tracker = ExperimentTracker("runs", experiment="segmentation")
        with tracker.start_run("pca-q") as run:
            run.log_params({"n_segments": 5})
            run.log_metrics({"covering": 0.93})
            run.log_figure(fig, "segmentation.png")

    Parameters
    ----------
    root : path
        Directory of the local runs (``root/<experiment>/<run_id>/``).
    experiment : str
    use_mlflow : bool or "auto"
        Mirror to MLflow if it can be imported.
    """

    def __init__(self, root="mvtsa_runs", experiment: str = "default", use_mlflow="auto"):
        self.root = Path(root) / experiment
        self.root.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self._mlflow = None
        if use_mlflow:
            try:
                import mlflow

                mlflow.set_experiment(experiment)
                self._mlflow = mlflow
            except Exception:  # noqa: BLE001 - MLflow is optional
                if use_mlflow is True:
                    raise

    def start_run(self, name: str | None = None) -> _Run:
        return _Run(self, name)

    def runs(self):
        """All local runs as a pandas DataFrame (parameters and metrics)."""
        import pandas as pd

        rows = []
        for f in sorted(self.root.glob("*/run.json")):
            r = json.loads(f.read_text())
            rows.append({"run_id": r["run_id"], "name": r["name"], "start": r["start"],
                         **{f"param.{k}": v for k, v in r["params"].items()},
                         **{f"metric.{k}": v for k, v in r["metrics"].items()}})
        return pd.DataFrame(rows)


class _Run:
    def __init__(self, tracker: ExperimentTracker, name):
        self.tracker = tracker
        self.run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.name = name or self.run_id
        self.dir = tracker.root / self.run_id
        self.record = {"run_id": self.run_id, "name": self.name, "params": {}, "metrics": {}, "artifacts": [],
                       "start": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.tracker._mlflow:
            self.tracker._mlflow.start_run(run_name=self.name)
        return self

    def __exit__(self, *exc):
        self.record["end"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self.record["status"] = "failed" if exc[0] else "finished"
        (self.dir / "run.json").write_text(json.dumps(self.record, indent=2, default=str))
        if self.tracker._mlflow:
            self.tracker._mlflow.end_run()
        return False

    def log_params(self, params: dict):
        self.record["params"].update({k: (v if isinstance(v, str | int | float | bool | type(None)) else repr(v))
                                      for k, v in params.items()})
        if self.tracker._mlflow:
            self.tracker._mlflow.log_params(self.record["params"])

    def log_metrics(self, metrics: dict, step: int | None = None):
        clean = {k: float(v) for k, v in metrics.items() if np.isscalar(v)}
        self.record["metrics"].update(clean)
        if self.tracker._mlflow:
            self.tracker._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path):
        src = Path(path)
        dst = self.dir / src.name
        shutil.copy(src, dst)
        self.record["artifacts"].append(dst.name)
        if self.tracker._mlflow:
            self.tracker._mlflow.log_artifact(str(dst))

    def log_figure(self, fig, filename: str):
        dst = self.dir / filename
        fig.savefig(dst, bbox_inches="tight")
        self.record["artifacts"].append(filename)
        if self.tracker._mlflow:
            self.tracker._mlflow.log_artifact(str(dst))

    def log_model(self, model, data=None, metrics=None):
        save_model(model, self.dir / "model", data=data, metrics=metrics or self.record["metrics"], overwrite=True)
        self.record["artifacts"].append("model/")
