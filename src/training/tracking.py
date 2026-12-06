"""Thin experiment-tracking wrapper (MLflow). Becomes a no-op if disabled/not installed."""

from __future__ import annotations


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(_flatten(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


class Tracker:
    def __init__(self, tracking_cfg: dict | None, params: dict):
        self._mlflow = None
        cfg = tracking_cfg or {}
        if not cfg.get("enabled", False):
            return
        try:
            import mlflow
        except ImportError:
            print("[tracking] mlflow not installed -> tracking disabled (pip install mlflow)")
            return
        mlflow.set_experiment(cfg.get("experiment", "cub-multimodal"))
        mlflow.start_run(run_name=cfg.get("run_name"))
        mlflow.log_params({k: str(v)[:490] for k, v in _flatten(params).items()})
        self._mlflow = mlflow

    def log_metrics(self, metrics: dict, step: int) -> None:
        if self._mlflow:
            self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path) -> None:
        if self._mlflow:
            self._mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self._mlflow:
            self._mlflow.end_run()
