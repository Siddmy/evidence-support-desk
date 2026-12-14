"""Experiment tracking.

Every run is appended to experiments/runs.jsonl (always, dependency-free). If MLflow is installed the
same parameters and metrics are also logged to a local file store under ./mlruns (git-ignored).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_LOG = ROOT / "experiments" / "runs.jsonl"


def mlflow_available() -> bool:
    if os.environ.get("SUPPORTDESK_DISABLE_MLFLOW") == "1":
        return False
    try:
        import mlflow  # noqa: F401
    except Exception:
        return False
    return True


def log_run(kind: str, params: dict, metrics: dict, run_log: Path | None = None) -> dict:
    """Append one run record to the JSONL log and mirror it to MLflow when available."""
    record = {
        "time_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kind": kind,
        "params": params,
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None},
        "mlflow": False,
    }
    if run_log is None and mlflow_available():
        # Recent MLflow releases require an explicit opt-in for the plain local file store.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        try:
            mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
            mlflow.set_experiment("evidence-support-desk")
            with mlflow.start_run(run_name=f"{kind}-{params.get('system', 'all')}"):
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in record["metrics"].items()})
            record["mlflow"] = True
        except Exception as exc:  # tracking must never break a tuning or evaluation run
            record["mlflow_error"] = str(exc)[:200]
    path = run_log or RUN_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record
