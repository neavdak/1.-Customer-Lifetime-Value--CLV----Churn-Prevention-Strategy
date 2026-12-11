"""Reusable live telemetry tracker and Keras epoch callback for real-time dashboarding."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import threading
import time

from src.config import TrainingConfig, get_dataset_dirs

STAGE_LABELS = [
    ("prep", "1. Data Prep & Sequences"),
    ("train", "2. 3-Way Train & Ablation"),
    ("clv", "3. 12-Month CLV"),
    ("shap", "4. Dual-Input SHAP"),
    ("matrix", "5. 2x2 Matrix & Playbook"),
]

IMAGE_ORDER = [
    "model_comparison.png",
    "shap_summary.png",
    "shap_temporal_heatmap.png",
    "prioritization_matrix.png",
    "roi_sensitivity_curve.png",
]


class LiveTracker:
    """Thread-safe atomic JSON state writer for real-time localhost dashboard polling."""

    def __init__(self, state_path: Path, dataset: str) -> None:
        self.state_path = state_path
        self.dataset = dataset
        self.started_monotonic = time.perf_counter()
        self._lock = threading.Lock()
        self._logs: deque[str] = deque(maxlen=120)
        self.state: dict = {
            "status": "running",
            "dataset": dataset,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_seconds": 0.0,
            "current_stage": None,
            "stages": {
                key: {"label": label, "status": "pending", "seconds": None, "summary": ""}
                for key, label in STAGE_LABELS
            },
            "epochs": [],
            "logs": [],
            "images": [],
            "metrics": {},
            "error": None,
        }
        self.flush()

    def _refresh_artifacts_locked(self) -> None:
        dirs = get_dataset_dirs(self.dataset)
        out_dir = dirs["outputs"]
        proc_dir = dirs["processed"]
        if out_dir.exists():
            existing = {p.name for p in out_dir.glob("*.png")}
            ordered = [name for name in IMAGE_ORDER if name in existing]
            extras = sorted(existing - set(ordered))
            self.state["images"] = ordered + extras

            ablation_path = out_dir / "model_ablation.json"
            if ablation_path.exists():
                try:
                    self.state["metrics"]["ablation"] = json.loads(
                        ablation_path.read_text(encoding="utf-8")
                    )
                except Exception:
                    pass

            clv_path = out_dir / "clv_predictions.parquet"
            if clv_path.exists() and "clv_summary" not in self.state["metrics"]:
                try:
                    import pandas as pd

                    clv_df = pd.read_parquet(clv_path)
                    self.state["metrics"]["clv_summary"] = {
                        "customers": int(len(clv_df)),
                        "mean_clv_12m": float(clv_df["predicted_clv_12m"].mean()),
                        "median_clv_12m": float(clv_df["predicted_clv_12m"].median()),
                    }
                except Exception:
                    pass

            triggers_path = out_dir / "top_churn_triggers.csv"
            if triggers_path.exists():
                try:
                    import pandas as pd

                    tdf = pd.read_csv(triggers_path).head(10)
                    self.state["metrics"]["top_triggers"] = tdf.to_dict(orient="records")
                except Exception:
                    pass

            roi_path = out_dir / "roi_sensitivity.csv"
            if roi_path.exists():
                try:
                    import pandas as pd

                    rdf = pd.read_csv(roi_path)
                    self.state["metrics"]["roi_curve"] = rdf.to_dict(orient="records")
                except Exception:
                    pass

            exec_path = out_dir / "executive_summary.json"
            if exec_path.exists():
                try:
                    self.state["metrics"]["executive_summary"] = json.loads(
                        exec_path.read_text(encoding="utf-8")
                    )
                except Exception:
                    pass

        meta_path = proc_dir / "test_meta.parquet"
        if meta_path.exists() and "test_accounts" not in self.state["metrics"]:
            try:
                import pandas as pd

                self.state["metrics"]["test_accounts"] = int(len(pd.read_parquet(meta_path)))
            except Exception:
                pass

    def flush(self, refresh_artifacts: bool = False) -> None:
        with self._lock:
            self.state["elapsed_seconds"] = round(time.perf_counter() - self.started_monotonic, 2)
            self.state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.state["logs"] = list(self._logs)
            if refresh_artifacts:
                self._refresh_artifacts_locked()
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.state_path)

    def add_log_line(self, line: str) -> None:
        cleaned = line.rstrip()
        if not cleaned:
            return
        with self._lock:
            self._logs.append(cleaned)
        self.flush(refresh_artifacts=False)

    def start_stage(self, key: str) -> None:
        with self._lock:
            self.state["current_stage"] = key
            self.state["stages"][key]["status"] = "running"
        self.flush(refresh_artifacts=True)

    def finish_stage(self, key: str, seconds: float, summary: str = "") -> None:
        with self._lock:
            self.state["stages"][key]["status"] = "done"
            self.state["stages"][key]["seconds"] = round(seconds, 2)
            if summary:
                self.state["stages"][key]["summary"] = summary
        self.flush(refresh_artifacts=True)

    def fail_stage(self, key: str | None, error_text: str) -> None:
        with self._lock:
            self.state["status"] = "error"
            self.state["error"] = error_text
            if key and key in self.state["stages"]:
                self.state["stages"][key]["status"] = "error"
        self.flush(refresh_artifacts=True)

    def record_epoch(self, model_name: str, epoch: int, total_epochs: int, logs: dict) -> None:
        entry = {
            "model": model_name,
            "epoch": int(epoch),
            "total_epochs": int(total_epochs),
            "loss": float(logs.get("loss", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "roc_auc": float(logs.get("roc_auc", 0.0)),
            "val_roc_auc": float(logs.get("val_roc_auc", 0.0)),
            "pr_auc": float(logs.get("pr_auc", 0.0)),
            "val_pr_auc": float(logs.get("val_pr_auc", 0.0)),
        }
        with self._lock:
            self.state["epochs"].append(entry)
        self.flush(refresh_artifacts=False)

    def mark_done(self) -> None:
        with self._lock:
            self.state["status"] = "done"
            self.state["current_stage"] = None
        self.flush(refresh_artifacts=True)


class TeeStream(io.TextIOBase):
    """Echoes output to original stream while forwarding cleaned lines to LiveTracker."""

    def __init__(self, orig_stream, tracker: LiveTracker) -> None:
        self.orig = orig_stream
        self.tracker = tracker
        self._buf = ""

    def write(self, s: str) -> int:
        res = self.orig.write(s)
        self.orig.flush()
        self._buf += s
        while "\n" in self._buf:
            raw_line, self._buf = self._buf.split("\n", 1)
            segment = raw_line.split("\r")[-1].replace("\x08", "")
            self.tracker.add_log_line(segment)
        return res

    def flush(self) -> None:
        self.orig.flush()


def run_train_with_live_epochs(
    tracker: LiveTracker, dataset: str, train_cfg: TrainingConfig, exp_name: str
) -> None:
    """Wrap keras.Model.fit temporarily so every epoch streams to LiveTracker."""
    from tensorflow import keras
    from src.model_tf import train_churn_model

    class _LiveEpochCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            tracker.record_epoch(
                self.model.name,
                epoch + 1,
                self.params.get("epochs", train_cfg.epochs),
                logs or {},
            )

    orig_fit = keras.Model.fit

    def _wrapped_fit(self, *args, **kwargs):
        cbs = list(kwargs.get("callbacks") or [])
        cbs.append(_LiveEpochCallback())
        kwargs["callbacks"] = cbs
        return orig_fit(self, *args, **kwargs)

    keras.Model.fit = _wrapped_fit
    try:
        train_churn_model(dataset, cfg=train_cfg, experiment_name=exp_name)
    finally:
        keras.Model.fit = orig_fit
