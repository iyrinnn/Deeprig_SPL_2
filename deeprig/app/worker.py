"""One background thread that runs experiments one at a time (a single-GPU queue).
For several workers / machines, replace this with Celery + Redis; the pipeline
function stays exactly the same."""
import queue
import threading
import time
import traceback

from . import db
from .pipeline import Config, run_pipeline, PipelineError, Cancelled
from .models import ConfigError
from . import tracking
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"
_q: "queue.Queue[str]" = queue.Queue()
_cancel: set = set()
_started = False


def submit(exp_id: str):
    _q.put(exp_id)


def cancel(exp_id: str):
    _cancel.add(exp_id)
    row = db.get(exp_id)
    if row and row["status"] == "queued":
        db.update(exp_id, status="cancelled", finished_at=time.time())


def _run(exp_id: str):
    row = db.get(exp_id)
    if row is None or row["status"] == "cancelled":
        return
    cfg = Config(**row["config"])
    mlrun = tracking.start_run(row["id"], {**row["config"], "model": row["model"], "dataset": row["dataset_name"]})
    if mlrun.run_id:
        db.update(exp_id, mlflow_run_id=mlrun.run_id)
    state = {"log": [], "history": []}
    db.update(exp_id, status="running", started_at=time.time(), stage="validate")

    def emit(event, **d):
        if event == "stage":
            state["log"].append(d["message"])
            db.update(exp_id, stage=d["name"], log=state["log"][-200:])
        elif event == "log":
            state["log"].append(d["message"])
            db.update(exp_id, log=state["log"][-200:])
        elif event == "progress":
            db.update(exp_id, progress=d["value"])
        elif event == "epoch":
            state["history"].append(d["record"])
            db.update(exp_id, history=state["history"])
            rec = d["record"]
            mlrun.log_metrics({"train_loss": rec["train_loss"], "train_accuracy": rec["train_acc"],
                               "validation_loss": rec["val_loss"], "validation_accuracy": rec["val_acc"]},
                              step=rec["epoch"])

    def should_stop():
        if exp_id in _cancel:
            raise Cancelled()

    try:
        result = run_pipeline(row["dataset_dir"], cfg, RUNS_DIR / exp_id, emit, should_stop)
        mlrun.log_metrics({f"test_{k}": result["test"][k] for k in ("accuracy", "precision", "recall", "f1")})
        mlrun.set_tag("deeprig.status", "completed")
        mlrun.log_artifacts(RUNS_DIR / exp_id)
        db.update(exp_id, status="completed", stage="done", progress=1.0,
                  result=result, finished_at=time.time())
        mlrun.end("FINISHED")
    except Cancelled:
        db.update(exp_id, status="cancelled", finished_at=time.time())
        mlrun.set_tag("deeprig.status", "cancelled")
        mlrun.end("KILLED")
    except (PipelineError, ConfigError) as e:
        db.update(exp_id, status="failed", error=str(e), finished_at=time.time())
        mlrun.set_tag("deeprig.status", "failed")
        mlrun.end("FAILED")
    except Exception as e:  # a bug, not a user error: keep the traceback
        traceback.print_exc()
        db.update(exp_id, status="failed", error=f"Unexpected error: {e}", finished_at=time.time())
        mlrun.set_tag("deeprig.status", "failed")
        mlrun.end("FAILED")


def _loop():
    while True:
        _run(_q.get())


def start():
    global _started
    if _started:
        return
    _started = True
    db.init()
    # Anything left "running"/"queued" from a previous crash can't resume.
    for r in db.list_all():
        if r["status"] in ("running", "queued"):
            db.update(r["id"], status="failed", error="Server restarted before this run finished.",
                      finished_at=time.time())
    threading.Thread(target=_loop, daemon=True).start()
