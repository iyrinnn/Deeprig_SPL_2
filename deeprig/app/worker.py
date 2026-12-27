import queue
import threading
import time
import traceback
from pathlib import Path

from . import db, tracking
from .models import ConfigError
from .pipeline import Cancelled, Config, PipelineError, run_pipeline

RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"
_q: "queue.Queue[str]" = queue.Queue()
_condition = threading.Condition()
_active = None
_paused = set()
_cancel = set()
_started = False


def submit(exp_id: str):
    _q.put(exp_id)


def control(exp_id, action):
    with _condition:
        row = db.get(exp_id)
        if row is None:
            raise KeyError(exp_id)
        status = row["status"]
        if row["stage"] == "finalizing":
            raise ValueError("The experiment is saving its final results.")
        allowed = {
            "pause": {"queued", "running"},
            "resume": {"paused"},
            "cancel": {"queued", "running", "paused"},
        }
        if status not in allowed[action]:
            raise ValueError(f"Cannot {action} a {status} experiment.")
        active = _active == exp_id
        if action == "pause":
            _paused.add(exp_id)
            db.update(exp_id, status="paused")
        elif action == "resume":
            _paused.discard(exp_id)
            db.update(exp_id, status="running" if active else "queued")
            if not active:
                submit(exp_id)
        else:
            _paused.discard(exp_id)
            if active:
                _cancel.add(exp_id)
                db.update(exp_id, status="cancelling")
            else:
                db.update(exp_id, status="cancelled", finished_at=time.time())
        _condition.notify_all()


def _run(exp_id: str):
    global _active
    with _condition:
        row = db.get(exp_id)
        if row is None or row["status"] != "queued":
            return
        _active = exp_id
        db.update(exp_id, status="running", started_at=time.time(), stage="validate")
    cfg = Config(**row["config"])
    mlrun = tracking.start_run(
        row["id"],
        {**row["config"], "model": row["model"], "dataset": row["dataset_name"]},
    )
    if mlrun.run_id:
        db.update(exp_id, mlflow_run_id=mlrun.run_id)
    state = {"log": [], "history": []}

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
            mlrun.log_metrics(
                {
                    "train_loss": rec["train_loss"],
                    "train_accuracy": rec["train_acc"],
                    "validation_loss": rec["val_loss"],
                    "validation_accuracy": rec["val_acc"],
                    "validation_macro_f1": rec["val_f1"],
                },
                step=rec["epoch"],
            )

    def should_stop():
        with _condition:
            _condition.wait_for(lambda: exp_id not in _paused)
            if exp_id in _cancel:
                raise Cancelled()

    try:
        result = run_pipeline(
            row["dataset_dir"], cfg, RUNS_DIR / exp_id, emit, should_stop
        )
        with _condition:
            should_stop()
            db.update(exp_id, stage="finalizing")
        mlrun.log_metrics(
            {
                f"test_{k}": result["test"][k]
                for k in ("accuracy", "precision", "recall", "f1")
            }
        )
        mlrun.set_tag("deeprig.status", "completed")
        mlrun.log_artifacts(RUNS_DIR / exp_id)
        db.update(
            exp_id,
            status="completed",
            stage="done",
            progress=1.0,
            result=result,
            **({"config": result["config"]} if cfg.local_budget else {}),
            finished_at=time.time(),
        )
        mlrun.end("FINISHED")
    except Cancelled:
        db.update(exp_id, status="cancelled", finished_at=time.time())
        mlrun.set_tag("deeprig.status", "cancelled")
        mlrun.end("KILLED")
    except (PipelineError, ConfigError) as e:
        db.update(exp_id, status="failed", error=str(e), finished_at=time.time())
        mlrun.set_tag("deeprig.status", "failed")
        mlrun.end("FAILED")
    except Exception as e:
        traceback.print_exc()
        db.update(
            exp_id,
            status="failed",
            error=f"Unexpected error: {e}",
            finished_at=time.time(),
        )
        mlrun.set_tag("deeprig.status", "failed")
        mlrun.end("FAILED")


def _loop():
    global _active
    while True:
        exp_id = _q.get()
        try:
            _run(exp_id)
        except Exception as exc:
            traceback.print_exc()
            db.update(exp_id, status="failed", error=str(exc), finished_at=time.time())
        finally:
            with _condition:
                if _active == exp_id:
                    _cancel.discard(exp_id)
                    _paused.discard(exp_id)
                    _active = None


def start():
    global _started
    if _started:
        return
    _started = True
    db.init()

    for r in db.list_all(limit=-1):
        if r["status"] in ("running", "queued", "paused", "cancelling"):
            db.update(
                r["id"],
                status="failed",
                error="Server restarted before this run finished.",
                finished_at=time.time(),
            )
    threading.Thread(target=_loop, daemon=True).start()
