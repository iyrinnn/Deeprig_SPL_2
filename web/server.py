from collections import deque
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cifar10_experiment import EPOCHS, MODELS, SPLIT


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
ACTIVE = {"queued", "running", "cancelling"}


class RunRequest(BaseModel):
    models: tuple[str, str]


def saved_benchmark():
    path = ROOT / "cifar10_adapter_results.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


class ExperimentRuns:
    def __init__(self):
        self.lock = Lock()
        self.latest = None
        self.process = None
        self.thread = None

    def snapshot(self, run_id=None):
        with self.lock:
            if run_id and (not self.latest or self.latest["id"] != run_id):
                raise HTTPException(404, "This run is no longer available.")
            return deepcopy(self.latest)

    def start(self, models):
        if len(set(models)) != 2 or any(model not in MODELS for model in models):
            raise HTTPException(422, "Choose two different DeepRig models.")
        with self.lock:
            if self.latest and self.latest["status"] in ACTIVE:
                raise HTTPException(409, "An experiment is already running.")
            self.latest = {
                "id": uuid4().hex,
                "models": models,
                "status": "queued",
                "steps": {model: {"phase": "waiting"} for model in models},
                "report": None,
                "error": None,
            }
            self.thread = Thread(target=self.run_benchmark, args=(models,), daemon=True)
            self.thread.start()
            return deepcopy(self.latest)

    def cancel(self, run_id):
        with self.lock:
            if not self.latest or self.latest["id"] != run_id:
                raise HTTPException(404, "This run is no longer available.")
            if self.latest["status"] in {"queued", "running"}:
                self.latest["status"] = "cancelling"
                if self.process and self.process.poll() is None:
                    self.process.terminate()
            return deepcopy(self.latest)

    def close(self):
        current = self.snapshot()
        if current and current["status"] in ACTIVE:
            self.cancel(current["id"])
            self.thread.join(timeout=5)

    def run_benchmark(self, models):
        recent_log = deque(maxlen=12)
        report = None
        error = None
        child = None
        try:
            with TemporaryDirectory(prefix="deeprig-run-") as directory:
                output = Path(directory) / "results.json"
                command = [
                    sys.executable,
                    "-u",
                    str(ROOT / "compare_cifar10_adapters.py"),
                    "--models",
                    *models,
                    "--progress-json",
                    "--output",
                    str(output),
                ]
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                checkpoint_cache = ROOT / "data" / "torch-cache" / "verified"
                if (checkpoint_cache / "hub" / "checkpoints").is_dir():
                    env.setdefault("TORCH_HOME", str(checkpoint_cache))
                with self.lock:
                    if self.latest["status"] == "cancelling":
                        return
                    child = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    self.process = child
                    self.latest["status"] = "running"
                current_model = None
                with child.stdout:
                    for line in child.stdout:
                        if line.startswith("PROGRESS "):
                            step = json.loads(line.removeprefix("PROGRESS "))
                            current_model = step.pop("model_id", current_model)
                            with self.lock:
                                self.latest["steps"][current_model] = step
                        else:
                            recent_log.append(line.rstrip())
                if child.wait() == 0:
                    report = json.loads(output.read_text(encoding="utf-8"))
                else:
                    error = (
                        "\n".join(recent_log).strip()
                        or "The benchmark process exited early."
                    )
        except (OSError, ValueError) as exc:
            error = str(exc)
        finally:
            if child and child.poll() is None:
                child.terminate()
                child.wait()
            with self.lock:
                self.process = None
                if self.latest["status"] == "cancelling":
                    self.latest.update(status="cancelled")
                elif report:
                    self.latest.update(status="completed", report=report)
                else:
                    self.latest.update(status="failed", error=error)


runs = ExperimentRuns()


@asynccontextmanager
async def lifespan(_app):
    yield
    runs.close()


app = FastAPI(title="DeepRig", lifespan=lifespan)


@app.get("/api/config")
def config():
    return {
        "models": [{"id": key, "name": name} for key, name in MODELS.items()],
        "split": SPLIT,
        "epochs": EPOCHS,
        "baseline": saved_benchmark(),
        "run": runs.snapshot(),
    }


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest):
    return runs.start(request.models)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return runs.snapshot(run_id)


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    return runs.cancel(run_id)


@app.get("/", include_in_schema=False)
def index():
    if not (DIST / "index.html").is_file():
        raise HTTPException(503, "Build the React page with npm run build in web/.")
    return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})


app.mount(
    "/assets", StaticFiles(directory=DIST / "assets", check_dir=False), name="assets"
)
