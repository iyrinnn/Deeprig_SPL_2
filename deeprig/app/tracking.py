import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACKING_URI = (ROOT / "data" / "mlruns").as_uri()


class NullRun:
    enabled = False
    run_id = None

    def log_params(self, values):
        pass

    def log_metrics(self, values, step=None):
        pass

    def log_artifacts(self, path):
        pass

    def set_tag(self, key, value):
        pass

    def end(self, status="FINISHED"):
        pass


class MLflowRun:
    enabled = True

    def __init__(self, mlflow, run):
        self.mlflow, self.run = mlflow, run
        self.run_id = run.info.run_id

    def log_params(self, values):
        try:
            self.mlflow.log_params(
                {k: str(v) for k, v in values.items() if v is not None}
            )
        except Exception:
            pass

    def log_metrics(self, values, step=None):
        clean = {k: float(v) for k, v in values.items() if isinstance(v, (int, float))}
        if clean:
            try:
                self.mlflow.log_metrics(clean, step=step)
            except Exception:
                pass

    def log_artifacts(self, path):
        try:
            self.mlflow.log_artifacts(str(path))
        except Exception:
            pass

    def set_tag(self, key, value):
        try:
            self.mlflow.set_tag(key, value)
        except Exception:
            pass

    def end(self, status="FINISHED"):
        try:
            self.mlflow.end_run(status=status)
        except Exception:
            pass


def start_run(run_name, params):
    try:
        import mlflow

        uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "DeepRig"))
        run = mlflow.start_run(run_name=run_name)
        handle = MLflowRun(mlflow, run)
        handle.log_params(params)
        return handle
    except Exception:
        return NullRun()


def status():
    uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    try:
        import mlflow

        return {
            "installed": True,
            "tracking_uri": uri,
            "experiment": os.getenv("MLFLOW_EXPERIMENT_NAME", "DeepRig"),
            "active": True,
        }
    except Exception:
        return {
            "installed": False,
            "tracking_uri": uri,
            "experiment": os.getenv("MLFLOW_EXPERIMENT_NAME", "DeepRig"),
            "active": False,
        }
