import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "deeprig.db"
JSON_FIELDS = {"config", "history", "result", "log"}
TERMINAL = {"completed", "failed", "cancelled"}

COLUMNS = [
    "id",
    "created_at",
    "started_at",
    "finished_at",
    "status",
    "stage",
    "progress",
    "model",
    "dataset_name",
    "dataset_dir",
    "config",
    "history",
    "result",
    "log",
    "error",
    "review_decision",
    "review_comment",
    "reviewed_by",
    "reviewed_at",
    "mlflow_run_id",
]


@contextmanager
def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # The sqlite transaction context commits or rolls back but leaves the file open.
    with closing(sqlite3.connect(DB_PATH, timeout=30)) as c, c:
        c.row_factory = sqlite3.Row
        yield c


def init():
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY, created_at REAL, started_at REAL, finished_at REAL,
            status TEXT, stage TEXT, progress REAL, model TEXT, dataset_name TEXT,
            dataset_dir TEXT, config TEXT, history TEXT, result TEXT, log TEXT, error TEXT,
            review_decision TEXT, review_comment TEXT, reviewed_by TEXT, reviewed_at REAL, mlflow_run_id TEXT)""")
        existing = {row[1] for row in c.execute("PRAGMA table_info(experiments)")}
        for name, kind in (
            ("review_decision", "TEXT"),
            ("review_comment", "TEXT"),
            ("reviewed_by", "TEXT"),
            ("reviewed_at", "REAL"),
            ("mlflow_run_id", "TEXT"),
        ):
            if name not in existing:
                c.execute(f"ALTER TABLE experiments ADD COLUMN {name} {kind}")
        # Older runs reused the extraction folder's name instead of the ZIP name.
        c.execute("""
            UPDATE experiments AS reused
            SET dataset_name = original.dataset_name
            FROM experiments AS original
            WHERE reused.dataset_name = 'data'
              AND reused.dataset_dir = original.dataset_dir
              AND original.dataset_name LIKE '%.zip'
              AND original.dataset_dir LIKE '%/uploads/' || original.id || '/data'
        """)


def _enc(k, v):
    return json.dumps(v) if k in JSON_FIELDS else v


def _dec(row):
    if row is None:
        return None
    d = dict(row)
    for k in JSON_FIELDS:
        d[k] = json.loads(d[k]) if d.get(k) else None
    return d


def create(**fields):
    fields.setdefault("created_at", time.time())
    fields.setdefault("status", "queued")
    fields.setdefault("progress", 0.0)
    fields.setdefault("history", [])
    fields.setdefault("log", [])
    keys = list(fields)
    with _conn() as c:
        c.execute(
            f"INSERT INTO experiments ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})",
            [_enc(k, fields[k]) for k in keys],
        )


def update(exp_id, **fields):
    sets = ", ".join(f"{k}=?" for k in fields)
    with _conn() as c:
        c.execute(
            f"UPDATE experiments SET {sets} WHERE id=?",
            [_enc(k, v) for k, v in fields.items()] + [exp_id],
        )


def get(exp_id):
    with _conn() as c:
        return _dec(
            c.execute("SELECT * FROM experiments WHERE id=?", (exp_id,)).fetchone()
        )


def list_all(limit=100):

    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = _dec(r)
        res = d.pop("result") or {}
        history = d.pop("history", None) or []
        log = d.pop("log", None) or []
        d["device"] = res.get("device") or next(
            (
                line.removeprefix("Device: ").strip()
                for line in reversed(log)
                if line.startswith("Device: ")
            ),
            None,
        )
        d["test"] = (
            {
                k: res.get("test", {}).get(k)
                for k in ("accuracy", "precision", "recall", "f1")
            }
            if res
            else None
        )
        d["total_seconds"] = res.get("total_seconds")
        d["weights"] = res.get("weights")
        d["actual_training_mode"] = res.get("actual_training_mode")
        d["trainable_parameters"] = res.get("trainable_parameters")
        d["epoch_seconds"] = (
            sum(epoch["seconds"] for epoch in history) if history else None
        )
        out.append(d)
    return out
