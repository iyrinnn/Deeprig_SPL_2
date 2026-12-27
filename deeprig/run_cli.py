import argparse
from dataclasses import fields
from pathlib import Path

from app.models import ConfigError, REGISTRY, get_weights
from app.pipeline import Config, PipelineError, run_pipeline

p = argparse.ArgumentParser()
p.add_argument(
    "--dataset", required=True, help="image dataset folder or local CSV image manifest"
)
p.add_argument("--model", required=True)
p.add_argument("--out", default="data/runs/cli")
for f in fields(Config):
    if f.name == "model":
        continue
    flag = "--" + f.name.replace("_", "-")
    if f.type is bool:
        p.add_argument(
            flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None
        )
    else:
        p.add_argument(flag, type=f.type, default=None)
a = p.parse_args()
if a.image_size is None and a.model in REGISTRY:
    a.image_size = get_weights(a.model).transforms().crop_size[0]

cfg = Config(
    model=a.model,
    **{
        f.name: getattr(a, f.name)
        for f in fields(Config)
        if f.name != "model" and getattr(a, f.name) is not None
    },
)


def emit(event, **d):
    if event == "stage":
        print(f"\n== {d['message']}")
    elif event == "log":
        print("  ", d["message"])


try:
    r = run_pipeline(a.dataset, cfg, a.out, emit)
except (PipelineError, ConfigError) as e:
    raise SystemExit(f"\nFailed: {e}")

print("Selected checkpoint", r["selection"])
t = r["test"]
print(
    f"\nTest accuracy {t['accuracy']:.3f} | precision {t['precision']:.3f} | "
    f"recall {t['recall']:.3f} | F1 {t['f1']:.3f} | {r['total_seconds']:.0f}s"
)
print("Confusion matrix (rows = true class):", r["classes"])
for row in t["confusion_matrix"]:
    print("  ", row)
print(f"Saved to {Path(a.out) / 'result.json'} and best.pt")
