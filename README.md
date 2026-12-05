# DeepRig

This is the active DeepRig project. The dashboard trains image classifiers on
class-folder datasets, saves checkpoints, and serves predictions. It includes
ViT-B/16 with adapter training and full fine-tuning.

[Run the dashboard and backend tests](deeprig/README.md)

[Read the file-by-file code guide](CODE_GUIDE.md)

## Project layout

- `deeprig/app/` — dashboard API, training pipeline, model catalog, database,
  worker, tracking, and dashboard page.
- `deeprig/tests/` — ViT training, checkpoint, prediction, and compatibility checks.
- `deeprig/run_cli.py` — runs the same dashboard pipeline from the terminal.
- `deeprig/make_demo_dataset.py` — generates a small dataset for trying the dashboard.
- `web/` — the React/FastAPI CIFAR-10 Experiment Lab.
- `compare_cifar10_adapters.py` and `cifar10_experiment.py` — the Lab runner and settings.
- `deeprig_image_adapter.py`, `deeprig_backbone_adapter.py`, and
  `input_adapter_simulation/` — adapters and registry used by the Lab. Backend tests
  also compare ViT preprocessing against this implementation.
- `Documents/` — project documents.
- `data/` — local datasets, weight caches, and verification artifacts; excluded from Git.

The older standalone comparison, preprocessing demo, and Step 3 export scripts
have been removed. The dashboard and Lab retain their complete dependency chains.

[Run the Experiment Lab](web/README.md) · [Saved CIFAR-10 results](cifar10_adapter_results.json)
