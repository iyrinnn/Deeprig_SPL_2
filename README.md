# DeepRig

This is the active DeepRig project. The dashboard trains image classifiers on
class-folder datasets, saves checkpoints, and serves predictions. It includes
ViT-B/16 with adapter training and full fine-tuning.

[Run the dashboard and backend tests](deeprig/README.md)

[Read the file-by-file code guide](CODE_GUIDE.md)

## Create an experiment

Open the dashboard and choose **New run**. The connected workflow has five steps:
**Dataset → Model → Classifier → Training → Results**. Click a node to edit it,
then choose **Execute workflow** to open live progress and the final results.

The dataset dropdown reuses sources from the latest 500 experiments, including
CSV column and image-directory settings. **Add a new dataset** accepts a ZIP or
server folder/CSV path; submitting a run makes that source reusable. Files must
remain available on the server. These entries are experiment history, not an
independent dataset registry or a guarantee that a dataset is valid.

ViT-B/16 uses 224-pixel inputs and disables the existing four-patch MIL heads.
This is a fixed image-classification workflow with selectable nodes, not a
free-form graph executor. CLAM, CHOWDER, ABMILX and TPFPM are not implemented.

## Compare runs

In **Experiments**, choose a dataset, select at least two completed runs, and
click **Compare runs**. The full-screen view shows test metrics, configuration
differences, and validation curves. Select a run ID to open its full results.
For a controlled comparison, reuse the same test split.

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
