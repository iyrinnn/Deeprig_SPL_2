# DeepRig

This is the active DeepRig project. The dashboard trains image classifiers on
class-folder datasets, saves checkpoints, and serves predictions. It includes
ViT-B/16 with frozen-head training, linear probing, adapter training and full fine-tuning.

**Moving to another computer?** Follow [START-HERE.md](START-HERE.md) for the Docker launchers, native Python setup and a demo run. Rebuild the portable source archive with `python package_deeprig.py` in a Python environment with Pillow installed.

## Run with Docker

Install Docker Desktop (Windows/macOS) or Docker Engine and the Compose plugin
(Linux), then build and start both apps from the repository root:

```bash
docker compose up --build
```

Open the dashboard at `http://localhost:8000` and Experiment Lab at
`http://localhost:8765`. To start just one app, add its service name, for
example `docker compose up --build deeprig`. Stop with `Ctrl+C`; run
`docker compose down` to remove the containers. Named volumes preserve
experiment data, Lab data, and downloaded weights between runs. To erase that
saved data and caches, run `docker compose down -v`.

The default image targets CPU. GPU training needs a host-specific Docker runtime
and PyTorch build; see the [PyTorch install selector](https://pytorch.org/get-started/locally/).

[Run the dashboard and backend tests](deeprig/README.md)

[Read the file-by-file code guide](CODE_GUIDE.md)

## Create an experiment

From this checkout on Windows, start the dashboard with the isolated environment.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'data/torch'
.\.venv\Scripts\python.exe -m uvicorn deeprig.app.main:app --host 127.0.0.1 --port 8787
```

Open [the local dashboard](http://127.0.0.1:8787/) and choose **New run**.
The six steps are **Dataset → Patches → Backbone → Classifier → Training → Evaluation**.
New dashboard runs bypass the feature adapter and pass native-width features to the classifier.
Use **Analyze dataset** to preview the splits before submitting. Choose **Execute workflow**
to train, load the selected checkpoint and evaluate it on the test split. Each checkout
stores its own runs in `deeprig/data`. This version has no accounts or workspaces.

### Import an image dataset

Choose **New run → Dataset → Add a new dataset**. Upload a ZIP, choose a
folder, or enter a server path to a folder, CSV or JSON file. Folder and ZIP
uploads are copied into `deeprig/data/uploads` during inspection and remain
on disk even if you close the wizard. Server paths use files in place.
Previous sources and their settings are available from recent experiments.

Review the suggested image, label, optional group and split columns in the
sample table. Image IDs can omit extensions if they are unique. For a
standalone label table, set **Image directory** if the images are elsewhere.
Supported annotations are comma-separated CSV and JSON arrays of flat
records (also accepted under a `records` key). Select **Analyze dataset**
to verify class counts and split sizes. Images without labels require a
label table or class folders for supervised training.

For Warwick GlaS, use the original archive or folder. Select `Grade.csv`,
`name`, `grade (GlaS)` and `patient ID`. Keep automatic splits and the mask
filter enabled. The filter uses filename and directory patterns such as
`_anno` and `_mask`. Grouping keeps each patient in one partition, so counts
may differ from requested fractions. Supplied partitions with overlapping
groups are rejected. Disable K-fold validation for grouped datasets.

ViT-B/16 supports mean pooling, basic attention pooling, ABMIL, CLAM, CHOWDER and
ABMILX. Each ViT tile uses a 224-pixel square input. Choose the grid dimensions independently.
This workflow has a fixed sequence of selectable steps. TPFPM is not implemented.

## Global + local classification

In **New run → Patches**, choose **Global + local**. Start with a 2×2 grid,
ResNet18, a frozen backbone and a batch of four images. The shared encoder
sees the padded whole image first, then four local views in row-major order.
Each view preserves aspect ratio. The classifier concatenates the global
embedding with pooled local features. Linear and MLP heads use a local
mean. MIL mean, attention and ABMIL pool after a shared per-view projection.
CLAM, CHOWDER and ABMILX remain available outside fusion mode.

This design takes inspiration from [S²](https://arxiv.org/abs/2403.13043).
It fuses embeddings instead of aligning and combining dense feature maps.
For a controlled comparison, use the same source images, split seed and grid
across backbones. The dashboard proposes the checkpoint input size and uses
the checkpoint interpolation and normalization for tiled views.

An automatic local budget selects a single grid using the median aspect
ratio of up to 64 sampled training images. It minimizes the longest tile edge
within the budget. **Analyze dataset** shows the resolved grid. The budget
excludes the whole-image view. **Views per encoder pass** limits frozen
encoder and evaluation calls. The input batch still holds all views.

To reuse features, disable augmentation and choose **Frozen Backbone +
Trainable Head** or **Linear probing**. Enable **Reuse frozen features on
disk** in Training. The optional cache stores per-image training and
validation embeddings beside the run directories in `feature_cache/`.
It keys entries by encoder weights, preprocessing, runtime and transformed
pixels. Test images and predictions always use the saved model directly.
Cache files persist across runs and consume disk space.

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
