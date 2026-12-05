# Cross-checking the build

Passing these checks establishes specific behavior, not perfection or general model accuracy.

## Automated checks

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m pytest deeprig/tests/test_vit.py -q
$env:TORCH_HOME = Join-Path (Get-Location) 'data/torch'
$env:DEEPRIG_TEST_PRETRAINED = '1'
.\.venv\Scripts\python.exe -m pytest deeprig/tests/test_vit_integration.py -q
```

The first command checks preprocessing against the Lab, old CNN checkpoint
compatibility, and invalid ViT settings. The second trains actual pretrained ViT
models on synthetic data, verifies frozen versus updated encoder weights, reloads
checkpoints strictly, and compares HTTP predictions against model outputs.

## Real-image verification

The official CIFAR-10 smoke run uses 200 training, 50 validation, and 100 test
images. The validation images come from the official training partition. Test
images come only from the official test partition. The selection seed is 42.

Inspect `data/official-cifar10/manifest.json` for official sample IDs and image
hashes. `live-verification.json` records independently recomputed test accuracy
and agreement between checkpoint predictions and the actual running HTTP server.
The download archive must match the official MD5
`c58f30108f718f92721af3b95e74349a`.

To check manually, open a completed experiment, inspect its recorded model,
pretrained weights, class names, actual split counts, and training history. Upload
a held-out image under REST prediction. Compare its result with the saved
checkpoint using the saved evaluation preprocessing. Refresh the page and confirm
the completed experiment remains visible. Restart the server only when no job is
active to check persistence.

## Known limits to check before broader use

- A paused active run holds the single training worker and blocks later jobs.
- The dataset loader accepts image files in class folders, or train/val/test
  folders. Raw MNIST IDX archives need conversion before upload.
- Five arbitrary images can be predicted one at a time, but outputs are restricted
  to the checkpoint's trained classes. Labels are needed to score accuracy.
- The loader needs at least two classes and five images per class for training.
  That minimum is an input check, not sufficient evidence for reliable learning.
- CIFAR-10 is low-resolution. This small smoke run does not establish performance
  on high-resolution images, other domains, or unseen classes.
- MLflow is optional and currently not installed in the running environment.
  Experiment metadata still persists in SQLite and artifacts on disk.
- Authentication, per-user ownership, distributed scheduling, and shared artifact
  storage remain deployment work. The PostgreSQL preview is a separate copy.

Dataset reference: [official CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
