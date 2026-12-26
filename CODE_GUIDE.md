# DeepRig code guide

This guide describes the active project. The PostgreSQL preview is a separate copy.
Explanations live here so source files can remain free of explanatory comments.
License and attribution documents are retained.

## How the dashboard runs

1. The dashboard page submits a dataset and configuration to `app/main.py`.
2. The API records an experiment in `app/db.py` and queues its ID in `app/worker.py`.
3. The worker calls `app/pipeline.py`, which validates images, chooses splits,
   constructs transforms and a model, trains, selects the best validation checkpoint,
   and evaluates it on test images.
4. The worker writes status and metrics to SQLite. The pipeline writes `best.pt`
   and `result.json` under `deeprig/data/runs/<run_id>/`.
5. The browser displays progress and results. Prediction requests reconstruct the
   saved model and preprocessing, then return the highest-scoring classes.

## Dashboard backend files

| File | What it does |
| --- | --- |
| `deeprig/app/__init__.py` | Marks `app` as a Python package. It contains no application logic. |
| `deeprig/app/main.py` | Defines the FastAPI application and HTTP routes. Handles ZIP uploads and server dataset paths, validates run options, starts jobs, returns run history, streams updates, exports CSV, handles reviews and job controls, downloads checkpoints, and performs image prediction. Serves the dashboard HTML. |
| `deeprig/app/db.py` | Creates and upgrades the local SQLite experiments table. `create`, `update`, `get`, and `list_all` persist and retrieve runs. Configuration, history, results, and logs are JSON stored in text columns. List responses summarize larger result records. |
| `deeprig/app/worker.py` | Owns the single background training thread and in-memory queue. `submit` enqueues IDs; `control` handles pause/resume/cancel; `_run` executes the pipeline and records its events; `start` initializes storage and starts the loop. Restart recovery marks interrupted runs as failed. A paused active run still occupies this worker. |
| `deeprig/app/configuration.py` | Defines `Config`, checks compatible settings and supplies the same model options to training and prediction. |
| `deeprig/app/pipeline.py` | Finds class folders, checks readable images and minimum class counts, accepts explicit train/val/test directories or creates stratified splits. Builds image transforms, loaders, optimizer, and learning-rate scheduler. Trains epochs, saves the best validation model, computes test accuracy/precision/recall/F1/confusion matrix, and writes artifacts. |
| `deeprig/app/models.py` | Registers 11 backbones and resolves torchvision weights. Replaces or strips classifier heads, including ViT's named `heads.head`. Builds frozen-encoder adapters or full fine-tuning models and optional feature classifiers. ViT uses pinned ImageNet V1 weights, requires 224-pixel inputs, and accepts preprocessed tiles for all six MIL options. Includes the MPS pooling compatibility implementation. |
| `deeprig/app/hardware.py` | Detects CPU, CUDA, and MPS availability. Resolves the requested execution device and gathers CPU/RAM, Apple GPU, and optional NVIDIA/NVML telemetry. |
| `deeprig/app/tracking.py` | Wraps optional MLflow logging. `MLflowRun` records parameters, metrics, tags, and files; `NullRun` lets training proceed when tracking is unavailable. Tracking failures are currently suppressed, so completed training does not prove MLflow recorded everything. |
| `deeprig/app/static/index.html` | Contains the dashboard markup, CSS, and JavaScript. Renders models, experiments, datasets, hardware, run configuration, training curves, metrics, and reviews. Submits API requests and image predictions. Formatting separates previously compressed statements and styles. |
| `deeprig/run_cli.py` | Converts command-line arguments into `Config` and runs the same training pipeline without starting a web server. Prints metrics and output locations. |
| `deeprig/make_demo_dataset.py` | Generates 40 synthetic images for each of circle, square, and triangle, providing a small local dataset for trying the pipeline. |

### The important pipeline functions

- `find_dataset_root`, `collect_items`, and `load_splits` determine which images and labels are used.
- `stratified_split` uses the configured seed to divide each class into train/validation/test lists.
- `preprocessing_spec` records the evaluation input policy; `make_transforms` reconstructs it.
- `ImageListDataset` loads each image and converts it to RGB before applying transforms.
- `run_epoch` performs training or validation; `evaluate` calculates held-out test metrics.
- `run_pipeline` coordinates these operations and saves the best checkpoint.

### The important model classes

- `ModelSpec` describes a model catalog entry.
- `AdaptedClassifier` combines an independently frozen or trainable encoder with a selected adapter and classification head.
- `FeatureClassifier` applies the configured MLP and feature gate or pools a configurable number of tiles. Grid mode cuts the original image before resizing each tile. Legacy checkpoints retain their original transform.
- `MpsAdaptiveAvgPool2d` provides compatible pooling behavior for VGG on MPS.
- `build_model` selects and combines the backbone, training strategy, and classifier.

## Experiment Lab files

The Lab is a second application for comparing two models on CIFAR-10. It does not
use the dashboard's experiment database or worker.

| File | What it does |
| --- | --- |
| `web/server.py` | Provides the Lab FastAPI service. Validates the selected model pair, launches the benchmark in a subprocess, parses progress and result messages, supports cancellation, and serves the built React frontend. Its latest run is kept in memory. |
| `web/src/main.jsx` | Implements the React interface: model selectors, progress panels, run/cancel actions, API polling, and comparisons of accuracy and timing. |
| `web/src/styles.css` | Defines the Lab's layout, typography, colors, controls, progress panels, and responsive breakpoints. |
| `web/index.html` | Provides the page shell and React mounting element, then loads the frontend entry module. |
| `web/vite.config.js` | Configures Vite's JSX handling and development API proxy to the Lab backend on port 8765. |
| `cifar10_experiment.py` | Lists the Lab's five models and shared experiment settings: CIFAR-10, 2,000 training images, 1,000 test images, seed 42, and 10 epochs. |
| `compare_cifar10_adapters.py` | Selects balanced class samples, extracts frozen encoder features, trains adapters and classifier heads, evaluates them, and emits progress/results for the Lab server. Its benchmark protocol differs from the dashboard's train/validation/test workflow. |
| `deeprig_backbone_adapter.py` | Loads a registry-selected torchvision backbone, strips its original final classifier, optionally freezes it, and projects its features to a common dimension. Its `LinearOutputAdapter` can include BatchNorm. |
| `deeprig_image_adapter.py` | Combines image preprocessing with `DeepRigBackboneAdapter`. Accepts supported image inputs, prepares a batch, moves it to the encoder's device, and returns embeddings. |
| `input_adapter_simulation/deeprig_model_registry.py` | Reads model entries from JSON, resolves aliases such as `vit`, and validates model identifiers. |
| `input_adapter_simulation/input_preprocessing_adapter.py` | Accepts PIL images, files, bytes, arrays, or tensors. Converts images to RGB and applies the selected weight preset's resize/crop/normalization policy. Training uses random resized crops and flips. |

## Tests

| File | What it checks |
| --- | --- |
| `deeprig/tests/test_vit.py` | ViT registration and pinned weights, named classifier handling, exact preprocessing agreement with the Lab, ViT tile and checkpoint preprocessing, invalid sizes and unknown MIL rejection, explicit weight-load errors, and old CNN preprocessing/checkpoint compatibility. |
| `deeprig/tests/test_vit_integration.py` | Opt-in real pretrained ViT training in adapter and fine-tuning modes. Checks changed head weights, frozen/updated encoder weights, strict checkpoint reload, matching predictions, grayscale input, and invalid uploads. Uses temporary synthetic data and storage. |

## Configuration and supporting files

| File | Purpose |
| --- | --- |
| `input_adapter_simulation/model_registry.json` | Maps Lab model keys to torchvision constructors and weight presets. |
| `deeprig/requirements.txt` | Dashboard runtime Python dependencies. |
| `deeprig/requirements-test.txt` | Dashboard requirements plus pytest and HTTP test tools. |
| `requirements-baselines.txt` | Python dependencies for the Lab benchmark. |
| `input_adapter_simulation/requirements.txt` | Dependencies for the standalone preprocessing library. |
| `web/requirements.txt` | Python dependencies for the Lab API. |
| `web/package.json`, `web/package-lock.json` | Frontend dependencies, development/build commands, and resolved npm dependency versions. |
| `cifar10_adapter_results.json` | Previously recorded benchmark results displayed by the Lab; not generated by the latest dashboard run. |
| `.gitignore`, `deeprig/.gitignore`, `web/.gitignore` | Keep local environments, generated outputs, datasets, and caches out of version control. |
| `LICENSE-pytorch-tutorials.txt` | Required attribution and license conditions for adapted tutorial code. |

Files under `data/` are local data, caches, checkpoints, recovery archives, and
verification artifacts. They are not application source. Project documents and
the separate PostgreSQL preview are outside this code cleanup.

See [verification instructions](deeprig/VERIFICATION.md) for repeatable checks.
