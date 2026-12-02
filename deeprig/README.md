# DeepRig

DeepRig is a local image classification workspace with a FastAPI REST service, a browser dashboard, a PyTorch training worker, optional MLflow tracking, and hardware telemetry.

## Start the prototype

From this directory:

```bash
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the dashboard and `http://127.0.0.1:8000/docs` for the interactive REST API. The local tracking store is written under `data/mlruns/` when MLflow is installed.

To browse the MLflow experiment UI in another terminal:

```bash
mlflow ui --backend-store-uri ./data/mlruns --port 5001
```

Then open `http://127.0.0.1:5001`. Set `MLFLOW_TRACKING_URI` to use a shared MLflow server instead of the local file store.

## Model catalog

The workspace exposes ten torchvision backbones: ResNet-18, ResNet-34, ResNet-50, EfficientNet-B0, EfficientNet-B1, MobileNet-V2, MobileNet-V3 Small, MobileNet-V3 Large, VGG-16, and DenseNet-121. This consolidates the model choices in the newer CIFAR-10 benchmark and the earlier terminal prototype.

Each run can use a frozen pretrained backbone with DeepRig's 512-dimensional adapter, or fine-tune the full backbone. If pretrained weights cannot be loaded, an adapter run falls back to full fine-tuning and records the choice in its run log.

## Multiple instance learning

In **New run → Classifier**, choose **Multiple instance learning · mean pooling** or **Multiple instance learning · attention pooling**. Each image forms a bag of four quadrant patches with one label from its class folder. The backbone and configurable MLP encode each patch. Mean pooling averages the four embeddings. Attention pooling learns a weight for each patch before combining them. Both produce one prediction per image.

## Dataset format

Upload a ZIP or point DeepRig at a local folder. With one folder per class, DeepRig creates a stratified train/validation/test split. To use existing splits, supply `train/`, `val/`, and `test/`, each with the same class folders. DeepRig validates the image folders and logs unreadable files.

```text
images.zip
  cats/ image-001.jpg image-002.jpg ...
  dogs/ image-001.jpg image-002.jpg ...
```

Each class needs at least five readable images. For large datasets, use the `dataset_path` field to point at a folder already available on the server.

## Dashboard workflows

- Start and cancel queued or active runs; follow training progress live.
- Inspect per-epoch loss and accuracy, test metrics, confusion matrix, and per-class scores.
- Filter and compare completed runs; rerun a saved configuration.
- Record supervisor decisions and review notes; export a run summary as CSV.
- Submit an image to a completed checkpoint using the REST prediction endpoint.
- Browse registered dataset sources and supported model options.
- Choose Automatic, CPU, Apple GPU (MPS), or NVIDIA GPU (CUDA) when creating a run. Automatic prefers CUDA, then MPS, then CPU. The CLI accepts the same choices as `--device auto|cpu|mps|cuda`.
- View system CPU utilization and memory, Apple GPU memory allocated by DeepRig, or NVIDIA GPU utilization and memory through NVML.
- Log parameters, per-epoch/test metrics, tags, checkpoints, and result artifacts to MLflow when installed.

## REST endpoints

- `GET /api/health`, `/api/models`, `/api/datasets`, `/api/experiments`
- `GET /api/hardware`, `/api/hardware/gpus`, `/api/tracking`
- `POST /api/experiments` to upload a dataset and queue a run
- `GET /api/experiments/{id}` and `/stream` for run state and live events
- `POST /api/experiments/{id}/cancel`, `/rerun`, `/review`, and `/predict`
- `GET /api/experiments/{id}/model` and `/export.csv`
- `GET /api/experiments/compare?ids=<id>&ids=<id>`

## Reference choices

DeepRig follows the TIML paper's reusable toolbox direction: separate model catalog, dataset preparation, training, tracking, and interactive result review so a practitioner can configure an experiment without editing training code. MLflow records reproducible run parameters, metrics, and artifacts. The REST endpoints keep the local prototype's model workflow portable toward MLflow-compatible serving or an Azure ML deployment.

## Prototype boundary

The current local prototype runs one training job at a time and has no sign-in or server-side project permissions. Keep it bound to localhost unless authentication and access controls are added for a shared deployment. Multi-GPU/cluster scheduling and advanced XAI visualizations remain outside this implementation.
