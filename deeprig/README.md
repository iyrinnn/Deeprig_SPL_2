# DeepRig

DeepRig is a local image classification application with a FastAPI REST service, a browser dashboard, a PyTorch training worker, optional MLflow tracking, and hardware telemetry.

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

The dashboard exposes eleven torchvision backbones: ResNet-18, ResNet-34, ResNet-50, EfficientNet-B0, EfficientNet-B1, MobileNet-V2, MobileNet-V3 Small, MobileNet-V3 Large, VGG-16, DenseNet-121, and ViT-B/16. This consolidates the model choices in the newer CIFAR-10 benchmark and the earlier terminal prototype.

## Configurable runs

The dashboard, REST form and CLI use the same configuration checks. Values in
the table are API field names. CLI flags use hyphens in place of underscores.

| Step | Controls and behavior |
| --- | --- |
| Dataset | **Analyze dataset** previews counts per class and split, warnings, and the range of image sizes from up to 64 training samples. Previewing a ZIP extracts a temporary copy. The worker analyzes the data again on execution. |
| Patches | `patch_mode=whole` uses the whole-image preprocessing policy. `grid` cuts `grid_rows × grid_cols` source regions in row-major order before resizing. Both axes accept 1–32. Choose a 1 × 1 grid to keep the full field of view with padding. |
| Backbone | `training_mode=frozen` requires pretrained weights. `finetune` updates the encoder with random or pretrained initialization. Use `image_size` to select the encoder input size. ViT-B/16 requires 224. |
| Adapter (API and CLI only) | New dashboard runs always use bypass. Saved runs retain their original settings. `adapter_type=bypass` preserves the backbone feature width. `linear` uses one affine projection to `adapter_dim`. `mlp` also uses `adapter_hidden` before the output projection. `residual` uses `adapter_dim` as a bottleneck, starts with a zero correction and keeps the original width. `legacy` applies projection, activation and dropout. Choose `adapter_activation` and `adapter_dropout` independently of the classifier. |
| Classifier | Linear and MLP variants average tile features before classification. MIL heads aggregate per-tile embeddings. CLAM and CHOWDER require at least `2 × mil_k` tiles. |
| Training | `loss=cross_entropy` or `balanced` (inverse training class frequency). `scheduler=cosine` or `constant`. The last batch is retained. |
| Evaluation | `selection_metric=val_acc` or `val_f1` maximizes the score. `val_loss` minimizes unweighted validation cross-entropy. Ties retain the first epoch. The stored `selection` records the criterion, score and epoch. The test split is evaluated after selection. |

Example from this directory with a dataset in `images` and the parent virtual environment.

```powershell
..\.venv\Scripts\python.exe run_cli.py --dataset images --model resnet18 --training-mode frozen --patch-mode grid --grid-rows 2 --grid-cols 3 --adapter-type residual --adapter-dim 128 --classifier mil_clam --mil-k 2 --selection-metric val_f1 --batch-size 4
```

Existing checkpoints and API calls without the new fields use `auto` for
extraction and adaptation. This preserves the original whole-image or four-tile
MIL paths, including the CNN resize-before-split operation, and the original
adapter or full fine-tuning model layout. The historical CNN fallback to random
initialization applies only to legacy automatic configurations. Explicit frozen
runs fail if the pretrained weights cannot be loaded.

## ViT-B/16 whole-image classification

Choose **ViT-B/16**, **Linear** classifier, and **224** image size. The model uses
`torchvision.models.vit_b_16` with pinned `ViT_B_16_Weights.IMAGENET1K_V1`.
The [official torchvision implementation](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/vision_transformer.html)
defines the model, named head, weight preset, and required input size.
This ports the Lab's `heads` classifier handling and weight-derived input policy
into the dashboard's existing training worker. The original 512-dimensional
adapter remains available through the API and CLI as `legacy`.

- Evaluation converts images to RGB, resizes the shorter edge to 256 with bilinear
  interpolation, center-crops to 224, and applies the weight preset's normalization.
  This matches the Lab evaluation transform. Cropping can remove edge content;
  this integration does not claim lossless preprocessing.
- With augmentation enabled, training uses the Lab's random resized crop and
  horizontal flip. Disable augmentation to use the evaluation transform in training.
- New checkpoints record the resolved weights and exact evaluation preprocessing.
  `/predict` reconstructs the architecture without downloading weights and uses the
  saved policy. Older CNN checkpoints retain their previous loading behavior.
- Explicit grid extraction uses the tile policy below with any classifier.

## Backend verification

From the **repository root**, install the dashboard requirements and test tools:

```powershell
python -m pip install -r deeprig/requirements-test.txt
python -m pytest deeprig/tests/test_vit.py -q
$env:DEEPRIG_TEST_PRETRAINED = '1'
$env:TORCH_HOME = 'data/torch'
$env:DEEPRIG_TEST_ARTIFACTS = 'data/vit-verification'
python -m pytest deeprig/tests/test_vit_integration.py -q -s
```

The integration tests download the official pretrained weights on first use
(about 330 MB), then run one CPU epoch for both adapter and full fine-tuning.
They submit the HTTP experiment request and execute the real worker job
synchronously using an isolated temporary SQLite database. Ten synthetic images
give 6 training, 2 validation, and 2 test samples. Tests verify head updates,
encoder freezing/updating, strict checkpoint reload, matching logits, and matching
`/predict` probabilities, plus grayscale and invalid-image handling. These checks
validate backend behavior; their accuracy is not a model-quality benchmark.

## Multiple instance learning

In **New run → Patches**, choose **Dynamic grid**. Then select a MIL head
in **Classifier**. Mean pooling averages tile embeddings. Attention pooling
learns a weight for each tile. Each source image contributes a single label.

Choose **ABMIL · gated attention** for the gated pooling operator from
[Ilse, Tomczak and Welling, ICML 2018, equation 9](https://proceedings.mlr.press/v80/ilse18a.html).
It multiplies tanh-transformed and sigmoid-transformed patch features, scores each
patch, and normalizes the scores across the bag before taking a weighted sum. The
existing attention option uses ungated pooling and remains available for comparison.
Adjust `attention_dim` for attention pooling, ABMIL or CLAM. The default is 64.

#### Dynamic grid preprocessing

Each grid tile is resized proportionally and padded to the selected encoder
size using the ImageNet channel means as fill. Augmentation flips the complete
image horizontally before cropping. Evaluation and uploaded predictions use
the same deterministic grid policy saved with the checkpoint.
The batch shape is `[batch, rows × columns, 3, size, size]`. Each tile is
encoded separately. Reduce batch size for larger grids. Training memory also
depends on the backbone and whether gradients are enabled.

#### Reference-based MIL heads

All three heads below use DeepRig's shared encoder and variable-size image
bags. The configurable hidden layers still project each patch before pooling.
The bag label is the image label, and the output is multiclass logits. The
published whole-slide results used different tiling and training protocols.

| Classifier | Implemented behavior | DeepRig adaptation |
| --- | --- | --- |
| [CLAM](https://www.nature.com/articles/s41551-020-00682-w) | Single gated attention branch and a separate binary instance classifier for each class. The known bag class selects the instance classifier. The highest and lowest K patches receive positive and negative pseudo-labels respectively. | The default is one patch per tail. The configurable bag weight defaults to 0.7 and the instance weight is its complement. The validation loss and predictions use the bag classifier. Optional out-of-class subtyping supervision is outside this variant. |
| [CHOWDER](https://arxiv.org/abs/1802.02212) | A shared linear scorer ranks patches. A configurable sigmoid MLP (default 200/100 units) learns from the selected high and low scores. | By default one score per tail, one model per run, and a multiclass output. The configurable dropout applies to the patch projection and the bag classifier MLP. The published ensemble and WSI-specific regularization are outside this variant. |
| [ABMILX](https://arxiv.org/html/2506.02408v2#S3.SS2) | A shared local scoring MLP operates on separate feature subspaces. Global Attention Plus propagates the local scores through learned query/key similarity and mixes them with a trainable scaling factor before pooling each head. | Eight heads by default. Feature vectors are padded when needed and the padding is discarded after pooling. Uses the paper's equations 3–4 with DeepRig's common patches, without the paper's separate multiscale WSI sampler. |

To compare the heads, use the same dataset, split, backbone, patch preprocessing,
and seeds. The CLAM training loss includes the auxiliary term; use the validation
loss to compare the bag prediction objective. The synthetic tests verify head
behavior and checkpoint serving. A held-out dataset study is needed to compare
model quality.



## Dataset format

Upload a ZIP or point DeepRig at a local folder. With one folder per class, DeepRig creates a stratified train/validation/test split. To use existing splits, supply `train/`, `val/`, and `test/`, each with the same class folders. DeepRig validates the image folders and logs unreadable files.

```text
images.zip
  cats/ image-001.jpg image-002.jpg ...
  dogs/ image-001.jpg image-002.jpg ...
```

Each class needs at least five readable images. For large datasets, use the `dataset_path` field to point at a folder already available on the server.

### Import a new image dataset

Use **New run → Server dataset path** with an extracted dataset directory or its
label CSV. A ZIP upload can contain the same layouts. DeepRig recognizes class
folders, split folders (including train/test), CSV-labeled photos and official
CIFAR-10/100 Python batches. It preserves existing partitions and derives missing
evaluation splits from training examples. CIFAR batches are read without exporting PNGs.

For a new CSV layout, open **CSV settings** and enter the image, label and optional
split column names. Use **Image directory** when the photos are stored elsewhere.
Relative paths, filenames and unique image IDs without extensions are supported.
For an ambiguous match, supply a relative path. Pick the CSV itself when several
label tables are present. These importers support single-label image classification.
The CSV column and image-directory settings are saved with each experiment. For a
HAM10000-style table, `image_id` is matched to photo filenames and `dx` is used as
the class label. When no split column is supplied, `lesion_id` keeps related
images together between training and validation; no patient-level grouping is
performed, and the generated test split remains image-level.

### CSV image manifests

Enter a local CSV file in **New run → Server dataset path**, pass it as the REST
`dataset_path`, or use `run_cli.py --dataset`. Each row references an existing
image. Relative paths start at the CSV directory. Absolute paths also work.

```csv
image_path,label,split
images/ISIC_001.jpg,nv,train
images/ISIC_002.jpg,mel,val
images/ISIC_003.jpg,nv,test
```

This illustrates the row format. A complete explicit split includes each class
in train, val and test. Omit the entire split column for seeded stratified
splitting. Save separate manifests for different partitions or folds to reuse
the same images. Keep the manifest and referenced files available for reruns.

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
- `POST /api/datasets/analyze` to preview a dataset with the experiment form without queuing training
- `POST /api/experiments` to upload a dataset and queue a run
- `GET /api/experiments/{id}` and `/stream` for run state and live events
- `POST /api/experiments/{id}/cancel`, `/rerun`, `/review`, and `/predict`
- `GET /api/experiments/{id}/model` and `/export.csv`
- `GET /api/experiments/compare?ids=<id>&ids=<id>`

## Reference choices

DeepRig follows the TIML paper's reusable toolbox direction: separate model catalog, dataset preparation, training, tracking, and interactive result review so a practitioner can configure an experiment without editing training code. MLflow records reproducible run parameters, metrics, and artifacts. The REST endpoints keep the local prototype's model workflow portable toward MLflow-compatible serving or an Azure ML deployment.

## Prototype boundary

The current local prototype runs one training job at a time and has no sign-in or server-side project permissions. Keep it bound to localhost unless authentication and access controls are added for a shared deployment. Multi-GPU/cluster scheduling and advanced XAI visualizations remain outside this implementation.
