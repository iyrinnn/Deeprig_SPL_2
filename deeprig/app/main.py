import asyncio
import csv
import json
import shutil
import time
import uuid
import zipfile
from dataclasses import asdict
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
from fastapi import Request, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import db, tracking, worker
from .hardware import gpu_snapshot, hardware_snapshot, resolve_device
from .models import (
    SUPPORTED,
    VIT_MIL_CLASSIFIERS,
    ConfigError, build_model, catalog, classifier_widths, get_weights,
)
from .importer import discover
from .pipeline import Config, PipelineError, inspect_dataset, make_transforms

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "data" / "uploads"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="DeepRig prototype")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "DeepRig FastAPI", "models": len(SUPPORTED)}


@app.on_event("startup")
def _startup():
    worker.start()


def _safe_extract(zf: zipfile.ZipFile, dest: Path):
    dest = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if target != dest and dest not in target.parents:
            raise HTTPException(400, "Zip file contains unsafe paths.")
    zf.extractall(dest)


@app.get("/api/models")
def models():
    return {
        "models": catalog(),
        "defaults": asdict(Config()),
        "count": len(SUPPORTED),
        "vit_mil_classifiers": sorted(VIT_MIL_CLASSIFIERS),
    }


@app.get("/api/hardware/gpus")
def hardware_gpus():
    return gpu_snapshot()


@app.get("/api/hardware")
def hardware():
    return hardware_snapshot()


@app.get("/api/tracking")
def tracking_status():
    return tracking.status()


def experiment_config(
    model: str = Form(...),
    epochs: Optional[int] = Form(None),
    batch_size: Optional[int] = Form(None),
    lr: Optional[float] = Form(None),
    optimizer: Optional[str] = Form(None),
    image_size: Optional[int] = Form(None),
    pretrained: Optional[bool] = Form(None),
    training_mode: Optional[str] = Form(None),
    adapter_dim: Optional[int] = Form(None),
    augment: Optional[bool] = Form(None),
    val_split: Optional[float] = Form(None),
    test_split: Optional[float] = Form(None),
    k_folds: Optional[int] = Form(None),
    seed: Optional[int] = Form(None),
    classifier: str = Form("linear"),
    mlp_hidden: str = Form("256"),
    mlp_dropout: float = Form(0.2),
    mlp_activation: str = Form("relu"),
    classifier_bias: bool = Form(True),
    device: str = Form("auto"),
    image_column: str = Form(""),
    label_column: str = Form(""),
    split_column: str = Form(""),
    image_root: str = Form(""),
    group_column: str = Form(""),
    annotation_file: str = Form(""),
    image_extension: str = Form(""),
    exclude_masks: bool = Form(True),
    patch_mode: str = Form("auto"),
    local_budget: int = Form(0),
    tile_batch_size: int = Form(8),
    cache_features: bool = Form(False),
    grid_rows: int = Form(2),
    grid_cols: int = Form(2),
    adapter_type: str = Form("auto"),
    adapter_hidden: int = Form(256),
    adapter_activation: str = Form("relu"),
    adapter_dropout: float = Form(0.2),
    attention_dim: int = Form(64),
    attention_heads: int = Form(8),
    bag_loss_weight: float = Form(0.7),
    mil_k: int = Form(1),
    chowder_hidden: str = Form("200,100"),
    loss: str = Form("cross_entropy"),
    scheduler: str = Form("cosine"),
    selection_metric: str = Form("val_acc"),
):
    if model.lower() not in SUPPORTED:
        raise HTTPException(
            400, f"Unknown model. Choose one of: {', '.join(SUPPORTED)}"
        )
    overrides = dict(
        patch_mode=patch_mode,
        local_budget=local_budget,
        tile_batch_size=tile_batch_size,
        cache_features=cache_features,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        adapter_type=adapter_type,
        adapter_hidden=adapter_hidden,
        adapter_activation=adapter_activation,
        adapter_dropout=adapter_dropout,
        attention_dim=attention_dim,
        attention_heads=attention_heads,
        bag_loss_weight=bag_loss_weight,
        mil_k=mil_k,
        chowder_hidden=chowder_hidden,
        loss=loss,
        scheduler=scheduler,
        selection_metric=selection_metric,
        image_column=image_column,
        label_column=label_column,
        split_column=split_column,
        image_root=image_root,
        group_column=group_column,
        annotation_file=annotation_file,
        image_extension=image_extension,
        exclude_masks=exclude_masks,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        optimizer=optimizer,
        image_size=image_size if image_size is not None else get_weights(model.lower()).transforms().crop_size[0],
        pretrained=pretrained,
        training_mode=training_mode,
        adapter_dim=adapter_dim,
        augment=augment,
        val_split=val_split,
        test_split=test_split,
        k_folds=k_folds,
        seed=seed,
        device=device,
        classifier=classifier,
        classifier_bias=classifier_bias,
        mlp_activation=mlp_activation,
        mlp_hidden=mlp_hidden,
        mlp_dropout=mlp_dropout,
    )
    cfg = Config(
        model=model.lower(), **{k: v for k, v in overrides.items() if v is not None}
    )
    try:
        resolve_device(device)
        classifier_widths(classifier, mlp_hidden, mlp_dropout, mlp_activation)
        cfg.validate()
    except (ValueError, ConfigError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return cfg


def resolve_dataset(dataset, dataset_path, dest):
    if dataset is not None and dataset.filename:
        if not dataset.filename.lower().endswith(".zip"):
            raise HTTPException(
                400, "Upload the dataset as a .zip file (one folder per class)."
            )
        dest.mkdir(parents=True, exist_ok=True)
        zpath = dest / "upload.zip"
        with open(zpath, "wb") as f:
            shutil.copyfileobj(dataset.file, f)
        try:
            with zipfile.ZipFile(zpath) as zf:
                _safe_extract(zf, dest / "data")
        except zipfile.BadZipFile:
            raise HTTPException(400, "That file is not a valid zip archive.")
        zpath.unlink()
        dataset_dir, dataset_name = str(dest / "data"), dataset.filename
    elif dataset_path:
        source = Path(dataset_path).expanduser().resolve()
        if not (
            source.is_dir() or (source.is_file() and source.suffix.lower() in {".csv", ".json"})
        ):
            raise HTTPException(
                400,
                f"Expected a dataset folder or image manifest CSV on the server: {dataset_path}",
            )
        dataset_dir, dataset_name = str(source), source.name
        if source.name == "data" and source.parent.parent == UPLOADS.resolve():
            original = db.get(source.parent.name)
            if original and original["dataset_dir"] == dataset_dir:
                dataset_name = original["dataset_name"]
    else:
        raise HTTPException(
            400,
            "Provide a dataset: upload a .zip or give a folder or image manifest CSV path.",
        )

    return dataset_dir, dataset_name


def stage_dataset(form):
    """Store each uploaded source once for preview, analysis and training."""
    folder = form.getlist("folder")
    archive = form.get("dataset")
    source = form.get("dataset_path")
    if sum(map(bool, (folder, archive, source))) != 1:
        raise PipelineError("Choose one ZIP, folder or server path.")
    if source:
        path, _ = resolve_dataset(None, source, None)
        return {**discover(path), "path": path}
    dest = UPLOADS / uuid.uuid4().hex
    try:
        if folder:
            for item in folder:
                relative = Path(item.filename or "")
                if relative.is_absolute() or ".." in relative.parts or len(relative.parts) < 2:
                    raise PipelineError("Invalid folder upload path.")
                if any(part.startswith((".", "__")) for part in relative.parts):
                    continue
                target = dest / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    shutil.copyfileobj(item.file, out)
            roots = list(dest.iterdir()) if dest.exists() else []
            if len(roots) != 1:
                raise PipelineError("Choose one nonempty dataset folder.")
            path = str(roots[0])
        else:
            path, name = resolve_dataset(archive, None, dest)
            named = dest / Path(name).name
            if not named.name.lower().endswith(".zip"):
                raise PipelineError("Invalid archive name.")
            Path(path).rename(named)
            path = str(named)
        return {**discover(path), "path": path}
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise


@app.post("/api/datasets/discover")
async def discover_dataset(request: Request):
    try:
        async with request.form(max_files=50000) as form:
            return await asyncio.to_thread(stage_dataset, form)
    except (PipelineError, ValueError, OSError, csv.Error, zipfile.BadZipFile) as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/datasets/analyze")
def analyze_dataset(
    cfg: Config = Depends(experiment_config),
    dataset: Optional[UploadFile] = File(None),
    dataset_path: Optional[str] = Form(None),
):
    with TemporaryDirectory() as tmp:
        path, _ = resolve_dataset(dataset, dataset_path, Path(tmp) / "preview")
        try:
            return inspect_dataset(path, cfg)
        except (
            PipelineError,
            ConfigError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
        ) as exc:
            raise HTTPException(400, str(exc)) from exc


@app.post("/api/experiments")
def create_experiment(
    cfg: Config = Depends(experiment_config),
    dataset: Optional[UploadFile] = File(None),
    dataset_path: Optional[str] = Form(None),
):
    exp_id = uuid.uuid4().hex[:10]
    dataset_dir, dataset_name = resolve_dataset(dataset, dataset_path, UPLOADS / exp_id)
    db.create(
        id=exp_id,
        model=cfg.model,
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        config=asdict(cfg),
    )
    worker.submit(exp_id)
    return {"id": exp_id}


@app.get("/api/experiments")
def list_experiments(
    status: Optional[str] = None,
    model: Optional[str] = None,
    dataset: Optional[str] = None,
    limit: int = 100,
):
    rows = db.list_all(max(1, min(limit, 500)))
    if status:
        rows = [r for r in rows if r["status"] == status]
    if model:
        rows = [r for r in rows if r["model"] == model]
    if dataset:
        rows = [r for r in rows if dataset.lower() in (r["dataset_name"] or "").lower()]
    return rows


@app.get("/api/datasets")
def list_datasets():
    grouped = {}
    for row in db.list_all(500):
        name = row.get("dataset_name") or "Unknown dataset"
        key = row.get("dataset_dir") or name
        item = grouped.setdefault(
            key,
            {
                "name": name,
                "runs": 0,
                "latest_run": None,
                "path": row.get("dataset_dir"),
            },
        )
        item["runs"] += 1
        item["latest_run"] = max(item["latest_run"] or 0, row.get("created_at") or 0)
    return list(grouped.values())


@app.get("/api/experiments/compare")
def compare_experiments(ids: list[str] = Query(...)):
    rows = []
    for exp_id in ids[:20]:
        row = db.get(exp_id)
        if row and row["status"] == "completed":
            test = (row.get("result") or {}).get("test", {})
            rows.append(
                {
                    "id": row["id"],
                    "model": row["model"],
                    "dataset_name": row["dataset_name"],
                    "config": row["config"],
                    "metrics": {
                        k: test.get(k)
                        for k in ("accuracy", "precision", "recall", "f1")
                    },
                    "total_seconds": (row.get("result") or {}).get("total_seconds"),
                    "created_at": row["created_at"],
                }
            )
    return {"runs": rows}


@app.get("/api/experiments/{exp_id}/export.csv")
def export_experiment(exp_id: str):
    row = db.get(exp_id)
    if not row or row["status"] != "completed":
        raise HTTPException(409, "Only completed experiments can be exported.")
    result = row.get("result") or {}
    test = result.get("test") or {}
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "run_id",
            "model",
            "dataset",
            "device",
            "epochs",
            "batch_size",
            "learning_rate",
            "optimizer",
            "seed",
            "train_images",
            "validation_images",
            "test_images",
            "accuracy",
            "precision",
            "recall",
            "macro_f1",
            "patch_mode",
            "tiles_per_image",
            "training_mode",
            "adapter_type",
            "adapter_dim",
            "selection_metric",
            "selected_epoch",
            "validation_score",
            "duration_seconds",
            "review_decision",
            "review_comment",
        ]
    )
    writer.writerow(
        [
            row["id"],
            row["model"],
            row["dataset_name"],
            result.get("device"),
            row["config"].get("epochs"),
            row["config"].get("batch_size"),
            row["config"].get("lr"),
            row["config"].get("optimizer"),
            row["config"].get("seed"),
            (result.get("splits") or {}).get("train"),
            (result.get("splits") or {}).get("val"),
            (result.get("splits") or {}).get("test"),
            test.get("accuracy"),
            test.get("precision"),
            test.get("recall"),
            test.get("f1"),
            row["config"].get("patch_mode"),
            (result.get("analysis") or {}).get("tiles_per_image"),
            result.get("actual_training_mode"),
            row["config"].get("adapter_type"),
            row["config"].get("adapter_dim"),
            (result.get("selection") or {}).get("metric"),
            (result.get("selection") or {}).get("epoch"),
            (result.get("selection") or {}).get("score"),
            result.get("total_seconds"),
            row.get("review_decision"),
            row.get("review_comment"),
        ]
    )
    return Response(
        output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="deeprig_{exp_id}.csv"'},
    )


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str):
    row = db.get(exp_id)
    if not row:
        raise HTTPException(404, "Experiment not found.")
    return row


@app.post("/api/experiments/{exp_id}/review")
def review_experiment(
    exp_id: str,
    decision: str = Form(...),
    comment: str = Form(""),
    reviewer: str = Form("Supervisor"),
):
    if decision not in {"accepted", "changes_requested", "reviewed"}:
        raise HTTPException(
            400, "Decision must be accepted, changes_requested, or reviewed."
        )
    row = db.get(exp_id)
    if not row:
        raise HTTPException(404, "Experiment not found.")
    if row["status"] != "completed":
        raise HTTPException(409, "Only completed experiments can be reviewed.")
    db.update(
        exp_id,
        review_decision=decision,
        review_comment=comment,
        reviewed_by=reviewer.strip() or "Supervisor",
        reviewed_at=time.time(),
    )
    return db.get(exp_id)


def control_experiment(exp_id, action):
    try:
        worker.control(exp_id, action)
    except KeyError as exc:
        raise HTTPException(404, "Experiment not found.") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"ok": True}


@app.post("/api/experiments/{exp_id}/pause")
def pause_experiment(exp_id: str):
    return control_experiment(exp_id, "pause")


@app.post("/api/experiments/{exp_id}/resume")
def resume_experiment(exp_id: str):
    return control_experiment(exp_id, "resume")


@app.post("/api/experiments/{exp_id}/cancel")
def cancel_experiment(exp_id: str):
    return control_experiment(exp_id, "cancel")


@app.post("/api/experiments/{exp_id}/rerun")
def rerun(exp_id: str):

    row = db.get(exp_id)
    if not row:
        raise HTTPException(404, "Experiment not found.")
    new_id = uuid.uuid4().hex[:10]
    db.create(
        id=new_id,
        model=row["model"],
        dataset_name=row["dataset_name"],
        dataset_dir=row["dataset_dir"],
        config=row["config"],
    )
    worker.submit(new_id)
    return {"id": new_id}


@app.get("/api/experiments/{exp_id}/stream")
async def stream(exp_id: str):

    async def gen():
        last = None
        while True:
            row = await asyncio.to_thread(db.get, exp_id)
            if row is None:
                break
            payload = json.dumps(row)
            if payload != last:
                last = payload
                yield f"data: {payload}\n\n"
            if row["status"] in db.TERMINAL:
                break
            await asyncio.sleep(1)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/experiments/{exp_id}/model")
def download_model(exp_id: str):
    p = worker.RUNS_DIR / exp_id / "best.pt"
    if not p.exists():
        raise HTTPException(404, "No trained model for this experiment.")
    return FileResponse(p, filename=f"{exp_id}_best.pt")


@app.post("/api/experiments/{exp_id}/predict")
async def predict(exp_id: str, image: UploadFile = File(...), top_k: int = Form(3)):

    row = db.get(exp_id)
    checkpoint_path = worker.RUNS_DIR / exp_id / "best.pt"
    if not row or row["status"] != "completed" or not checkpoint_path.is_file():
        raise HTTPException(
            409, "This experiment has no completed model checkpoint to serve."
        )
    if top_k < 1 or top_k > 10:
        raise HTTPException(400, "top_k must be between 1 and 10.")
    try:
        pil_image = Image.open(BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Upload a readable image file.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = Config(**checkpoint["config"])
    actual_mode = checkpoint.get("actual_training_mode", cfg.training_mode)
    device = resolve_device()
    model, _, _ = build_model(
        cfg.model,
        len(checkpoint["classes"]),
        pretrained=False,
        training_mode=actual_mode,
        force_adapter=actual_mode in {"adapter", "frozen"},
        from_checkpoint=True,
        **cfg.model_options(),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    preprocessing = checkpoint.get("preprocessing")

    weights = get_weights(cfg.model, cfg.pretrained) if preprocessing is None else None
    _, eval_transform = make_transforms(cfg, weights, preprocessing=preprocessing)
    with torch.inference_mode():
        probs = torch.softmax(
            model(eval_transform(pil_image).unsqueeze(0).to(device))[0], dim=0
        )
    values, indices = torch.topk(probs, k=min(top_k, len(checkpoint["classes"])))
    predictions = [
        {"class": checkpoint["classes"][int(i)], "confidence": float(v)}
        for v, i in zip(values.cpu(), indices.cpu())
    ]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "run_id": exp_id,
        "model": cfg.model,
        "predicted_class": predictions[0]["class"],
        "confidence": predictions[0]["confidence"],
        "predictions": predictions,
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
