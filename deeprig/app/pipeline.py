import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .models import build_model, ConfigError, get_weights, validate_model_options
from .hardware import resolve_device

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
MIN_PER_CLASS = 5
SPLIT_FOLDER_NAMES = {"train", "val", "valid", "validation", "test"}


class PipelineError(Exception):
    pass


class Cancelled(Exception):
    pass


@dataclass
class Config:
    model: str = "resnet18"
    epochs: int = 5
    batch_size: int = 32
    lr: float = 3e-4
    optimizer: str = "adam"
    image_size: int = 224
    val_split: float = 0.15
    test_split: float = 0.15
    pretrained: bool = True
    training_mode: str = "adapter"
    adapter_dim: int = 512
    augment: bool = True
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    classifier: str = "linear"
    mlp_hidden: str = "256"
    mlp_activation: str = "relu"
    classifier_bias: bool = True
    mlp_dropout: float = 0.2


def find_dataset_root(path) -> Path:
    p = Path(path)
    if not p.is_dir():
        raise PipelineError(f"Dataset folder not found: {p}")
    for _ in range(3):
        subdirs = [
            d for d in p.iterdir() if d.is_dir() and not d.name.startswith(("__", "."))
        ]
        files = [f for f in p.iterdir() if f.suffix.lower() in IMG_EXT]

        if (
            len(subdirs) == 1
            and not files
            and any(x.is_dir() for x in subdirs[0].iterdir())
        ):
            p = subdirs[0]
        else:
            break
    return p


def collect_items(root: Path, emit):
    subdirs = sorted(
        d for d in root.iterdir() if d.is_dir() and not d.name.startswith(("__", "."))
    )
    if {d.name.lower() for d in subdirs} & SPLIT_FOLDER_NAMES:
        raise PipelineError(
            "Use class folders directly, or provide exactly train/, val/ and test/ "
            "with the same class folders in each."
        )
    if not subdirs and any(f.suffix.lower() in IMG_EXT for f in root.iterdir()):
        raise PipelineError(
            "The images are not inside class folders. Put each class in its own "
            "folder, e.g. dataset/cats/*.jpg and dataset/dogs/*.jpg."
        )
    items, classes, bad = [], [], 0
    for d in subdirs:
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
        good = []
        for f in files:
            try:
                with Image.open(f) as im:
                    im.verify()
                good.append(f)
            except Exception:
                bad += 1
        if good:
            classes.append(d.name)
            items += [(f, len(classes) - 1) for f in good]
    if bad:
        emit("log", message=f"Skipped {bad} unreadable image(s).")
    if len(classes) < 2:
        raise PipelineError(
            f"Need at least 2 class folders with images, found {len(classes)}. "
            "Expected layout: dataset/<class_name>/<image files>."
        )
    counts = {c: sum(1 for _, y in items if y == i) for i, c in enumerate(classes)}
    small = [c for c, n in counts.items() if n < MIN_PER_CLASS]
    if small:
        raise PipelineError(
            f"Each class needs at least {MIN_PER_CLASS} images. Too few in: {', '.join(small)}"
        )
    if bad and bad / (bad + len(items)) > 0.2:
        raise PipelineError(
            f"{bad} of {bad + len(items)} files are not valid images. Check the dataset."
        )
    return items, classes, counts


def stratified_split(items, num_classes, val_frac, test_frac, seed):
    rng = random.Random(seed)
    train, val, test = [], [], []
    for c in range(num_classes):
        cls = [it for it in items if it[1] == c]
        rng.shuffle(cls)
        n = len(cls)
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        test += cls[:n_test]
        val += cls[n_test : n_test + n_val]
        train += cls[n_test + n_val :]
    return train, val, test


def load_splits(root, cfg, emit):
    folders = {
        d.name
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(("__", "."))
    }
    if folders == {"train", "val", "test"}:
        train, classes, train_counts = collect_items(root / "train", emit)
        val, val_classes, val_counts = collect_items(root / "val", emit)
        test, test_classes, test_counts = collect_items(root / "test", emit)
        if classes != val_classes or classes != test_classes:
            raise PipelineError(
                "Train, val and test folders must contain the same classes."
            )
        counts = {
            name: train_counts[name] + val_counts[name] + test_counts[name]
            for name in classes
        }
        emit("log", message="Using the dataset's train / validation / test folders.")
        return train, val, test, classes, counts

    items, classes, counts = collect_items(root, emit)
    train, val, test = stratified_split(
        items, len(classes), cfg.val_split, cfg.test_split, cfg.seed
    )
    return train, val, test, classes, counts


class ImageListDataset(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def preprocessing_spec(cfg: Config, weights=None):

    validate_model_options(cfg.model, cfg.image_size, cfg.classifier)
    if cfg.model == "vit_b_16":
        preset = (weights or get_weights(cfg.model)).transforms()
        return {
            "version": 1,
            "policy": "resize_center_crop",
            "color_mode": "RGB",
            "resize_size": list(preset.resize_size),
            "crop_size": list(preset.crop_size),
            "mean": list(preset.mean),
            "std": list(preset.std),
            "interpolation": preset.interpolation.value,
            "antialias": preset.antialias,
        }
    return {
        "version": 1,
        "policy": "square_resize",
        "color_mode": "RGB",
        "resize_size": [cfg.image_size, cfg.image_size],
        "mean": list(getattr(weights, "meta", {}).get("mean", [0.485, 0.456, 0.406])),
        "std": list(getattr(weights, "meta", {}).get("std", [0.229, 0.224, 0.225])),
        "interpolation": "bilinear",
        "antialias": True,
    }


def make_transforms(cfg: Config, weights=None, preprocessing=None):
    validate_model_options(cfg.model, cfg.image_size, cfg.classifier)
    spec = (
        preprocessing if preprocessing is not None else preprocessing_spec(cfg, weights)
    )
    if spec.get("version") != 1 or spec.get("color_mode") != "RGB":
        raise ConfigError("Unsupported checkpoint preprocessing version or color mode.")
    norm = transforms.Normalize(spec["mean"], spec["std"])
    interpolation = transforms.InterpolationMode(spec["interpolation"])
    resize = transforms.Resize(
        spec["resize_size"], interpolation=interpolation, antialias=spec["antialias"]
    )
    spatial = [resize]
    if spec["policy"] == "resize_center_crop":
        spatial.append(transforms.CenterCrop(spec["crop_size"]))
    elif spec["policy"] != "square_resize":
        raise ConfigError("Unknown checkpoint preprocessing policy.")
    eval_tf = transforms.Compose([*spatial, transforms.ToTensor(), norm])
    if cfg.augment and cfg.model == "vit_b_16":
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    spec["crop_size"],
                    interpolation=interpolation,
                    antialias=spec["antialias"],
                ),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                norm,
            ]
        )
    elif cfg.augment:
        train_tf = transforms.Compose(
            [
                resize,
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                norm,
            ]
        )
    else:
        train_tf = eval_tf
    return train_tf, eval_tf


def make_optimizer(cfg: Config, params):
    name = cfg.optimizer.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9)
    raise ConfigError(f"Unknown optimizer '{cfg.optimizer}'. Use adam, adamw or sgd.")


def run_epoch(
    model, loader, criterion, optimizer, device, train, should_stop, on_batch=None
):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.enable_grad() if train else torch.no_grad():
        for i, (x, y) in enumerate(loader):
            should_stop()
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
            if on_batch:
                on_batch(i + 1, len(loader))
    return total_loss / n, correct / n


def evaluate(model, loader, device, num_classes, should_stop):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            should_stop()
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()
    labels = list(range(num_classes))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    pc, rc, fc, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true),
        "precision": p,
        "recall": r,
        "f1": f,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": [
            {
                "precision": float(a),
                "recall": float(b),
                "f1": float(c),
                "support": int(d),
            }
            for a, b, c, d in zip(pc, rc, fc, sup)
        ],
    }


def run_pipeline(
    dataset_dir,
    cfg: Config,
    run_dir,
    emit=lambda *a, **k: None,
    should_stop=lambda: None,
):

    t0 = time.time()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    try:
        device = resolve_device(cfg.device)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    try:
        emit("stage", name="validate", message="Checking the dataset")
        validate_model_options(cfg.model, cfg.image_size, cfg.classifier)
        if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.lr <= 0 or cfg.adapter_dim < 1:
            raise PipelineError("epochs, batch_size and lr must be positive.")
        if cfg.training_mode not in {"adapter", "finetune"}:
            raise PipelineError("training_mode must be 'adapter' or 'finetune'.")
        if cfg.val_split + cfg.test_split >= 0.8:
            raise PipelineError("val_split + test_split must be below 0.8.")
        root = find_dataset_root(dataset_dir)
        should_stop()

        emit("stage", name="split", message="Splitting into train / validation / test")
        train_items, val_items, test_items, classes, counts = load_splits(
            root, cfg, emit
        )
        emit(
            "log",
            message=f"{sum(counts.values())} images, {len(classes)} classes: {', '.join(classes)}",
        )
        if not train_items:
            raise PipelineError("Not enough images left for training after splitting.")
        emit(
            "log",
            message=f"train {len(train_items)} | val {len(val_items)} | test {len(test_items)}",
        )
        weights = get_weights(cfg.model, cfg.pretrained)
        preprocessing = preprocessing_spec(cfg, weights)
        train_tf, eval_tf = make_transforms(cfg, preprocessing=preprocessing)
        kw = dict(
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        train_dl = DataLoader(
            ImageListDataset(train_items, train_tf),
            shuffle=True,
            drop_last=len(train_items) > cfg.batch_size,
            **kw,
        )
        val_dl = DataLoader(ImageListDataset(val_items, eval_tf), **kw)
        test_dl = DataLoader(ImageListDataset(test_items, eval_tf), **kw)

        emit("stage", name="build", message=f"Building {cfg.model}")
        model, used_weights, actual_training_mode = build_model(
            cfg.model,
            len(classes),
            cfg.pretrained,
            cfg.training_mode,
            cfg.adapter_dim,
            classifier=cfg.classifier,
            mlp_activation=cfg.mlp_activation,
            classifier_bias=cfg.classifier_bias,
            mlp_hidden=cfg.mlp_hidden,
            mlp_dropout=cfg.mlp_dropout,
            log=lambda m: emit("log", message=m),
        )
        model.to(device)
        criterion = nn.CrossEntropyLoss()
        trainable = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        optimizer = make_optimizer(cfg, trainable)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs
        )
        emit("log", message=f"Device: {device}")
        emit(
            "log",
            message=f"Trainable parameters: {sum(p.numel() for p in trainable):,}",
        )

        emit("stage", name="train", message="Training")
        best_acc, best_state, history = -1.0, None, []
        last_push = [0.0]
        for epoch in range(1, cfg.epochs + 1):
            e0 = time.time()

            def on_batch(i, n, epoch=epoch):
                now = time.time()
                if now - last_push[0] > 0.5 or i == n:
                    last_push[0] = now
                    emit("progress", value=((epoch - 1) + i / n) / cfg.epochs)

            tr_loss, tr_acc = run_epoch(
                model,
                train_dl,
                criterion,
                optimizer,
                device,
                True,
                should_stop,
                on_batch,
            )
            va_loss, va_acc = run_epoch(
                model, val_dl, criterion, None, device, False, should_stop
            )
            scheduler.step()
            rec = {
                "epoch": epoch,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": va_loss,
                "val_acc": va_acc,
                "seconds": time.time() - e0,
            }
            history.append(rec)
            emit("epoch", record=rec)
            emit(
                "log",
                message=f"epoch {epoch}/{cfg.epochs}  train_loss {tr_loss:.4f}  "
                f"val_loss {va_loss:.4f}  val_acc {va_acc:.3f}",
            )
            if va_acc > best_acc:
                best_acc = va_acc
                best_state = {
                    name: tensor.detach().to("cpu", copy=True)
                    for name, tensor in model.state_dict().items()
                }

        emit(
            "stage",
            name="evaluate",
            message="Evaluating the best model on the test set",
        )
        model.load_state_dict(best_state)
        torch.save(
            {
                "state_dict": best_state,
                "classes": classes,
                "config": asdict(cfg),
                "actual_training_mode": actual_training_mode,
                "weights": str(used_weights) if used_weights is not None else None,
                "preprocessing": preprocessing,
            },
            run_dir / "best.pt",
        )
        test = evaluate(model, test_dl, device, len(classes), should_stop)
        for c, m in zip(classes, test["per_class"]):
            m["class"] = c

        result = {
            "config": asdict(cfg),
            "classes": classes,
            "class_counts": counts,
            "splits": {
                "train": len(train_items),
                "val": len(val_items),
                "test": len(test_items),
            },
            "history": history,
            "best_val_acc": best_acc,
            "test": test,
            "device": str(device),
            "weights": str(used_weights) if used_weights is not None else None,
            "actual_training_mode": actual_training_mode,
            "preprocessing": preprocessing,
            "total_seconds": time.time() - t0,
        }
        (run_dir / "result.json").write_text(json.dumps(result, indent=2))
        emit("progress", value=1.0)
        return result

    except (PipelineError, ConfigError, Cancelled):
        raise
    except torch.cuda.OutOfMemoryError:
        raise PipelineError(
            "The GPU ran out of memory. Lower the batch size or image size, "
            "or pick a smaller model."
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise PipelineError(
                "The machine ran out of memory. Lower the batch size or image size, "
                "or pick a smaller model."
            )
        raise PipelineError(f"Training failed: {e}")
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
