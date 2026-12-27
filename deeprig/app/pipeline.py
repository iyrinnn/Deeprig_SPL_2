"""The whole experiment pipeline in one place:
validate -> split -> build model -> train -> evaluate.

Only `dataset_dir` and `model` are required. Everything else has a default.
"""
import csv
import json
import math
import random
import re
import time
import zipfile
from collections import Counter
from dataclasses import asdict, replace
from statistics import median
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.transforms import functional as TF

from .configuration import Config
from .hardware import resolve_device
from .mil import ClamHead
from .models import (
    VIT_MIL_CLASSIFIERS,
    ConfigError,
    FeatureClassifier,
    build_model,
    get_weights,
    validate_model_options,
    validate_training_strategy,
)

from .importer import (
    IMG_EXT, COLUMN_NAMES, PipelineError, group_partitions, is_mask,
    read_table, suggestion, visible,
)

MIN_PER_CLASS = 5
SPLIT_FOLDER_NAMES = {"train", "val", "valid", "validation", "test"}


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- data
def csv_column(fields, selected, role):
    if selected == "__none__" and role in {"group", "split"}:
        return None
    if selected:
        if selected not in fields:
            raise PipelineError(f"CSV has no column '{selected}'. Available: {', '.join(fields)}")
        return selected
    matches = [field for field in fields if field.strip().lower() in COLUMN_NAMES[role]]
    if role == "image" and len(matches) > 1:
        matches = [f for f in matches if f.strip().lower() != "name"]
    if len(matches) > 1:
        raise PipelineError(f"Choose a {role} column in CSV settings: {', '.join(matches)}")
    return next(iter(matches), None)


def cifar_format(root):
    for kind in (CIFAR10, CIFAR100):
        if (root / kind.meta["filename"]).is_file() and (root / kind.train_list[0][0]).is_file():
            return kind
    return None


def label_tables(folder):
    tables = []
    for file in sorted(folder.iterdir()):
        if not visible(file, folder) or not file.is_file() or not (file.suffix.lower() == ".csv" or
                                     (not file.suffix and "metadata" in file.name.lower())):
            continue
        with file.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            fields = {v.strip().lower() for v in next(csv.reader(stream), [])}
        if fields.intersection(COLUMN_NAMES["image"]) and fields.intersection(COLUMN_NAMES["label"]):
            tables.append(file)
    return tables


def table_role(file):
    tokens = set(re.split(r"[^a-z0-9]+", file.stem.lower()))
    if "test" in tokens:
        return "test"
    if tokens & {"training", "train", "metadata"}:
        return "train"
    return None


class ImageArchive:
    def __init__(self, path):
        self.path = path
        self.handle = None

    def image(self, member):
        if self.handle is None:
            self.handle = zipfile.ZipFile(self.path)
        with self.handle.open(member) as stream, Image.open(stream) as image:
            return image.convert("RGB")

    def __getstate__(self):
        return {"path": self.path, "handle": None}


def load_table_bundle(root, tables, cfg, emit):
    # Join label IDs against loose images first, then against image archive members.
    index = {}
    def add(name, source):
        for key in (name.name, name.stem):
            index[key] = None if key in index else source

    for file in root.rglob("*"):
        if file.suffix.lower() in IMG_EXT and file.is_file():
            add(file, file)
    loose = set(index)
    for archive in sorted(root.glob("*.zip")):
        source = ImageArchive(archive)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                name = Path(member)
                if (name.suffix.lower() in IMG_EXT and "__MACOSX" not in name.parts
                        and not name.name.startswith(".") and name.stem not in loose):
                    add(name, (source, member))

    records = {"train": [], "test": []}
    seen = set()
    for table in tables:
        role = table_role(table)
        missing = []
        with table.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            image_key = csv_column(reader.fieldnames, cfg.image_column, "image")
            label_key = csv_column(reader.fieldnames, cfg.label_column, "label")
            for row in reader:
                key = row[image_key].strip()
                label = row[label_key].strip()
                if not key or not label:
                    raise PipelineError(f"{table.name} line {reader.line_num}: missing image ID or label.")
                if key not in index and role == "test":
                    missing.append(key)
                    continue
                item = index.get(key)
                if item is None or item in seen:
                    raise PipelineError(f"{table.name} line {reader.line_num}: missing, ambiguous or repeated image {key}.")
                seen.add(item)
                records[role].append((item, label, row.get("lesion_id") or key))
        if missing:
            emit("log", message=f"{table.name}: excluded {len(missing)} missing test images: {', '.join(missing[:8])}.")
    classes = sorted({label for _, label, _ in records["train"]})
    if len(classes) < 2 or set(classes) != {label for _, label, _ in records["test"]}:
        raise PipelineError("Training and available test images must cover the same classes.")
    rng = random.Random(cfg.seed)
    train, val, test = [], [], []
    counts = Counter()
    group_labels = {}
    for _, label, group in records["train"]:
        if group_labels.setdefault(group, label) != label:
            raise PipelineError(f"Conflicting class labels for group {group}.")
    for i, label in enumerate(classes):
        groups = sorted(group for group, cls in group_labels.items() if cls == label)
        if len(groups) < 2:
            raise PipelineError(f"Need two training groups for {label} to create validation.")
        validation = set(rng.sample(groups, min(len(groups)-1, max(1, round(cfg.val_split * len(groups))))))
        for item, cls, group in records["train"]:
            if cls == label:
                (val if group in validation else train).append((item, i))
                counts[label] += 1
    for item, label, group in records["test"]:
        test.append((item, classes.index(label)))
        counts[label] += 1
    emit("log", message="Matched training and test metadata to images. Validation comes from training groups.")
    return train, val, test, classes, dict(counts)
def find_dataset_root(path, cfg=None) -> Path:
    p = Path(path)
    if cfg and cfg.annotation_file:
        base = p.parent if p.is_file() else p
        table = (base / cfg.annotation_file).resolve()
        if (not table.is_relative_to(base.resolve()) or not table.is_file()
                or (p.is_file() and table != p.resolve())
                or not (table.suffix.lower() in {".csv", ".json"} or
                        (not table.suffix and "metadata" in table.name.lower()))):
            raise PipelineError("Select an annotation file inside this dataset.")
        return table
    if p.is_file() and p.suffix.lower() in {".csv", ".json"}:
        return p
    if not p.is_dir():
        raise PipelineError(f"Dataset folder not found: {p}")
    for _ in range(4):  # unwrap zips that contain one wrapper folder
        subdirs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith(("__", "."))]
        files = [f for f in p.iterdir() if f.suffix.lower() in IMG_EXT]
        if cifar_format(p):
            return p
        tables = label_tables(p)
        roles = [table_role(file) for file in tables]
        if len(tables) == 2 and set(roles) == {"train", "test"}:
            return p
        if len(tables) == 1:
            if roles == ["test"]:
                raise PipelineError(f"{tables[0].name} provides test labels only. Include labeled training images.")
            return tables[0]
        if len(tables) > 1:
            raise PipelineError("Multiple label tables found. Select an explicit split manifest in Dataset path.")
        # Unwrap only if the single folder is a wrapper (it holds class folders, not images).
        if len(subdirs) == 1 and subdirs[0].name.lower() not in SPLIT_FOLDER_NAMES and not files and (any(x.is_dir() for x in subdirs[0].iterdir()) or cifar_format(subdirs[0]) or list(subdirs[0].glob("*.csv"))):
            p = subdirs[0]
        else:
            break
    return p


def collect_items(root: Path, emit, minimum=MIN_PER_CLASS, exclude_masks=True):
    subdirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(("__", ".")))
    if {d.name.lower() for d in subdirs} & SPLIT_FOLDER_NAMES:
        raise PipelineError(
            "Use class folders directly, or provide exactly train/, val/ and test/ "
            "with the same class folders in each."
        )
    if not subdirs and any(f.suffix.lower() in IMG_EXT for f in root.iterdir()):
        raise PipelineError("These images have no class folders. Select their label CSV and set Image directory, or put each class in its own "
                            "folder, e.g. dataset/cats/*.jpg and dataset/dogs/*.jpg.")
    items, classes, bad = [], [], 0
    for d in subdirs:
        files = sorted(f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT
                       and visible(f, root) and not (exclude_masks and is_mask(f)))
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
    small = [c for c, n in counts.items() if n < minimum]
    if small:
        raise PipelineError(f"Each class needs at least {minimum} images. Too few in: {', '.join(small)}")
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


def complete_splits(partitions, classes, cfg):
    if not partitions.get("train"):
        raise PipelineError("The dataset needs labeled training images. An evaluation split alone cannot train a model.")
    for split, items in partitions.items():
        if len({index for _, index in items}) != len(classes):
            raise PipelineError(f"The {split} split needs examples of every class.")
    rng = random.Random(cfg.seed)
    for missing, fraction in (("test", cfg.test_split), ("val", cfg.val_split)):
        if missing in partitions:
            continue
        kept, held_out = [], []
        for label in range(len(classes)):
            candidates = [item for item in partitions["train"] if item[1] == label]
            rng.shuffle(candidates)
            cut = max(1, round(len(candidates) * fraction))
            if cut >= len(candidates):
                raise PipelineError(f"Too few training examples of {classes[label]} to create a {missing} split.")
            held_out.extend(candidates[:cut])
            kept.extend(candidates[cut:])
        partitions["train"], partitions[missing] = kept, held_out
    return partitions["train"], partitions["val"], partitions["test"]


def load_manifest(path, cfg, emit):
    records = []
    seen = set()
    aliases = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
    with read_table(path) as (fields, reader):
        img_key = csv_column(fields, cfg.image_column, "image")
        label_key = csv_column(fields, cfg.label_column, "label")
        split_key = csv_column(fields, cfg.split_column, "split")
        group_key = csv_column(fields, cfg.group_column, "group") if cfg.group_column else None
        if not cfg.group_column:
            group_key = next((k for k in fields if k.strip().lower() == "lesion_id"), None)
            if not group_key and suggestion(fields, "label").strip().lower() == "grade (glas)":
                group_key = suggestion(fields, "group")
        if img_key and img_key == label_key:
            raise PipelineError("Choose different image and label columns.")
        if cfg.image_extension and cfg.image_extension.lower() not in IMG_EXT:
            raise PipelineError("Unsupported image extension.")
        if not img_key or not label_key:
            raise PipelineError("Select the image and label columns in the dataset wizard. "
                                f"Available columns: {', '.join(fields)}")
        explicit = bool(split_key)
        base = Path(cfg.image_root).expanduser().resolve() if cfg.image_root else path.parent
        if not base.is_dir():
            raise PipelineError(f"Image directory not found: {base}")
        image_index = None
        for line, row in enumerate(reader, 2):
            name = (row.get(img_key) or "").strip()
            label = (row.get(label_key) or "").strip()
            if cfg.exclude_masks and is_mask(Path(name)):
                continue
            if name and cfg.image_extension and Path(name).suffix.lower() not in IMG_EXT:
                name += cfg.image_extension
            split = aliases.get((row.get(split_key) or "").strip().lower())
            if not name or not label or (explicit and not split):
                raise PipelineError(f"Annotation row {line}: missing path, label, or invalid split.")
            image = (base / name).resolve()
            if not image.is_file() and Path(name).name == name:
                if image_index is None:
                    image_index = {}
                    for candidate in base.rglob("*"):
                        if candidate.suffix.lower() in IMG_EXT and candidate.is_file() and visible(candidate, base) and not (cfg.exclude_masks and is_mask(candidate)):
                            for key in (candidate.name, candidate.stem):
                                image_index[key] = None if key in image_index else candidate.resolve()
                if name in image_index and image_index[name] is None:
                    raise PipelineError(f"Annotation row {line}: ambiguous image {name}. Use a relative path.")
                image = image_index.get(name, image)
            if cfg.exclude_masks and is_mask(image):
                continue
            if image in seen:
                raise PipelineError(f"Annotation row {line}: duplicate image {name}.")
            if image.suffix.lower() not in IMG_EXT or not image.is_file():
                raise PipelineError(f"Annotation row {line}: image missing or unsupported: {name}")
            try:
                with Image.open(image) as source:
                    source.verify()
            except (OSError, ValueError, SyntaxError) as exc:
                raise PipelineError(f"Annotation row {line}: unreadable image {name}.") from exc
            seen.add(image)
            group = (row.get(group_key) or "").strip() if group_key else ""
            if group_key and not group:
                raise PipelineError(f"Annotation row {line}: missing group identifier.")
            records.append((image, label, split, group or name))

    counts = Counter(label for _, label, _, _ in records)
    classes = sorted(counts)
    if len(classes) < 2:
        raise PipelineError("An image manifest needs at least two classes.")
    indices = {label: i for i, label in enumerate(classes)}
    if group_key:
        train, val, test = group_partitions(records, indices, cfg, explicit)
        emit("log", message=f"Kept {len({r[3] for r in records})} groups from {group_key.strip()} separate across train, validation and test.")
    elif explicit:
        partitions = {}
        for image, label, split, _ in records:
            partitions.setdefault(split, []).append((image, indices[label]))
        train, val, test = complete_splits(partitions, classes, cfg)
        emit("log", message=f"Using splits recorded in {path.name}.")
    else:
        if min(counts.values()) < MIN_PER_CLASS:
            raise PipelineError(f"Automatic splitting needs at least {MIN_PER_CLASS} images per class.")
        items = [(image, indices[label]) for image, label, _, _ in records]
        train, val, test = stratified_split(items, len(classes), cfg.val_split, cfg.test_split, cfg.seed)
        emit("log", message=f"Splitting {path.name} with seed {cfg.seed}.")
    return train, val, test, classes, dict(counts)


def load_splits(root, cfg, emit):
    kind = cifar_format(root) if root.is_dir() else None
    if kind:
        # torchvision checks the official batch and metadata hashes before decoding.
        class LocalBatches(kind):
            base_folder = root.name
        try:
            training = LocalBatches(root.parent, train=True)
            testing = LocalBatches(root.parent, train=False)
        except RuntimeError as exc:
            raise PipelineError(f"Incomplete or damaged {kind.__name__} Python batches.") from exc
        rng = random.Random(cfg.seed)
        train, val = [], []
        for label in range(len(training.classes)):
            indices = [i for i, target in enumerate(training.targets) if target == label]
            rng.shuffle(indices)
            cut = max(1, round(len(indices) * cfg.val_split))
            val.extend((training.data[i], label) for i in indices[:cut])
            train.extend((training.data[i], label) for i in indices[cut:])
        test = list(zip(testing.data, testing.targets))
        counts = Counter(training.targets) + Counter(testing.targets)
        emit("log", message=f"Reading {kind.__name__} batches directly; preserving the official test split.")
        return train, val, test, training.classes, {c: counts[i] for i, c in enumerate(training.classes)}
    if root.is_file():
        return load_manifest(root, cfg, emit)
    tables = label_tables(root)
    if len(tables) == 2 and {table_role(file) for file in tables} == {"train", "test"}:
        return load_table_bundle(root, tables, cfg, emit)
    folders = {d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(("__", "."))}
    if any(name.lower() in SPLIT_FOLDER_NAMES for name in folders):
        partitions = {}
        counts = Counter()
        classes = None
        for folder in sorted(folders):
            key = folder.lower()
            if key not in SPLIT_FOLDER_NAMES:
                raise PipelineError(f"Unexpected folder beside dataset splits: {folder}. Select the split dataset root.")
            split = "val" if key in {"val", "valid", "validation"} else key
            if split in partitions:
                raise PipelineError(f"More than one folder represents {split}.")
            items, names, sizes = collect_items(root / folder, emit, minimum=1, exclude_masks=cfg.exclude_masks)
            if classes is not None and classes != names:
                raise PipelineError("All split folders must have the same classes.")
            classes = names
            counts.update(sizes)
            partitions[split] = items
        train, val, test = complete_splits(partitions, classes, cfg)
        emit("log", message="Preserved supplied dataset splits; derived missing splits from training images.")
        return train, val, test, classes, dict(counts)

    items, classes, counts = collect_items(root, emit, exclude_masks=cfg.exclude_masks)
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
        if isinstance(path, tuple):
            archive, member = path
            return self.transform(archive.image(member)), label
        if not isinstance(path, Path):
            return self.transform(Image.fromarray(path)), label
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def preprocessing_spec(cfg: Config, weights=None):

    validate_model_options(cfg.model, cfg.image_size, cfg.classifier)
    if cfg.patch_mode in {"grid", "global_local"}:
        preset = (weights or get_weights(cfg.model)).transforms()
        return {
            "version": 2,
            "policy": "global_local" if cfg.patch_mode == "global_local" else "grid_letterbox",
            "color_mode": "RGB",
            "tile_size": cfg.image_size,
            "grid": [cfg.grid_rows, cfg.grid_cols],
            "mean": list(preset.mean),
            "std": list(preset.std),
            "interpolation": preset.interpolation.value,
            "antialias": preset.antialias,
            "fill": [round(channel * 255) for channel in preset.mean],
        }
    if cfg.model == "vit_b_16":
        preset = (weights or get_weights(cfg.model)).transforms()
        if cfg.patch_mode == "auto" and cfg.classifier in VIT_MIL_CLASSIFIERS:
            return {
                "version": 1,
                "policy": "vit_quadrant_letterbox",
                "color_mode": "RGB",
                "tile_size": preset.crop_size[0],
                "grid": [2, 2],
                "fill": [round(channel * 255) for channel in preset.mean],
                "mean": list(preset.mean),
                "std": list(preset.std),
                "interpolation": preset.interpolation.value,
                "antialias": preset.antialias,
            }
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


class GridTransform:
    def __init__(self, spec, augment=False):
        self.global_local = spec["policy"] == "global_local"
        self.size = spec["tile_size"]
        self.rows, self.cols = spec["grid"]
        self.norm = transforms.Normalize(spec["mean"], spec["std"])
        self.interpolation = transforms.InterpolationMode(spec["interpolation"])
        self.antialias = spec["antialias"]
        self.fill = tuple(spec["fill"])
        self.flip = transforms.RandomHorizontalFlip() if augment else None

    def _letterbox(self, patch):
        ratio = self.size / max(patch.size)
        w, h = (max(1, round(length * ratio)) for length in patch.size)
        tile = TF.resize(
            patch, [h, w], self.interpolation, antialias=self.antialias
        )
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(tile, ((self.size - w) // 2, (self.size - h) // 2))
        return self.norm(TF.to_tensor(canvas))

    def __call__(self, image):
        image = image.convert("RGB")
        if self.flip is not None:
            image = self.flip(image)
        tiles = [self._letterbox(image)] if self.global_local else []
        width, height = image.size
        if width < self.cols or height < self.rows:
            image = TF.pad(
                image,
                [0, 0, max(0, self.cols - width), max(0, self.rows - height)],
                padding_mode="edge",
            )
            width, height = image.size
        xs = [i * width // self.cols for i in range(self.cols + 1)]
        ys = [i * height // self.rows for i in range(self.rows + 1)]
        for row in range(self.rows):
            for column in range(self.cols):
                patch = image.crop((xs[column], ys[row], xs[column + 1], ys[row + 1]))
                tiles.append(self._letterbox(patch))
        return torch.stack(tiles)


def make_transforms(cfg: Config, weights=None, preprocessing=None):
    validate_model_options(cfg.model, cfg.image_size, cfg.classifier)
    spec = (
        preprocessing if preprocessing is not None else preprocessing_spec(cfg, weights)
    )
    grid = cfg.patch_mode in {"grid", "global_local"}
    if spec.get("version") != (2 if grid else 1) or spec.get("color_mode") != "RGB":
        raise ConfigError("Unsupported checkpoint preprocessing version or color mode.")
    vit_mil = (
        cfg.patch_mode == "auto"
        and cfg.model == "vit_b_16"
        and cfg.classifier in VIT_MIL_CLASSIFIERS
    )
    if grid or spec.get("policy") in {"grid_letterbox", "vit_quadrant_letterbox", "global_local"}:
        expected = "grid_letterbox" if grid else "vit_quadrant_letterbox"
        if cfg.patch_mode == "global_local":
            expected = "global_local"
        if (
            not (grid or vit_mil)
            or spec.get("policy") != expected
            or spec.get("tile_size") != cfg.image_size
            or spec.get("grid") != list(cfg.grid)
        ):
            raise ConfigError(
                "Tile preprocessing does not match the saved configuration."
            )
        eval_tf = GridTransform(spec)
        train_tf = GridTransform(spec, augment=True) if cfg.augment else eval_tf
        return train_tf, eval_tf
    if vit_mil:
        raise ConfigError(
            "ViT MIL requires the saved quadrant tile preprocessing policy."
        )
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


def budget_grid(sizes, budget):
    """Maximize the shorter tile side's use of a square encoder under a view limit."""
    aspect = median(w / h for w, h in sizes)
    # Minimize the longest source edge after normalizing source height to one.
    # Break ties by using fewer views to avoid unnecessary encoder calls.
    candidates = ((r, c) for r in range(1, min(32, budget) + 1)
                  for c in range(1, min(32, budget // r) + 1) if r * c >= 2)
    return min(candidates, key=lambda rc: (max(1 / rc[0], aspect / rc[1]), rc[0] * rc[1]))


def analyze_splits(parts, cfg):
    train, val, test, classes, counts = parts
    if not train or not val or not test:
        raise PipelineError(
            "Training, validation and test splits must all contain images."
        )
    distribution = {}
    for name, items in (("train", train), ("val", val), ("test", test)):
        frequencies = Counter(label for _, label in items)
        distribution[name] = [frequencies[i] for i in range(len(classes))]
        if min(distribution[name]) == 0:
            raise PipelineError(f"The {name} split needs examples of every class.")
    # Only inspect training image sizes. No evaluation images influence the configuration.
    sample = random.Random(cfg.seed).sample(train, min(64, len(train)))
    sizes = []
    for source, _ in sample:
        if isinstance(source, Path):
            with Image.open(source) as image:
                sizes.append(image.size)
        elif isinstance(source, tuple):
            archive, member = source
            with (
                zipfile.ZipFile(archive.path) as z,
                z.open(member) as f,
                Image.open(f) as image,
            ):
                sizes.append(image.size)
        else:
            sizes.append((source.shape[1], source.shape[0]))
    widths, heights = zip(*sizes)
    warnings = []
    rows, cols = budget_grid(sizes, cfg.local_budget) if cfg.local_budget else cfg.grid
    if cfg.patch_mode == "global_local" and max(max(widths), max(heights)) <= cfg.image_size:
        warnings.append("Sampled images fit the encoder already. Try a whole-image baseline first.")
    if min(widths) < cols or min(heights) < rows:
        warnings.append("Some sampled images need edge padding to fill this grid.")
    if max(distribution["train"]) > 2 * min(distribution["train"]):
        warnings.append(
            "Uneven training classes. Consider balanced loss and validation macro F1."
        )
    return {
        "classes": classes,
        "class_counts": counts,
        "distribution": distribution,
        "splits": {"train": len(train), "val": len(val), "test": len(test)},
        "sample_size": len(sample),
        "width": [min(widths), max(widths)],
        "height": [min(heights), max(heights)],
        "warnings": warnings,
        "grid": [rows, cols],
        "tiles_per_image": rows * cols + int(cfg.patch_mode == "global_local"),
    }


def inspect_dataset(path, cfg):
    messages = []
    parts = load_splits(
        find_dataset_root(path, cfg), cfg, lambda event, message: messages.append(message)
    )
    return {**analyze_splits(parts, cfg), "messages": messages}


def run_epoch(
    model, loader, criterion, optimizer, device, train, should_stop, on_batch=None
):
    model.train(train)
    clam = (
        train
        and isinstance(model, FeatureClassifier)
        and isinstance(model.mil_head, ClamHead)
    )
    total_loss, correct, n = 0.0, 0, 0
    targets, predictions = [], []
    with torch.enable_grad() if train else torch.no_grad():
        for i, (x, y) in enumerate(loader):
            should_stop()
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
                # Keep the final singleton batch. CNN batch norm cannot estimate
                # variance from a single value at 1x1 spatial resolution.
                if x.shape[0] == 1:
                    for layer in model.modules():
                        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                            layer.eval()
            if clam:
                out, instance_loss = model(x, instance_labels=y)
                weight = model.mil_head.bag_loss_weight
                loss = weight * criterion(out, y).mean() + (1 - weight) * instance_loss
            else:
                out = model(x)
                loss = criterion(out, y).mean()
            if train:
                loss.backward()
                optimizer.step()
                if x.shape[0] == 1:
                    model.train()
            else:
                targets.extend(y.cpu().tolist())
                predictions.extend(out.argmax(1).cpu().tolist())
            value = loss.item()
            if not math.isfinite(value):
                raise PipelineError("Non-finite loss. Check the inputs and learning rate.")
            total_loss += value * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
            if on_batch:
                on_batch(i + 1, len(loader))
    if train:
        return total_loss / n, correct / n
    f1 = precision_recall_fscore_support(
        targets, predictions, average="macro", zero_division=0
    )[2]
    return total_loss / n, correct / n, float(f1)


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
        y_true, y_pred, labels=labels, average=None, zero_division=0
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

    cfg.validate()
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
        validate_training_strategy(cfg.training_mode, cfg.pretrained, cfg.classifier)
        if cfg.val_split + cfg.test_split >= 0.8:
            raise PipelineError("val_split + test_split must be below 0.8.")
        if cfg.k_folds not in range(0, 11):
            raise PipelineError("k_folds must be 0 (off) or between 2 and 10.")
        root = find_dataset_root(dataset_dir, cfg)
        should_stop()

        emit("stage", name="split", message="Splitting into train / validation / test")
        parts = load_splits(root, cfg, emit)
        analysis = analyze_splits(parts, cfg)
        if cfg.local_budget:
            rows, cols = analysis["grid"]
            cfg = replace(cfg, grid_rows=rows, grid_cols=cols)
        train_items, val_items, test_items, classes, counts = parts
        for warning in analysis["warnings"]:
            emit("log", message=warning)
        emit("log", message=f"Grid {cfg.grid} · {cfg.tile_count} input(s) per image")
        emit(
            "log",
            message=f"{sum(counts.values())} images, {len(classes)} classes: {', '.join(classes)}",
        )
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
        test_dl = DataLoader(ImageListDataset(test_items, eval_tf), **kw)
        validation_loss = nn.CrossEntropyLoss()
        emit("log", message=f"Device: {device}")
        if cfg.k_folds:
            cv_items = train_items + val_items
            labels = [label for _, label in cv_items]
            if min(Counter(labels).values()) < cfg.k_folds:
                raise PipelineError("Each class needs at least k_folds examples for K fold validation.")
            splitter = StratifiedKFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
            folds = list(splitter.split(range(len(cv_items)), labels))
            emit("log", message=f"Running {cfg.k_folds}-fold stratified validation; test set remains held out.")
        else:
            cv_items = train_items + val_items
            folds = [(list(range(len(train_items))), list(range(len(train_items), len(cv_items))))]
        fold_scores, history, best, best_state = [], [], None, None
        last_push = [0.0]
        for fold_number, (train_indices, val_indices) in enumerate(folds, 1):
            fold_train = [cv_items[i] for i in train_indices]
            fold_val = [cv_items[i] for i in val_indices]
            train_dl = DataLoader(ImageListDataset(fold_train, train_tf), shuffle=True, **kw)
            val_dl = DataLoader(ImageListDataset(fold_val, eval_tf), **kw)
            emit("stage", name="build", message=f"Building {cfg.model} (fold {fold_number}/{len(folds)})")
            model, used_weights, actual_training_mode = build_model(
                cfg.model, len(classes), cfg.pretrained, cfg.training_mode,
                **cfg.model_options(), log=lambda m: emit("log", message=m),
            )
            class_weights = None
            if cfg.loss == "balanced":
                freq = torch.bincount(torch.tensor([y for _, y in fold_train], device=device), minlength=len(classes))
                class_weights = len(fold_train) / (len(classes) * freq.float())
            criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
            model.to(device)
            if cfg.cache_features:
                from .feature_cache import cache_loaders

                train_dl, val_dl = cache_loaders(
                    model, train_dl.dataset, val_dl.dataset, cfg, preprocessing,
                    run_dir.parent / "feature_cache", device, emit, should_stop,
                )
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            optimizer = make_optimizer(cfg, trainable)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
            trainable_count = sum(p.numel() for p in trainable)
            emit("log", message=f"Trainable parameters: {trainable_count:,}")
            emit("stage", name="train", message=f"Training fold {fold_number}/{len(folds)}")
            fold_best_acc = -1.0
            for epoch in range(1, cfg.epochs + 1):
                e0 = time.time()

                def on_batch(i, n, epoch=epoch):
                    now = time.time()
                    if now - last_push[0] > 0.5 or i == n:
                        last_push[0] = now
                        emit("progress", value=((fold_number - 1) * cfg.epochs + epoch - 1 + i / n) / (len(folds) * cfg.epochs))

                tr_loss, tr_acc = run_epoch(
                    model, train_dl, criterion, optimizer, device, True, should_stop, on_batch
                )
                va_loss, va_acc, va_f1 = run_epoch(
                    model, val_dl, validation_loss, None, device, False, should_stop
                )
                if cfg.scheduler == "cosine":
                    scheduler.step()
                rec = {
                    "epoch": epoch,
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                    "val_f1": va_f1,
                    "seconds": time.time() - e0,
                    "fold": fold_number,
                }
                history.append(rec)
                emit("epoch", record=rec)
                emit(
                    "log",
                    message=f"fold {fold_number}/{len(folds)} epoch {epoch}/{cfg.epochs}  train_loss {tr_loss:.4f}  "
                    f"val_loss {va_loss:.4f}  val_acc {va_acc:.3f}",
                )
                fold_best_acc = max(fold_best_acc, va_acc)
                metric = cfg.selection_metric
                if best is None or (
                    rec[metric] < best[metric] if metric == "val_loss"
                    else rec[metric] > best[metric]
                ):
                    best = rec
                    best_state = {
                        name: tensor.detach().to("cpu", copy=True)
                        for name, tensor in model.state_dict().items()
                    }
            fold_scores.append(fold_best_acc)
            if fold_number < len(folds):
                del model

        emit(
            "stage",
            name="evaluate",
            message="Evaluating the best model on the test set",
        )
        selection = {
            "metric": cfg.selection_metric,
            "epoch": best["epoch"],
            "score": best[cfg.selection_metric],
        }
        emit(
            "log",
            message=f"Selected epoch {best['epoch']} by {cfg.selection_metric} = {selection['score']:.4f}",
        )
        model.load_state_dict(best_state)
        torch.save(
            {
                "state_dict": best_state,
                "selection": selection,
                "schema_version": 2,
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
            "best_val_acc": max(fold_scores),
            "selection": selection,
            "analysis": analysis,
            "k_fold_scores": fold_scores if cfg.k_folds else None,
            "test": test,
            "device": str(device),
            "weights": str(used_weights) if used_weights is not None else None,
            "actual_training_mode": actual_training_mode,
            "preprocessing": preprocessing,
            "trainable_parameters": trainable_count,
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
