"""Discover image classification sources and map flat annotation records."""
import csv
import json
import math
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit


class PipelineError(Exception):
    pass


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
COLUMN_NAMES = {
    "image": ("image_path", "filename", "file_name", "image_id", "image", "filepath", "path", "name"),
    "label": ("label", "class", "category", "target", "diagnosis", "dx", "grade (glas)", "grade"),
    "split": ("split", "partition", "subset"),
    "group": ("patient_id", "patient id", "patient", "subject_id", "subject id", "case_id", "lesion_id"),
}


def is_mask(path):
    return (path.stem.lower().endswith(("_anno", "_mask", "_seg", "_annotation"))
            or path.parent.name.lower() in {"masks", "annotations", "ground_truth"})


def visible(path, root):
    return not any(p.startswith((".", "__")) for p in path.relative_to(root).parts)


def suggestion(fields, role):
    names = {f.strip().lower(): f for f in fields}
    return next((names[k] for k in COLUMN_NAMES[role] if k in names), "")


@contextmanager
def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".json":
            rows = json.load(stream)
            if isinstance(rows, dict):
                rows = rows.get("records")
            if not isinstance(rows, list) or not rows or not all(
                isinstance(row, dict) and all(not isinstance(v, (dict, list)) for v in row.values())
                for row in rows
            ):
                raise PipelineError("Use a JSON array of flat image records or a records array.")
            fields = list(rows[0])
            records = ({k: str(v) if v is not None else "" for k, v in row.items()} for row in rows)
        else:
            reader = csv.DictReader(stream)
            fields, records = reader.fieldnames or [], reader
        if not fields or len(fields) != len(set(fields)) or any(not f.strip() for f in fields):
            raise PipelineError(f"{path.name} needs unique, nonempty column names.")
        yield fields, records


def schema(path, root):
    with read_table(path) as (fields, records):
        sample = [[(row.get(f) or "")[:100] for f in fields] for row in islice(records, 3)]
    return dict(file=path.relative_to(root).as_posix(), fields=fields, sample=sample,
                suggested={key: suggestion(fields, key) for key in COLUMN_NAMES})


def discover(source):
    from .pipeline import cifar_format, find_dataset_root
    path = Path(source).resolve()
    root = path.parent if path.is_file() else path
    tables, warnings = [], []
    images = masks = 0
    extensions = Counter()
    for item in (root.rglob("*") if path.is_dir() else [path]):
        if not visible(item, root) or not item.is_file() or item.is_symlink():
            continue
        ext = item.suffix.lower()
        if ext in IMG_EXT:
            images += 1
            masks += int(is_mask(item))
            extensions[ext] += 1
        elif ext in {".csv", ".json"} or (not ext and "metadata" in item.name.lower()):
            try:
                tables.append(schema(item, root))
            except (ValueError, csv.Error, PipelineError) as exc:
                if path.is_file():
                    raise
                warnings.append(f"Skipped {item.name}: {exc}")
    tables.sort(key=lambda t: t["file"])
    try:
        detected = find_dataset_root(path)
    except PipelineError:
        detected = None
    selected = ""
    if detected and detected.is_file():
        selected = detected.relative_to(root).as_posix()
    elif detected and cifar_format(detected):
        return dict(kind="CIFAR batches", tables=[], selected="", warnings=[], images=0,
                    masks=0, extensions=[])
    elif len(tables) == 1 and (not detected or not any(
        d.is_dir() and visible(d, detected) for d in detected.iterdir()
    ) or all(tables[0]["suggested"][k] for k in ("image", "label"))):
        selected = tables[0]["file"]
    if selected:
        kind = "Image annotations"
    elif tables:
        kind = "Check the annotation selection"
    elif images and not any(d.is_dir() and visible(d, detected) for d in detected.iterdir()):
        kind = "Unlabelled images"
        warnings.append("Supply a CSV or JSON label table, or place images in class folders to train.")
    else:
        kind = "Class folders or supplied splits"
    return dict(kind=kind, tables=tables, selected=selected, warnings=warnings,
                images=images, masks=masks, extensions=sorted(extensions))


def group_partitions(records, indices, cfg, explicit):
    """Keep groups intact even when a patient has images of both classes."""
    partitions = {}
    assignments = {}
    for image, label, split, group in records:
        key = split if explicit else "train"
        if assignments.setdefault(group, key) != key:
            raise PipelineError("A group appears in multiple supplied splits. Choose automatic splits or fix the table.")
        partitions.setdefault(key, []).append((image, indices[label], group))
    if "train" not in partitions:
        raise PipelineError("A training partition is required.")
    if cfg.k_folds:
        raise PipelineError("Turn off K-fold validation when grouping images to avoid splitting a group across folds.")
    for key, fraction in (("test", cfg.test_split), ("val", cfg.val_split)):
        if key in partitions:
            continue
        items = partitions["train"]
        groups = [item[2] for item in items]
        totals = Counter(item[1] for item in items)
        if len(set(groups)) < 2:
            raise PipelineError(f"Too few distinct groups for {key}.")
        if not explicit and key == "val":
            fraction /= 1 - cfg.test_split
        best = None
        splitter = GroupShuffleSplit(500, test_size=min(len(set(groups))-1,
                                     max(1, math.ceil(len(set(groups))*fraction))), random_state=cfg.seed)
        for keep, held in splitter.split(items, groups=groups):
            counts = Counter(items[i][1] for i in held)
            if any(not 0 < counts[c] < totals[c] for c in indices.values()):
                continue
            if key == "test" and "val" not in partitions:
                if any(len({groups[i] for i in keep if items[i][1] == c}) < 2 for c in indices.values()):
                    continue
            score = sum(abs(counts[c] - totals[c]*fraction) for c in totals)
            if best is None or score < best[0]:
                best = score, keep, held
        if best is None:
            raise PipelineError(f"Could not include every class in {key} with separate groups. Check group counts and split fractions.")
        partitions["train"] = [items[i] for i in best[1]]
        partitions[key] = [items[i] for i in best[2]]
    result = []
    for key in ("train", "val", "test"):
        if len({y for _, y, _ in partitions[key]}) != len(indices):
            raise PipelineError(f"The {key} split needs examples of every class.")
        result.append([(image, y) for image, y, _ in partitions[key]])
    return result
