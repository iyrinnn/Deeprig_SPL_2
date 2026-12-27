import csv
import json
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deeprig.app import main, pipeline


def bmp():
    buf = BytesIO()
    Image.new("RGB", (16, 14), "red").save(buf, format="BMP")
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["zip", "folder"])
def test_warwick_style_import(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(main, "UPLOADS", tmp_path)
    client = TestClient(main.app)
    files = {}
    rows = ["name,patient ID, grade (GlaS), other grade"]
    for patient in range(8):
        for label in ("benign", "malignant"):
            name = f"{patient}_{label}"
            rows.append(f"{name},{patient}, {label}, extra")
            files[f"Warwick/{name}.bmp"] = bmp()
            files[f"Warwick/{name}_anno.bmp"] = bmp()
    files["Warwick/Grade.csv"] = "\r".join(rows).encode()
    files["__MACOSX/Warwick/._Grade.csv"] = b"unrelated"
    if mode == "zip":
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        upload = {"dataset": ("slides.zip", buf.getvalue())}
    else:
        upload = [("folder", pair) for pair in files.items()]
    response = client.post("/api/datasets/discover", files=upload)
    assert response.status_code == 200, response.text
    info = response.json()
    assert (info["images"], info["masks"]) == (32, 16)
    assert len(info["tables"]) == 1
    suggestions = info["tables"][0]["suggested"]
    assert suggestions["label"] == " grade (GlaS)"
    assert suggestions["group"] == "patient ID"
    settings = dict(annotation_file=info["selected"], image_column=suggestions["image"],
                    label_column=suggestions["label"], group_column=suggestions["group"])
    preview = client.post("/api/datasets/analyze", data=dict(
        model="resnet18", dataset_path=info["path"], **settings))
    assert preview.status_code == 200, preview.text
    assert preview.json()["class_counts"] == {"benign": 8, "malignant": 8}
    cfg = pipeline.Config(**settings)
    root = pipeline.find_dataset_root(info["path"], cfg)
    parts = pipeline.load_splits(root, cfg, lambda *a, **kw: None)
    groups = [{p.name.split("_")[0] for p, _ in subset} for subset in parts[:3]]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 8
    assert all(not p.stem.endswith("_anno") for subset in parts[:3] for p, _ in subset)


def test_arbitrary_table_and_custom_mapping(tmp_path):
    rows = []
    for idx in range(12):
        (tmp_path / f"{idx}.bmp").write_bytes(bmp())
        rows.append({"source": idx, "finding": idx % 2, "donor": idx // 2})
    (tmp_path / "data.json").write_text(json.dumps({"records": rows}))
    (tmp_path / "extra.csv").write_text("a,b\n1,2\n")
    client = TestClient(main.app)
    info = client.post("/api/datasets/discover", data={"dataset_path": str(tmp_path)}).json()
    assert len(info["tables"]) == 2
    data = dict(model="resnet18", dataset_path=str(tmp_path), annotation_file="data.json",
                image_column="source", label_column="finding", group_column="donor",
                image_extension=".bmp")
    response = client.post("/api/datasets/analyze", data=data)
    assert response.status_code == 200, response.text
    assert response.json()["class_counts"] == {"0": 6, "1": 6}
    data["annotation_file"] = "../other.csv"
    assert client.post("/api/datasets/analyze", data=data).status_code == 400


def test_reject_overlapping_groups_and_unsafe_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOADS", tmp_path)
    client = TestClient(main.app)
    response = client.post("/api/datasets/discover", files={"folder": ("../bad.bmp", bmp())})
    assert response.status_code == 400
    path = tmp_path / "labels.csv"
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "label", "patient", "split"])
        for split in ("train", "val", "test"):
            for label in ("A", "B"):
                name = split + label + ".bmp"
                (tmp_path / name).write_bytes(bmp())
                writer.writerow([name, label, "same", split])
    with pytest.raises(pipeline.PipelineError, match="multiple supplied splits"):
        pipeline.inspect_dataset(path, pipeline.Config(group_column="patient"))
