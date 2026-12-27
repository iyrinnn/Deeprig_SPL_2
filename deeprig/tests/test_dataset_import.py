import csv
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image

from deeprig.app import main, pipeline


def save_image(path: Path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def test_ham10000_manifest_joins_image_ids_and_splits_by_lesion(tmp_path):
    image_root = tmp_path / "photos"
    manifest = tmp_path / "HAM10000_metadata.csv"
    rows = []
    for label, diagnosis in enumerate(("nv", "mel")):
        for group in range(4):
            lesion_id = f"lesion-{label}-{group}"
            for image_num in range(2):
                image_id = f"image-{label}-{group}-{image_num}"
                save_image(
                    image_root / f"{image_id}.jpg",
                    (label * 100, group * 20, image_num * 50),
                )
                rows.append(
                    {
                        "image_id": image_id,
                        "dx": diagnosis,
                        "lesion_id": lesion_id,
                        "patient_id": f"patient-{label}",
                    }
                )
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    cfg = pipeline.Config(
        image_root=str(image_root), val_split=0.25, test_split=0.25, seed=7
    )
    train, val, test, classes, _ = pipeline.load_manifest(
        manifest, cfg, lambda *_args, **_kwargs: None
    )
    assert classes == ["mel", "nv"]
    group_by_image = {
        row["image_id"]: row["lesion_id"] for row in rows
    }
    train_groups = {group_by_image[path.stem] for path, _ in train}
    val_groups = {group_by_image[path.stem] for path, _ in val}
    assert train_groups.isdisjoint(val_groups)
    assert {f"patient-{label}" for _, label in train} & {
        f"patient-{label}" for _, label in val
    }
    assert {label for _, label in train} == {0, 1}
    assert {label for _, label in val} == {0, 1}
    assert {label for _, label in test} == {0, 1}


def test_manifest_preserves_explicit_split_and_resolves_relative_image_paths(tmp_path):
    image_root = tmp_path / "images"
    manifest = tmp_path / "labels.csv"
    rows = []
    for split in ("train", "val", "test"):
        for label in ("cat", "dog"):
            name = f"{split}-{label}.png"
            save_image(image_root / name, (30, 60, 90))
            rows.append(
                {"image_path": name, "label": label, "partition": split}
            )
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    cfg = pipeline.Config(
        image_column="image_path",
        label_column="label",
        split_column="partition",
        image_root=str(image_root),
    )
    train, val, test, classes, _ = pipeline.load_manifest(
        manifest, cfg, lambda *_args, **_kwargs: None
    )
    assert classes == ["cat", "dog"]
    assert {path.name.split("-")[0] for path, _ in train} == {"train"}
    assert {path.name.split("-")[0] for path, _ in val} == {"val"}
    assert {path.name.split("-")[0] for path, _ in test} == {"test"}


def test_create_experiment_persists_csv_settings(tmp_path, monkeypatch):
    manifest = tmp_path / "labels.csv"
    manifest.write_text("image,label\n")
    saved = {}
    submit = Mock()
    monkeypatch.setattr(main.db, "create", lambda **fields: saved.update(fields))
    monkeypatch.setattr(main.worker, "submit", submit)

    response = TestClient(main.app).post(
        "/api/experiments",
        data={
            "model": "resnet18",
            "dataset_path": str(manifest),
            "image_column": "image_id",
            "label_column": "dx",
            "split_column": "partition",
            "image_root": str(tmp_path / "photos"),
        },
    )

    assert response.status_code == 200
    assert {
        key: saved["config"][key]
        for key in ("image_column", "label_column", "split_column", "image_root")
    } == {
        "image_column": "image_id",
        "label_column": "dx",
        "split_column": "partition",
        "image_root": str(tmp_path / "photos"),
    }
    submit.assert_called_once_with(response.json()["id"])


def test_reuse_keeps_selected_upload_and_repairs_old_labels(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(main, "UPLOADS", uploads)
    monkeypatch.setattr(main.db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(main.worker, "submit", Mock())
    main.db.init()
    for run_id in ("first", "second"):
        source = uploads / run_id / "data"
        source.mkdir(parents=True)
        main.db.create(id=run_id, dataset_dir=str(source), dataset_name="photos.zip")

    selected = str(uploads / "first" / "data")
    main.db.create(id="old", dataset_dir=selected, dataset_name="data")
    main.db.init()
    assert main.db.get("old")["dataset_name"] == "photos.zip"

    client = TestClient(main.app)
    response = client.post(
        "/api/experiments", data={"model": "resnet18", "dataset_path": selected}
    )
    assert response.status_code == 200
    saved = main.db.get(response.json()["id"])
    assert saved["dataset_dir"] == selected
    assert saved["dataset_name"] == "photos.zip"
    assert {d["path"]: d["runs"] for d in client.get("/api/datasets").json()} == {
        selected: 3,
        str(uploads / "second" / "data"): 1,
    }
