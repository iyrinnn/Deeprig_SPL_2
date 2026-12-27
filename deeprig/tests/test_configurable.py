from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from deeprig.app import main, models, pipeline, worker
from deeprig.app.configuration import Config


def test_grid_order_coverage_and_saved_policy():
    cfg = Config(
        patch_mode="grid", grid_rows=2, grid_cols=3, image_size=32, augment=False
    )
    image = Image.new("RGB", (11, 7))
    for i in range(6):
        r, c = divmod(i, 3)
        image.paste(
            (40 * i, 0, 0),
            (11 * c // 3, 7 * r // 2, 11 * (c + 1) // 3, 7 * (r + 1) // 2),
        )
    spec = pipeline.preprocessing_spec(cfg)
    train, evaluate = pipeline.make_transforms(cfg, preprocessing=spec)
    tiles = evaluate(image)
    assert tiles.shape == (6, 3, 32, 32)
    torch.testing.assert_close(tiles, train(image))
    torch.testing.assert_close(
        tiles[:, 0, 16, 16], (torch.arange(6) * 40 / 255 - 0.485) / 0.229
    )
    assert evaluate(Image.new("L", (1, 1))).shape == tiles.shape
    with pytest.raises(models.ConfigError):
        pipeline.make_transforms(replace(cfg, grid_cols=4), preprocessing=spec)
    vit = replace(cfg, model="vit_b_16", image_size=224)
    assert pipeline.make_transforms(vit)[1](image).shape == (6, 3, 224, 224)


@pytest.mark.parametrize("kind", ["bypass", "linear", "mlp", "residual", "legacy"])
@pytest.mark.parametrize("frozen", [True, False])
def test_adapter_gradient_and_width(kind, frozen):
    backbone = nn.Sequential(nn.Linear(10, 8), nn.BatchNorm1d(8))
    net = models.AdaptedClassifier(
        backbone, 8, 2, adapter_dim=5, kind=kind, frozen=frozen
    )
    net.train()
    assert net.backbone.training != frozen
    assert net.classifier.in_features == (8 if kind in {"residual", "bypass"} else 5)
    x = torch.randn(4, 10)
    if kind == "residual":
        net.eval()
        torch.testing.assert_close(net.adapter(backbone(x)), backbone(x))
        net.train()
    net(x).square().mean().backward()
    assert (backbone[0].weight.grad is None) == frozen
    assert net.classifier.weight.grad is not None
    if kind != "bypass":
        assert any(p.grad is not None for p in net.adapter.parameters())


@pytest.mark.parametrize(
    "bad",
    [
        {"patch_mode": "grid", "grid_rows": 0},
        {"patch_mode": "whole", "classifier": "mil_clam"},
        {"patch_mode": "grid", "grid_cols": 3, "mil_k": 4, "classifier": "mil_chowder"},
        {"training_mode": "frozen", "pretrained": False},
        {"selection_metric": "test_accuracy"},
        {"adapter_type": "invalid"},
        {"loss": "unsupported"},
        {"adapter_dropout": 1},
    ],
)
def test_reject_before_queue(monkeypatch, bad):
    monkeypatch.setattr(worker, "submit", lambda _: pytest.fail("queued invalid run"))
    response = TestClient(main.app).post(
        "/api/experiments", data={"model": "resnet18", **bad}
    )
    assert response.status_code == 400
    assert "Provide a dataset" not in response.text


def dataset(root):
    for label, color in [("one", "red"), ("two", "blue")]:
        d = root / label
        d.mkdir(parents=True)
        for i in range(5):
            Image.new("RGB", (39 + i, 37), color).save(d / f"{i}.png")


def test_zip_preview_does_not_queue(tmp_path, monkeypatch):
    dataset(tmp_path)
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for path in tmp_path.rglob("*.png"):
            archive.write(path, path.relative_to(tmp_path))
    monkeypatch.setattr(worker, "submit", lambda _: pytest.fail("preview queued a job"))
    result = TestClient(main.app).post(
        "/api/datasets/analyze",
        data={"model": "resnet18"},
        files={"dataset": ("example.zip", data.getvalue())},
    )
    assert result.status_code == 200, result.text
    assert result.json()["splits"] == {"train": 6, "val": 2, "test": 2}
    assert result.json()["distribution"]["train"] == [3, 3]


@pytest.mark.parametrize(
    "classifier",
    ["linear", "mlp", "attention_mlp", *sorted(models.VIT_MIL_CLASSIFIERS)],
)
def test_grid_all_heads(classifier):
    cfg = Config(
        classifier=classifier,
        patch_mode="grid",
        grid_cols=3,
        grid_rows=2,
        mil_k=3,
        attention_dim=7,
        attention_heads=3,
        mlp_hidden="8",
    )
    cfg.validate()
    net = models.FeatureClassifier(
        nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()),
        3,
        2,
        classifier,
        [] if classifier == "linear" else [8],
        0,
        "relu",
        True,
        tile_shape=(6, 3, 32, 32),
        mil_k=3,
        attention_dim=7,
        attention_heads=3,
    )
    assert net(torch.rand(2, 6, 3, 32, 32)).shape == (2, 2)
    with pytest.raises(models.ConfigError):
        net(torch.rand(2, 5, 3, 32, 32))


@pytest.mark.parametrize("metric", ["val_f1", "val_loss", "val_acc"])
def test_selected_checkpoint_prediction(tmp_path, monkeypatch, metric):
    dataset(tmp_path / "data")
    cfg = Config(
        model="mobilenet_v3_small",
        training_mode="finetune",
        pretrained=False,
        patch_mode="grid",
        grid_rows=2,
        grid_cols=3,
        image_size=32,
        device="cpu",
        classifier="mil_clam",
        mil_k=2,
        attention_dim=7,
        bag_loss_weight=0.6,
        adapter_type="mlp",
        adapter_dim=12,
        adapter_hidden=16,
        adapter_activation="gelu",
        mlp_hidden="8",
        selection_metric=metric,
        loss="balanced",
        scheduler="constant",
        epochs=2,
        batch_size=5,
        augment=False,
    )
    result = pipeline.run_pipeline(tmp_path / "data", cfg, tmp_path / "job")
    best = (min if metric == "val_loss" else max)(
        result["history"], key=lambda r: r[metric]
    )
    assert result["selection"] == {
        "epoch": best["epoch"],
        "score": best[metric],
        "metric": metric,
    }
    assert result["analysis"]["tiles_per_image"] == 6
    checkpoint = torch.load(
        tmp_path / "job" / "best.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["selection"] == result["selection"]
    assert checkpoint["preprocessing"]["grid"] == [2, 3]
    monkeypatch.setattr(worker, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(main.db, "get", lambda _: {"status": "completed"})
    monkeypatch.setattr(main, "resolve_device", lambda: torch.device("cpu"))
    response = TestClient(main.app).post(
        "/api/experiments/job/predict",
        files={"image": ("x.png", (tmp_path / "data" / "one" / "0.png").read_bytes())},
    )
    assert response.status_code == 200, response.text
    assert sum(
        p["confidence"] for p in response.json()["predictions"]
    ) == pytest.approx(1)
