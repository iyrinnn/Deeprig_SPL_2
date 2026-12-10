from collections import OrderedDict
from dataclasses import asdict, replace
from io import BytesIO
import json
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from torch import nn
from fastapi.testclient import TestClient

from deeprig.app import main, models, pipeline
from input_adapter_simulation.input_preprocessing_adapter import (
    InputPreprocessingAdapter,
)


def test_vit_catalog_and_pinned_weights():
    client = TestClient(main.app)
    catalog = client.get("/api/models").json()["models"]
    assert (
        next(m for m in catalog if m["key"] == "vit_b_16")["weights_name"]
        == "IMAGENET1K_V1"
    )
    assert models.get_weights("vit_b_16") is models.tvm.ViT_B_16_Weights.IMAGENET1K_V1
    assert models.get_weights("vit_b_16", False) is None


def test_named_vit_head_keeps_checkpoint_keys():
    model = nn.Module()
    model.heads = nn.Sequential(OrderedDict(head=nn.Linear(768, 1000)))
    assert models.replace_classifier(model, 3, bias=False) == 768
    assert list(model.state_dict()) == ["heads.head.weight"]
    assert model.heads(torch.zeros(2, 768)).shape == (2, 3)
    assert models.strip_classifier(model) == 768
    assert isinstance(model.heads.head, nn.Identity)


def test_vit_preprocessing_matches_lab_and_survives_serialization():
    cfg = pipeline.Config(model="vit_b_16", augment=False)
    weights = models.get_weights(cfg.model)
    image = Image.effect_noise((351, 239), 30).convert("RGB")
    spec = json.loads(json.dumps(pipeline.preprocessing_spec(cfg, weights)))
    train, evaluate = pipeline.make_transforms(cfg, preprocessing=spec)
    expected = InputPreprocessingAdapter(
        "vit_b_16", is_training=False, weights=weights
    )(image)[0]
    torch.testing.assert_close(evaluate(image), expected, rtol=0, atol=0)
    torch.testing.assert_close(train(image), expected, rtol=0, atol=0)
    assert expected.shape == (3, 224, 224)
    augmented, _ = pipeline.make_transforms(
        replace(cfg, augment=True), preprocessing=spec
    )
    assert augmented(image).shape == (3, 224, 224)

    assert pipeline.preprocessing_spec(replace(cfg, pretrained=False)) == spec


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_size": 112},
        {"image_size": 112, "classifier": "mil_mean"},
        {"classifier": "mil_unknown"},
    ],
)
def test_vit_invalid_options_rejected_before_queue_or_dataset(
    tmp_path, monkeypatch, overrides
):
    submit = Mock()
    monkeypatch.setattr(main.worker, "submit", submit)
    response = TestClient(main.app).post(
        "/api/experiments", data={"model": "vit_b_16", **overrides}
    )
    assert response.status_code == 400
    expected = (
        "Unknown classifier"
        if overrides.get("classifier") == "mil_unknown"
        else "ViT-B/16"
    )
    assert expected in response.json()["detail"]
    submit.assert_not_called()
    cfg = pipeline.Config(model="vit_b_16", device="cpu", **overrides)
    with pytest.raises(models.ConfigError, match="ViT-B/16"):
        pipeline.run_pipeline(tmp_path / "absent-dataset", cfg, tmp_path / "run")


def test_vit_weight_failure_does_not_silently_train_random_model(monkeypatch):
    ctor = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr(models.tvm, "vit_b_16", ctor)
    with pytest.raises(models.ConfigError, match="Could not load ViT_B_16"):
        models.build_model("vit_b_16", 2)
    assert ctor.call_count == 1


def test_legacy_cnn_preprocessing_unchanged():
    cfg = pipeline.Config(model="resnet18", image_size=96, augment=False)
    _, actual = pipeline.make_transforms(cfg)
    expected = pipeline.transforms.Compose(
        [
            pipeline.transforms.Resize((96, 96)),
            pipeline.transforms.ToTensor(),
            pipeline.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image = Image.effect_noise((250, 180), 20).convert("RGB")
    torch.testing.assert_close(actual(image), expected(image), rtol=0, atol=0)


def test_legacy_cnn_checkpoint_predict(tmp_path, monkeypatch):

    torch.set_num_threads(2)
    cfg = pipeline.Config(
        model="resnet18",
        image_size=32,
        pretrained=False,
        training_mode="finetune",
        augment=False,
    )
    model, _, _ = models.build_model(
        "resnet18", 2, pretrained=False, training_mode="finetune"
    )
    classes = ["a", "b"]
    run_dir = tmp_path / "legacy"
    run_dir.mkdir()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "config": asdict(cfg),
            "actual_training_mode": "finetune",
        },
        run_dir / "best.pt",
    )
    monkeypatch.setattr(main.worker, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(main.db, "get", lambda _: {"status": "completed"})
    monkeypatch.setattr(main, "resolve_device", lambda: torch.device("cpu"))
    image = Image.new("RGB", (64, 45), (17, 59, 200))
    _, transform = pipeline.make_transforms(cfg)
    with torch.inference_mode():
        expected = model.eval()(transform(image).unsqueeze(0)).softmax(dim=1)[0]
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    response = TestClient(main.app).post(
        "/api/experiments/legacy/predict",
        files={"image": ("sample.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200, response.text
    for item in response.json()["predictions"]:
        assert item["confidence"] == pytest.approx(
            expected[classes.index(item["class"])].item(), abs=1e-6
        )


def test_vit_mil_tiles_keep_quadrants_and_roundtrip_checkpoint_policy():
    cfg = pipeline.Config(model="vit_b_16", classifier="mil_abmil", augment=False)
    image = Image.new("RGB", (121, 61))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
    for bounds, color in zip(
        [(0, 0, 60, 30), (60, 0, 121, 30), (0, 30, 60, 61), (60, 30, 121, 61)],
        colors,
        strict=True,
    ):
        image.paste(color, bounds)
    spec = pipeline.preprocessing_spec(cfg)
    train, evaluate = pipeline.make_transforms(
        cfg, preprocessing=json.loads(json.dumps(spec))
    )
    tiles = evaluate(image)
    assert tiles.shape == (4, 3, 224, 224)
    torch.testing.assert_close(train(image), tiles)
    mean = torch.tensor(spec["mean"])
    std = torch.tensor(spec["std"])
    torch.testing.assert_close(
        tiles[:, :, 112, 112],
        (torch.tensor(colors) / 255 - mean) / std,
    )
    torch.testing.assert_close(
        tiles[:, :, 0, 112],
        ((torch.tensor(spec["fill"]) / 255 - mean) / std).expand(4, 3),
    )
    assert evaluate(Image.new("L", (1, 3))).shape == (4, 3, 224, 224)
    with pytest.raises(models.ConfigError, match="quadrant tile preprocessing"):
        pipeline.make_transforms(
            cfg,
            preprocessing=pipeline.preprocessing_spec(
                replace(cfg, classifier="linear")
            ),
        )
