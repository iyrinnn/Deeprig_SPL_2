import gc
import json
import math
import os
import platform
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image
from fastapi.testclient import TestClient

from deeprig.app import db, main, models, pipeline, tracking, worker


pytestmark = pytest.mark.skipif(
    os.getenv("DEEPRIG_TEST_PRETRAINED") != "1",
    reason="Set DEEPRIG_TEST_PRETRAINED=1 for real pretrained ViT tests",
)


@pytest.mark.parametrize(
    ("training_mode", "classifier"),
    [
        ("adapter", "linear"),
        ("finetune", "linear"),
        ("adapter", "mil_mean"),
        ("adapter", "mil_attention"),
        ("frozen_head", "mil_abmilx"),
    ],
)
def test_training_reload_and_predict(tmp_path, monkeypatch, training_mode, classifier):
    torch.set_num_threads(2)
    rng = np.random.default_rng(123)
    dataset = tmp_path / "images"
    for label, name in enumerate(["horizontal", "vertical"]):
        folder = dataset / name
        folder.mkdir(parents=True)
        for index in range(5):
            pixels = rng.integers(0, 60, size=(240, 320, 3), dtype=np.uint8)
            if label == 0:
                pixels[80:160, :, 0] = 220
            else:
                pixels[:, 100:220, 2] = 220
            Image.fromarray(pixels).save(folder / f"{index}.png")

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "experiments.db")
    monkeypatch.setattr(worker, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(tracking, "start_run", lambda *a, **k: tracking.NullRun())
    queued = []
    monkeypatch.setattr(worker, "submit", queued.append)
    monkeypatch.setattr(main, "resolve_device", lambda *a, **k: torch.device("cpu"))
    db.init()
    captured = {}
    original_build = models.build_model

    def encoder_and_head(model, mode):
        encoder = model if classifier == "linear" else model.encoder
        backbone = encoder.backbone if mode in {"adapter", "frozen_head"} else encoder
        if classifier == "mil_abmilx":
            return backbone, model.mil_head.classifier
        if classifier != "linear":
            return backbone, model.output
        return backbone, encoder.classifier if mode == "adapter" else encoder.heads.head

    def capture_model(*args, **kwargs):
        model, weights, mode = original_build(*args, **kwargs)
        captured["model"] = model
        backbone, head = encoder_and_head(model, mode)
        if classifier == "mil_attention":
            captured["attention_before"] = model.attention[0].weight.detach().clone()
        captured["encoder_before"] = backbone.conv_proj.weight.detach().clone()
        captured["head_before"] = head.weight.detach().clone()
        return model, weights, mode

    monkeypatch.setattr(pipeline, "build_model", capture_model)
    client = TestClient(main.app)
    response = client.post(
        "/api/experiments",
        data={
            "model": "vit_b_16",
            "classifier": classifier,
            "dataset_path": str(dataset),
            "epochs": 1,
            "batch_size": 2,
            "optimizer": "sgd",
            "lr": 0.01,
            "device": "cpu",
            "pretrained": "true",
            "training_mode": training_mode,
            "augment": "false",
        },
    )
    assert response.status_code == 200, response.text
    exp_id = response.json()["id"]
    assert queued == [exp_id]

    worker._run(exp_id)
    row = client.get(f"/api/experiments/{exp_id}").json()
    assert row["status"] == "completed", row.get("error")
    result = row["result"]
    assert result["actual_training_mode"] == training_mode
    assert result["weights"] == "ViT_B_16_Weights.IMAGENET1K_V1"
    assert result["splits"] == {"train": 6, "val": 2, "test": 2}
    assert math.isfinite(result["history"][0]["train_loss"])

    trained = captured.pop("model")
    assert result["trainable_parameters"] == sum(p.numel() for p in trained.parameters() if p.requires_grad)
    backbone, head = encoder_and_head(trained, training_mode)
    if classifier == "mil_attention":
        assert not torch.equal(
            trained.attention[0].weight, captured["attention_before"]
        )
    assert not torch.equal(head.weight, captured["head_before"])
    encoder_changed = not torch.equal(
        backbone.conv_proj.weight, captured["encoder_before"]
    )
    assert encoder_changed == (training_mode == "finetune")
    checkpoint_path = worker.RUNS_DIR / exp_id / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["weights"] == result["weights"]
    assert checkpoint["preprocessing"] == result["preprocessing"]
    assert checkpoint["config"]["classifier"] == classifier
    if classifier != "linear":
        assert checkpoint["preprocessing"]["policy"] == "vit_quadrant_letterbox"
    cfg = pipeline.Config(**checkpoint["config"])
    _, evaluate = pipeline.make_transforms(
        cfg, preprocessing=checkpoint["preprocessing"]
    )
    image_path = dataset / "horizontal" / "0.png"
    with Image.open(image_path) as image:
        tensor = evaluate(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        expected_logits = trained.eval()(tensor)
    del trained, backbone, head
    gc.collect()

    restored, weights, mode = original_build(
        "vit_b_16",
        2,
        pretrained=False,
        training_mode=training_mode,
        force_adapter=training_mode == "adapter",
        from_checkpoint=True,
        adapter_dim=cfg.adapter_dim,
        classifier=cfg.classifier,
    )
    assert weights is None and mode == training_mode
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    with torch.inference_mode():
        restored_logits = restored.eval()(tensor)
    torch.testing.assert_close(restored_logits, expected_logits, rtol=0, atol=1e-6)
    expected_probs = expected_logits.softmax(dim=1)[0]
    del restored, checkpoint
    gc.collect()

    def forbid_preset_lookup(*args, **kwargs):
        raise AssertionError("Prediction should use the saved preprocessing policy")

    monkeypatch.setattr(main, "get_weights", forbid_preset_lookup)
    prediction = client.post(
        f"/api/experiments/{exp_id}/predict",
        data={"top_k": 10},
        files={"image": ("sample.png", image_path.read_bytes(), "image/png")},
    )
    assert prediction.status_code == 200, prediction.text
    body = prediction.json()
    assert len(body["predictions"]) == 2
    differences = []
    for item in body["predictions"]:
        class_index = result["classes"].index(item["class"])
        differences.append(abs(item["confidence"] - expected_probs[class_index].item()))
    assert max(differences) < 1e-6
    assert body["predicted_class"] == result["classes"][expected_probs.argmax().item()]
    assert sum(item["confidence"] for item in body["predictions"]) == pytest.approx(1.0)

    buffer = BytesIO()
    Image.new("L", (91, 137), 128).save(buffer, format="PNG")
    gray = client.post(
        f"/api/experiments/{exp_id}/predict",
        files={"image": ("gray.png", buffer.getvalue(), "image/png")},
    )
    assert gray.status_code == 200, gray.text
    bad = client.post(
        f"/api/experiments/{exp_id}/predict",
        files={"image": ("bad.png", b"not an image", "image/png")},
    )
    assert bad.status_code == 400
    bad_top_k = client.post(
        f"/api/experiments/{exp_id}/predict",
        data={"top_k": 0},
        files={"image": ("sample.png", image_path.read_bytes(), "image/png")},
    )
    assert bad_top_k.status_code == 400

    report = {
        "training_mode": training_mode,
        "classifier": classifier,
        "device": "cpu",
        "synthetic_data": True,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "weights": result["weights"],
        "splits": result["splits"],
        "training_seconds": result["total_seconds"],
        "head_updated": True,
        "encoder_updated": encoder_changed,
        "reload_max_logit_difference": (restored_logits - expected_logits)
        .abs()
        .max()
        .item(),
        "predict_max_probability_difference": max(differences),
        "prediction": body,
        "checkpoint": str(checkpoint_path),
        "preprocessing": result["preprocessing"],
    }
    if os.getenv("DEEPRIG_TEST_ARTIFACTS"):
        output = Path(os.environ["DEEPRIG_TEST_ARTIFACTS"])
        output.mkdir(parents=True, exist_ok=True)
        name = (
            training_mode if classifier == "linear" else f"{training_mode}-{classifier}"
        )
        (output / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
