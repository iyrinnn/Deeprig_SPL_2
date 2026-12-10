import math

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from deeprig.app import db, main, pipeline, tracking, worker
from deeprig.app.mil import AbmilxHead, ChowderHead, ClamHead, GatedAttentionPool


def test_gated_pool_is_order_invariant_and_trains_both_branches():
    torch.manual_seed(42)
    pool = GatedAttentionPool(8)
    instances = torch.randn(2, 7, 8)
    weights = pool.attention_weights(instances)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2, 1))
    assert (weights > 0).all()
    pooled = pool(instances)
    torch.testing.assert_close(pooled, pool(instances.flip(dims=(1,))))
    pooled.square().sum().backward()
    assert pool.value.weight.grad.abs().sum().item() > 0
    assert pool.gate.weight.grad.abs().sum().item() > 0


@pytest.mark.parametrize(
    ("classifier", "trained_parameter"),
    [
        ("mil_abmil", "attention.gate.weight"),
        ("mil_clam", "mil_head.instance_classifiers.weight"),
        ("mil_chowder", "mil_head.tile_score.weight"),
        ("mil_abmilx", "mil_head.query_key.weight"),
    ],
)
def test_mil_experiment_checkpoint_and_predict(
    tmp_path, monkeypatch, classifier, trained_parameter
):
    dataset = tmp_path / "dataset"
    for label, color in (("red", (240, 30, 20)), ("blue", (20, 30, 240))):
        folder = dataset / label
        folder.mkdir(parents=True)
        for index in range(10):
            Image.new("RGB", (64 + index, 64), color).save(folder / f"{index}.png")

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "experiments.db")
    monkeypatch.setattr(worker, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(
        tracking, "start_run", lambda *args, **kwargs: tracking.NullRun()
    )
    monkeypatch.setattr(main, "resolve_device", lambda *_: torch.device("cpu"))
    queued = []
    monkeypatch.setattr(worker, "submit", queued.append)
    monkeypatch.setattr(worker, "_active", None)
    db.init()
    initial = {}
    build = pipeline.build_model

    def record_initial_parameters(*args, **kwargs):
        model, weights, mode = build(*args, **kwargs)
        initial["parameter"] = model.state_dict()[trained_parameter].detach().clone()
        return model, weights, mode

    monkeypatch.setattr(pipeline, "build_model", record_initial_parameters)

    client = TestClient(main.app)
    response = client.post(
        "/api/experiments",
        data={
            "model": "mobilenet_v3_small",
            "classifier": classifier,
            "dataset_path": str(dataset),
            "device": "cpu",
            "image_size": 64,
            "epochs": 1,
            "batch_size": 4,
            "pretrained": "false",
            "training_mode": "finetune",
            "augment": "false",
        },
    )
    assert response.status_code == 200, response.text
    exp_id = response.json()["id"]
    assert queued == [exp_id]

    worker._run(exp_id)
    run = client.get(f"/api/experiments/{exp_id}").json()
    assert run["status"] == "completed", run.get("error")
    assert math.isfinite(run["history"][0]["train_loss"])
    checkpoint = torch.load(
        worker.RUNS_DIR / exp_id / "best.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["config"]["classifier"] == classifier
    assert not torch.equal(
        checkpoint["state_dict"][trained_parameter], initial["parameter"]
    )

    image = (dataset / "red" / "0.png").read_bytes()
    prediction = client.post(
        f"/api/experiments/{exp_id}/predict",
        files={"image": ("sample.png", image, "image/png")},
    )
    assert prediction.status_code == 200, prediction.text
    scores = prediction.json()["predictions"]
    assert {item["class"] for item in scores} == {"red", "blue"}
    assert sum(item["confidence"] for item in scores) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "classifier",
    ["mil_mean", "mil_attention", "mil_abmil", "mil_clam", "mil_chowder", "mil_abmilx"],
)
def test_vit_mil_reaches_dataset_validation(monkeypatch, classifier):
    queued = []
    monkeypatch.setattr(worker, "submit", queued.append)
    response = TestClient(main.app).post(
        "/api/experiments", data={"model": "vit_b_16", "classifier": classifier}
    )
    assert response.status_code == 400
    assert "Provide a dataset" in response.json()["detail"]
    assert queued == []


def test_clam_uses_only_the_bag_class_and_distinct_attention_extremes():
    head = ClamHead(1, 2, k=1)
    with torch.no_grad():
        head.attention.value.weight.fill_(1)
        head.attention.value.bias.zero_()
        head.attention.gate.weight.zero_()
        head.attention.gate.bias.zero_()
        head.attention.score.weight.fill_(1)
        head.instance_classifiers.weight.zero_()
        head.instance_classifiers.weight[3, 0] = 1
        head.instance_classifiers.bias.zero_()
    instances = torch.tensor([[[-2.0], [0.0], [1.0], [2.0]]])
    logits, instance_loss = head(instances, torch.tensor([1]))
    torch.testing.assert_close(logits, head(instances.flip((1,))))
    torch.testing.assert_close(
        instance_loss, torch.nn.functional.softplus(torch.tensor(-2.0))
    )
    instance_loss.backward()
    gradients = head.instance_classifiers.weight.grad
    torch.testing.assert_close(gradients[:2], torch.zeros_like(gradients[:2]))
    assert gradients[2:].abs().sum().item() > 0


def test_chowder_retains_ranked_extremes_and_only_they_receive_gradients():
    head = ChowderHead(1, 3, dropout=0, k=2)
    with torch.no_grad():
        head.tile_score.weight.fill_(1)
    instances = torch.tensor(
        [[[2.0], [6.0], [-1.0], [4.0], [9.0], [0.0]]], requires_grad=True
    )
    evidence = head.evidence(instances)
    torch.testing.assert_close(evidence, torch.tensor([[9.0, 6.0, -1.0, 0.0]]))
    torch.testing.assert_close(head(instances), head(instances.flip((1,))))
    evidence.sum().backward()
    torch.testing.assert_close(
        instances.grad.flatten(), torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    )


def test_abmilx_global_attention_matches_paper_and_is_order_invariant():
    head = AbmilxHead(2, 2, heads=2)
    head.local_score = torch.nn.Identity()
    with torch.no_grad():
        head.query_key.weight.fill_(1)
        head.alpha.fill_(0.5)
    instances = torch.tensor([[[1.0, -1.0], [2.0, 1.0]]])
    patches = instances.transpose(1, 2).unsqueeze(-1)
    expected = []
    for values in ([1.0, 2.0], [-1.0, 1.0]):
        weights = []
        for value in values:
            similarity = [math.exp(value * other) for other in values]
            weights.append(
                value
                + 0.5
                * sum(a * b for a, b in zip(similarity, values, strict=True))
                / sum(similarity)
            )
        expected.append(torch.tensor(weights).softmax(dim=0))
    torch.testing.assert_close(
        head.head_weights(patches).squeeze(), torch.stack(expected)
    )
    torch.testing.assert_close(head(instances), head(instances.flip((1,))))
    with torch.no_grad():
        head.alpha.zero_()
    torch.testing.assert_close(head.head_weights(patches), patches.softmax(dim=2))
