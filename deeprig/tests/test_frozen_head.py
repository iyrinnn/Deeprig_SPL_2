import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from deeprig.app import main, models


class TinyEncoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm2d(3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout()
        )
        self.fc = nn.Linear(3, 1000)

    def forward(self, x):
        return self.fc(self.features(x))


@pytest.mark.parametrize("head", ["linear", "mlp", "attention_mlp", *sorted(models.VIT_MIL_CLASSIFIERS)])
def test_frozen_head_updates_only_head(monkeypatch, head):
    torch.manual_seed(17)
    monkeypatch.setattr(models, "get_weights", lambda name, pretrained: object() if pretrained else None)
    monkeypatch.setattr(models.tvm, "resnet18", TinyEncoder)
    options = dict(training_mode="frozen_head", classifier=head, mlp_hidden="16")
    model, _, mode = models.build_model("resnet18", 2, **options)
    assert mode == "frozen_head"
    encoder = model if head == "linear" else model.encoder
    assert isinstance(encoder.adapter, nn.Identity)
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    model.eval().train()
    assert not any(layer.training for layer in encoder.backbone.modules())
    before = {k: v.clone() for k, v in encoder.backbone.state_dict().items()}
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 0, 0, 1])
    if head == "mil_clam":
        logits, aux = model(x, y)
    else:
        logits, aux = model(x), 0
    (nn.functional.cross_entropy(logits, y) + aux).backward()
    torch.optim.SGD(params, lr=0.1).step()
    assert any(not torch.equal(p, v) for p, v in zip(params, initial))
    assert all(torch.equal(before[k], v) for k, v in encoder.backbone.state_dict().items())
    restored, _, _ = models.build_model("resnet18", 2, pretrained=False, from_checkpoint=True, **options)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.eval()(x), model.eval()(x))


def test_frozen_head_requires_pretraining(monkeypatch):
    response = TestClient(main.app).post("/api/experiments", data={
        "model": "resnet18", "pretrained": "false", "training_mode": "frozen_head"
    })
    assert response.status_code == 400
    assert "pretrained" in response.json()["detail"]

    def unavailable(weights):
        raise OSError("offline")

    monkeypatch.setattr(models.tvm, "resnet18", unavailable)
    with pytest.raises(models.ConfigError, match="pretrained"):
        models.build_model("resnet18", 2, training_mode="frozen_head")
