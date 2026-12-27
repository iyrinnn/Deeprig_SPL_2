from dataclasses import replace

import pytest
import torch
from PIL import Image
from torch import nn

from deeprig.app import models, pipeline
from deeprig.app.configuration import Config


def test_whole_view_and_same_original_regions():
    cfg = Config(patch_mode="global_local", image_size=32, augment=False)
    image = Image.effect_noise((131, 93), 30).convert("RGB")
    views = pipeline.make_transforms(cfg)[1](image)
    def grid(rows):
        return pipeline.make_transforms(replace(cfg, patch_mode="grid",
                                                grid_rows=rows, grid_cols=rows))[1](image)
    assert views.shape == (5, 3, 32, 32)
    torch.testing.assert_close(views[:1], grid(1))
    torch.testing.assert_close(views[1:], grid(2))
    assert pipeline.preprocessing_spec(replace(cfg, model="efficientnet_b0"))["interpolation"] == "bicubic"
    assert pipeline.budget_grid([(800, 1200)], 6) == (3, 2)
    assert pipeline.budget_grid([(1200, 800)], 6) == (2, 3)
    assert pipeline.budget_grid([(512, 512)], 4) == (2, 2)


@pytest.mark.parametrize("head", ["linear", "mlp", "attention_mlp", "mil_mean",
                                  "mil_attention", "mil_abmil"])
def test_fusion_and_checkpoint(head):
    def build():
        return models.FeatureClassifier(
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten()), 3, 2, head,
            [] if head == "linear" else [7], 0, "relu", True,
            tile_shape=(5, 3, 32, 32), global_local=True, tile_batch_size=2)
    model = build()
    x = torch.rand(2, 5, 3, 32, 32)
    calls = []
    model.encoder.register_forward_hook(lambda m, inputs, out: calls.append(len(out)))
    y = model(x)
    assert calls == [2] * 5
    assert y.shape == (2, 2)
    y.sum().backward()
    restored = build()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.eval()(x), y)
    features = x.mean((-1, -2))
    if head == "linear":
        expected = torch.cat([features[:, 0], features[:, 1:].mean(1)], dim=1)
        torch.testing.assert_close(y, model.output(expected))
