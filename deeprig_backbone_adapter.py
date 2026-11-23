"""Frozen torchvision backbones with a trainable 512-D output adapter."""

from typing import Tuple

import torch
from torch import nn
from torchvision import models
from deeprig_model_registry import resolve_model


class LinearOutputAdapter(nn.Module):
    """Project backbone embeddings into a shared feature space."""

    def __init__(
        self,
        in_features: int,
        unified_dim: int = 512,
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.adapter_block = nn.Sequential(
            nn.Linear(in_features, unified_dim),
            nn.BatchNorm1d(unified_dim) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter_block(x)


class DeepRigBackboneAdapter(nn.Module):
    """Extract pretrained image features and map them to ``unified_dim``.

    Model names and weight presets are read from ``model_registry.json``.
    Add supported torchvision classifier models there without editing this file.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        unified_dim: int = 512,
        freeze_backbone: bool = True,
        dropout_rate: float = 0.2,
        weights: bool = True,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name, self.model_config = resolve_model(backbone_name)

        self.freeze_backbone = freeze_backbone
        self.backbone, self.in_features = self._build_backbone(weights)
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            self.backbone.eval()

        self.adapter = LinearOutputAdapter(
            self.in_features,
            unified_dim=unified_dim,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
        )

    def _build_backbone(self, pretrained: bool) -> Tuple[nn.Module, int]:
        model_name = self.model_config["torchvision_model"]
        weight_enum = models.get_model_weights(model_name)
        if pretrained:
            weight_name = self.model_config.get("weights", "DEFAULT")
            weights = getattr(weight_enum, weight_name)
        else:
            weights = None
        model = models.get_model(model_name, weights=weights)

        # Torchvision image classifiers conventionally expose their final
        # classification block as `classifier` or `fc`. Remove its last Linear.
        head_name = next(
            (name for name in ("classifier", "fc", "head") if hasattr(model, name)),
            None,
        )
        if head_name is None:
            raise ValueError(
                f"Model {model_name!r} has no classifier/fc/head attribute to strip."
            )
        head = getattr(model, head_name)
        if isinstance(head, nn.Linear):
            feature_count = head.in_features
            setattr(model, head_name, nn.Identity())
        elif isinstance(head, nn.Sequential):
            layers = list(head.children())
            linear_index = next(
                (i for i in range(len(layers) - 1, -1, -1)
                 if isinstance(layers[i], nn.Linear)),
                None,
            )
            if linear_index is None:
                raise ValueError(f"No Linear layer found in {model_name!r} classifier.")
            feature_count = layers[linear_index].in_features
            layers[linear_index] = nn.Identity()
            setattr(model, head_name, nn.Sequential(*layers))
        else:
            raise ValueError(
                f"Unsupported classifier type {type(head).__name__} for {model_name!r}."
            )
        return model, feature_count

    def train(self, mode: bool = True):
        """Keep frozen backbone batch norm and dropout layers in evaluation mode."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] input, got shape {tuple(x.shape)}")
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(x)
        else:
            features = self.backbone(x)
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        return self.adapter(features)
