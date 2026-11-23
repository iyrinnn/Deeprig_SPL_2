"""Standalone Step 3: project backbone features into a shared feature space."""

from pathlib import Path
from typing import Any, Dict, Union

import torch
from torch import nn
from torch.utils.data import DataLoader


class LinearOutputAdapter(nn.Module):
    """Map a backbone feature vector to a fixed-size embedding.

    Accepts tensors shaped ``[B, features]`` or spatial feature maps such as
    ``[B, C, H, W]`` (which are flattened from dimension 1).
    """

    def __init__(
        self,
        in_features: int,
        unified_dim: int = 512,
        dropout_rate: float = 0.2,
        use_batch_norm: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or unified_dim <= 0:
            raise ValueError("in_features and unified_dim must be positive.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in the range [0, 1).")

        self.in_features = in_features
        self.unified_dim = unified_dim
        self.adapter_block = nn.Sequential(
            nn.Linear(in_features, unified_dim),
            nn.BatchNorm1d(unified_dim) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
        )

    def forward(self, backbone_features: torch.Tensor) -> torch.Tensor:
        if backbone_features.ndim < 2:
            raise ValueError(
                "Expected features with a batch dimension and feature dimensions."
            )
        if backbone_features.ndim > 2:
            backbone_features = torch.flatten(backbone_features, start_dim=1)
        if backbone_features.shape[1] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} features, got "
                f"{backbone_features.shape[1]}."
            )
        return self.adapter_block(backbone_features)


def extract_and_export_step3_outputs(
    backbone_adapter_model: nn.Module,
    dataloader: DataLoader,
    save_filepath: Union[str, Path] = "step3_aligned_features_512.pt",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """Run images through a backbone-plus-adapter model and save embeddings."""
    target_device = torch.device(device)
    backbone_adapter_model = backbone_adapter_model.to(target_device)
    backbone_adapter_model.eval()

    features_list = []
    labels_list = []
    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(target_device)
            aligned_features = backbone_adapter_model(images)
            if aligned_features.ndim != 2:
                raise ValueError(
                    "Expected model output shaped [batch, feature_dim], got "
                    f"{tuple(aligned_features.shape)}."
                )
            features_list.append(aligned_features.cpu())
            labels_list.append(torch.as_tensor(labels).cpu())

    if not features_list:
        raise ValueError("Cannot export features from an empty dataloader.")

    all_features = torch.cat(features_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    payload = {
        "features": all_features,
        "labels": all_labels,
        "unified_dim": all_features.shape[1],
    }
    torch.save(payload, save_filepath)
    print(f"Saved features {tuple(all_features.shape)} to {save_filepath}")
    return payload


if __name__ == "__main__":
    batch_size = 16
    for name, feature_dim in (("ResNet-50", 2048), ("MobileNetV3/EfficientNet-B0", 1280), ("VGG-16", 4096)):
        sample_features = torch.randn(batch_size, feature_dim)
        adapter = LinearOutputAdapter(in_features=feature_dim, unified_dim=512)
        aligned = adapter(sample_features)
        print(f"{name}: {tuple(sample_features.shape)} -> {tuple(aligned.shape)}")
