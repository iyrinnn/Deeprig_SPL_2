"""Backbone-aware image preprocessing for DeepRig."""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T
from torchvision.transforms import functional as F
from deeprig_model_registry import resolve_model


ImageInput = Union[Image.Image, np.ndarray, torch.Tensor]


class InputPreprocessingAdapter(nn.Module):
    """Convert raw RGB images into normalized ``[B, 3, H, W]`` tensors.

    Tensor inputs are assumed to be unnormalized image data in ``[0, 1]`` or
    ``[0, 255]``. Supported tensor layouts are ``[C,H,W]`` and ``[B,C,H,W]``.
    NumPy inputs use ``[H,W,C]`` (or ``[H,W]`` for grayscale).
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        is_training: bool = True,
        custom_crop_size: Optional[Union[int, Tuple[int, int]]] = None,
        weights: Optional[Any] = None,
    ) -> None:
        super().__init__()
        key, config = resolve_model(backbone_name)
        weight_enum = models.get_model_weights(config["torchvision_model"])
        configured_weights = config.get("weights", "DEFAULT")
        if weights is not None:
            self.weights = weights
        else:
            self.weights = getattr(weight_enum, configured_weights)
        if not isinstance(self.weights, weight_enum):
            raise TypeError(f"weights must be a member of {weight_enum.__name__}.")
        self.preset = self.weights.transforms()
        self.input_size = custom_crop_size or tuple(self.preset.crop_size)
        self.mean = tuple(self.preset.mean)
        self.std = tuple(self.preset.std)
        self.interpolation = self.preset.interpolation
        self.is_training = is_training
        self.transform = self._build_transforms()

    def _build_transforms(self) -> T.Compose:
        if self.is_training:
            # Keep checkpoint normalization while adding stochastic train crops.
            spatial = [
                T.RandomResizedCrop(self.input_size,
                    interpolation=self.interpolation,
                    antialias=getattr(self.preset, "antialias", True)),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Normalize(self.mean, self.std),
            ]
            return T.Compose(spatial)
        if self.input_size == tuple(self.preset.crop_size):
            # Exact torchvision checkpoint recipe (resize, center crop,
            # rescale, normalize, including its resize size and antialiasing).
            return self.preset
        else:
            size = self.input_size
            shorter_side = min(size) if isinstance(size, tuple) else size
            resize_dim = int(shorter_side * 1.14)
            spatial = [
                T.Resize(resize_dim, interpolation=self.interpolation),
                T.CenterCrop(size),
                T.ToTensor(),
                T.Normalize(self.mean, self.std),
            ]
            return T.Compose(spatial)

    @staticmethod
    def _as_pil(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        if isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
            if tensor.ndim != 3:
                raise ValueError("Each tensor image must have shape [C,H,W].")
            if tensor.shape[0] not in (1, 3, 4) and tensor.shape[-1] in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
            if tensor.dtype != torch.uint8:
                tensor = tensor.float()
                if tensor.numel() and tensor.max() > 1:
                    tensor = tensor / 255.0
                tensor = tensor.clamp(0, 1)
            return F.to_pil_image(tensor).convert("RGB")
        raise TypeError(f"Unsupported image type: {type(image).__name__}")

    def forward(self, x: Union[ImageInput, list]) -> torch.Tensor:
        """Preprocess a single image or a batch/list of images."""
        if isinstance(x, torch.Tensor) and x.ndim == 4:
            images = [x[i] for i in range(x.shape[0])]
        elif isinstance(x, list):
            images = x
        else:
            images = [x]

        if not images:
            raise ValueError("Cannot preprocess an empty image batch.")
        return torch.stack(
            [self.transform(self._as_pil(image)) for image in images], dim=0
        )


if __name__ == "__main__":
    # Quick shape check using a synthetic RGB image.
    adapter = InputPreprocessingAdapter("efficientnet_b0", is_training=False)
    output = adapter(Image.new("RGB", (320, 240)))
    print("Preprocessed tensor shape:", tuple(output.shape))
