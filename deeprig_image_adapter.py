from typing import Union

import torch
from torch import nn

from deeprig_backbone_adapter import DeepRigBackboneAdapter
from input_adapter_simulation.input_preprocessing_adapter import (
    ImageInput,
    InputPreprocessingAdapter,
)


class DeepRigImageAdapter(nn.Module):
    def __init__(
        self,
        model_id: str,
        embedding_dim: int = 512,
        *,
        weights: bool = True,
    ) -> None:
        super().__init__()
        self.preprocess = InputPreprocessingAdapter(model_id, is_training=False)
        self.encoder = DeepRigBackboneAdapter(
            model_id, unified_dim=embedding_dim, weights=weights
        )
        self.eval()

    def forward(self, images: Union[ImageInput, list[ImageInput]]) -> torch.Tensor:
        batch = self.preprocess(images)
        projection_parameter = next(self.encoder.adapter.parameters())
        batch = batch.to(
            device=projection_parameter.device, dtype=projection_parameter.dtype
        )
        return self.encoder(batch)
