"""Shared experiment options for HTTP requests, CLI jobs and saved models."""

import math
from dataclasses import dataclass

from .models import (
    ACTIVATIONS,
    REGISTRY,
    ConfigError,
    classifier_widths,
    validate_model_options,
    validate_training_strategy,
)


@dataclass
class Config:
    model: str = "resnet18"
    epochs: int = 5
    batch_size: int = 32
    lr: float = 3e-4
    optimizer: str = "adam"
    image_size: int = 224
    val_split: float = 0.15
    test_split: float = 0.15
    pretrained: bool = True
    training_mode: str = "adapter"
    adapter_dim: int = 512
    augment: bool = True
    k_folds: int = 0
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    classifier: str = "linear"
    mlp_hidden: str = "256"
    mlp_activation: str = "relu"
    classifier_bias: bool = True
    mlp_dropout: float = 0.2
    image_column: str = ""
    label_column: str = ""
    split_column: str = ""
    image_root: str = ""
    annotation_file: str = ""
    group_column: str = ""
    image_extension: str = ""
    exclude_masks: bool = True
    # auto preserves the original dashboard and pre-grid checkpoints.
    patch_mode: str = "auto"
    grid_rows: int = 2
    grid_cols: int = 2
    local_budget: int = 0
    tile_batch_size: int = 8
    cache_features: bool = False
    adapter_type: str = "auto"
    adapter_hidden: int = 256
    adapter_activation: str = "relu"
    adapter_dropout: float = 0.2
    mil_k: int = 1
    attention_dim: int = 64
    attention_heads: int = 8
    bag_loss_weight: float = 0.7
    chowder_hidden: str = "200,100"
    selection_metric: str = "val_acc"
    loss: str = "cross_entropy"
    scheduler: str = "cosine"

    @property
    def grid(self):
        if self.patch_mode in {"grid", "global_local"}:
            return self.grid_rows, self.grid_cols
        if self.patch_mode == "auto" and self.classifier.startswith("mil_"):
            return 2, 2
        return 1, 1

    @property
    def tile_count(self):
        return math.prod(self.grid) + int(self.patch_mode == "global_local")

    def model_options(self):
        """Used by both training and inference. No dataset or optimizer state."""
        return dict(
            classifier=self.classifier,
            classifier_bias=self.classifier_bias,
            mlp_activation=self.mlp_activation,
            mlp_hidden=self.mlp_hidden,
            mlp_dropout=self.mlp_dropout,
            adapter_dim=self.adapter_dim,
            adapter_type=self.adapter_type,
            adapter_hidden=self.adapter_hidden,
            adapter_activation=self.adapter_activation,
            adapter_dropout=self.adapter_dropout,
            patch_mode=self.patch_mode,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            tile_batch_size=self.tile_batch_size,
            image_size=self.image_size,
            attention_dim=self.attention_dim,
            mil_k=self.mil_k,
            attention_heads=self.attention_heads,
            bag_loss_weight=self.bag_loss_weight,
            chowder_hidden=tuple(int(w) for w in self.chowder_hidden.split(",")),
        )

    def validate(self):
        if self.model not in REGISTRY:
            raise ConfigError("Unknown backbone.")
        validate_model_options(self.model, self.image_size, self.classifier)
        classifier_widths(
            self.classifier, self.mlp_hidden, self.mlp_dropout, self.mlp_activation
        )
        if self.patch_mode not in {"whole", "grid", "global_local", "auto"}:
            raise ConfigError("Unknown patch mode.")
        if not 1 <= self.tile_batch_size <= 1024:
            raise ConfigError("Tile batch size must be between 1 and 1024.")
        if self.local_budget and (self.patch_mode != "global_local" or not 2 <= self.local_budget <= 64):
            raise ConfigError("Use a local tile budget of 2–64 with global + local extraction.")
        if self.patch_mode == "global_local":
            if not self.local_budget and self.grid_rows * self.grid_cols < 2:
                raise ConfigError("Global + local needs at least two local tiles.")
            if self.classifier in {"mil_clam", "mil_chowder", "mil_abmilx"}:
                raise ConfigError("Use mean, attention or ABMIL for global + local fusion.")
        if self.cache_features and (
            self.patch_mode not in {"grid", "global_local"} or self.augment
            or self.training_mode not in {"linear_probe", "frozen_head"}
        ):
            raise ConfigError("Feature caching needs a grid or global + local, a frozen head or linear probe, and augmentation off.")
        if not (1 <= self.grid_rows <= 32 and 1 <= self.grid_cols <= 32):
            raise ConfigError("Grid rows and columns must each be between 1 and 32.")
        if not 32 <= self.image_size <= 1024:
            raise ConfigError("Encoder resolution must be between 32 and 1024.")
        validate_training_strategy(self.training_mode, self.pretrained, self.classifier)
        if self.k_folds != 0 and not 2 <= self.k_folds <= 10:
            raise ConfigError("k_folds must be 0 (off) or between 2 and 10.")
        if not self.pretrained and (
            self.training_mode == "frozen"
            or (self.training_mode == "adapter" and self.adapter_type != "auto")
        ):
            raise ConfigError("Freezing the backbone requires pretrained weights.")
        if self.adapter_type not in {
            "auto",
            "legacy",
            "bypass",
            "linear",
            "mlp",
            "residual",
        }:
            raise ConfigError("Unknown feature adapter.")
        if not (1 <= self.adapter_dim <= 8192 and 1 <= self.adapter_hidden <= 8192):
            raise ConfigError("Adapter widths must be between 1 and 8192.")
        if (
            self.adapter_activation not in ACTIVATIONS
            or not 0 <= self.adapter_dropout < 1
        ):
            raise ConfigError(
                "Choose a supported adapter activation and dropout in [0, 1)."
            )
        if self.mil_k < 1 or (
            self.classifier in {"mil_clam", "mil_chowder"}
            and 2 * self.mil_k > self.tile_count
        ):
            raise ConfigError(
                f"CLAM and CHOWDER need at least 2 × K distinct tiles. Got {self.tile_count} tiles and K={self.mil_k}."
            )
        if not (1 <= self.attention_dim <= 4096 and 1 <= self.attention_heads <= 128):
            raise ConfigError("Use 1–4096 attention units and 1–128 heads.")
        if not 0 <= self.bag_loss_weight <= 1:
            raise ConfigError("CLAM bag loss weight must be between 0 and 1.")
        if len(classifier_widths("mlp", self.chowder_hidden, 0)) != 2:
            raise ConfigError("CHOWDER needs two hidden widths.")
        if self.selection_metric not in {"val_acc", "val_f1", "val_loss"}:
            raise ConfigError("Select validation accuracy, macro F1 or loss.")
        if self.loss not in {"cross_entropy", "balanced"} or self.scheduler not in {
            "cosine",
            "constant",
        }:
            raise ConfigError("Unsupported training loss or learning rate schedule.")
        if self.optimizer.lower() not in {"adam", "adamw", "sgd"}:
            raise ConfigError("Choose Adam, AdamW or SGD.")
        if (
            self.epochs < 1
            or self.batch_size < 1
            or not math.isfinite(self.lr)
            or self.lr <= 0
        ):
            raise ConfigError("Epochs, batch size and learning rate must be positive.")
        if not (
            self.val_split > 0
            and self.test_split > 0
            and self.val_split + self.test_split < 0.8
        ):
            raise ConfigError(
                "Use positive validation and test fractions with a sum below 0.8."
            )
        if self.num_workers < 0 or not 0 <= self.seed < 2**63:
            raise ConfigError("Use a nonnegative worker count and seed below 2^63.")
