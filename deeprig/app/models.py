"""Supported torchvision image-classification backbones for DeepRig."""

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torchvision import models as tvm


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    torchvision_name: str
    description: str
    size: str


# Includes the models already benchmarked in this workspace, the earlier CLI
# catalogue, and DenseNet121 used as an extensible torchvision example.
SPECS = [
    ModelSpec("resnet18", "ResNet-18", "ResNet", "resnet18", "Residual CNN · compact baseline", "11.7M"),
    ModelSpec("resnet34", "ResNet-34", "ResNet", "resnet34", "Residual CNN · deeper baseline", "21.8M"),
    ModelSpec("resnet50", "ResNet-50", "ResNet", "resnet50", "Residual CNN · high-capacity benchmark", "25.6M"),
    ModelSpec("efficientnet_b0", "EfficientNet-B0", "EfficientNet", "efficientnet_b0", "Compound-scaled CNN · benchmark model", "5.3M"),
    ModelSpec("efficientnet_b1", "EfficientNet-B1", "EfficientNet", "efficientnet_b1", "Compound-scaled CNN · larger variant", "7.8M"),
    ModelSpec("mobilenet_v2", "MobileNet-V2", "MobileNet", "mobilenet_v2", "Mobile CNN · efficient baseline", "3.5M"),
    ModelSpec("mobilenet_v3_small", "MobileNet-V3 Small", "MobileNet", "mobilenet_v3_small", "Mobile CNN · low-resource option", "2.5M"),
    ModelSpec("mobilenet_v3_large", "MobileNet-V3 Large", "MobileNet", "mobilenet_v3_large", "Mobile CNN · benchmark variant", "5.5M"),
    ModelSpec("vgg16", "VGG-16", "VGG", "vgg16", "Classic deep CNN · benchmark model", "138.4M"),
    ModelSpec("densenet121", "DenseNet-121", "DenseNet", "densenet121", "Dense connectivity · compact research option", "8.0M"),
]
REGISTRY = {spec.key: spec for spec in SPECS}
SUPPORTED = list(REGISTRY)


class ConfigError(Exception):
    """A supported model or training option was configured incorrectly."""


def catalog():
    return [asdict(spec) for spec in SPECS]


def get_weights(name: str, pretrained: bool = True):
    """Return the official torchvision weights preset when it is available."""
    if not pretrained:
        return None
    tv_name = REGISTRY[name].torchvision_name
    weights_enum = tvm.get_model_weights(tv_name)
    return weights_enum.DEFAULT


def replace_classifier(model: nn.Module, num_classes: int) -> int:
    """Replace the final Linear layer and return its input feature count."""
    for head_name in ("classifier", "fc", "head"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Linear):
            in_features = head.in_features
            setattr(model, head_name, nn.Linear(in_features, num_classes))
            return in_features
        if isinstance(head, nn.Sequential):
            layers = list(head.children())
            for i in range(len(layers) - 1, -1, -1):
                if isinstance(layers[i], nn.Linear):
                    in_features = layers[i].in_features
                    layers[i] = nn.Linear(in_features, num_classes)
                    setattr(model, head_name, nn.Sequential(*layers))
                    return in_features
    raise ConfigError(f"Could not find a replaceable classifier in {type(model).__name__}.")


def strip_classifier(model: nn.Module) -> int:
    """Replace the final Linear layer with Identity for feature extraction."""
    for head_name in ("classifier", "fc", "head"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Linear):
            in_features = head.in_features
            setattr(model, head_name, nn.Identity())
            return in_features
        if isinstance(head, nn.Sequential):
            layers = list(head.children())
            for i in range(len(layers) - 1, -1, -1):
                if isinstance(layers[i], nn.Linear):
                    in_features = layers[i].in_features
                    layers[i] = nn.Identity()
                    setattr(model, head_name, nn.Sequential(*layers))
                    return in_features
    raise ConfigError(f"Could not find a replaceable classifier in {type(model).__name__}.")


class AdaptedClassifier(nn.Module):
    """Frozen pretrained backbone with DeepRig's shared 512-D adapter head."""

    def __init__(self, backbone: nn.Module, in_features: int, num_classes: int, adapter_dim: int = 512):
        super().__init__()
        self.backbone = backbone
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.adapter = nn.Sequential(nn.Linear(in_features, adapter_dim), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.classifier = nn.Linear(adapter_dim, num_classes)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        return self.classifier(self.adapter(features))


class MpsAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    def forward(self, features):
        height, width = features.shape[-2:]
        out_height, out_width = self.output_size
        if features.device.type != "mps" or (height % out_height == 0 and width % out_width == 0):
            return super().forward(features)
        # Use the same floor/ceil bin boundaries as adaptive pooling.
        for dim, size, target in ((-2, height, out_height), (-1, width, out_width)):
            bins = []
            for index in range(target):
                start = index * size // target
                end = ((index + 1) * size + target - 1) // target
                bins.append(features.narrow(dim, start, end - start).mean(dim=dim))
            features = torch.stack(bins, dim=dim)
        return features


def build_model(name: str, num_classes: int, pretrained: bool = True, training_mode: str = "adapter",
                adapter_dim: int = 512, force_adapter: bool = False, log=print):
    name = name.lower().strip()
    if name not in REGISTRY:
        raise ConfigError(f"Unknown model '{name}'. Choose one of: {', '.join(SUPPORTED)}")
    spec = REGISTRY[name]
    ctor = getattr(tvm, spec.torchvision_name)
    weights = get_weights(name, pretrained)
    try:
        model = ctor(weights=weights)
    except Exception as e:
        if not pretrained:
            raise
        log(f"Pretrained weights unavailable ({type(e).__name__}); continuing with random initialization.")
        model = ctor(weights=None)
        weights = None

    if name == "vgg16":
        model.avgpool = MpsAdaptiveAvgPool2d(model.avgpool.output_size)

    if training_mode == "adapter" and (weights is not None or force_adapter):
        in_features = strip_classifier(model)
        return AdaptedClassifier(model, in_features, num_classes, adapter_dim), weights, "adapter"
    replace_classifier(model, num_classes)
    if training_mode == "adapter":
        log("Adapter mode requires pretrained weights; using full fine-tuning for this run.")
    return model, weights, "finetune"
