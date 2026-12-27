from dataclasses import asdict, dataclass

import torch
from torch import nn
from torchvision import models as tvm

from .mil import AbmilxHead, ChowderHead, ClamHead, GatedAttentionPool


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    torchvision_name: str
    description: str
    size: str
    weights_name: str = "DEFAULT"


SPECS = [
    ModelSpec(
        "resnet18",
        "ResNet-18",
        "ResNet",
        "resnet18",
        "Residual CNN · compact baseline",
        "11.7M",
    ),
    ModelSpec(
        "resnet34",
        "ResNet-34",
        "ResNet",
        "resnet34",
        "Residual CNN · deeper baseline",
        "21.8M",
    ),
    ModelSpec(
        "resnet50",
        "ResNet-50",
        "ResNet",
        "resnet50",
        "Residual CNN · high-capacity benchmark",
        "25.6M",
    ),
    ModelSpec(
        "efficientnet_b0",
        "EfficientNet-B0",
        "EfficientNet",
        "efficientnet_b0",
        "Compound-scaled CNN · benchmark model",
        "5.3M",
    ),
    ModelSpec(
        "efficientnet_b1",
        "EfficientNet-B1",
        "EfficientNet",
        "efficientnet_b1",
        "Compound-scaled CNN · larger variant",
        "7.8M",
    ),
    ModelSpec(
        "mobilenet_v2",
        "MobileNet-V2",
        "MobileNet",
        "mobilenet_v2",
        "Mobile CNN · efficient baseline",
        "3.5M",
    ),
    ModelSpec(
        "mobilenet_v3_small",
        "MobileNet-V3 Small",
        "MobileNet",
        "mobilenet_v3_small",
        "Mobile CNN · low-resource option",
        "2.5M",
    ),
    ModelSpec(
        "mobilenet_v3_large",
        "MobileNet-V3 Large",
        "MobileNet",
        "mobilenet_v3_large",
        "Mobile CNN · benchmark variant",
        "5.5M",
    ),
    ModelSpec(
        "vgg16",
        "VGG-16",
        "VGG",
        "vgg16",
        "Classic deep CNN · benchmark model",
        "138.4M",
    ),
    ModelSpec(
        "densenet121",
        "DenseNet-121",
        "DenseNet",
        "densenet121",
        "Dense connectivity · compact research option",
        "8.0M",
    ),
    ModelSpec(
        "vit_b_16",
        "ViT-B/16",
        "Vision Transformer",
        "vit_b_16",
        "Vision Transformer · 16-pixel patches · 224px input",
        "86.6M",
        "IMAGENET1K_V1",
    ),
]
REGISTRY = {spec.key: spec for spec in SPECS}
SUPPORTED = list(REGISTRY)


class ConfigError(Exception):
    pass


def catalog():
    result = []
    for spec in SPECS:
        preset = get_weights(spec.key).transforms()
        result.append(dict(asdict(spec), input_size=preset.crop_size[0],
                           interpolation=preset.interpolation.value))
    return result


def get_weights(name: str, pretrained: bool = True):

    if not pretrained:
        return None
    tv_name = REGISTRY[name].torchvision_name
    weights_enum = tvm.get_model_weights(tv_name)
    return getattr(weights_enum, REGISTRY[name].weights_name)


VIT_MIL_CLASSIFIERS = frozenset(
    {"mil_mean", "mil_attention", "mil_abmil", "mil_clam", "mil_chowder", "mil_abmilx"}
)


def validate_model_options(
    name: str, image_size: int = 224, classifier: str = "linear"
):
    if name == "vit_b_16":
        if image_size != 224:
            raise ConfigError(
                "ViT-B/16 requires image_size=224 for this implementation and checkpoint."
            )
        if classifier.startswith("mil_") and classifier not in VIT_MIL_CLASSIFIERS:
            raise ConfigError("Unsupported MIL classifier for ViT-B/16.")


def replace_classifier(model: nn.Module, num_classes: int, bias=True) -> int:

    for head_name in ("classifier", "fc", "head", "heads"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Linear):
            in_features = head.in_features
            setattr(model, head_name, nn.Linear(in_features, num_classes, bias=bias))
            return in_features
        if isinstance(head, nn.Sequential):
            layers = list(head.named_children())
            for i in range(len(layers) - 1, -1, -1):
                key, layer = layers[i]
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    setattr(head, key, nn.Linear(in_features, num_classes, bias=bias))
                    return in_features
    raise ConfigError(
        f"Could not find a replaceable classifier in {type(model).__name__}."
    )


def strip_classifier(model: nn.Module) -> int:

    for head_name in ("classifier", "fc", "head", "heads"):
        head = getattr(model, head_name, None)
        if isinstance(head, nn.Linear):
            in_features = head.in_features
            setattr(model, head_name, nn.Identity())
            return in_features
        if isinstance(head, nn.Sequential):
            layers = list(head.named_children())
            for i in range(len(layers) - 1, -1, -1):
                key, layer = layers[i]
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    setattr(head, key, nn.Identity())
                    return in_features
    raise ConfigError(
        f"Could not find a replaceable classifier in {type(model).__name__}."
    )


HEAD_ONLY_MODES = {"linear_probe", "frozen_head"}


def validate_training_strategy(mode, pretrained, classifier):
    if mode not in {"adapter", "frozen", "finetune", *HEAD_ONLY_MODES}:
        raise ConfigError("Choose adapter, frozen_head, linear_probe or finetune.")
    if mode == "frozen_head" and not pretrained:
        raise ConfigError("Frozen Backbone + Trainable Head requires pretrained weights.")
    if mode == "linear_probe" and (not pretrained or classifier != "linear"):
        raise ConfigError("Linear probing requires pretrained weights and a linear classifier.")


class ResidualAdapter(nn.Module):
    def __init__(self, width, bottleneck, activation, dropout):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(width, bottleneck),
            ACTIVATIONS[activation](),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, width),
        )
        # Start from the original feature vector.
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)

    def forward(self, features):
        return features + self.branch(features)


class AdaptedClassifier(nn.Module):
    def __init__(
        self,
        backbone,
        in_features,
        num_classes,
        adapter_dim=512,
        bias=True,
        *,
        frozen=True,
        kind="legacy",
        hidden=256,
        activation="relu",
        dropout=0.2,
    ):
        super().__init__()
        self.backbone = backbone
        self.frozen = frozen
        if frozen:
            backbone.requires_grad_(False)
            backbone.eval()
        width = adapter_dim
        if kind == "bypass":
            self.adapter = nn.Identity()
            width = in_features
        elif kind == "linear":
            self.adapter = nn.Linear(in_features, width)
        elif kind == "mlp":
            self.adapter = nn.Sequential(
                nn.Linear(in_features, hidden),
                ACTIVATIONS[activation](),
                nn.Dropout(dropout),
                nn.Linear(hidden, width),
            )
        elif kind == "residual":
            self.adapter = ResidualAdapter(
                in_features, adapter_dim, activation, dropout
            )
            width = in_features
        elif kind == "legacy":
            self.adapter = nn.Sequential(
                nn.Linear(in_features, width),
                ACTIVATIONS[activation](),
                nn.Dropout(dropout),
            )
        else:
            raise ConfigError("Unknown feature adapter.")
        self.classifier = nn.Linear(width, num_classes, bias=bias)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, images):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            features = self.backbone(images).flatten(1)
        return self.classifier(self.adapter(features))


class MpsAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    def forward(self, features):
        height, width = features.shape[-2:]
        out_height, out_width = self.output_size
        if features.device.type != "mps" or (
            height % out_height == 0 and width % out_width == 0
        ):
            return super().forward(features)

        for dim, size, target in ((-2, height, out_height), (-1, width, out_width)):
            bins = []
            for index in range(target):
                start = index * size // target
                end = ((index + 1) * size + target - 1) // target
                bins.append(features.narrow(dim, start, end - start).mean(dim=dim))
            features = torch.stack(bins, dim=dim)
        return features


ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


def classifier_widths(kind, hidden, dropout, activation="relu"):
    if activation not in ACTIVATIONS:
        raise ConfigError("Choose ReLU, GELU or Tanh for the classifier activation.")
    if kind not in {
        "linear",
        "mlp",
        "attention_mlp",
        "mil_mean",
        "mil_attention",
        "mil_abmil",
        "mil_clam",
        "mil_chowder",
        "mil_abmilx",
    }:
        raise ConfigError("Unknown classifier.")
    if kind == "linear":
        return []
    try:
        widths = [int(value.strip()) for value in hidden.split(",")]
    except ValueError as exc:
        raise ConfigError("Enter comma-separated hidden layer widths.") from exc
    if not 1 <= len(widths) <= 6 or any(not 1 <= width <= 4096 for width in widths):
        raise ConfigError("Choose 1–6 hidden layers with 1–4096 units each.")
    if not 0 <= dropout < 1:
        raise ConfigError("Dropout must be between 0 (inclusive) and 1 (exclusive).")
    return widths


class FeatureClassifier(nn.Module):
    def __init__(
        self,
        encoder,
        features,
        classes,
        kind,
        widths,
        dropout,
        activation,
        bias,
        tile_shape=None,
        global_local=False,
        tile_batch_size=8,
        legacy_split=False,
        attention_dim=64,
        mil_k=1,
        bag_loss_weight=0.7,
        attention_heads=8,
        chowder_hidden=(200, 100),
    ):
        super().__init__()
        self.encoder = encoder
        self.kind = kind
        self.tile_shape = tile_shape
        self.global_local = global_local
        self.tile_batch_size = tile_batch_size
        if global_local and not kind.startswith("mil_"):
            features *= 2
        self.legacy_split = legacy_split
        layers = []
        for width in widths:
            layers.extend(
                [
                    nn.Linear(features, width),
                    ACTIVATIONS[activation](),
                    nn.Dropout(dropout),
                ]
            )
            features = width
        self.mlp = nn.Sequential(*layers)
        self.mil_head = None
        if kind == "mil_clam":
            self.mil_head = ClamHead(
                features, classes, bias, mil_k, attention_dim, bag_loss_weight
            )
        elif kind == "mil_chowder":
            self.mil_head = ChowderHead(
                features, classes, dropout, bias, mil_k, chowder_hidden
            )
        elif kind == "mil_abmilx":
            self.mil_head = AbmilxHead(features, classes, bias, attention_heads)
        elif kind == "mil_attention":
            self.attention = nn.Sequential(
                nn.Linear(features, attention_dim),
                nn.Tanh(),
                nn.Linear(attention_dim, 1),
            )
        elif kind == "mil_abmil":
            self.attention = GatedAttentionPool(features, attention_dim)
        elif kind == "attention_mlp":
            self.gate = nn.Sequential(nn.Linear(features, features), nn.Sigmoid())
        if self.mil_head is None:
            if global_local and kind.startswith("mil_"):
                features *= 2
            self.output = nn.Linear(features, classes, bias=bias)

    def encode_views(self, images):
        # Splitting trainable batch norm changes its statistics. Only chunk
        # evaluation or a frozen encoder with no trainable adapter.
        if not self.training or not any(p.requires_grad for p in self.encoder.parameters()):
            return torch.cat([self.encoder(chunk) for chunk in images.split(self.tile_batch_size)])
        return self.encoder(images)

    def forward(self, images, instance_labels=None):
        batch = images.size(0)
        tiles = 1
        cached = self.tile_shape and images.ndim == 3
        if cached:
            tiles = self.tile_shape[0]
            if images.shape[1] != tiles:
                raise ConfigError("Cached view count does not match this grid.")
            features = images.flatten(0, 1)
        elif self.tile_shape:
            if tuple(images.shape[1:]) != self.tile_shape:
                raise ConfigError(f"Expected per-image tile shape {self.tile_shape}.")
            tiles = images.size(1)
            images = images.flatten(0, 1)
        elif self.legacy_split:
            # Original CNN checkpoints split an already resized image.
            tiles = 4
            _, channels, height, width = images.shape
            padded = images
            if width % 2 or height % 2:
                padded = nn.functional.pad(
                    images, (0, width % 2, 0, height % 2), mode="replicate"
                )
            h, w = padded.shape[-2] // 2, padded.shape[-1] // 2
            patches = padded.reshape(batch, channels, 2, h, 2, w).permute(
                0, 2, 4, 1, 3, 5
            )
            images = patches.reshape(batch * tiles, channels, h, w)
            if min(h, w) < 32:
                images = nn.functional.interpolate(
                    images,
                    size=(max(32, h), max(32, w)),
                    mode="bilinear",
                    align_corners=False,
                )
        if not cached:
            features = self.encode_views(images) if self.tile_shape else self.encoder(images)
        if self.global_local:
            if self.kind.startswith("mil_"):
                features = self.mlp(features)
            views = features.reshape(batch, tiles, -1)
            global_view, local = views[:, 0], views[:, 1:]
            if self.kind == "mil_abmil":
                pooled = self.attention(local)
            elif self.kind == "mil_attention":
                pooled = (local * self.attention(local).softmax(dim=1)).sum(dim=1)
            else:
                pooled = local.mean(dim=1)
            fused = torch.cat([global_view, pooled], dim=1)
            if not self.kind.startswith("mil_"):
                fused = self.mlp(fused)
            if self.kind == "attention_mlp":
                fused = fused * self.gate(fused)
            return self.output(fused)
        if tiles > 1 and not self.kind.startswith("mil_"):
            features = features.reshape(batch, tiles, -1).mean(dim=1)
        features = self.mlp(features)
        if self.kind.startswith("mil_"):
            instances = features.reshape(batch, tiles, -1)
            if isinstance(self.mil_head, ClamHead):
                return self.mil_head(instances, instance_labels)
            if self.mil_head is not None:
                return self.mil_head(instances)
            if self.kind == "mil_attention":
                weights = self.attention(instances).softmax(dim=1)
                features = (instances * weights).sum(dim=1)
            elif self.kind == "mil_abmil":
                features = self.attention(instances)
            else:
                features = instances.mean(dim=1)
        elif self.kind == "attention_mlp":
            features = features * self.gate(features)
        return self.output(features)


def build_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    training_mode: str = "adapter",
    adapter_dim: int = 512,
    force_adapter: bool = False,
    log=print,
    classifier="linear",
    mlp_hidden="256",
    mlp_dropout=0.2,
    mlp_activation="relu",
    classifier_bias=True,
    adapter_type="auto",
    adapter_hidden=256,
    adapter_activation="relu",
    adapter_dropout=0.2,
    patch_mode="auto",
    grid_rows=2,
    grid_cols=2,
    image_size=224,
    attention_dim=64,
    mil_k=1,
    bag_loss_weight=0.7,
    attention_heads=8,
    chowder_hidden=(200, 100),
    from_checkpoint=False,
    tile_batch_size=8,
):
    validate_training_strategy(training_mode, pretrained or from_checkpoint, classifier)
    widths = classifier_widths(classifier, mlp_hidden, mlp_dropout, mlp_activation)
    name = name.lower().strip()
    if name not in REGISTRY:
        raise ConfigError(
            f"Unknown model '{name}'. Choose one of: {', '.join(SUPPORTED)}"
        )
    validate_model_options(name, image_size, classifier)
    spec = REGISTRY[name]
    ctor = getattr(tvm, spec.torchvision_name)
    weights = get_weights(name, pretrained)
    try:
        model = ctor(weights=weights)
    except Exception as e:
        if not pretrained:
            raise
        if training_mode in HEAD_ONLY_MODES:
            raise ConfigError("Could not load pretrained weights for the frozen backbone.") from e
        if name == "vit_b_16":
            raise ConfigError(
                "Could not load ViT_B_16_Weights.IMAGENET1K_V1. Check the weight cache/network "
                "or explicitly disable pretrained weights to train from scratch."
            ) from e
        if training_mode == "frozen" or adapter_type != "auto":
            raise ConfigError(
                f"Could not load pretrained weights for {spec.name}."
            ) from e
        log(
            f"Pretrained weights unavailable ({type(e).__name__}); continuing with random initialization."
        )
        model = ctor(weights=None)
        weights = None

    if name == "vgg16":
        model.avgpool = MpsAdaptiveAvgPool2d(model.avgpool.output_size)

    mode = training_mode
    if mode in {"adapter", "frozen"} and weights is None and not force_adapter:
        if mode == "frozen" or adapter_type != "auto":
            raise ConfigError("Freezing the backbone requires pretrained weights.")
        mode = "finetune"
        log(
            "Adapter mode requires pretrained weights; using full fine-tuning for this run."
        )
    kind = "bypass" if mode in HEAD_ONLY_MODES else adapter_type
    if kind == "auto":
        kind = "bypass" if mode == "finetune" else "legacy"
    if mode == "finetune" and kind == "bypass":
        replace_classifier(model, num_classes, bias=classifier_bias)
    else:
        in_features = strip_classifier(model)
        model = AdaptedClassifier(
            model,
            in_features,
            num_classes,
            adapter_dim,
            bias=classifier_bias,
            frozen=mode != "finetune",
            kind=kind,
            hidden=adapter_hidden,
            activation=adapter_activation,
            dropout=adapter_dropout,
        )
    legacy_mil = patch_mode == "auto" and classifier.startswith("mil_")
    tile_shape = None
    if patch_mode in {"grid", "global_local"} or (legacy_mil and name == "vit_b_16"):
        count = 4 if legacy_mil else grid_rows * grid_cols + int(patch_mode == "global_local")
        tile_shape = (count, 3, image_size, image_size)
    if classifier != "linear" or tile_shape:
        features = strip_classifier(model)
        model = FeatureClassifier(
            model,
            features,
            num_classes,
            classifier,
            widths,
            mlp_dropout,
            mlp_activation,
            classifier_bias,
            tile_shape=tile_shape,
            global_local=patch_mode == "global_local",
            tile_batch_size=tile_batch_size,
            legacy_split=legacy_mil and name != "vit_b_16",
            attention_dim=attention_dim,
            mil_k=mil_k,
            bag_loss_weight=bag_loss_weight,
            attention_heads=attention_heads,
            chowder_hidden=chowder_hidden,
        )
    return model, weights, mode
