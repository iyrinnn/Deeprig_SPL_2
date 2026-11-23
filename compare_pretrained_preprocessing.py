
from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple

import torchvision
from torchvision import models


@dataclass
class PreprocessingConfig:
    model: str
    weights: str
    crop_size: Any
    resize_size: Any
    mean: Any
    std: Any
    interpolation: str
    antialias: Any


# These cover the models already used or added to the DeepRig experiments.
WEIGHT_PRESETS = (
    ("ResNet-18", models.ResNet18_Weights.DEFAULT),
    ("ResNet-50", models.ResNet50_Weights.DEFAULT),
    ("MobileNetV3-Large", models.MobileNet_V3_Large_Weights.DEFAULT),
    ("EfficientNet-B0", models.EfficientNet_B0_Weights.DEFAULT),
    ("VGG-16", models.VGG16_Weights.DEFAULT),
)


def _value(transform: Any, name: str) -> Any:
    """Read common preset settings while handling torchvision version changes."""
    value = getattr(transform, name, None)
    if value is None:
        return None
    if name == "interpolation":
        return getattr(value, "name", str(value))
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return value


def collect_configs() -> Tuple[PreprocessingConfig, ...]:
    rows = []
    for model_name, weight_enum in WEIGHT_PRESETS:
        preset = weight_enum.transforms()
        rows.append(
            PreprocessingConfig(
                model=model_name,
                weights=weight_enum.name,
                crop_size=_value(preset, "crop_size"),
                resize_size=_value(preset, "resize_size"),
                mean=_value(preset, "mean"),
                std=_value(preset, "std"),
                interpolation=_value(preset, "interpolation"),
                antialias=_value(preset, "antialias"),
            )
        )
    return tuple(rows)


def main() -> None:
    print(f"torchvision version: {torchvision.__version__}")
    print("Source: each torchvision weights enum's transforms() preset")
    print("Weights are not downloaded by this comparison.\n")
    for config in collect_configs():
        print(f"{config.model} ({config.weights})")
        for key, value in asdict(config).items():
            if key != "model":
                print(f"  {key}: {value}")
        print()


if __name__ == "__main__":
    main()
