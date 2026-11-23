"""Load model definitions from the user-editable model_registry.json file."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple


REGISTRY_PATH = Path(__file__).with_name("model_registry.json")
ALIASES = {
    "vggnet": "vgg16",
    "vgg_net": "vgg16",
    "mobilenetv3": "mobilenet_v3",
}


def load_model_registry() -> Dict[str, Dict[str, Any]]:
    with REGISTRY_PATH.open(encoding="utf-8") as registry_file:
        registry = json.load(registry_file)
    if not isinstance(registry, dict):
        raise ValueError(f"{REGISTRY_PATH} must contain a JSON object.")
    return registry


def resolve_model(name: str) -> Tuple[str, Dict[str, Any]]:
    key = name.lower().replace("-", "_")
    key = ALIASES.get(key, key)
    registry = load_model_registry()
    if key not in registry:
        raise ValueError(
            f"Unknown model {name!r}. Add it to {REGISTRY_PATH.name}. "
            f"Available models: {', '.join(sorted(registry))}"
        )
    config = registry[key]
    if "torchvision_model" not in config:
        raise ValueError(f"Registry entry {key!r} needs 'torchvision_model'.")
    return key, config
