import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision.transforms import ToPILImage
from input_preprocessing_adapter import InputPreprocessingAdapter

parser = argparse.ArgumentParser(description="Run the DeepRig input adapter demo.")
parser.add_argument("--image", help="Optional path to a local image file.")
parser.add_argument("--model", default="resnet50", help="Model key from model_registry.json.")
parser.add_argument(
    "--output",
    default="preprocessed_preview.png",
    help="Where to save the visible preprocessed image.",
)
args = parser.parse_args()

# A synthetic image makes the demo runnable immediately. Pass --image to use a
# real image instead.
if args.image:
    image = Image.open(args.image).convert("RGB")
else:
    image = Image.new("RGB", (400, 300), color="royalblue")

adapter = InputPreprocessingAdapter(
    backbone_name=args.model,
    is_training=False,
)

batch = adapter(image)
print("Selected model:", args.model)
print("Input tensor shape:", tuple(batch.shape))  # (1, 3, 224, 224)
print("Normalized value range:", (batch.min().item(), batch.max().item()))

# Reverse normalization for display only; the model input stays normalized.
mean = torch.tensor(adapter.mean).view(1, 3, 1, 1)
std = torch.tensor(adapter.std).view(1, 3, 1, 1)
display_tensor = (batch.cpu() * std + mean).clamp(0, 1)
preview_path = Path(args.output).expanduser().resolve()
ToPILImage()(display_tensor[0]).save(preview_path)
print("Saved visible preprocessing preview to:", preview_path)
