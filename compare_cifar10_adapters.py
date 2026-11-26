import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets

from cifar10_experiment import EPOCHS, MODELS, SPLIT
from deeprig_image_adapter import DeepRigImageAdapter


EMBEDDING_DIM = 512
ROOT = Path(__file__).resolve().parent


def progress(enabled, phase, **details):
    if enabled:
        print("PROGRESS " + json.dumps({"phase": phase, **details}), flush=True)


def shared_indices(dataset, count, seed):
    labels = torch.tensor(dataset.targets)
    generator = torch.Generator().manual_seed(seed)
    per_class = count // len(dataset.classes)
    indices = []
    for label in range(len(dataset.classes)):
        candidates = (labels == label).nonzero(as_tuple=True)[0]
        order = torch.randperm(len(candidates), generator=generator)[:per_class]
        indices.extend(candidates[order].tolist())
    return sorted(indices)


@torch.no_grad()
def extract_features(
    backbone, dataset, indices, device, split_name, report_progress=False
):
    loader = DataLoader(Subset(dataset, indices), batch_size=32)
    features = []
    targets = []
    for batch_number, (images, labels) in enumerate(loader, start=1):
        features.append(backbone(images.to(device)).flatten(1).cpu())
        targets.append(labels)
        if batch_number == 1 or batch_number % 10 == 0 or batch_number == len(loader):
            done = min(batch_number * loader.batch_size, len(indices))
            print(f"  {split_name} features {done}/{len(indices)}", flush=True)
            progress(report_progress, split_name.lower(), done=done, total=len(indices))
    return TensorDataset(torch.cat(features), torch.cat(targets))


def train_head(model, data, device, epochs, seed, report_progress=False):
    loader = DataLoader(
        data,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        epoch_loss = running_loss / len(data)
        print(f"  Epoch {epoch + 1}/{epochs}  train loss {epoch_loss:.4f}", flush=True)
        progress(report_progress, "fit", done=epoch + 1, total=epochs)


@torch.inference_mode()
def evaluate(model, data, device, num_classes):
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for inputs, labels in DataLoader(data, batch_size=64):
        predictions = model(inputs.to(device)).argmax(dim=1).cpu()
        pairs = labels * num_classes + predictions
        confusion += torch.bincount(pairs, minlength=num_classes**2).view_as(confusion)

    correct = confusion.diag()

    f1 = 2 * correct / (confusion.sum(dim=0) + confusion.sum(dim=1))
    return {
        "correct": int(correct.sum()),
        "test_count": len(data),
        "accuracy": int(correct.sum()) / len(data),
        "macro_f1": f1.mean().item(),
        "confusion_matrix": confusion.tolist(),
    }


def run_model(
    model_id, train_data, test_data, train_indices, test_indices, device, args
):
    name = MODELS[model_id]
    print(f"\n{name}", flush=True)
    progress(args.progress_json, "loading", model_id=model_id)

    torch.manual_seed(args.seed)
    image_adapter = DeepRigImageAdapter(model_id, embedding_dim=EMBEDDING_DIM).to(
        device
    )

    train_data.transform = test_data.transform = image_adapter.preprocess.transform
    encoder = image_adapter.encoder
    num_classes = len(train_data.classes)
    torch.manual_seed(args.seed)
    model = nn.Sequential(encoder.adapter, nn.Linear(EMBEDDING_DIM, num_classes)).to(
        device
    )

    started = perf_counter()
    train_features = extract_features(
        encoder.backbone,
        train_data,
        train_indices,
        device,
        "Train",
        args.progress_json,
    )
    train_feature_seconds = perf_counter() - started

    started = perf_counter()
    train_head(
        model, train_features, device, args.epochs, args.seed, args.progress_json
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_head_seconds = perf_counter() - started

    test_features = extract_features(
        encoder.backbone,
        test_data,
        test_indices,
        device,
        "Test",
        args.progress_json,
    )
    progress(args.progress_json, "evaluate")
    metrics = evaluate(model, test_features, device, num_classes)
    progress(args.progress_json, "done")
    return {
        "model": name,
        "checkpoint": image_adapter.preprocess.weights.name,
        "backbone_features": encoder.in_features,
        "embedding_dim": EMBEDDING_DIM,
        "train_feature_seconds": round(train_feature_seconds, 2),
        "train_head_seconds": round(train_head_seconds, 2),
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare DeepRig models on the same CIFAR-10 split."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--train-count", type=int, default=SPLIT["train_count"])
    parser.add_argument("--test-count", type=int, default=SPLIT["test_count"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SPLIT["seed"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--progress-json", action="store_true")
    args = parser.parse_args()
    for count, maximum, setting in (
        (args.train_count, 50000, "--train-count"),
        (args.test_count, 10000, "--test-count"),
    ):
        if not 10 <= count <= maximum or count % 10:
            parser.error(f"{setting} must be a multiple of 10 between 10 and {maximum}")
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = datasets.CIFAR10(args.data, train=True, download=False)
    test_data = datasets.CIFAR10(args.data, train=False, download=False)
    train_indices = shared_indices(train_data, args.train_count, args.seed)
    test_indices = shared_indices(test_data, args.test_count, args.seed + 1)
    split = {
        "dataset": "CIFAR-10",
        "seed": args.seed,
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "indices_sha256": hashlib.sha256(
            json.dumps([train_indices, test_indices]).encode()
        ).hexdigest(),
    }
    print(
        f"CIFAR-10 on {device}  |  train {len(train_indices)}  |  test {len(test_indices)}"
        f"  |  seed {args.seed}  |  {args.epochs} epochs",
        flush=True,
    )
    print(f"Shared split SHA-256 {split['indices_sha256']}", flush=True)

    results = []
    for model_id in args.models:
        results.append(
            run_model(
                model_id,
                train_data,
                test_data,
                train_indices,
                test_indices,
                device,
                args,
            )
        )

    print("\nTest results on the same held-out images")
    print(
        f"{'Model':<19} {'Correct':>10} {'Accuracy':>10} {'Macro F1':>10} "
        f"{'Train features':>16} {'Train head':>12}"
    )
    for result in results:
        correct = f"{result['correct']}/{result['test_count']}"
        print(
            f"{result['model']:<19} {correct:>10} {result['accuracy']:>10.2%} "
            f"{result['macro_f1']:>10.4f} {result['train_feature_seconds']:>15.2f}s "
            f"{result['train_head_seconds']:>11.2f}s"
        )

    if args.output:
        report = {
            "split": split,
            "device": str(device),
            "epochs": args.epochs,
            "classes": train_data.classes,
            "models": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
