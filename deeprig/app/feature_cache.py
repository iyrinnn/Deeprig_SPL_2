"""Reuse deterministic frozen encoder embeddings across epochs and runs."""
import hashlib
import json
import os
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset


class FeatureBags(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        return torch.from_numpy(np.load(path, allow_pickle=False)), label


@torch.no_grad()
def cache_loaders(model, train, val, cfg, spec, root, device, emit, should_stop):
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("A trainable encoder cannot be cached.")
    model.eval()
    # Exclude the classifier and labels so different heads can reuse identical bags.
    signature = [1, cfg.model, spec, torch.__version__, torchvision.__version__, device.type]
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode())
    for name, tensor in model.encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    directory = root / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    loaders = []
    hits = 0
    for dataset in (train, val):
        records = []
        for index in range(len(dataset)):
            should_stop()
            views, label = dataset[index]
            key = hashlib.sha256(views.contiguous().numpy()).hexdigest()
            path = directory / (key + ".npy")
            if path.is_file():
                hits += 1
            else:
                embeddings = model.encode_views(views.to(device)).cpu().numpy()
                with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                    np.save(tmp, embeddings, allow_pickle=False)
                os.replace(tmp.name, path)
            records.append((path, label))
        loaders.append(DataLoader(FeatureBags(records), batch_size=cfg.batch_size,
                                  shuffle=dataset is train))
    emit("log", message=f"Frozen features: reused {hits} of {len(train) + len(val)} bags.")
    return loaders
