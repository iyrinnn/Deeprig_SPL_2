# DeepRig Experiment Lab

Pick two image models and see how they perform on the same CIFAR-10 images.
Watch each model load, train, and finish testing, then compare the scores and
timings side by side. Every run uses 2,000 training images and 1,000 test images
selected with seed 42.

## Start locally

Use Docker Compose as described in the root [README](../README.md). The Lab is
available at `http://localhost:8765`. To run just this service:

```bash
docker compose up --build experiment-lab
```

Open [DeepRig Experiment Lab on localhost](http://localhost:8765).

For Docker, populate the Lab volume once from the repository root before running a fresh comparison.

```sh
docker compose run --rm experiment-lab python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', download=True)"
```

For a native Windows installation, use the local Python environment instead.

```powershell
.\.venv\Scripts\python.exe -c "from torchvision.datasets import CIFAR10; CIFAR10('data', download=True)"
```

Torchvision downloads any missing model weights when you first run a model. The
server uses `data/torch-cache/verified` if that checkpoint cache exists. Set
`TORCH_HOME` to point to a different cache.

**Saved benchmark** displays the repository's existing test results. **Run
experiment** starts a fresh comparison. The server tracks one active experiment
and keeps its latest run in memory until the server restarts. Stopping a run
terminates its local benchmark process.

The training loop adapts Sasank Chilamkurthy's
[PyTorch transfer learning tutorial](https://github.com/pytorch/tutorials/blob/main/beginner_source/transfer_learning_tutorial.py).
See the [BSD license notice](../LICENSE-pytorch-tutorials.txt).
