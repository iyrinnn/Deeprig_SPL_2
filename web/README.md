# DeepRig Experiment Lab

Pick two image models and see how they perform on the same CIFAR-10 images.
Watch each model load, train, and finish testing, then compare the scores and
timings side by side. Every run uses 2,000 training images and 1,000 test images
selected with seed 42.

## Start locally

From the repository root in PowerShell, with the project's Python virtual
environment and an active Node.js installation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-baselines.txt -r web\requirements.txt
Push-Location web
npm ci
npm run build
Pop-Location
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8765
```

Open [DeepRig on localhost](http://127.0.0.1:8765).

If CIFAR-10 is missing, run this once from the repository root before starting
an experiment:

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
