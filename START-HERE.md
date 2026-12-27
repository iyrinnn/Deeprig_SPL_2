# DeepRig on a new computer

## Start the dashboard

1. Extract the complete DeepRig folder to a writable location. Keep the files together.
2. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/) on macOS or Windows using Linux containers. On Linux, use Docker Engine with Compose v2.
3. Open a terminal in the extracted folder containing `compose.yaml` and run the command below. You can also use `Start-DeepRig.bat` on Windows or `sh Start-DeepRig.command` on macOS or Linux.

```sh
docker compose up --build --wait deeprig
```

Open [DeepRig](http://127.0.0.1:8000). The first build downloads PyTorch and other packages. Allow several minutes and several GB of free space. The dashboard uses CPU in Docker. Pretrained weights download on first use. Charts and web fonts also use an internet connection.

If port 8000 is busy, create a file called `.env` beside `compose.yaml` containing `DEEPRIG_PORT=8001`. Repeat the command and open http://127.0.0.1:8001. If the launcher opens the default port, use the configured address directly.

- Stop with `docker compose stop deeprig`. Restart with `docker compose start deeprig`.
- If startup fails, run `docker compose logs --tail 60 deeprig`.
- The service listens on the local computer. It has no user authentication.
- Each installation starts with its own database. Docker volumes retain uploads, checkpoints and model weights on that computer. Copying the ZIP does not transfer those volumes. Keep the folder name stable so Compose reuses the same project.
- Use ZIP uploads for portability. A path entered in the dashboard must exist inside the container. For the optional separate Experiment Lab, see [its instructions](web/README.md).

## First frozen-head run

1. Click **New run → Dataset → Add a new dataset**. Upload the included `demo-shapes.zip` directly. It contains 120 synthetic PNGs in three class folders. You can also use your own ZIP with one folder per class.
2. Under **Model**, try **ResNet-18** and **Frozen Backbone + Trainable Head**. Keep **Initialization** set to **ImageNet pretrained**. If you previously chose random weights, set initialization back to pretrained in **Training** first.
3. Under **Classifier**, pick **ABMILX**. Under **Training**, try one epoch and **Automatic** device. Select **Execute workflow**.
4. Check the training log and results for the trainable parameter count. For your ViT experiment, use **ViT-B/16** at **224**. Compare heads using the same weights, dataset split, preprocessing and training budget. Whole-image and tiled heads use different inputs.

## Native dashboard with Python 3.11

This alternative supports Apple Silicon acceleration on compatible Macs. Use a fresh virtual environment on each computer. The dashboard does not need Node.js. For NVIDIA acceleration install the matching [PyTorch build](https://pytorch.org/get-started/locally/) inside the environment before installing the dashboard requirements.

macOS or Linux, from the project root

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r deeprig/requirements.txt
.venv/bin/python -m uvicorn deeprig.app.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell, from the project root

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r deeprig/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn deeprig.app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and use Ctrl+C to stop. Native runs save results under `deeprig/data`. Avoid starting two native servers on the same database.
