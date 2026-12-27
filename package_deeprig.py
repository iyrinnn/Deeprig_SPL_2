"""Build a source-only release with a synthetic demo, independent of Git."""
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = """
START-HERE.md README.md CODE_GUIDE.md LICENSE-pytorch-tutorials.txt
Start-DeepRig.bat Start-DeepRig.command Dockerfile .dockerignore compose.yaml
requirements.txt requirements-baselines.txt package_deeprig.py
cifar10_adapter_results.json cifar10_experiment.py compare_cifar10_adapters.py
deeprig_backbone_adapter.py deeprig_image_adapter.py
input_adapter_simulation/*.py input_adapter_simulation/requirements.txt
input_adapter_simulation/model_registry.json input_adapter_simulation/README.md
deeprig/app/*.py deeprig/app/static/index.html deeprig/tests/test_*.py
deeprig/README.md deeprig/VERIFICATION.md deeprig/requirements*.txt
deeprig/make_demo_dataset.py deeprig/run_cli.py
web/README.md web/requirements.txt web/server.py web/index.html
web/vite.config.js web/package*.json web/src/*.jsx web/src/*.css
""".split()


def package():
    target = ROOT / "DeepRig-portable.zip"
    with tempfile.TemporaryDirectory() as tmp:
        demo = Path(tmp) / "shapes"
        subprocess.run([sys.executable, ROOT / "deeprig/make_demo_dataset.py", demo], check=True)
        sample = Path(tmp) / "demo-shapes.zip"
        with ZipFile(sample, "w", ZIP_DEFLATED) as archive:
            for image in sorted(demo.glob("*/*.png")):
                archive.write(image, image.relative_to(demo))
        with ZipFile(target, "w", ZIP_DEFLATED) as archive:
            for pattern in FILES:
                files = sorted(ROOT.glob(pattern))
                if not files:
                    raise FileNotFoundError(pattern)
                for file in files:
                    archive.write(file, Path("DeepRig") / file.relative_to(ROOT))
            archive.write(sample, "DeepRig/demo-shapes.zip")
    print(target)


if __name__ == "__main__":
    package()
