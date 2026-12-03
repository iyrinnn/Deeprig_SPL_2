"""Makes a small synthetic image dataset (circles / squares / triangles) so you can
test the whole pipeline without downloading anything.
    python make_demo_dataset.py demo_shapes
"""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_shapes")
random.seed(0)
for cls in ("circle", "square", "triangle"):
    (out / cls).mkdir(parents=True, exist_ok=True)
    for i in range(40):
        bg = tuple(random.randint(0, 80) for _ in range(3))
        fg = tuple(random.randint(150, 255) for _ in range(3))
        im = Image.new("RGB", (96, 96), bg)
        d = ImageDraw.Draw(im)
        x, y, s = random.randint(20, 40), random.randint(20, 40), random.randint(24, 40)
        if cls == "circle":
            d.ellipse([x, y, x + s, y + s], fill=fg)
        elif cls == "square":
            d.rectangle([x, y, x + s, y + s], fill=fg)
        else:
            d.polygon([(x + s // 2, y), (x, y + s), (x + s, y + s)], fill=fg)
        im.save(out / cls / f"{i:03d}.png")
print(f"Wrote {out}/ (3 classes x 40 images)")
