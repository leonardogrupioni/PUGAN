"""Recreate the 200 normalised Stanford Dogs photos, which are not distributed with this repository.

    python tools/prepare_stanford.py [IMAGES_DIR]

IMAGES_DIR is pugan/real_images by default, the folder filled by tools/download_data.py. It can also
be the folder Images/n02110958-pug of the Stanford Dogs archive.

The photos are written to pugan/normalized_v2/real with the final step of the normalisation used in
the notebook. The image is resized to 512 pixels, cropped at the centre and compressed twice as JPEG
with the same quality, exactly as the notebook does. Needs numpy pandas pillow."""
import hashlib
import io
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZE, QUALITY = 512, (78, 94)


def normalise(path):
    seed = int(hashlib.md5(f"jpegq|{path.stem}".encode()).hexdigest()[:8], 16)
    save = {"format": "JPEG", "quality": random.Random(seed).randint(*QUALITY), "subsampling": 2}
    img = Image.open(path).convert("RGB")
    scale = SIZE / min(img.size)
    img = img.resize(tuple(max(SIZE, round(side * scale)) for side in img.size), Image.LANCZOS)
    left, top = (img.width - SIZE) // 2, (img.height - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    first = io.BytesIO()
    img.save(first, **save)
    return Image.open(first).convert("RGB"), save


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "pugan/real_images"
    out = ROOT / "pugan/normalized_v2/real"
    manifest = pd.read_csv(ROOT / "pugan/results/manifest.csv")
    keys = manifest.query("arm == 'real' and origin == 'stanford'").key
    missing = [k for k in keys if not (source / f"{k}.jpg").exists()]
    if missing:
        sys.exit(f"{len(missing)} photos not found in {source}, for example {missing[0]}.jpg")
    out.mkdir(parents=True, exist_ok=True)
    for k in keys:
        img, save = normalise(source / f"{k}.jpg")
        img.save(out / f"{k}.jpg", **save)
    print(f"{len(keys)} photos written to {out}")


if __name__ == "__main__":
    main()
