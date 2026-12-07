#!/usr/bin/env python3
"""Eye boxes of the Figshare eye photos with the released detector.

Each photo is rotated by its EXIF orientation and shrunk so that its longer side is at most 1280 px;
the box of the highest-scoring detection is kept, in pixels of that shrunk photo.

    python scripts/detect_eyes.py --zip "data/raw/Dataset Of Fish Freshness.zip" \
        --weights weights/eye_detector.pth --out annotations/figshare_eye_boxes.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paoa.data import figshare_grade  # noqa: E402
from paoa.detector import detect, load_detector  # noqa: E402

ZIP_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(f"[STAMP] gpu {torch.cuda.get_device_name(0)}; torch {torch.__version__}; "
          f"args {sys.argv[1:]}")
    z = zipfile.ZipFile(args.zip)
    names = sorted(n for n in z.namelist() if n.lower().endswith(ZIP_EXT) and "__MACOSX" not in n)
    names = [n for n in names if Path(n).parts[-2].lower().endswith("eye")
             and figshare_grade("/".join(Path(n).parts[:-1])) is not None]
    model = load_detector(args.weights)
    rows = []
    for i, n in enumerate(names):
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(n)))).convert("RGB")
        img.thumbnail((1280, 1280), Image.BICUBIC)
        box, s = detect(model, img)
        rows.append({"id": n, "width": img.size[0], "height": img.size[1],
                     **dict(zip(("x0", "y0", "x1", "y1"), map(repr, box))), "score": repr(s)})
        if i % 500 == 0:
            print(f"[DETECT] {i}/{len(names)}", flush=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] {len(rows)} boxes -> {args.out}")


if __name__ == "__main__":
    main()
