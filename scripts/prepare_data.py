#!/usr/bin/env python3
"""Index, 448 px eye images and eye boxes of FFE, the MFED development subset and Figshare.

    python scripts/prepare_data.py ffe --src data/raw/FFE --out data/ffe
    python scripts/prepare_data.py mfed --src "data/raw/Multistage Fish Eye Dataset" --out data/mfed
    python scripts/prepare_data.py figshare --src "data/raw/Dataset Of Fish Freshness.zip" \
        --out data/figshare
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paoa import data as D  # noqa: E402

ANNOTATIONS = Path(__file__).resolve().parents[1] / "annotations"
MAX_SIDE = 1280
ZIP_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
BOX = ("x0", "y0", "x1", "y1")


def f32(v: float) -> str:
    return repr(float(np.float32(v)))


def write(out: Path, rows: list[dict], images) -> None:
    arr = np.lib.format.open_memmap(out / "images448.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(rows), D.SIZE, D.SIZE, 3))
    for i, im in enumerate(images):
        arr[i] = np.asarray(im.resize((D.SIZE, D.SIZE), Image.BICUBIC))
    arr.flush()
    D.write_index(rows, out / "index.csv")
    grades = np.bincount([r["label"] for r in rows]).tolist()
    print(f"[PREPARE] {len(rows)} photos, grades {grades} -> {out}")


def ffe(src: Path, out: Path) -> None:
    boxes = {r["id"]: r for r in D.read_csv(ANNOTATIONS / "ffe_eye_boxes.csv")}
    items = D.ffe_items(src)
    dates = [D.ffe_date(i) for i, _, _ in items]
    camp, day = D.ffe_campaign_day(dates)
    rows = []
    for (i, label, species), date, c, d in zip(items, dates, camp, day):
        b = boxes[i]
        w, h = int(b["width"]), int(b["height"])
        rel = [int(b["x0"]) / w, int(b["y0"]) / h, int(b["x1"]) / w, int(b["y1"]) / h]
        rows.append({"id": i, "label": label, "species": species, "date": date, "campaign": c,
                     "day": d, **{k: f32(v) for k, v in zip(BOX, rel)}})
    write(out, rows, (Image.open(src / r["id"]).convert("RGB") for r in rows))


def mfed(src: Path, out: Path) -> None:
    boxes = {r["id"]: r for r in D.read_csv(ANNOTATIONS / "mfed_eye_boxes.csv")}
    rows, crops = [], []
    for label, grade in enumerate(D.GRADES):
        for p in sorted((src / grade).glob("*.png"), key=lambda q: int(q.stem)):
            i, n = f"{grade}/{p.name}", int(p.stem)
            b = boxes[i]
            if b["source"] == "none" or (n - 1) // D.MFED_BLOCK not in D.MFED_DEV_BLOCKS:
                continue
            box = [int(b[k]) for k in BOX]
            rows.append({"id": i, "label": label, "number": n, "block": (n - 1) // D.MFED_BLOCK,
                         "session": f"{label}_{(n - 1) // D.MFED_SESSION}",
                         "fish": label * 100000 + (n - 1) // D.MFED_FISH,
                         **{k: f32(v) for k, v in zip(BOX, D.box_in_crop(box))}})
            crops.append((p, box))
    images = (Image.fromarray(D.square_crop(np.asarray(Image.open(p).convert("RGB")), box,
                                            round_ends=True)) for p, box in crops)
    write(out, rows, images)


def figshare(src: Path, out: Path) -> None:
    boxes = {r["id"]: r for r in D.read_csv(ANNOTATIONS / "figshare_eye_boxes.csv")}
    z = zipfile.ZipFile(src)
    names = sorted(n for n in z.namelist() if n.lower().endswith(ZIP_EXT) and "__MACOSX" not in n)
    names = [n for n in names if Path(n).parts[-2].lower().endswith("eye")
             and D.figshare_grade("/".join(Path(n).parts[:-1])) is not None]
    rows = []
    for j, n in enumerate(names):
        folder = "/".join(Path(n).parts[:-1])
        box = [float(boxes[n][k]) for k in BOX]
        rows.append({"id": n, "label": D.figshare_grade(folder),
                     "species": D.figshare_species(folder), "fish": j, "score": boxes[n]["score"],
                     **{k: f32(v) for k, v in zip(BOX, D.box_in_crop(box))}})
    for key in sorted({(r["species"], r["label"]) for r in rows}):
        sel = sorted((r for r in rows if (r["species"], r["label"]) == key), key=lambda r: r["id"])
        for k, r in enumerate(sel):
            r["session"] = f"{key[0]}|{key[1]}|{k // D.FIGSHARE_SESSION}"

    def images():
        for r in rows:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(r["id"])))).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
            b = boxes[r["id"]]
            assert img.size == (int(b["width"]), int(b["height"])), (r["id"], img.size)
            yield Image.fromarray(D.square_crop(np.asarray(img), [float(b[k]) for k in BOX]))

    write(out, rows, images())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["ffe", "mfed", "figshare"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "images448.npy").exists(), f"{out} is already prepared"
    {"ffe": ffe, "mfed": mfed, "figshare": figshare}[args.dataset](Path(args.src), out)


if __name__ == "__main__":
    main()
