"""Dataset indices, eye crops and prepared arrays for FFE, MFED and Figshare."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRADES = ("Highly Fresh", "Fresh", "Not Fresh")
SIZE = 448
CROP_FACTOR = 1.8
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
FFE_CAMPAIGNS = {"A": ("20190930", "20191005"), "B": ("20191014", "20191019"),
                 "C": ("20191110", "20191115")}
MFED_BLOCK, MFED_SESSION, MFED_FISH = 400, 25, 5
MFED_DEV_BLOCKS = (0, 2)
FIGSHARE_SESSION = 25
FIGSHARE_GRADE_WORDS = (("medium", 1), ("spoil", 2), ("fresh", 0))
FIGSHARE_SPECIES = {"Pangash": "Pangas", "Rui": "Rohu", "Telapia": "Tilapia"}
INT_COLUMNS = ("label", "day", "number", "block", "fish")
FLOAT_COLUMNS = ("x0", "y0", "x1", "y1", "score")


def ffe_items(root: Path) -> list[tuple[str, int, str]]:
    """(id, grade, species) of every FFE image, folders and files in sorted order."""
    out = []
    for folder in sorted(p.name for p in root.iterdir() if p.is_dir()):
        parts = folder.split(" - ")
        if len(parts) != 2 or parts[1].strip() not in GRADES:
            continue
        for name in sorted(p.name for p in (root / folder).iterdir()):
            if name.lower().endswith(IMAGE_EXT):
                out.append((f"{folder}/{name}", GRADES.index(parts[1].strip()), parts[0].strip()))
    return out


def ffe_date(image_id: str) -> str:
    return re.search(r"(20\d{6})", Path(image_id).name).group(1)


def ffe_campaign_day(dates: list[str]) -> tuple[list[str], list[int]]:
    """Capture campaign of each date and the day of that date within its campaign (1-6)."""
    camp = [next(c for c, (lo, hi) in FFE_CAMPAIGNS.items() if lo <= d <= hi) for d in dates]
    days = {c: sorted({d for d, k in zip(dates, camp) if k == c}) for c in set(camp)}
    return camp, [days[c].index(d) + 1 for d, c in zip(dates, camp)]


def mfed_number(image_id: str) -> int:
    return int(Path(image_id).stem)


def figshare_grade(folder: str) -> int | None:
    for part in folder.split("/"):
        for word, grade in FIGSHARE_GRADE_WORDS:
            if word in part.lower():
                return grade
    return None


def figshare_species(folder: str) -> str:
    words = [w for w, _ in FIGSHARE_GRADE_WORDS]
    parts = [p for p in folder.split("/") if p and not any(w in p.lower() for w in words)]
    return parts[-1] if parts else "all"


def square_crop(a: np.ndarray, box: list[float], factor: float = CROP_FACTOR,
                round_ends: bool = False) -> np.ndarray:
    """Square crop centred on the box, side factor x the longer box side, edges replicated.

    round_ends rounds both crop ends (MFED crops); otherwise the start and the side are rounded.
    """
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = factor * max(box[2] - box[0], box[3] - box[1]) / 2
    x0, y0 = round(cx - half), round(cy - half)
    if round_ends:
        x1, y1 = round(cx + half), round(cy + half)
    else:
        x1, y1 = x0 + round(2 * half), y0 + round(2 * half)
    ys = np.clip(np.arange(y0, y1), 0, a.shape[0] - 1)
    xs = np.clip(np.arange(x0, x1), 0, a.shape[1] - 1)
    return a[ys][:, xs]


def box_in_crop(box: list[float], factor: float = CROP_FACTOR) -> list[float]:
    """Eye box as fractions of the square crop centred on it."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = factor * max(bw, bh)
    return [0.5 - bw / side / 2, 0.5 - bh / side / 2, 0.5 + bw / side / 2, 0.5 + bh / side / 2]


def write_index(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class Dataset:
    """A prepared dataset: index.csv, images448.npy and features/<backbone>.npz."""

    root: Path
    index: dict[str, np.ndarray]

    @classmethod
    def load(cls, root: str | Path) -> Dataset:
        root = Path(root)
        rows = read_csv(root / "index.csv")
        cols = {}
        for k in rows[0]:
            v = [r[k] for r in rows]
            cols[k] = (np.array(v, int) if k in INT_COLUMNS else
                       np.array(v, float) if k in FLOAT_COLUMNS else np.array(v))
        return cls(root, cols)

    def __len__(self) -> int:
        return len(self.index["id"])

    @property
    def labels(self) -> np.ndarray:
        return self.index["label"]

    @property
    def boxes(self) -> np.ndarray:
        return np.stack([self.index[k] for k in ("x0", "y0", "x1", "y1")], 1).astype(np.float32)

    def images(self) -> np.ndarray:
        return np.load(self.root / "images448.npy", mmap_mode="r")

    def features(self, backbones: tuple[str, ...]) -> dict[str, np.ndarray]:
        """Eye features per backbone: mean_eye and mean_eye15 side by side, float64."""
        out = {}
        for b in backbones:
            z = np.load(self.root / "features" / f"{b}.npz")
            out[b] = np.concatenate([z["mean_eye"], z["mean_eye15"]], axis=1).astype(np.float64)
        return out
