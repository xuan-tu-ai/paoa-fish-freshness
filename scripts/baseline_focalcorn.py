#!/usr/bin/env python3
"""The FocalCORN-Swin model of the earlier FFE study, unchanged, on the target sets (scenario D).

Checkpoint: focalcorn_swin_seed7.pth of the v1.0 release of
https://github.com/xuan-tu-ai/focalcorn-swin-ffe
(SHA256 46c7c09f1b9da22fdbef2560e63d491a875d962eb25bd74b944110818f8695df).

    python scripts/baseline_focalcorn.py --checkpoint weights/focalcorn_swin_seed7.pth \
        --targets data/figshare data/mfed
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paoa.data import Dataset  # noqa: E402
from paoa.protocols import score  # noqa: E402

SEED = 123


class FocalCornSwin(torch.nn.Module):
    """Swin-Tiny, global average pooling and a CORN head with two conditional logits."""

    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False,
                                          num_classes=0)
        self.fc = torch.nn.Linear(self.backbone.num_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone.forward_features(x).mean(dim=[1, 2]))


def corn_grade(logits: torch.Tensor) -> torch.Tensor:
    return (torch.cumprod(torch.sigmoid(logits), dim=1) > 0.5).sum(dim=1)


@torch.no_grad()
def grade_all(model: torch.nn.Module, images: np.ndarray, device: str, bs: int = 64) -> np.ndarray:
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for s in range(0, len(images), bs):
        x = torch.stack([tf(Image.fromarray(np.asarray(im))) for im in images[s:s + bs]])
        out.append(corn_grade(model(x.to(device))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "baseline_focalcorn.csv"))
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stamp = {"seed": SEED, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
             "torch": torch.__version__, "timm": timm.__version__, "args": sys.argv[1:],
             "time": datetime.now().isoformat(timespec="seconds")}
    print(f"[STAMP] {json.dumps(stamp)}", flush=True)
    model = FocalCornSwin()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.to(device).eval()

    rows = []
    for root in args.targets:
        ds = Dataset.load(root)
        y, p = ds.labels, grade_all(model, ds.images(), device)
        units = {"photo": (y, p)}
        fish = ds.index["fish"]
        if len(np.unique(fish)) < len(fish):
            keys = np.unique(fish)
            units["fish"] = (np.array([y[fish == k][0] for k in keys]),
                             np.array([int(np.median(p[fish == k])) for k in keys]))
        for unit, (yt, yp) in units.items():
            r = {"target": ds.root.name, "unit": unit, **score(yt, yp),
                 "pred_share": "/".join(f"{v:.4f}" for v in np.bincount(yp, minlength=3) / len(yp))}
            rows.append(r)
            print(f"[{r['target']} {unit}] acc {r['acc']:.4f}  qwk {r['qwk']:.4f}  "
                  f"nf->hf {r['nf_as_hf']:.4f}  n {r['n']}  predicted HF/F/NF {r['pred_share']}",
                  flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        f.write(f"# {json.dumps(stamp)}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
