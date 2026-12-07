#!/usr/bin/env python3
"""Grayscale eye features of prepared datasets; writes <dataset>/features/<backbone>.npz.

    python scripts/extract_features.py data/ffe data/mfed data/figshare
    python scripts/extract_features.py data/figshare --backbones dinov2_l
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paoa.data import Dataset  # noqa: E402
from paoa.features import BACKBONES, extract, load_backbone  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    args = ap.parse_args()
    print(f"[STAMP] gpu {torch.cuda.get_device_name(0)}; torch {torch.__version__}; "
          f"args {sys.argv[1:]}", flush=True)
    sets = [Dataset.load(r) for r in args.datasets]
    for name in args.backbones:
        todo = [ds for ds in sets if not (ds.root / "features" / f"{name}.npz").exists()]
        if not todo:
            continue
        backbone = load_backbone(name)
        for ds in todo:
            f = extract(name, backbone, ds.images(), ds.boxes)
            assert all(np.isfinite(v).all() for v in f.values())
            (ds.root / "features").mkdir(exist_ok=True)
            np.savez(ds.root / "features" / f"{name}.npz", **f)
            print(f"[FEATURES] {name} {ds.root.name} {f['mean_eye'].shape}", flush=True)
        del backbone
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
