#!/usr/bin/env python3
"""Fit PAOA on FFE and grade the evaluation episodes of a target dataset.

Seed 0 trains on every FFE photo, other seeds on a bootstrap resample. Writes per-photo predictions
to results/predictions/ and scores per scenario (per photo, and per fish where fish have several
photos) to results/<target>_<method>[_<variant>].csv.

    python scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json
    python scripts/evaluate.py --target data/mfed --episodes episodes/mfed_dev.json --method full
    python scripts/evaluate.py --target data/figshare --episodes episodes/figshare.json \
        --variant no_anchor
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paoa import PAOA, Context  # noqa: E402
from paoa.data import Dataset  # noqa: E402
from paoa.model import LIGHT  # noqa: E402
from paoa.protocols import SCENARIOS, fish_median, load_episodes, score, tasks  # noqa: E402


class NearestClassMean(PAOA):
    """Few-shot baseline: with labelled shots of several grades, the nearest class mean."""

    def predict(self, context: Context, items: dict) -> np.ndarray:
        if context.shots is None or len(np.unique(context.shot_labels)) < 2:
            return super().predict(context, items)
        sm = self.models["dinov2_l"]
        zl, y = sm.transform(context.shots["dinov2_l"]), np.asarray(context.shot_labels, int)
        cm = np.stack([zl[y == g].mean(0) for g in range(3)])
        zi = sm.transform(items["dinov2_l"])
        return ((zi[:, None, :] - cm[None]) ** 2).sum(2).argmin(1)


VARIANTS = {
    "none": lambda method: PAOA.full() if method == "full" else PAOA.light(),
    "no_adapt": lambda _: PAOA.light(adapt=False),
    "shift_only": lambda _: PAOA.light(refit=False),
    "no_shift": lambda _: PAOA.light(shift=False),
    "no_anchor": lambda _: PAOA.light(aw=1e-4, ath=1e-4, aw_pseudo=1e-4),
    "no_pseudo": lambda _: PAOA.light(pseudo=False),
    "nearest_mean": lambda _: NearestClassMean(LIGHT),
}


def train_index(n: int, seed: int) -> np.ndarray:
    if seed == 0:
        return np.arange(n)
    return np.sort(np.random.default_rng(1000 + seed).choice(n, n, replace=True))


def grade_episodes(model: PAOA, episodes: list, target: Dataset, feats: dict,
                   group_by: str) -> list:
    """Predictions of every task of every episode, as lists of ints."""
    y, groups = target.labels, target.index[group_by].astype(str)
    sub = lambda idx: {b: f[idx] for b, f in feats.items()} if len(idx) else None
    out = []
    for ep in episodes:
        preds = []
        for t in tasks(ep, np.flatnonzero(groups == ep["group"]), y):
            labels = y[t["shots"]] if len(t["shots"]) else None
            ctx = Context(shots=sub(t["shots"]), shot_labels=labels, batch=sub(t["batch"]))
            preds.append(model.predict(ctx, sub(t["test"])).astype(int).tolist())
        out.append(preds)
    return out


def scores(episodes: list, preds: list, target: Dataset, group_by: str) -> list[dict]:
    y, fish = target.labels, target.index["fish"]
    groups = target.index[group_by].astype(str)
    units = ["photo"] + (["fish"] if len(np.unique(fish)) < len(fish) else [])
    rows = []
    for unit in units:
        for sc in SCENARIOS:
            yt, yp = [], []
            for ep, pe in zip(episodes, preds):
                if ep["scenario"] != sc:
                    continue
                for t, p in zip(tasks(ep, np.flatnonzero(groups == ep["group"]), y), pe):
                    p = np.asarray(p)
                    yt.append(y[t["test"]])
                    yp.append(fish_median(t["test"], p, fish) if unit == "fish" else p)
            if yt:
                s = score(np.concatenate(yt), np.concatenate(yp))
                rows.append({"unit": unit, "scenario": sc, **s})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/ffe")
    ap.add_argument("--target", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--method", choices=["light", "full"], default="light")
    ap.add_argument("--variant", choices=list(VARIANTS), default="none")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    stamp = {"seeds": args.seeds, "gpu": gpu, "torch": torch.__version__, "timm": timm.__version__,
             "sklearn": sklearn.__version__, "numpy": np.__version__, "args": sys.argv[1:],
             "time": datetime.now().isoformat(timespec="seconds")}
    print(f"[STAMP] {json.dumps(stamp)}", flush=True)

    backbones = VARIANTS[args.variant](args.method).backbones
    src, target = Dataset.load(args.source), Dataset.load(args.target)
    ep_file = load_episodes(args.episodes)
    episodes, group_by = ep_file["episodes"], ep_file["group_by"]
    fs, ft = src.features(backbones), target.features(backbones)
    name = f"{target.root.name}_{args.method}"
    if args.variant != "none":
        name += f"_{args.variant}"
    out = Path(args.out)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        idx = train_index(len(src), seed)
        model = VARIANTS[args.variant](args.method).fit(
            {b: f[idx] for b, f in fs.items()}, src.labels[idx], src.index["day"][idx],
            src.index["campaign"][idx], src.index["species"][idx], seed)
        preds = grade_episodes(model, episodes, target, ft, group_by)
        (out / "predictions" / f"{name}_s{seed}.json").write_text(json.dumps(preds))
        for r in scores(episodes, preds, target, group_by):
            rows.append({"target": target.root.name, "method": args.method,
                         "variant": args.variant, "seed": seed, **r})
            print(f"[{name} s{seed}] {r['unit']:5s} {r['scenario']}  acc {r['acc']:.4f}  "
                  f"qwk {r['qwk']:.4f}  nf->hf {r['nf_as_hf']:.4f}  n {r['n']}", flush=True)
    path = out / f"{name}.csv"
    with path.open("w", newline="") as f:
        f.write(f"# {json.dumps(stamp)}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] {len(episodes)} episodes x seeds {args.seeds} -> {path}")


if __name__ == "__main__":
    main()
