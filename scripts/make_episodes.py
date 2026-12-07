#!/usr/bin/env python3
"""Draw new evaluation episodes for a prepared target dataset.

C and D are drawn 3 times and R 10 times per group (seeds base + draw). The episodes behind the
thesis numbers are in episodes/.

    python scripts/make_episodes.py --target data/figshare --group-by species --out my_figshare.json
    python scripts/make_episodes.py --target data/mfed --group-by block --out my_mfed.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paoa.data import Dataset  # noqa: E402
from paoa.protocols import draw_episodes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--group-by", choices=["species", "block"], required=True)
    ap.add_argument("--draws-cd", type=int, default=3)
    ap.add_argument("--draws-r", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = Dataset.load(args.target)
    groups = ds.index[args.group_by].astype(str)
    episodes = []
    for d in range(max(args.draws_cd, args.draws_r)):
        rng = np.random.default_rng(args.seed_base + d)
        scenarios = tuple(s for s in ("R", "C", "D") if (s == "R" and d < args.draws_r) or
                          (s != "R" and d < args.draws_cd))
        episodes += draw_episodes(groups, ds.labels, ds.index["session"], ds.index["fish"], rng,
                                  scenarios, d)
    Path(args.out).write_text(json.dumps({"dataset": ds.root.name, "group_by": args.group_by,
                                          "episodes": episodes}, separators=(",", ":")))
    print(f"[EPISODES] {len(episodes)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
