"""Usage scenarios C (calibration set), R (rolling shift) and D (no context) as evaluation episodes.

An episode file lists, per scenario, draw and group (a simulated capture setting), the photos that
form the context. Photos are row numbers of the dataset's index.csv.
  C  {"shots": [...]}: 3 labelled photos per grade; every other photo of the group is graded.
  R  {"refs": [...], "fish": [[...], ...]}: 3 Highly Fresh photos of one session, then up to 60 fish
     graded one after another; fish k sees the references and the photos of fish 1..k-1.
  D  {}: every photo of the group is graded with no context.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

SCENARIOS = ("C", "R", "D")
N_SHOTS, N_REFS, N_FISH = 3, 3, 60


def load_episodes(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def tasks(episode: dict, members: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Expand an episode into tasks (context and test photos); members = the photos of its group."""
    none = np.array([], int)
    if episode["scenario"] == "D":
        return [{"shots": none, "batch": none, "test": members}]
    if episode["scenario"] == "C":
        shots = np.asarray(episode["shots"], int)
        return [{"shots": shots, "batch": none, "test": np.setdiff1d(members, shots)}]
    refs, seen, out = np.asarray(episode["refs"], int), none, []
    for fish in episode["fish"]:
        fish = np.asarray(fish, int)
        out.append({"shots": refs, "batch": seen, "test": fish})
        seen = np.r_[seen, fish]
    return out


def draw_episodes(groups: np.ndarray, labels: np.ndarray, sessions: np.ndarray, fish: np.ndarray,
                  rng: np.random.Generator, scenarios: tuple = SCENARIOS,
                  draw: int = 0) -> list[dict]:
    """One draw of every scenario for every group, in sorted group order."""
    out = []
    for g in sorted(set(groups)):
        idx = np.flatnonzero(groups == g)
        for sc in scenarios:
            ep = {"scenario": sc, "draw": draw, "group": str(g)}
            if sc == "R":
                hf = idx[labels[idx] == 0]
                ses, cnt = np.unique(sessions[hf], return_counts=True)
                pool = hf[sessions[hf] == rng.choice(ses[cnt >= N_REFS])]
                ep["refs"] = rng.choice(pool, N_REFS, replace=False).tolist()
                rest = np.setdiff1d(idx, pool)
                order = rng.permutation(np.unique(fish[rest]))[:N_FISH]
                ep["fish"] = [rest[fish[rest] == k].tolist() for k in order]
            elif sc == "C":
                ep["shots"] = np.concatenate([rng.choice(idx[labels[idx] == k], N_SHOTS,
                                                         replace=False) for k in range(3)]).tolist()
            out.append(ep)
    return out


def fish_median(test: np.ndarray, pred: np.ndarray, fish: np.ndarray) -> np.ndarray:
    """Every photo takes the median grade of the graded photos of its fish."""
    q, key = pred.copy(), fish[test]
    for k in np.unique(key):
        q[key == k] = int(np.median(pred[key == k]))
    return q


def score(y: np.ndarray, p: np.ndarray) -> dict:
    """Accuracy, quadratic weighted kappa and the share of Not Fresh photos called Highly Fresh."""
    return {"acc": float((y == p).mean()),
            "qwk": float(cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic")),
            "nf_as_hf": float((p[y == 2] == 0).mean()) if (y == 2).any() else 0.0,
            "n": int(len(y))}
