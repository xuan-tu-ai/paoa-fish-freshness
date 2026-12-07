"""PAOA on synthetic features: valid grades, and every item graded independently of the others."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paoa import PAOA, Context  # noqa: E402


def synthetic(n: int, rng: np.random.Generator, offset: float = 0.0) -> tuple:
    day = rng.integers(1, 7, n)
    x = rng.normal(size=(n, 512)) + np.outer(day, np.linspace(-1, 1, 512)) * 0.3 + offset
    return x, day, (day - 1) // 2


def test_independent_grades() -> None:
    rng = np.random.default_rng(0)
    x, day, y = synthetic(400, rng)
    camp = np.where(np.arange(400) < 200, "A", "B")
    species = np.where(np.arange(400) % 2 == 0, "s1", "s2")
    model = PAOA.light().fit({"dinov2_l": x}, y, day, camp, species, seed=0)
    xt, _, yt = synthetic(60, rng, offset=0.5)
    feats = lambda idx: {"dinov2_l": xt[idx]}
    shots = np.concatenate([np.flatnonzero(yt == g)[:3] for g in range(3)])
    refs = np.flatnonzero(yt == 0)[3:6]
    contexts = [Context(),
                Context(shots=feats(shots), shot_labels=yt[shots]),
                Context(shots=feats(refs), shot_labels=yt[refs], batch=feats(np.arange(30, 45)))]
    items = feats(np.arange(45, 60))
    for ctx in contexts:
        together = model.predict(ctx, items)
        alone = np.array([model.predict(ctx, feats(np.array([i])))[0] for i in range(45, 60)])
        assert set(together) <= {0, 1, 2}
        assert (together == alone).all()


if __name__ == "__main__":
    test_independent_grades()
    print("ok")
