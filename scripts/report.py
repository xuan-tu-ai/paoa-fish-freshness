#!/usr/bin/env python3
"""Tables (results/tables.md) and figures (figures/) of the experiments from the saved results.

    python scripts/report.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paoa.data import FIGSHARE_SPECIES, Dataset  # noqa: E402
from paoa.protocols import SCENARIOS, load_episodes, tasks  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
SEEDS = (0, 1)
EPISODES = {"figshare": "figshare", "mfed": "mfed_dev"}
POSITION_BINS = ((1, 1), (2, 3), (4, 10), (11, 30), (31, 60))
VARIANTS = (("none", "All components"),
            ("no_adapt", "No adaptation (zero shift, source direction and cuts)"),
            ("shift_only", "Shift only"),
            ("no_shift", "No shift"),
            ("no_anchor", "MAP without the anchoring prior"),
            ("no_pseudo", "No pseudo-labels"),
            ("nearest_mean", "Few-shot only: nearest class mean of the calibration set"))


def read(name: str) -> list[dict]:
    with (RES / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def mean_of(rows: list[dict], key: str, **match) -> float:
    v = [float(r[key]) for r in rows if all(r[k] == str(m) for k, m in match.items())]
    assert len(v) == len(SEEDS), (match, len(v))
    return float(np.mean(v))


def pct(v: float) -> str:
    return f"{100 * v:.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def episodes_of(ds: Dataset, target: str) -> tuple[list, list]:
    """Episodes and their tasks."""
    ep = load_episodes(ROOT / "episodes" / f"{EPISODES[target]}.json")
    groups = ds.index[ep["group_by"]].astype(str)
    eps = ep["episodes"]
    return eps, [tasks(e, np.flatnonzero(groups == e["group"]), ds.labels) for e in eps]


def predictions(name: str) -> list:
    return [json.loads((RES / "predictions" / f"{name}_s{s}.json").read_text()) for s in SEEDS]


def graded(eps: list, tl: list, preds: list, scenario: str):
    """(task, prediction) of every graded task of one scenario, over seeds."""
    for p in preds:
        for e, ts, pe in zip(eps, tl, p):
            if e["scenario"] == scenario:
                yield from zip(ts, pe)


def figshare_tables(fig: Dataset, base: list[dict]) -> str:
    b = next(r for r in base if r["target"] == "figshare" and r["unit"] == "photo")
    rows = [["FocalCORN-Swin (earlier model)", "D", pct(float(b["acc"])), f"{float(b['qwk']):.3f}",
             pct(float(b["nf_as_hf"]))]]
    for method in ("light", "full"):
        r = read(f"figshare_{method}.csv")
        for sc in SCENARIOS:
            rows.append([f"PAOA {method}", sc, pct(mean_of(r, "acc", scenario=sc)),
                         f"{mean_of(r, 'qwk', scenario=sc):.3f}",
                         pct(mean_of(r, "nf_as_hf", scenario=sc))])
    y, sp = fig.labels, fig.index["species"]
    eps, tl = episodes_of(fig, "figshare")
    r_test = np.concatenate([y[t["test"]] for e, ts in zip(eps, tl) if e["scenario"] == "R"
                             for t in ts])
    out = ["### Figshare (independent test set), per photo, mean of seeds 0 and 1\n",
           table(["Method", "Scenario", "Accuracy (%)", "QWK",
                  "Not Fresh called Highly Fresh (%)"], rows),
           f"\nAlways predicting Not Fresh: {pct((y == 2).mean())} % of all photos, "
           f"{pct((r_test == 2).mean())} % of the photos graded in R.\n"]

    lines = []
    for s in sorted(set(sp)):
        share = np.bincount(y[sp == s], minlength=3) / (sp == s).sum()
        row = [FIGSHARE_SPECIES.get(s, s), " / ".join(pct(v) for v in share)]
        for sc, method in (("C", "light"), ("C", "full"), ("D", "light"), ("D", "full")):
            ok = n = 0
            for t, q in graded(eps, tl, predictions(f"figshare_{method}"), sc):
                m = sp[t["test"]] == s
                ok += int((np.asarray(q)[m] == y[t["test"]][m]).sum())
                n += int(m.sum())
            row.append(pct(ok / n))
        lines.append(row)
    out += ["### Figshare accuracy per species (%), per photo\n",
            table(["Species", "Highly Fresh / Fresh / Not Fresh (%)", "C light", "C full",
                   "D light", "D full"], lines)]
    return "\n".join(out)


def mfed_table(base: list[dict]) -> str:
    def cells(acc, qwk, nf):
        return [pct(acc), f"{qwk:.3f}", pct(nf)]

    rows = []
    b = {u: next(r for r in base if r["target"] == "mfed" and r["unit"] == u)
         for u in ("photo", "fish")}
    rows.append(["FocalCORN-Swin (earlier model)", "D"]
                + [c for u in ("photo", "fish")
                   for c in cells(*(float(b[u][k]) for k in ("acc", "qwk", "nf_as_hf")))])
    for method in ("light", "full"):
        r = read(f"mfed_{method}.csv")
        for sc in ("R", "C", "D"):
            rows.append([f"PAOA {method}", sc]
                        + [c for u in ("photo", "fish")
                           for c in cells(*(mean_of(r, k, unit=u, scenario=sc)
                                            for k in ("acc", "qwk", "nf_as_hf")))])
    head = ["Method", "Scenario", "Photo acc (%)", "Photo QWK", "Photo NF->HF (%)",
            "Fish acc (%)", "Fish QWK", "Fish NF->HF (%)"]
    return "### MFED development set, mean of seeds 0 and 1\n\n" + table(head, rows)


def ablation_table() -> str:
    full = predictions("figshare_light")
    fig = Dataset.load(ROOT / "data" / "figshare")
    eps, _ = episodes_of(fig, "figshare")
    rows = []
    for v, label in VARIANTS:
        name = "figshare_light" if v == "none" else f"figshare_light_{v}"
        r, p = read(f"{name}.csv"), predictions(name)
        row = [label]
        for sc in SCENARIOS:
            same = v != "none" and all(
                pe == pf for a, b in zip(p, full) for e, pe, pf in zip(eps, a, b)
                if e["scenario"] == sc)
            row.append("-" if same else pct(mean_of(r, "acc", scenario=sc)))
        rows.append(row + [pct(mean_of(r, "nf_as_hf", scenario="C"))])
    head = ["Variant", "C", "R", "D", "C: Not Fresh called Highly Fresh (%)"]
    return ("### Components of PAOA light on Figshare, accuracy per photo (%), mean of two seeds"
            "\n\n- : this scenario is graded exactly as with all components.\n\n"
            + table(head, rows))


def figure_overview(base: list[dict]) -> None:
    b = next(r for r in base if r["target"] == "figshare" and r["unit"] == "photo")
    acc = {m: [100 * mean_of(read(f"figshare_{m}.csv"), "acc", scenario=sc) for sc in SCENARIOS]
           for m in ("light", "full")}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x, w = np.arange(len(SCENARIOS)), 0.36
    for k, (m, col) in enumerate((("light", "#8fb3d9"), ("full", "#2c5d8f"))):
        bars = ax.bar(x + (k - 0.5) * w, acc[m], w, label=f"PAOA {m}", color=col)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(100 * float(b["acc"]), color="#c0392b", ls="--", lw=1.2,
               label=f"FocalCORN-Swin, D ({100 * float(b['acc']):.1f})")
    ax.axhline(100 / 3, color="gray", ls=":", lw=1.0, label="Random (33.3)")
    ax.set_xticks(x, ["C: calibration set", "R: rolling shift", "D: no context"])
    ax.set_ylabel("Accuracy per photo (%)")
    ax.set_ylim(0, 85)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figshare_accuracy")


def figure_confusion(fig_ds: Dataset) -> None:
    eps, tl = episodes_of(fig_ds, "figshare")
    preds = predictions("figshare_full")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, sc in zip(axes, ("C", "D")):
        c = np.zeros((3, 3), int)
        for t, q in graded(eps, tl, preds, sc):
            np.add.at(c, (fig_ds.labels[t["test"]], np.asarray(q)), 1)
        r = c / c.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{100 * r[i, j]:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if r[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), ["HF", "F", "NF"])
        ax.set_yticks(range(3), ["HF", "F", "NF"])
        ax.set_xlabel("Predicted grade")
        ax.set_title(f"Scenario {sc}", fontsize=10)
    axes[0].set_ylabel("True grade")
    save(fig, "figshare_confusion_full")


def figure_position(mfed: Dataset) -> None:
    eps, tl = episodes_of(mfed, "mfed")
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for method, col in (("light", "#8fb3d9"), ("full", "#2c5d8f")):
        hits = {b: [0, 0] for b in POSITION_BINS}
        for p in predictions(f"mfed_{method}"):
            for e, ts, pe in zip(eps, tl, p):
                if e["scenario"] != "R":
                    continue
                for pos, (t, q) in enumerate(zip(ts, pe), start=1):
                    b = next(b for b in POSITION_BINS if b[0] <= pos <= b[1])
                    hits[b][0] += int(np.median(q)) == mfed.labels[t["test"]][0]
                    hits[b][1] += 1
        acc = [100 * hits[b][0] / hits[b][1] for b in POSITION_BINS]
        ax.plot(range(len(POSITION_BINS)), acc, "o-", color=col, label=f"PAOA {method}")
        print(f"[POSITION] {method}: " + ", ".join(
            f"{a}-{b} {100 * hits[(a, b)][0] / hits[(a, b)][1]:.1f} (n {hits[(a, b)][1]})"
            for a, b in POSITION_BINS))
    ax.set_xticks(range(len(POSITION_BINS)),
                  [(f"{a}" if a == b else f"{a}-{b}") + f"\n(n = {hits[(a, b)][1]})"
                   for a, b in POSITION_BINS])
    ax.set_xlabel("Position of the fish in the selling session")
    ax.set_ylabel("Accuracy per fish (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "mfed_rolling_by_position")


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"[FIGURE] figures/{name}.pdf")


def main() -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    base = read("baseline_focalcorn.csv")
    fig_ds, mfed = Dataset.load(ROOT / "data" / "figshare"), Dataset.load(ROOT / "data" / "mfed")
    text = "\n\n".join([figshare_tables(fig_ds, base), mfed_table(base), ablation_table()])
    (RES / "tables.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    figure_overview(base)
    figure_confusion(fig_ds)
    figure_position(mfed)
    print("[DONE] results/tables.md and figures/")


if __name__ == "__main__":
    main()
