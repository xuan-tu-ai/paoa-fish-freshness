"""PAOA: prior-anchored ordinal adaptation of a source freshness model to a new capture setting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_COMPONENTS = 256
RIDGE_ALPHA = 1000.0
TAU = 0.02
CUTS = np.array([1.0 / 3.0, 2.0 / 3.0])
LIGHT = ("dinov2_l",)
FULL_CONTEXT = ("dinov2_l", "dinov2_g", "dinov3_l", "pe_l")
FULL_NO_CONTEXT = ("dinov2_g", "dinov3_l", "radio_l")


@dataclass
class Context:
    """What is known about a capture setting: labelled shots and/or unlabelled photos (batch).

    Features are dicts backbone -> (n, d). Calibration (C): shots of several grades. Rolling shift
    (R): Highly Fresh references as shots plus the photos of earlier fish as the batch. None (D).
    """

    shots: dict | None = None
    shot_labels: np.ndarray | None = None
    batch: dict | None = None

    @property
    def empty(self) -> bool:
        return self.shots is None and self.batch is None

    @property
    def rolling(self) -> bool:
        one_grade = self.shot_labels is None or len(np.unique(self.shot_labels)) == 1
        return not self.empty and one_grade


def _nll(z, y, w, a, b):
    s = z @ w
    p0 = torch.sigmoid(s - a)
    p1 = torch.sigmoid(s - a - torch.exp(b))
    probs = torch.stack([1 - p0, p0 - p1, p1], 1).clamp_min(1e-12)
    return -torch.log(probs[torch.arange(len(y)), y]).sum()


def fit_ordinal(z: np.ndarray, y: np.ndarray, w0: np.ndarray, th0: np.ndarray, aw: float,
                ath: float, init: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative logit MAP: argmin NLL + aw/2 |w - w0|^2 + ath/2 |theta - th0|^2 (L-BFGS)."""
    Z, Y = torch.from_numpy(z), torch.from_numpy(y.astype(np.int64))
    W0, TH0 = torch.from_numpy(w0), torch.from_numpy(th0)
    wi, ti = init if init is not None else (w0, th0)
    w = torch.tensor(wi, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(float(ti[0]), dtype=torch.float64, requires_grad=True)
    gap = max(ti[1] - ti[0], 1e-3)
    b = torch.tensor(float(np.log(gap)), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, a, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        th = torch.stack([a, a + torch.exp(b)])
        loss = (_nll(Z, Y, w, a, b) + aw / 2 * ((w - W0) ** 2).sum()
                + ath / 2 * ((th - TH0) ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return w.numpy().copy(), np.array([a.item(), a.item() + np.exp(b.item())])


class SourceModel:
    """Ordinal model of storage days learnt on the source photos of one backbone."""

    def __init__(self, x: np.ndarray, label: np.ndarray, day: np.ndarray, campaign: np.ndarray,
                 species: np.ndarray, seed: int):
        self.pca = make_pipeline(StandardScaler(), PCA(N_COMPONENTS, random_state=seed)).fit(x)
        z = self.pca.transform(x)
        zr = z.copy()
        for c in np.unique(campaign):
            z[campaign == c] -= z[campaign == c].mean(0)
        y, d = label.astype(int), day.astype(float)
        self.m = np.stack([z[y == g].mean(0) for g in range(3)])
        beta = Ridge(alpha=RIDGE_ALPHA).fit(z, d).coef_
        c, self.th0 = fit_ordinal((z @ beta)[:, None], y, np.zeros(1), np.zeros(2), 0.0, 0.0,
                                  init=(np.zeros(1), np.array([-1.0, 1.0])))
        self.w0 = c[0] * beta
        self.th_d = np.quantile(z @ self.w0, CUTS)
        gid = np.unique(np.char.add(np.asarray(campaign).astype(str),
                                    np.char.add("|", np.asarray(species).astype(str))),
                        return_inverse=True)[1]
        gs = [gid == g for g in range(gid.max() + 1)]
        self.groups = {"n": np.array([i.sum() for i in gs], float),
                       "mu": np.stack([zr[i].mean(0) for i in gs]),
                       "s": np.stack([z[i].sum(0) for i in gs]),
                       "zz": np.stack([z[i].T @ z[i] for i in gs]),
                       "sd": np.array([d[i].sum() for i in gs]),
                       "zd": np.stack([z[i].T @ d[i] for i in gs])}
        self.cov = z.T @ z / len(z) - np.outer(z.mean(0), z.mean(0))
        self.sd_src = np.std(z @ self.w0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.pca.transform(x)

    def local_w0(self, zc: np.ndarray) -> np.ndarray:
        """Day ridge refit with source (campaign x species) groups weighted by closeness to zc."""
        g = self.groups
        dg = ((g["mu"] - zc) ** 2).sum(1)
        k = np.exp(-dg / (TAU * max(np.median(dg), 1e-12)))
        wg = k / k.mean()
        wg = wg * g["n"].sum() / (wg * g["n"]).sum()
        n = (wg * g["n"]).sum()
        zbar, dbar = (wg[:, None] * g["s"]).sum(0) / n, (wg * g["sd"]).sum() / n
        s = np.tensordot(wg, g["zz"], 1) - n * np.outer(zbar, zbar)
        b = np.linalg.solve(s + RIDGE_ALPHA * np.eye(len(zbar)),
                            (wg[:, None] * g["zd"]).sum(0) - n * zbar * dbar)
        return b * (self.sd_src / np.sqrt(max(b @ self.cov @ b, 1e-24)))


class PAOA:
    """Source models on one or more frozen backbones, adapted to every context at prediction time.

    The flags switch off single components (ablation); defaults give the method of the thesis.
    """

    def __init__(self, members: tuple = LIGHT, members_no_context: tuple | None = None,
                 local: bool = False, aw: float = 10.0, ath: float = 100.0,
                 aw_pseudo: float = 100.0, adapt: bool = True, shift: bool = True,
                 refit: bool = True, pseudo: bool = True):
        self.members = members
        self.members_no_context = members_no_context or members
        self.local = local
        self.aw, self.ath, self.aw_pseudo = aw, ath, aw_pseudo
        self.adapt, self.shift, self.refit, self.pseudo = adapt, shift, refit, pseudo
        self.models: dict[str, SourceModel] = {}

    @classmethod
    def light(cls, **kw) -> PAOA:
        return cls(LIGHT, **kw)

    @classmethod
    def full(cls, **kw) -> PAOA:
        return cls(FULL_CONTEXT, FULL_NO_CONTEXT, local=True, **kw)

    @property
    def backbones(self) -> tuple:
        return tuple(dict.fromkeys(self.members + self.members_no_context))

    def fit(self, features: dict, label: np.ndarray, day: np.ndarray, campaign: np.ndarray,
            species: np.ndarray, seed: int) -> PAOA:
        for b in self.backbones:
            self.models[b] = SourceModel(features[b], label, day, campaign, species, seed)
        return self

    def _adapt(self, sm: SourceModel, w0: np.ndarray, zu, zl, yl) -> tuple:
        if not self.adapt:
            return np.zeros(sm.m.shape[1]), w0, sm.th0
        num, cnt = np.zeros(sm.m.shape[1]), 0
        if zu is not None:
            num, cnt = zu.sum(0), len(zu)
        if zl is not None:
            num, cnt = num + (zl - sm.m[yl]).sum(0), cnt + len(zl)
        delta = num / (cnt + 0.0) if cnt else num
        if not self.shift:
            delta = np.zeros_like(num)
        w = w0
        th = sm.th_d if zu is None and zl is None else sm.th0
        if not self.refit:
            return delta, w, th
        if zl is not None and len(np.unique(yl)) > 1:
            w, th = fit_ordinal(zl - delta, yl, w0, sm.th0, self.aw, self.ath)
        if zu is not None:
            s_u = (zu - delta) @ w
            if self.pseudo and zl is not None and len(np.unique(yl)) == 1:
                pseudo = (s_u[:, None] > np.quantile(s_u, CUTS)[None, :]).sum(1)
                w, _ = fit_ordinal(np.concatenate([zu, zl]) - delta, np.concatenate([pseudo, yl]),
                                   w0, sm.th0, self.aw_pseudo, self.ath)
                s_u = (zu - delta) @ w
            th = np.quantile(s_u, CUTS) + 1e-9
        return delta, w, th

    def margins(self, b: str, context: Context, items: np.ndarray) -> np.ndarray:
        """(n, 2) signed distances of the item scores to the two cuts, in units of the cut gap."""
        sm = self.models[b]
        zu = sm.transform(context.batch[b]) if context.batch is not None else None
        zl = sm.transform(context.shots[b]) if context.shots is not None else None
        yl = np.asarray(context.shot_labels, int) if zl is not None else None
        w0 = sm.w0
        if self.local and context.rolling:
            w0 = sm.local_w0(np.concatenate([z for z in (zu, zl) if z is not None]).mean(0))
        delta, w, th = self._adapt(sm, w0, zu, zl, yl)
        s = (sm.transform(items[b]) - delta) @ w
        return (s[:, None] - th[None, :]) / max(th[1] - th[0], 1e-9)

    def predict(self, context: Context, items: dict) -> np.ndarray:
        """Grade 0 (Highly Fresh), 1 (Fresh) or 2 (Not Fresh) of every item, each on its own."""
        keys = self.members_no_context if context.empty else self.members
        mg = np.mean([self.margins(b, context, items) for b in keys], axis=0)
        return (mg > 0).sum(1)
