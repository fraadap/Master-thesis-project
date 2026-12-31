"""Encoding models from the music to the shared response.

- Outer folds: 5 by piece, stratified by phase, seed ``1000 + s``, with purging; in every fold the target is fitted on
  the training rows only (:mod:`crossstim.bcmi.encoding.targets`).
- Features per (presentation, position, lag 0-3): families of descriptors of the music. For the wide families
  (MERT) the layer and the dimension of the PCA are chosen in the inner cross-validation (PCA on lag 0 of the training
  rows).
- Banded ridge regression: one penalty per family (columns scaled by ``alpha_b ** -0.5``, then ridge with penalty 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from crossstim.bcmi.encoding.corrca import residualise
from crossstim.bcmi.encoding.metrics import _ridge_parts, inner_audio_folds, ridge_predict, standardise, subject_metrics
from crossstim.bcmi.encoding.targets import audio_folds, split

GRID = np.logspace(-3, 6, 19)
DIMS = (64, 128, 256)
DYNAMIC = ("e4", "f0extra", "musicgen", "clap", "mert95", "mert330")
WIDE = ("clap", "mert95", "mert330")


def outer_folds(rows: pd.DataFrame, seeds: list[int], n: int = 5) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    idx = np.arange(len(rows))
    out = []
    for s in seeds:
        fold_of = audio_folds(rows.audio.to_numpy(), rows.dataset.to_numpy(), n, 1000 + s)
        for f in range(n):
            est, held = split(rows, idx, fold_of, f)
            out.append((s, f, est, held))
    return out


def fwl(F: torch.Tensor, R: torch.Tensor | None, st, tr: np.ndarray, te: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Frisch-Waugh-Lovell on the kinematics (per participant, deviations from the course of the participant, fitted
    on the training rows) and standardization on the training rows.
    """
    idx = np.r_[tr, te]
    Ft, Fe = F[torch.as_tensor(tr, device=F.device)], F[torch.as_tensor(te, device=F.device)]
    if R is not None:
        cat = residualise(torch.cat([Ft, Fe]), R[torch.as_tensor(idx, device=F.device)], st.subject[idx], np.arange(len(tr)), stratum=st.stratum[idx])
        Ft, Fe = cat[: len(tr)], cat[len(tr) :]
    return standardise(Ft, Fe)


def _pca_lagged(T: torch.Tensor, tr: np.ndarray, d: int) -> torch.Tensor:
    """``T (n, K, 4, D)`` -> ``(n, K, 4, d)`` with the PCA fitted on lag 0 of the rows ``tr``."""
    x0 = T[torch.as_tensor(tr, device=T.device)][:, :, 0].reshape(-1, T.shape[-1]).double()
    mu = x0.mean(dim=0)
    _, _, Vt = torch.linalg.svd(x0 - mu, full_matrices=False)
    return (T.double() - mu) @ Vt[:d].T


def _ridge_err(F: torch.Tensor, T: torch.Tensor, folds, grid) -> np.ndarray:
    p, q = F.shape[-1], T.shape[-1]
    err = np.zeros(len(grid))
    for a, b in folds:
        ta, tb = torch.as_tensor(a, device=F.device), torch.as_tensor(b, device=F.device)
        parts = _ridge_parts(F[ta].reshape(-1, p), T[ta].reshape(-1, q))
        Fb, Tb = F[tb].reshape(-1, p), T[tb].reshape(-1, q)
        for i, al in enumerate(grid):
            err[i] += float(((ridge_predict(parts, Fb, al) - Tb) ** 2).sum())
    return err


def wide_choice(table: torch.Tensor, widx: torch.Tensor, R, st, tr: np.ndarray, T_tr: torch.Tensor, audio_tr: np.ndarray,
                seed: int) -> tuple[int | None, int]:
    """Layer (if the table has layers) and PCA dimension by inner cross-validation with a one-band ridge on the training rows."""
    folds = inner_audio_folds(audio_tr, 3, seed)
    layers = range(table.shape[1]) if table.dim() == 3 else [None]
    best, arg = np.inf, (None, DIMS[0])
    sub, Rs = st.subset(tr), (R[torch.as_tensor(tr, device=R.device)] if R is not None else None)
    loc = np.arange(len(tr))
    for layer in layers:
        X = (table[:, layer] if layer is not None else table)[widx[torch.as_tensor(tr, device=widx.device)]]  # (n_tr, K, 4, D)
        P = _pca_lagged(X, loc, max(DIMS))
        for d in DIMS:
            F = P[..., :d].reshape(len(tr), P.shape[1], -1)
            Ft, _ = fwl(F, Rs, sub, loc, np.arange(0))
            e = _ridge_err(Ft, T_tr, folds, GRID).min()
            if e < best:
                best, arg = e, (layer, d)
    return arg


def build_features(store: dict, families: list[str], R, st, tr: np.ndarray, te: np.ndarray, T_tr: torch.Tensor,
                   audio_tr: np.ndarray, seed: int) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict]:
    """Features of the fold: ``(F_tr, F_te, band of every column, choices)``."""
    Ftr, Fte, bands, info = [], [], [], {}
    for b, fam in enumerate(families):
        if fam == "mp":
            P = store["mp"]
            ft, fe = standardise(P[torch.as_tensor(tr, device=P.device)], P[torch.as_tensor(te, device=P.device)])
        else:
            if fam in WIDE:
                table, widx = store[fam]
                layer, d = wide_choice(table, widx, R, st, tr, T_tr, audio_tr, seed)
                info[fam] = {"layer": layer, "pca": d}
                X = (table[:, layer] if layer is not None else table)[widx]
                F = _pca_lagged(X, tr, d).reshape(len(widx), X.shape[1], -1)
            else:
                F = store[fam].reshape(*store[fam].shape[:2], -1).double()
            ft, fe = fwl(F, R, st, tr, te)
        Ftr.append(ft)
        Fte.append(fe)
        bands += [b] * ft.shape[-1]
    return torch.cat(Ftr, -1), torch.cat(Fte, -1), np.array(bands), info


def banded_ridge(Ftr: torch.Tensor, Ttr: torch.Tensor, Fte: torch.Tensor, bands: np.ndarray, audio_tr: np.ndarray, seed: int,
                 n_search: int = 50) -> tuple[torch.Tensor, dict]:
    """Ridge with penalty ``alpha_b`` per band (columns scaled by ``alpha_b ** -0.5``, then ridge with penalty 1).

    Combinations: the diagonal of the grid plus ``n_search`` draws (log10 uniform in [-3, 6]) for several bands.
    """
    nb = int(bands.max()) + 1
    rng = np.random.default_rng(seed)
    combos = [np.full(nb, a) for a in GRID] + ([10 ** rng.uniform(-3, 6, nb) for _ in range(n_search)] if nb > 1 else [])
    folds = inner_audio_folds(audio_tr, 3, seed)
    p, q = Ftr.shape[-1], Ttr.shape[-1]
    bt = torch.as_tensor(bands, device=Ftr.device)
    err = np.zeros(len(combos))
    for a, b in folds:
        ta, tb = torch.as_tensor(a, device=Ftr.device), torch.as_tensor(b, device=Ftr.device)
        Fa, Fb, Ta, Tb = Ftr[ta].reshape(-1, p), Ftr[tb].reshape(-1, p), Ttr[ta].reshape(-1, q), Ttr[tb].reshape(-1, q)
        for i, c in enumerate(combos):
            sc = torch.as_tensor(c, device=Ftr.device, dtype=Ftr.dtype)[bt] ** -0.5
            parts = _ridge_parts(Fa * sc, Ta)
            err[i] += float(((ridge_predict(parts, Fb * sc, 1.0) - Tb) ** 2).sum())
    best = combos[int(np.argmin(err))]
    sc = torch.as_tensor(best, device=Ftr.device, dtype=Ftr.dtype)[bt] ** -0.5
    parts = _ridge_parts(Ftr.reshape(-1, p) * sc, Ttr.reshape(-1, q))
    pred = ridge_predict(parts, Fte.reshape(-1, p) * sc, 1.0).reshape(Fte.shape[0], Fte.shape[1], q)
    W = parts[3].T @ ((parts[2] / (parts[2] ** 2 + 1.0))[:, None] * parts[4])  # (p, q) in the scaled space
    return pred, {"alphas_log10": np.log10(best).round(3).tolist(), "weights": (W * sc[:, None]).cpu().numpy()}


def evaluate(pred: torch.Tensor, tgt: dict, rows: pd.DataFrame, st, subjects: np.ndarray, isc: np.ndarray | None) -> pd.DataFrame:
    mu = tgt["T_tr"].mean(dim=(0, 1))
    te = tgt["te"]
    return subject_metrics(pred, tgt["T_te"], mu, subjects[st.subject[te]], rows.audio.to_numpy()[te], isc, afc=True)


def aggregate(tab: pd.DataFrame) -> pd.DataFrame:
    """Per participant: mean weighted by presentations over the folds of a seed, then mean over the seeds."""
    cols = [c for c in ("r", "r2", "r_concat", "r_norm", "afc") if c in tab]
    w = tab.assign(**{f"{c}_w": tab[c] * tab.n for c in cols})
    g = w.groupby(["subject", "seed"]).agg(**{c: (f"{c}_w", "sum") for c in cols}, n=("n", "sum"))
    for c in cols:
        g[c] = g[c] / g.n
    return g.groupby("subject")[cols].mean()


def to_lagged(F: torch.Tensor, bands: np.ndarray, families: list[str], lags: int = 4) -> torch.Tensor:
    """Columns of :func:`build_features` (per family, lag by lag) -> ``(n, K, lags, p)``; the static ``mp`` block is
    repeated over the lags.
    """
    out = []
    for b, fam in enumerate(families):
        cols = F[..., torch.as_tensor(np.flatnonzero(bands == b), device=F.device)]
        out.append(cols[:, :, None, :].expand(-1, -1, lags, -1) if fam == "mp" else cols.reshape(*cols.shape[:2], lags, -1))
    return torch.cat(out, dim=-1)
