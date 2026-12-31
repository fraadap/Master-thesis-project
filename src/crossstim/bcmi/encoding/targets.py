"""Encoding target (the response shared by the listeners) and its ceilings.

For every fold, on the training rows only:

- non-transductive normalization (:func:`fold_normalise`): z-score per run with the mean and SD of the fitting rows
  of the fold in the run (all positions); a run without fitting rows uses those of its participant;
- PCA of the tokens with the dimension chosen by inner cross-validation (ISC of the first component on the held-out
  inner pieces), residualization on the kinematics of the cursor (deviations from the course of the participant),
  removal of the mean course and correlated component analysis; the courses of the first ``q`` components for the
  training and test presentations are the target.

The ceilings are the leave-one-subject-out ISC, the share bound to the stimulus and the identification of held-out
pieces from the mean response of the other listeners.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from crossstim.bcmi.encoding.ceiling import concat, group_stats, summarise
from crossstim.bcmi.encoding.corrca import Structure, fit_corrca, fit_pca, mean_course, residualise
from crossstim.bcmi.encoding.metrics import two_afc_centred

STRATA = ("calibration", "training_s1", "training_s2")


def audio_folds(audio: np.ndarray, phase: np.ndarray, n: int, seed: int) -> dict:
    """Fold of every piece: per phase, pieces shuffled with the seed and assigned in turn."""
    rng = np.random.default_rng(seed)
    out = {}
    for ph in sorted(set(phase)):
        a = np.array(sorted(set(audio[phase == ph])))
        a = a[rng.permutation(len(a))]
        out.update({x: i % n for i, x in enumerate(a)})
    return out


def split(rows: pd.DataFrame, idx: np.ndarray, fold_of: dict, f: int) -> tuple[np.ndarray, np.ndarray]:
    """(fitting rows, held-out rows) within ``idx``, purged of the companions of the held-out trials."""
    audio, trial = rows.audio.to_numpy()[idx], rows.trial.to_numpy()[idx]
    held = idx[np.array([fold_of[a] == f for a in audio])]
    trials = set(rows.trial.to_numpy()[held])
    est = idx[np.array([(fold_of[a] != f) and (t not in trials) for a, t in zip(audio, trial, strict=True)])]
    return est, held


def dims_for(D: int, cands: list[int]) -> list[int]:
    return [d for d in cands if d < D] + ([D] if max(cands) >= D else [])


def fold_normalise(X: torch.Tensor, runs: np.ndarray, subject: np.ndarray, est: np.ndarray) -> torch.Tensor:
    """Copy of ``X (n, K, D)`` with a z-score per run and dimension from the rows ``est`` of the run only."""
    out = X.clone()
    est_mask = np.zeros(len(X), bool)
    est_mask[est] = True
    for r in np.unique(runs):
        rr = np.flatnonzero(runs == r)
        fit = rr[est_mask[rr]]
        if len(fit) == 0:
            fit = np.flatnonzero((subject == subject[rr[0]]) & est_mask)
        A = X[torch.as_tensor(fit, device=X.device)].reshape(-1, X.shape[2])
        mu, sd = A.mean(dim=0), A.std(dim=0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        t = torch.as_tensor(rr, device=X.device)
        out[t] = (X[t] - mu) / sd
    return out


def _criterion(Z: torch.Tensor, st: Structure, V: torch.Tensor) -> float:
    s = summarise(group_stats(Z.double() @ V[:, :1], st), k=1)
    return s["isc"][0] if Z.shape[1] > 1 else s["frac_weighted"]


def _resid(Ya, Yb, ia, ib, R, st):
    if R is None:
        return Ya, Yb
    idx = np.r_[ia, ib]
    out = residualise(torch.cat([Ya, Yb]), R[torch.as_tensor(idx, device=Ya.device)], st.subject[idx], np.arange(len(ia)), stratum=st.stratum[idx])
    return out[: len(ia)], out[len(ia) :]


def _pca_project(X, est, held, d, pca=None):
    D = X.shape[2]
    if pca is None:
        pca = fit_pca(X[torch.as_tensor(est, device=X.device)].reshape(-1, D), d)

    def proj(i):
        return pca.transform(X[torch.as_tensor(i, device=X.device)].reshape(-1, D), d).reshape(len(i), X.shape[1], -1)

    return pca, proj(est), proj(held)


def build_target(X: torch.Tensor, st: Structure, rows: pd.DataFrame, R: torch.Tensor | None, est: np.ndarray, held: np.ndarray,
                 dims: list[int], q: int, seed: int, normalise: bool = True, n_inner: int = 3) -> dict:
    """Courses of the first ``q`` components for ``est`` and ``held`` (``T_tr``, ``T_te``) and the dimension ``d``."""
    Xn = fold_normalise(X, rows.run_id.to_numpy(), st.subject, est) if normalise else X
    audio, phase = rows.audio.to_numpy(), rows.dataset.to_numpy()
    cand = dims_for(X.shape[2], dims)
    fold_in = audio_folds(audio[est], phase[est], n_inner, seed + 100)
    crit = np.zeros((n_inner, len(cand)))
    for i in range(n_inner):
        e_i, h_i = split(rows, est, fold_in, i)
        Xi = fold_normalise(X, rows.run_id.to_numpy(), st.subject, e_i) if normalise else X
        pca, Ye, Yh = _pca_project(Xi, e_i, h_i, max(cand))
        Ye, Yh = _resid(Ye, Yh, e_i, h_i, R, st)
        M = mean_course(Ye, st.subset(e_i), len(STRATA))
        Ze = Ye - M[torch.as_tensor(st.stratum[e_i], device=X.device)]
        Zh = Yh - M[torch.as_tensor(st.stratum[h_i], device=X.device)]
        for j, d in enumerate(cand):
            cc = fit_corrca(Ze[..., :d], st.subset(e_i), q=1)
            crit[i, j] = _criterion(Zh[..., :d], st.subset(h_i), cc.V)
        del Xi, Ye, Yh, Ze, Zh
    d = cand[int(np.argmax(crit.mean(axis=0)))]
    _, Ye, Yh = _pca_project(Xn, est, held, d)
    Ye, Yh = _resid(Ye, Yh, est, held, R, st)
    M = mean_course(Ye, st.subset(est), len(STRATA))
    Ze = Ye - M[torch.as_tensor(st.stratum[est], device=X.device)]
    Zh = Yh - M[torch.as_tensor(st.stratum[held], device=X.device)]
    cc = fit_corrca(Ze, st.subset(est), q=q)
    out = {"tr": est, "te": held, "T_tr": Ze.double() @ cc.V, "T_te": Zh.double() @ cc.V, "d": d,
           "crit": crit.mean(axis=0).round(5).tolist(), "isc_train": cc.isc_train.cpu().numpy().round(4).tolist()}
    del Xn
    torch.cuda.empty_cache()
    return out


def identification(Z: torch.Tensor, st: Structure, audio: np.ndarray, mu: torch.Tensor) -> pd.DataFrame:
    """2AFC centered per participant with the prediction = mean of the other participants on the same group.

    Mean of their units; presentations without other participants in the group are excluded.
    """
    n = len(Z)
    keys = pd.Series(list(zip(st.subject, st.group, strict=True)))
    unit = pd.factorize(keys)[0]
    U = torch.zeros((unit.max() + 1, *Z.shape[1:]), dtype=Z.dtype, device=Z.device).index_add_(0, torch.as_tensor(unit, device=Z.device), Z)
    cnt = np.bincount(unit)
    U = U / torch.as_tensor(cnt, dtype=Z.dtype, device=Z.device).view(-1, 1, 1)
    u_subj = np.zeros(len(cnt), int)
    u_grp = np.zeros(len(cnt), int)
    u_subj[unit], u_grp[unit] = st.subject, st.group
    pred = torch.full_like(Z, float("nan"))
    for i in range(n):
        others = np.flatnonzero((u_grp == st.group[i]) & (u_subj != st.subject[i]))
        if len(others):
            pred[i] = U[torch.as_tensor(others, device=Z.device)].mean(dim=0)
    ok = ~torch.isnan(pred.reshape(n, -1)).any(dim=1).cpu().numpy()
    rows = []
    for s in np.unique(st.subject):
        m = np.flatnonzero((st.subject == s) & ok)
        if len(m) < 3:
            continue
        tm = torch.as_tensor(m, device=Z.device)
        a = two_afc_centred((pred[tm] - mu).reshape(len(m), -1).cpu().numpy(), (Z[tm] - mu).reshape(len(m), -1).cpu().numpy(), audio[m], n_perm=0)
        rows.append({"subject": int(s), "n": len(m), "afc": a["acc"]})
    return pd.DataFrame(rows)


def ceilings(X: torch.Tensor, st: Structure, rows: pd.DataFrame, R: torch.Tensor | None, dims: list[int], seed: int,
             n_folds: int = 5, q: int = 10, k: int = 5, normalise: bool = True) -> dict:
    """Leave-one-subject-out ISC, weighted share and identification ceiling on the held-out pieces."""
    idx = np.arange(len(rows))
    fold_of = audio_folds(rows.audio.to_numpy(), rows.dataset.to_numpy(), n_folds, seed)
    gs, ident, info = [], [], []
    for f in range(n_folds):
        est, held = split(rows, idx, fold_of, f)
        tgt = build_target(X, st, rows, R, est, held, dims, q, seed + f, normalise)
        gs.append(group_stats(tgt["T_te"], st.subset(held)))
        mu = tgt["T_tr"].mean(dim=(0, 1))[:k]
        ident.append(identification(tgt["T_te"][..., :k], st.subset(held), rows.audio.to_numpy()[held], mu).assign(fold=f))
        info.append({"fold": f, "d": tgt["d"], "crit": tgt["crit"], "isc_train": tgt["isc_train"]})
        del tgt
        torch.cuda.empty_cache()
    summ = summarise(concat(gs), k=k)
    by_phase = {STRATA[s]: summarise(concat(gs), k=k, strata=np.array([s])) for s in range(len(STRATA))}
    idt = pd.concat(ident).assign(w=lambda d: d.afc * d.n).groupby("subject").agg(w=("w", "sum"), n=("n", "sum"))
    afc = (idt.w / idt.n).to_numpy()
    return {"isc": summ["isc"], "frac_weighted": summ["frac_weighted"], "n_groups": summ["n_groups"],
            "identification_median": float(np.median(afc)), "identification_per_subject": afc.round(4).tolist(),
            "identification_n_positive": int((afc > 0.5).sum()), "by_phase": by_phase, "folds": info}
