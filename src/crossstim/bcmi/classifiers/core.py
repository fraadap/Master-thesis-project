"""Classifiers of the emotional quadrant from the EEG alone: data, feature schemes, folds, models and metrics.

- Schemes: ``SR`` (per segment, 340 columns: 10 statistics of 34 differential-entropy series), ``PW`` (per window, 17
  windows x 115 columns, probabilities averaged over the windows of a segment), ``CW`` (common model within subject:
  ``SR`` columns, folds by piece shared by the participants); ``CW@L2`` keeps only the 34 means.
- Validation: ``within`` (per participant, 5 folds by piece, purging) and ``loso``; ``CW`` has its own.
- Models: elastic-net logistic regression (saga) and LightGBM here, the other ensembles of trees in
  :mod:`crossstim.bcmi.classifiers.models`; balanced class weights and fixed ``random_state``.
- Metrics per participant and a hierarchical bootstrap (participants, then pieces within participant).

Targets: the quadrant of the rating (``vote_quad``, sides of the median of the aligned trajectory after the initial
movement) and the quadrant of the category of the piece (``stim_quad``, corner categories only).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold

SEEDS = {"e3_folds": 27050, "e3_battery": 27051, "e3_direction": 27052, "e3_boot": 27053, "e3_perm": 27054,
         "e3_mi": 27055, "e3_models": 27056, "e3_tune": 27057, "e3_optuna": 27040}
EPS = 1e-6
TARGETS = ("vote_quad", "stim_quad")
LEVEL_STATS = ("mean", "p10", "p90")
KCOLS = ["k_vx", "k_vy", "k_speed", "k_acc", "k_path", "k_mov"]
OCOLS = ["o_heog", "o_veog", "o_blink", "o_fpd"]
ECOLS = ["m_emg"]


def _zsess(X: np.ndarray, sess: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z-score of every column within session with the mean and SD of the rows ``use`` only; returns (Z, SD per row and column)."""
    Z = np.empty_like(X, dtype=np.float64)
    SD = np.empty_like(X, dtype=np.float64)
    for s in np.unique(sess):
        m = sess == s
        ref = X[m & use]
        mu = np.nanmean(ref, axis=0) if len(ref) else np.zeros(X.shape[1])
        sd = np.nanstd(ref, axis=0, ddof=1) if len(ref) > 1 else np.ones(X.shape[1])
        mu = np.nan_to_num(mu)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Z[m] = (X[m] - mu) / sd
        SD[m] = sd
    return Z, SD


def target_rows(S: dict, target: str) -> np.ndarray:
    """Exploration rows with a label and finite controls (for the rating also the music).

    The same rows are used by the EEG alone and by the secondary contrasts.
    """
    m = S["explore"] & np.isfinite(S["T"][target]) & np.isfinite(S["ctrl"]).all(1)
    if target.startswith("vote"):
        m &= np.isfinite(S["Mu"]).all(1)
    return np.flatnonzero(m)


def _purge(tr: np.ndarray, te: np.ndarray, trial: np.ndarray) -> np.ndarray:
    return tr[~np.isin(trial[tr], np.unique(trial[te]))]


def grouped_folds(idx: np.ndarray, S: dict, y: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    g = S["group"][idx]
    kk = min(k, len(np.unique(g)))
    if kk < 2:
        return []
    _, cnt = np.unique(y[idx], return_counts=True)
    if cnt.min() < kk:
        from sklearn.model_selection import GroupKFold

        split = GroupKFold(n_splits=kk, shuffle=True, random_state=seed).split(np.zeros(len(idx)), groups=g)
    else:
        split = StratifiedGroupKFold(n_splits=kk, shuffle=True, random_state=seed).split(np.zeros(len(idx)), y[idx], g)
    return [(_purge(idx[a], idx[b], S["trial"]), idx[b]) for a, b in split]


def outer_folds(S: dict, target: str, valid: str) -> list[dict]:
    """Outer folds with their inner folds. ``valid``: within | loso | cw."""
    y = S["T"][target]
    rows = target_rows(S, target)
    seed = int(SEEDS["e3_folds"])
    out = []
    if valid == "within":
        for s in np.unique(S["subject"][rows]):
            idx = rows[S["subject"][rows] == s]
            if len(np.unique(y[idx])) < 2 or len(np.unique(S["group"][idx])) < 6:
                continue
            for f, (tr, te) in enumerate(grouped_folds(idx, S, y, 5, seed)):
                if len(np.unique(y[tr])) < 2:
                    continue
                out.append({"key": f"{s}|{f}", "tr": tr, "te": te, "inner": grouped_folds(tr, S, y, 3, seed + 1 + f)})
    elif valid == "loso":
        subs = np.unique(S["subject"][rows])
        for i, s in enumerate(subs):
            te = rows[S["subject"][rows] == s]
            tr = rows[S["subject"][rows] != s]
            others = subs[subs != s]
            parts = np.array_split(np.random.default_rng(seed + i).permutation(others), 3)
            inner = [(tr[~np.isin(S["subject"][tr], p)], tr[np.isin(S["subject"][tr], p)]) for p in parts]
            out.append({"key": s, "tr": tr, "te": te, "inner": inner})
    elif valid == "cw":
        for f, (tr, te) in enumerate(grouped_folds(rows, S, y, 5, seed)):
            out.append({"key": f"cw|{f}", "tr": tr, "te": te, "inner": grouped_folds(tr, S, y, 3, seed + 1 + f)})
    else:
        raise ValueError(valid)
    return out


def full_proba(model_classes: np.ndarray, P: np.ndarray, classes: np.ndarray) -> np.ndarray:
    out = np.full((P.shape[0], len(classes)), EPS)
    for j, c in enumerate(model_classes):
        out[:, np.searchsorted(classes, c)] = np.maximum(P[:, j], EPS)
    return out / out.sum(1, keepdims=True)


def rank_columns(A: np.ndarray, y: np.ndarray, method: str, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "mi":
            sc = mutual_info_classif(A, y, n_neighbors=3, random_state=seed)
        else:
            sc, _ = f_classif(A, y)
    return np.argsort(-np.nan_to_num(sc, nan=-1.0), kind="stable")


def make(model: str, p: dict, n_classes: int, seed: int):
    if model == "enet":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(penalty="elasticnet", solver="saga", C=p["C"], l1_ratio=p["l1_ratio"], max_iter=2000, tol=1e-3,
                                  class_weight="balanced", random_state=seed)
    if model == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(objective="multiclass" if n_classes > 2 else "binary", class_weight="balanced", n_estimators=p["n_estimators"],
                              learning_rate=p["learning_rate"], num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                              colsample_bytree=p["colsample_bytree"], subsample=p["subsample"], subsample_freq=1, reg_alpha=p["reg_alpha"],
                              reg_lambda=p["reg_lambda"], random_state=seed, n_jobs=1, verbose=-1)
    from crossstim.bcmi.classifiers import models  # the other ensembles of trees

    return models.make(model, p, n_classes, seed)


def fit_proba(model: str, p: dict, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, classes: np.ndarray, n_fixed: int = 0,
              select: str = "f", seed: int = 0) -> np.ndarray:
    """Imputation and standardization on the training rows; the first ``k`` columns (after the ``n_fixed`` control
    columns, always included) by ``select``; probabilities on ``classes``.
    """
    med = np.nanmedian(Xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    A = np.where(np.isfinite(Xtr), Xtr, med)
    B = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    A, B = (A - mu) / sd, (B - mu) / sd
    k = p.get("k")
    n_e = A.shape[1] - n_fixed
    if k is not None and k < n_e:
        r = rank_columns(A[:, n_fixed:], ytr, select, seed)[:k] + n_fixed
        keep = np.r_[np.arange(n_fixed), r]
        A, B = A[:, keep], B[:, keep]
    yc = np.unique(ytr)
    if len(yc) < 2:
        return full_proba(yc, np.ones((len(B), 1)), classes)
    m = make(model, p, len(yc), seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(A, ytr)
        P = m.predict_proba(B)
    return full_proba(m.classes_, P, classes)


def cv_proba(scheme: str, model: str, p: dict, S: dict, X_seg: np.ndarray | None, X_win: np.ndarray | None, y: np.ndarray,
             folds: list[dict], classes: np.ndarray, n_fixed: int = 0, select: str = "f") -> np.ndarray:
    """Out-of-fold probabilities per segment on the outer folds (NaN outside the test rows).

    PW: probabilities of the windows averaged per segment.
    """
    seed = int(SEEDS["e3_models"])
    P = np.full((len(y), len(classes)), np.nan)
    sw = S["seg_of_win"]
    for f in folds:
        tr, te = f["tr"], f["te"]
        if scheme == "PW":
            wtr, wte = np.flatnonzero(np.isin(sw, tr)), np.flatnonzero(np.isin(sw, te))
            Pw = fit_proba(model, p, X_win[wtr], y[sw[wtr]], X_win[wte], classes, n_fixed, select, seed)
            acc = pd.DataFrame(Pw).groupby(sw[wte]).mean()
            P[acc.index.to_numpy()] = acc.to_numpy()
        else:
            P[te] = fit_proba(model, p, X_seg[tr], y[tr], X_seg[te], classes, n_fixed, select, seed)
    return P


def per_subject_ba(y: np.ndarray, pred: np.ndarray, subj: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    out = {}
    w = np.ones(len(y)) if w is None else w
    for s in np.unique(subj):
        m = subj == s
        rec = []
        for c in np.unique(y[m]):
            mc = m & (y == c)
            rec.append((w[mc] * (pred[mc] == c)).sum() / w[mc].sum())
        out[s] = float(np.mean(rec))
    return out


def hier_boot_diff(subj: np.ndarray, audio: np.ndarray, stat_fn, B: int, seed: int) -> np.ndarray:
    """Hierarchical bootstrap (participants with replacement, then piece groups within participant).

    ``stat_fn(idx, w)`` returns the statistic of a participant on the rows ``idx`` with weights ``w`` (B x n_rows).
    Returns (B,) means across participants.
    """
    rng = np.random.default_rng(seed)
    subs = np.unique(subj)
    per = np.empty((len(subs), B))
    for i, s in enumerate(subs):
        idx = np.flatnonzero(subj == s)
        ga, inv = np.unique(audio[idx], return_inverse=True)
        cnt = rng.multinomial(len(ga), np.full(len(ga), 1.0 / len(ga)), size=B)  # (B, n_groups)
        per[i] = stat_fn(idx, cnt[:, inv].astype(float))
    pick = rng.integers(0, len(subs), size=(B, len(subs)))
    return per[pick, np.arange(B)[:, None]].mean(axis=1)


def ba_weighted(y: np.ndarray, correct: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Balanced accuracy weighted per row of weights (B x n): mean of the recalls over the classes present."""
    rec = []
    for c in np.unique(y):
        m = y == c
        den = W[:, m].sum(1)
        rec.append(np.where(den > 0, (W[:, m] * correct[m]).sum(1) / np.where(den > 0, den, 1), np.nan))
    return np.nanmean(np.column_stack(rec), axis=1)


def success_vs_reference(y: np.ndarray, pred_m: np.ndarray, pred_r: np.ndarray, subj: np.ndarray, audio: np.ndarray, B: int, seed: int) -> dict:
    """Mean difference per participant of the balanced accuracy (model - reference) with a one-sided p."""
    cm, cr = (pred_m == y).astype(float), (pred_r == y).astype(float)

    def fn(idx, W):
        return ba_weighted(y[idx], cm[idx], W) - ba_weighted(y[idx], cr[idx], W)

    obs = float(np.mean([fn(np.flatnonzero(subj == s), np.ones((1, (subj == s).sum())))[0] for s in np.unique(subj)]))
    bt = hier_boot_diff(subj, audio, fn, B, seed)
    p = float((1 + np.sum(bt <= 0)) / (B + 1))
    return {"est": obs, "p": p, "success": bool(obs > 0 and p < 0.05)}


def success_vs_chance(y: np.ndarray, pred_m: np.ndarray, subj: np.ndarray, audio: np.ndarray, B: int, seed: int) -> dict:
    """Mean difference per participant of the balanced accuracy from chance 1/K, with a one-sided p.

    K is the number of classes present among the evaluated rows of the participant (in the bootstrap, the classes with
    positive weight).
    """
    cm = (pred_m == y).astype(float)

    def fn(idx, W):
        yy = y[idx]
        k = np.column_stack([W[:, yy == c].sum(1) > 0 for c in np.unique(yy)]).sum(1)
        return ba_weighted(yy, cm[idx], W) - 1.0 / k

    obs = float(np.mean([fn(np.flatnonzero(subj == s), np.ones((1, (subj == s).sum())))[0] for s in np.unique(subj)]))
    bt = hier_boot_diff(subj, audio, fn, B, seed)
    p = float((1 + np.sum(bt <= 0)) / (B + 1))
    return {"est": obs, "p": p, "success": bool(obs > 0 and p < 0.05)}


def success_logloss(ll_ref: np.ndarray, ll_mod: np.ndarray, subj: np.ndarray, audio: np.ndarray, B: int, seed: int) -> dict:
    """Mean difference per participant of the log-loss (reference - model) > 0 with a one-sided p."""
    d = ll_ref - ll_mod

    def fn(idx, W):
        return (W * d[idx]).sum(1) / W.sum(1)

    obs = float(np.mean([d[subj == s].mean() for s in np.unique(subj)]))
    bt = hier_boot_diff(subj, audio, fn, B, seed)
    p = float((1 + np.sum(bt <= 0)) / (B + 1))
    return {"est": obs, "p": p, "success": bool(obs > 0 and p < 0.05)}


def log_loss_rows(P: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), np.searchsorted(classes, y)], EPS, 1.0))


def load(lab: pd.DataFrame, trials_fixed: pd.DataFrame, sr: pd.DataFrame, sr_meta: dict, pw: pd.DataFrame,
         pw_meta: dict, p_final: pd.DataFrame, roles: pd.DataFrame) -> dict:
    """Everything the classifiers need: frozen labels, features without labels and the roles of the held-out set.

    ``roles`` maps every segment to ``explore``, ``lockbox`` (held-out pieces) or ``quarantine`` (other segments of a
    held-out trial, kept out of exploration and of the final fit).
    """
    from crossstim.bcmi.rating.data import music_design
    from crossstim.bcmi.rating.table import build

    D = build(lab, trials_fixed)  # controls and kinematic codes on the fixed window [2, 20] s
    role = roles.set_index("segment_id").reindex(lab.segment_id).role.to_numpy()
    explore = role == "explore"
    sess = D.sess.to_numpy()
    group = lab.group_audio.astype(object).where(lab.group_audio.notna(), "unk_" + lab.segment_id).to_numpy()
    assert (sr.segment_id.to_numpy() == lab.segment_id.to_numpy()).all()
    sr_cols = sr_meta["columns"]
    SRz, SRsd = _zsess(sr[sr_cols].to_numpy(np.float64), sess, explore)
    de_series = list(dict.fromkeys(sr_meta["series"][c] for c in sr_cols))
    mean_idx = np.array([sr_cols.index(f"{n}__mean") for n in de_series])
    pw_cols = pw_meta["columns"]
    pos = pd.Series(np.arange(len(lab)), index=lab.segment_id)
    seg_of_win = pos.reindex(pw.segment_id).to_numpy()
    assert np.isfinite(seg_of_win).all()
    seg_of_win = seg_of_win.astype(int)
    PWz, PWsd = _zsess(pw[pw_cols].to_numpy(np.float64), sess[seg_of_win], explore[seg_of_win])
    T, sides = {}, {}
    sv = np.sign(lab.Q_valence.to_numpy(float) - 4.5)
    sa = np.sign(lab.Q_arousal.to_numpy(float) - 4.5)
    sv[sv == 0], sa[sa == 0] = np.nan, np.nan
    T["vote_quad"] = np.where(np.isfinite(sv) & np.isfinite(sa), 2 * (sa > 0) + (sv > 0), np.nan)
    sides["vote_quad"] = (sv, sa)
    cv, ca = lab.cat_valence.to_numpy(float), lab.cat_arousal.to_numpy(float)
    corner = np.isin(cv, (-1, 1)) & np.isin(ca, (-1, 1))
    T["stim_quad"] = np.where(corner, 2 * (ca > 0) + (cv > 0), np.nan)
    sides["stim_quad"] = (np.where(corner, cv, np.nan), np.where(corner, ca, np.nan))
    return {"lab": lab, "explore": explore, "role": role, "sess": sess, "subject": lab.subject.to_numpy(),
            "run": lab.run_id.to_numpy(), "group": group,
            "trial": lab.trial_key.astype(object).fillna("t_" + lab.segment_id).to_numpy(), "audio": D.audio.to_numpy(),
            "dataset": lab.dataset.to_numpy(), "segment": lab.segment.to_numpy(), "SRz": SRz, "SRsd": SRsd,
            "sr_cols": sr_cols, "de_series": de_series, "mean_idx": mean_idx, "PWz": PWz, "PWsd": PWsd,
            "pw_cols": pw_cols, "seg_of_win": seg_of_win, "w": pw.w.to_numpy(float), "T": T, "sides": sides,
            "ctrl": D[KCOLS + OCOLS + ECOLS].to_numpy(float), "ctrl_names": KCOLS + OCOLS + ECOLS,
            "Mu": music_design(lab, p_final).to_numpy(float),
            "kin": {k: D[f"enc_neg_{k}"].to_numpy(float) for k in ("v", "a")}}
