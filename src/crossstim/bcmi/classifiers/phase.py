"""Classifiers of the emotional quadrant on the development pieces (held-out pieces closed), EEG alone.

Nested cross-validation: for every outer fold an Optuna study (TPE) on the inner folds, with the mean log-loss over
participants on the inner test rows as objective; the model is then refitted on the outer training rows with the
chosen hyperparameters and gives out-of-fold probabilities on the outer test rows. Phase 2 runs the seven models with
50 trials on the schemes ``PW`` (within subject and leave one subject out) and ``SR``; phase 3 runs them on
``CW@L2``, the scheme chosen for the category of the piece within subject by the battery of injected signals.

The summary of a configuration reports balanced accuracy, macro-F1, kappa and log-loss per participant, their mean
and median, intervals from a hierarchical bootstrap (participants, then pieces; 1 000 draws) and the references per
participant (chance 1/K, most frequent class of the training rows, random prediction with the training frequencies).
"""

from __future__ import annotations

import time
import warnings
import zlib

import numpy as np
import pandas as pd

from crossstim.bcmi.classifiers import core as C
from crossstim.bcmi.classifiers import models as M

SCHEMES = [("SR", "within"), ("PW", "within"), ("CW", "cw"), ("SR", "loso"), ("PW", "loso")]
PHASES = {2: {"models": ("enet", "lgbm", "rf", "et", "xgb", "cat", "hgb"), "trials": 50},
          3: {"models": ("enet", "lgbm", "rf", "et", "xgb", "cat", "hgb"), "trials": 50}}
# XGBoost and CatBoost on the GPU where a probe showed a gain
GPU = {("xgb", "PW", "loso"), ("xgb", "SR", "loso"), ("xgb", "CW", "cw"), ("cat", "PW", "loso"), ("cat", "SR", "loso"),
       ("cat", "CW", "cw"), ("cat", "PW", "within")}
N_BOOT = 1000
_G: dict = {}


def init_state(S: dict) -> None:
    """Store the data and the folds of both targets in the worker process."""
    warnings.filterwarnings("ignore")
    _G["S"] = S
    _G["T"] = {}
    for t in C.TARGETS:
        y = S["T"][t]
        _G["T"][t] = {"y": y, "classes": np.unique(y[C.target_rows(S, t)]),
                      "folds": {v: C.outer_folds(S, t, v) for v in ("within", "loso", "cw")}}


def reduced(scheme: str) -> tuple[str, np.ndarray | None]:
    """``CW@L2`` is the ``CW`` scheme on the 34 mean columns only; every other scheme uses all its columns."""
    if "@" not in scheme:
        return scheme, None
    sc, lv = scheme.split("@")
    assert lv == "L2" and sc in ("SR", "CW"), scheme
    return sc, np.asarray(_G["S"]["mean_idx"])


def space(trial, model: str, scheme: str, valid: str) -> dict:
    """Search spaces (identical to the tuning of the battery); with ``CW@L2`` the number of columns is 25 or all 34."""
    if scheme.endswith("@L2"):
        k = trial.suggest_categorical("k", [25, 0])
        k = None if k == 0 else k
    elif scheme == "PW":
        k = None
    elif valid == "within":
        k = trial.suggest_categorical("k", [25, 50, 100])
    else:
        k = trial.suggest_categorical("k", [25, 50, 100, 200, 0])
        k = None if k == 0 else k
    if model not in ("enet", "lgbm"):
        return M.space(trial, model) | {"k": k}
    if model == "enet":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True), "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0), "k": k}
    return {"n_estimators": trial.suggest_int("n_estimators", 50, 300, log=True), "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64), "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 1.0), "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True), "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True), "k": k}


def _subject_logloss(P: np.ndarray, y: np.ndarray, classes: np.ndarray, subj: np.ndarray) -> float:
    m = np.isfinite(P).all(1)
    ll = C.log_loss_rows(P[m], y[m], classes)
    return float(pd.Series(ll).groupby(subj[m]).mean().mean())


def study_job(job: tuple) -> dict:
    """One study; an error returns to the main process as a RuntimeError (always serializable)."""
    try:
        return _study_job(job)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"{job}: {type(e).__name__}: {e}") from None


def _study_job(job: tuple) -> dict:
    """One study: (phase, target, scheme, validation, model, index of the outer fold)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    phase, t, scheme, valid, model, i = job
    S, Tt = _G["S"], _G["T"][t]
    f = Tt["folds"][valid][i]
    y, classes = Tt["y"], Tt["classes"]
    inner = [{"tr": a, "te": b} for a, b in f["inner"]]
    t0 = time.time()
    M.FALLBACKS[0] = 0
    dev = {"device": "cuda"} if is_gpu(job) else {}
    base, ix = reduced(scheme)
    Xs = S["SRz"] if ix is None else S["SRz"][:, ix]
    keep: dict = {}

    def objective(trial) -> float:
        prm = space(trial, model, scheme, valid) | dev
        P = C.cv_proba(base, model, prm, S, Xs, S["PWz"], y, inner, classes)
        v = _subject_logloss(P, y, classes, S["subject"])
        if not keep or v < keep["v"]:
            keep.update(v=v, P=P)  # inner out-of-fold probabilities of the best trial (calibration)
        return v

    seed = int(C.SEEDS["e3_optuna"]) + zlib.crc32(f"{phase}|{t}|{scheme}|{valid}|{model}|{f['key']}".encode()) % 1_000_000
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=PHASES[phase]["trials"])
    best = space(optuna.trial.FixedTrial(st.best_params), model, scheme, valid) | dev
    t1 = time.time()
    P = C.cv_proba(base, model, best, S, Xs, S["PWz"], y, [f], classes)
    te = f["te"]
    extra = {}
    if phase >= 2:
        cal = M.fit_calibrators(keep["P"], y, classes)
        Pp, Pi = apply_calibrators_rows(cal, P[te], classes)
        extra = {"P_platt": Pp, "P_iso": Pi, "device": dev.get("device", "cpu"), "cat_fallbacks": M.FALLBACKS[0]}
    return extra | {"phase": phase, "target": t, "scheme": scheme, "valid": valid, "model": model, "fold": f["key"], "fold_i": i, "te": te, "P": P[te],
            "best": best, "inner_logloss": float(st.best_value), "trials": [tr.value for tr in st.trials], "sec_tune": t1 - t0,
            "sec_refit": time.time() - t1}


def apply_calibrators_rows(cal, P: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(P).all(1)
    Pp, Pi = np.full_like(P, np.nan), np.full_like(P, np.nan)
    if ok.any():
        Pp[ok], Pi[ok] = M.apply_calibrators(cal, P[ok], classes)
    return Pp, Pi


def is_gpu(job: tuple) -> bool:
    return (job[4], job[2].split("@")[0], job[3]) in GPU


def _confusion_w(y: np.ndarray, pred: np.ndarray, W: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """(B, K, K) weighted confusion matrix (rows = true, columns = predicted)."""
    K = len(classes)
    M = np.zeros((W.shape[0], K, K))
    for a, ca in enumerate(classes):
        for b, cb in enumerate(classes):
            m = (y == ca) & (pred == cb)
            if m.any():
                M[:, a, b] = W[:, m].sum(1)
    return M


def _metrics_w(M: np.ndarray) -> dict[str, np.ndarray]:
    """Balanced accuracy (classes present), macro-F1 (classes present) and Cohen's kappa from (B, K, K)."""
    row, col, tot = M.sum(2), M.sum(1), M.sum((1, 2))
    diag = np.einsum("bkk->bk", M)
    present = row > 0
    rec = np.where(present, diag / np.where(present, row, 1), np.nan)
    prec = np.where(col > 0, diag / np.where(col > 0, col, 1), 0.0)
    f1 = np.where(present, 2 * prec * np.nan_to_num(rec) / np.where(prec + np.nan_to_num(rec) > 0, prec + np.nan_to_num(rec), 1), np.nan)
    po = diag.sum(1) / tot
    pe = (row * col).sum(1) / tot**2
    return {"ba": np.nanmean(rec, 1), "f1": np.nanmean(f1, 1), "kappa": np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), 0.0)}


def reference_pred(S: dict, folds: list[dict], y: np.ndarray, classes: np.ndarray, valid: str) -> tuple[np.ndarray, np.ndarray]:
    """Most frequent class of the training rows (of the participant within subject and in ``CW``, of the training
    participants in leave one subject out) and the training frequencies for the random reference, per test row.
    """
    r1 = np.full(len(y), np.nan)
    q = np.full((len(y), len(classes)), np.nan)
    for f in folds:
        tr, te = f["tr"], f["te"]
        for s in np.unique(S["subject"][te]):
            src = tr[S["subject"][tr] == s] if valid == "cw" else tr
            if valid == "cw" and not len(src):
                src = tr
            cnt = np.array([(y[src] == c).sum() for c in classes], float)
            tt = te[S["subject"][te] == s]
            r1[tt] = classes[cnt.argmax()]
            q[tt] = cnt / cnt.sum()
    return r1, q


def summarise_config(t: str, scheme: str, valid: str, model: str, R: list[dict], S: dict, Tt: dict) -> tuple[dict, pd.DataFrame]:
    y, classes = Tt["y"], Tt["classes"]
    te = np.concatenate([r["te"] for r in R])
    P = np.concatenate([r["P"] for r in R])
    ok = np.isfinite(P).all(1)
    te, P = te[ok], P[ok]
    yy, subj, audio = y[te], S["subject"][te], S["audio"][te]
    pred = classes[P.argmax(1)]
    ll = C.log_loss_rows(P, yy, classes)
    r1, q = reference_pred(S, Tt["folds"][valid], y, classes, valid)
    r1, q = r1[te], q[te]
    e2 = q[np.arange(len(te)), np.searchsorted(classes, yy)]  # r2: expected correctness and probability of the true class
    per = []
    for s in np.unique(subj):
        m = subj == s
        W = np.ones((1, m.sum()))
        mm = _metrics_w(_confusion_w(yy[m], pred[m], W, classes))
        m1 = _metrics_w(_confusion_w(yy[m], r1[m], W, classes))
        cls_s = np.unique(yy[m])
        r2_ba = float(np.mean([e2[m][yy[m] == c].mean() for c in cls_s]))
        per.append({"target": t, "scheme": scheme, "valid": valid, "model": model, "subject": s, "n_rows": int(m.sum()), "n_classes": len(cls_s),
                    "ba": float(mm["ba"][0]), "f1": float(mm["f1"][0]), "kappa": float(mm["kappa"][0]), "logloss": float(ll[m].mean()),
                    "chance_ba": 1.0 / len(cls_s), "r1_ba": float(m1["ba"][0]), "r2_ba": r2_ba,
                    "r2_logloss": float(-np.log(np.clip(e2[m], C.EPS, 1)).mean())})
    per = pd.DataFrame(per)
    seed = int(C.SEEDS["e3_boot"])

    def boot(fn) -> tuple[float, float]:
        bt = C.hier_boot_diff(subj, audio, fn, N_BOOT, seed)
        return float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))

    def mfn(key):
        return lambda idx, W: _metrics_w(_confusion_w(yy[idx], pred[idx], W, classes))[key]

    ci = {k: boot(mfn(k)) for k in ("ba", "f1", "kappa")}
    ci["logloss"] = boot(lambda idx, W: (W * ll[idx]).sum(1) / W.sum(1))
    ci["ba_minus_chance"] = boot(lambda idx, W: mfn("ba")(idx, W) - 1.0 / np.column_stack([W[:, yy[idx] == c].sum(1) > 0 for c in np.unique(yy[idx])]).sum(1))
    row = {"target": t, "scheme": scheme, "valid": valid, "model": model, "n_subjects": len(per), "n_rows": int(len(te)),
           "sec_total": float(sum(r["sec_tune"] + r["sec_refit"] for r in R)), "inner_logloss_mean": float(np.mean([r["inner_logloss"] for r in R]))}
    for k in ("ba", "f1", "kappa", "logloss"):
        row[f"{k}_mean"], row[f"{k}_median"] = float(per[k].mean()), float(per[k].median())
        row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = ci[k]
    row["ba_minus_chance_mean"] = float((per.ba - per.chance_ba).mean())
    row["ba_minus_chance_ci_lo"], row["ba_minus_chance_ci_hi"] = ci["ba_minus_chance"]
    for k in ("chance_ba", "r1_ba", "r2_ba", "r2_logloss"):
        row[f"{k}_mean"] = float(per[k].mean())
    bins = []
    if "P_platt" in R[0]:  # calibration estimated in the inner folds only (descriptive)
        cal = {"raw": P} | {n: np.concatenate([r[f"P_{n}"] for r in R])[ok] for n in ("platt", "iso")}
        for n, Pc in cal.items():
            Rb, ece = M.reliability(Pc, yy, classes)
            row[f"ece_{n}"] = ece
            bins.append(pd.DataFrame(Rb, columns=["bin", "n", "confidence", "accuracy"]).assign(calibration=n))
            if n == "raw":
                continue
            llc = C.log_loss_rows(Pc, yy, classes)
            per_ll = pd.Series(llc).groupby(subj).mean()
            per[f"logloss_{n}"] = per.subject.map(per_ll).to_numpy()
            row[f"logloss_{n}_mean"], row[f"logloss_{n}_median"] = float(per_ll.mean()), float(per_ll.median())
            row[f"logloss_{n}_ci_lo"], row[f"logloss_{n}_ci_hi"] = boot(lambda idx, W, lc=llc: (W * lc[idx]).sum(1) / W.sum(1))
    row["_bins"] = pd.concat(bins).assign(target=t, scheme=scheme, valid=valid, model=model) if bins else None
    return row, per


def jobs(phase: int, S: dict) -> list[tuple]:
    """All the studies of a phase: (phase, target, scheme, validation, model, outer fold)."""
    if phase == 3:  # category of the piece within subject, scheme chosen by the battery
        nf = len(C.outer_folds(S, "stim_quad", "cw"))
        return [(3, "stim_quad", "CW@L2", "cw", m, i) for i in range(nf)
                for m in ("rf", "cat", "et", "xgb", "hgb", "enet", "lgbm")]
    out = []
    for t in C.TARGETS:
        nf = {v: len(C.outer_folds(S, t, v)) for v in ("within", "loso", "cw")}
        for scheme, valid in SCHEMES:
            for model in PHASES[phase]["models"]:
                out += [(phase, t, scheme, valid, model, i) for i in range(nf[valid])]
    return out
