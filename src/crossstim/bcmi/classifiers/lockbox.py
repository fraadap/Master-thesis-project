"""Evaluation of the final classifiers on the held-out pieces, run once.

For each of the four tests (target x validation, with the model chosen on the development pieces):

1. an Optuna study with 50 trials on the outer folds of the development pieces, with the mean log-loss over
   participants out of fold as objective;
2. a final fit on all the development rows (within subject: per participant; ``CW``: one common model; leave one
   subject out: per participant, on the other participants);
3. predictions on the rows of the held-out pieces; metrics per participant with intervals from the hierarchical
   bootstrap;
4. 10 000 permutations of the held-out labels within participant, exchanging blocks of the same piece only with
   blocks of the same size;
5. Holm correction over the four p values.
"""

from __future__ import annotations

import time
import warnings
import zlib

import numpy as np
import pandas as pd

from crossstim.bcmi.classifiers import core as C
from crossstim.bcmi.classifiers import phase as PH

TESTS = [("vote_quad", "PW", "within", "et"), ("vote_quad", "PW", "loso", "rf"), ("stim_quad", "PW", "loso", "enet"),
         ("stim_quad", "CW@L2", "cw", "enet")]
N_TRIALS = 50
N_PERM = 10_000
_W: dict = {}


def init_state(S: dict) -> None:
    """Data of the worker process."""
    warnings.filterwarnings("ignore")
    PH.init_state(S)
    _W["S"] = S


def fold_job(arg: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities on the test rows of a fold (``te``) for (target, scheme, model, parameters, fold, y)."""
    t, scheme, model, prm, f, y, classes = arg
    S = _W["S"]
    base, ix = PH.reduced(scheme)
    Xs = S["SRz"] if ix is None else S["SRz"][:, ix]
    P = C.cv_proba(base, model, prm, S, Xs, S["PWz"], y, [f], classes)
    return f["te"], P[f["te"]]


def pooled_proba(ex, t, scheme, model, prm, folds, y, classes) -> np.ndarray:
    P = np.full((len(y), len(classes)), np.nan)
    for te, Pt in ex.map(fold_job, [(t, scheme, model, prm, f, y, classes) for f in folds]):
        P[te] = Pt
    return P


def final_folds(S: dict, t: str, valid: str, lb: np.ndarray, outer: list[dict]) -> list[dict]:
    """Final fit: within subject per participant, leave one subject out per participant on the others, ``CW`` common."""
    rows = C.target_rows(S, t)
    subj = S["subject"]
    if valid == "cw":
        return [{"key": "cw", "tr": rows, "te": lb}]
    if valid == "within":
        elig = sorted({f["key"].split("|")[0] for f in outer})
        return [{"key": s, "tr": rows[subj[rows] == s], "te": lb[subj[lb] == s]} for s in elig if (subj[lb] == s).any()]
    return [{"key": s, "tr": rows[subj[rows] != s], "te": lb[subj[lb] == s]} for s in np.unique(subj[lb])]


def perm_blocks(subj: np.ndarray, audio: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """(n, len) indices: within participant, blocks of the same piece exchanged only with blocks of the same size."""
    out = np.tile(np.arange(len(subj)), (n, 1))
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s)
        blocks: dict[int, list[np.ndarray]] = {}
        for a in pd.unique(audio[idx]):
            b = idx[audio[idx] == a]
            blocks.setdefault(len(b), []).append(b)
        for _, bl in blocks.items():
            if len(bl) < 2:
                continue
            B = np.stack(bl)  # (m, size)
            for i in range(n):
                out[i, B.reshape(-1)] = B[rng.permutation(len(bl))].reshape(-1)
    return out


def ba_minus_chance(y: np.ndarray, pred: np.ndarray, subj: np.ndarray) -> float:
    v = []
    for s in np.unique(subj):
        m = subj == s
        cls = np.unique(y[m])
        v.append(np.mean([(pred[m][y[m] == c] == c).mean() for c in cls]) - 1.0 / len(cls))
    return float(np.mean(v))


def run_test(ex, S: dict, test: tuple, y: np.ndarray, check: bool) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t, scheme, valid, model = test
    classes = np.unique(y[C.target_rows(S, t)])
    outer = C.outer_folds(S, t, valid)
    t0 = time.time()

    def objective(trial) -> float:
        prm = PH.space(trial, model, scheme, valid)
        P = pooled_proba(ex, t, scheme, model, prm, outer, y, classes)
        return PH._subject_logloss(P, y, classes, S["subject"])

    seed = int(C.SEEDS["e3_optuna"]) + zlib.crc32(f"lockbox|{t}|{scheme}|{valid}|{model}".encode()) % 1_000_000
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=2 if check else N_TRIALS)
    best = PH.space(optuna.trial.FixedTrial(st.best_params), model, scheme, valid)
    t1 = time.time()
    lb = lockbox_rows(S, t)
    ff = final_folds(S, t, valid, lb, outer)
    P = pooled_proba(ex, t, scheme, model, best, ff, y, classes)
    te = np.concatenate([f["te"] for f in ff])
    return {"test": test, "best": best, "cv_logloss": float(st.best_value), "trials": [tr.value for tr in st.trials], "seed": seed,
            "folds": ff, "te": te, "P": P[te], "classes": classes, "sec_tune": t1 - t0, "sec_fit": time.time() - t1}


def evaluate(S: dict, R: dict, y: np.ndarray) -> tuple[dict, pd.DataFrame, np.ndarray]:
    t, scheme, valid, model = R["test"]
    classes, te, P = R["classes"], R["te"], R["P"]
    ok = np.isfinite(P).all(1)
    te, P = te[ok], P[ok]
    subj0 = S["subject"][te]
    keep = np.isin(subj0, [s for s in np.unique(subj0) if len(np.unique(y[te][subj0 == s])) >= 2])
    dropped = sorted(set(subj0[~keep]))
    te, P = te[keep], P[keep]
    yy, subj, audio = y[te], S["subject"][te], S["audio"][te]
    pred = classes[P.argmax(1)]
    ll = C.log_loss_rows(P, yy, classes)
    r1, q = PH.reference_pred(S, R["folds"], y, classes, valid)
    r1, q = r1[te], q[te]
    e2 = q[np.arange(len(te)), np.searchsorted(classes, yy)]
    per = []
    for s in np.unique(subj):
        m = subj == s
        W = np.ones((1, m.sum()))
        mm = PH._metrics_w(PH._confusion_w(yy[m], pred[m], W, classes))
        m1 = PH._metrics_w(PH._confusion_w(yy[m], r1[m], W, classes))
        cls_s = np.unique(yy[m])
        per.append({"target": t, "scheme": scheme, "valid": valid, "model": model, "subject": s, "n_rows": int(m.sum()), "n_audio": int(len(np.unique(audio[m]))),
                    "n_classes": len(cls_s), "ba": float(mm["ba"][0]), "f1": float(mm["f1"][0]), "kappa": float(mm["kappa"][0]),
                    "logloss": float(ll[m].mean()), "chance_ba": 1.0 / len(cls_s), "r1_ba": float(m1["ba"][0]),
                    "r2_ba": float(np.mean([e2[m][yy[m] == c].mean() for c in cls_s])), "r2_logloss": float(-np.log(np.clip(e2[m], C.EPS, 1)).mean())})
    per = pd.DataFrame(per)
    seed = int(C.SEEDS["e3_boot"])

    def boot(fn) -> tuple[float, float]:
        bt = C.hier_boot_diff(subj, audio, fn, PH.N_BOOT, seed)
        return float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))

    def mfn(key, pr=pred):
        return lambda idx, W: PH._metrics_w(PH._confusion_w(yy[idx], pr[idx], W, classes))[key]

    def kfn(idx, W):
        return 1.0 / np.column_stack([W[:, yy[idx] == c].sum(1) > 0 for c in np.unique(yy[idx])]).sum(1)

    ci = {k: boot(mfn(k)) for k in ("ba", "f1", "kappa")}
    ci["logloss"] = boot(lambda idx, W: (W * ll[idx]).sum(1) / W.sum(1))
    ci["ba_minus_chance"] = boot(lambda idx, W: mfn("ba")(idx, W) - kfn(idx, W))
    obs = ba_minus_chance(yy, pred, subj)
    rng = np.random.default_rng(int(C.SEEDS["e3_perm"]) + zlib.crc32("|".join(R["test"]).encode()) % 1_000_000)
    PI = perm_blocks(subj, audio, rng, N_PERM)
    null = np.array([ba_minus_chance(yy[pi], pred, subj) for pi in PI])
    p = float((1 + np.sum(null >= obs - 1e-12)) / (N_PERM + 1))
    row = {"target": t, "scheme": scheme, "valid": valid, "model": model, "n_subjects": len(per), "n_rows": int(len(te)),
           "n_audio": int(len(np.unique(audio))), "subjects_dropped_one_class": ";".join(map(str, dropped)),
           "cv_logloss": R["cv_logloss"], "best": str(R["best"]), "sec_tune": R["sec_tune"], "sec_fit": R["sec_fit"],
           "ba_minus_chance_mean": obs, "p_perm": p, "null_mean": float(null.mean()), "null_q95": float(np.quantile(null, 0.95))}
    row["ba_minus_chance_ci_lo"], row["ba_minus_chance_ci_hi"] = ci["ba_minus_chance"]
    for k in ("ba", "f1", "kappa", "logloss"):
        row[f"{k}_mean"], row[f"{k}_median"] = float(per[k].mean()), float(per[k].median())
        row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = ci[k]
    for k in ("chance_ba", "r1_ba", "r2_ba", "r2_logloss"):
        row[f"{k}_mean"] = float(per[k].mean())
    if t == "vote_quad" and valid == "within":  # most frequent class of the participant, descriptive
        r1d = per.r1_ba - per.chance_ba
        row["r1_minus_chance_mean"] = float(r1d.mean())
        row["r1_minus_chance_ci_lo"], row["r1_minus_chance_ci_hi"] = boot(lambda idx, W: mfn("ba", r1)(idx, W) - kfn(idx, W))
    return row, per, null


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def lockbox_rows(S: dict, t: str) -> np.ndarray:
    """Rows of the held-out pieces with a label and finite controls (for the rating also the music)."""
    m = (S["role"] == "lockbox") & np.isfinite(S["T"][t]) & np.isfinite(S["ctrl"]).all(1)
    if t.startswith("vote"):
        m &= np.isfinite(S["Mu"]).all(1)
    return np.flatnonzero(m)
