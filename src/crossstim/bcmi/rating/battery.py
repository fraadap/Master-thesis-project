"""Batteries of injected signals of known strength, run before the analyses of the real data.

The simulated inputs start from real EEG whose rows are permuted within each participant and run, which removes any
relation with the ratings and keeps the statistics of the signal. A signal is then added along a fixed direction with
a given correlation ``s``. The encodings of the injected signal are the rating (``level``), its trajectory with the
delay of the report (``level_lag``), the rating of the windows in which the cursor is still (``still_only``), the
category of the piece (``audio_cat``) and, as negative control, the kinematics of the cursor alone (``negative``).

- :func:`index_battery`: tests of the EEG indices (mixed models in R, 200 replicates per condition);
- :func:`decoder_replicate`: tests of the rating decoder (two-stage ridge), with the direction of the indices of the
  literature;
- :func:`calibrated_battery`: the arousal decoder of the same listener, with the injection along the direction of the
  decoder of every participant and the strength calibrated so that the realized gain beyond music and controls
  equals the observed one (0.016); the negative control is run 1 000 times and its false positives are reported with
  a Clopper-Pearson interval.

A test is diagnostic when it detects the signal in at least 80% of the replicates and the kinematics in at most 5%
(7.5% upper Clopper-Pearson limit for the calibrated battery).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi.rating.decode import (
    ALPHAS,
    _best_alpha,
    audio_bootstrap,
    ci_p,
    group_folds,
    loso_folds,
    ridge_path,
    stage1_cache,
    stage1_only,
    two_stage_multi,
    within_folds,
)
from crossstim.bcmi.rating.table import EXPECTED, zgroup
from crossstim.bcmi.rating.tests import tests_for
from crossstim.bcmi.rstats import rscript
from crossstim.stats import clopper_pearson

SEED_BATTERY = 26015
ENC_COL = {"level": "enc_level", "level_lag": "enc_lag", "still_only": "enc_stillonly", "audio_cat": "enc_cat",
           "negative": "enc_neg"}
ENCODINGS = tuple(ENC_COL)
TESTS = (("alone", ("alone", "const")), ("beyond_music", ("bm", "music")), ("beyond_controls", ("bmc", "mc")))
ALPHA_E = 0.05 / 16
N_BOOT = 1000


# ------------------------------------------------------------------------------------------------- index tests
def index_battery(job_id: int, index: str, ax: str, D: pd.DataFrame, base: dict, out: Path) -> dict:
    """Battery of one index and axis in R; with ``base["obs"]`` only the tests whose observed strength exceeds 0.10,
    at 0.5, 1 and 2 times that strength."""
    sign = EXPECTED.get((index, ax))
    tests = tests_for(index, ax)
    obs = base.get("obs")
    if obs is not None:
        keep = []
        for t in tests:
            so = obs.get(f"{index}|{ax}|{t['name']}|{t['coefs'][0]['name']}")
            if so is not None and so > 0.10:
                keep.append({**t, "strengths": [round(f * so, 4) for f in (0.5, 1.0, 2.0) if f * so < 0.95]})
        tests = keep
        if not tests:
            return {"index": index, "axis": ax, "skipped": True}
    cols = {"subject", "sess", "run_id", "audio", "phase"}
    for t in tests:
        cols |= {t["resp"], *t["terms"], *t["encodings"].values()} | ({t["subset"]} if "subset" in t else set())
    cols.discard("phase")
    spec = {**base, "job_id": job_id, "sign": sign if sign is not None else 1, "two_sided": sign is None, "tests": tests}
    spec.pop("obs", None)
    with tempfile.TemporaryDirectory() as tmp:
        data, sp = Path(tmp) / "d.csv", Path(tmp) / "s.json"
        D[sorted(cols) + ["phase"]].to_csv(data, index=False, lineterminator="\n")
        sp.write_text(json.dumps(spec), encoding="utf-8")
        t0 = time.time()
        r = rscript(["battery_indices.R", str(data), str(sp), str(out)])
        if r.returncode != 0:
            return {"index": index, "axis": ax, "error": r.stderr[-3000:]}
    return {"index": index, "axis": ax, "seconds": time.time() - t0, "out": str(out)}


def collect_index_battery(outdir: Path) -> pd.DataFrame:
    """Detection rates of all index tests, conditions and coefficients."""
    rows = []
    for f in sorted(outdir.glob("*__*.json")):
        index, ax = f.stem.split("__")
        res = json.loads(f.read_text(encoding="utf-8"))
        for test, v in res.items():
            if test == "noise":
                continue
            for c in v["conditions"]:
                for coef, rate in c["rate"].items():
                    rows.append({"index": index, "axis": ax, "test": test, "coef": coef, "n_rows": v["n_rows"],
                                 "df": v["df"][coef], "encoding": c["enc"], "s": c["s"], "rate": rate, "n_reps": c["n"],
                                 "mean_est": c["mean_est"][coef]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------- rating decoder
def decoder_prepare(E: dict, k: str, target: str, seed_folds: int) -> dict:
    """Folds, stage-1 caches and standardized encodings of one axis and target."""
    y = E[f"{target}_{k}"]
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(E["X"]).all(1) & np.isfinite(E["music"]).all(1)
                          & np.isfinite(E["ctrl"]).all(1) & np.isfinite(E[f"y_{k}"]))
    yy = np.where(np.isfinite(y), y, 0.0)
    folds = {"within": within_folds(E["subject"], E["group"], E["strata"], E["trial"], rows, seed_folds),
             "loso": loso_folds(E["subject"], rows, seed=seed_folds)}
    mc = np.hstack([E["music"], E["ctrl"]])
    caches = {sc: [stage1_cache(None, yy, F), stage1_cache(E["music"], yy, F), stage1_cache(mc, yy, F)]
              for sc, F in folds.items()}
    refs = {sc: [stage1_only(c, folds[sc], len(yy)) for c in caches[sc]] for sc in folds}
    C = {}
    for e in ENCODINGS:
        v = E[f"{ENC_COL[e]}_{k}"].astype(float).copy()
        z = np.zeros(len(v))
        z[rows] = np.nan_to_num(zgroup(v[rows], E["sess"][rows]), nan=0.0)
        C[e] = z
    return {"y": yy, "rows": rows, "folds": folds, "caches": caches, "refs": refs, "C": C}


def decoder_replicate(E: dict, P: dict, k: str, target: str, b: int, strengths: list[float], seed: int) -> list[dict]:
    """One replicate of the battery of the rating decoder, all encodings and strengths."""
    rows, y = P["rows"], P["y"]
    rng = np.random.default_rng(seed + b)
    X = E["X"].copy()
    grp = pd.Series(np.arange(len(X))[rows]).groupby(E["subject"][rows] + "|" + E["run"][rows]).apply(list)
    perm = np.arange(len(X))
    for ix in grp:
        ix = np.asarray(ix)
        perm[ix] = ix[rng.permutation(len(ix))]
    Xn = X[perm]
    w = E[f"w_{k}"]
    sw = float(np.std(Xn[rows] @ w))
    out = []
    for enc, s in [("none", 0.0)] + [(e, s) for e in ENCODINGS for s in strengths]:
        Xs = Xn if enc == "none" else Xn + (s * sw / np.sqrt(1 - s**2)) * P["C"][enc][:, None] * w[None, :]
        for sc, F in P["folds"].items():
            pt = two_stage_multi(Xs, y, F, P["caches"][sc], ALPHAS)
            preds = {"const": P["refs"][sc][0][rows], "music": P["refs"][sc][1][rows], "mc": P["refs"][sc][2][rows],
                     "alone": pt[rows, 0], "bm": pt[rows, 1], "bmc": pt[rows, 2]}
            sse, _ = audio_bootstrap(y[rows], preds, E["audio"][rows], N_BOOT, seed + 7)
            for test, (mod, ref) in TESTS:
                est, lo, hi, p = ci_p((sse[ref] - sse[mod]) / sse["const"])
                out.append({"axis": k, "target": target, "rep": b, "encoding": enc, "s": s, "scheme": sc, "test": test,
                            "est": est, "lo": lo, "hi": hi, "p": p, "success": bool(p < ALPHA_E and est > 0)})
    return out


# ------------------------------------------------------------------------------------------------- calibrated arousal battery
LEVELS = {"primary": 0.016, "lower_ci": 0.0086, "a1_equivalent": 0.005}
POS = ("level", "level_lag", "still_only", "audio_cat")
_G: dict = {}


def init_state(state: dict) -> None:
    """Initializer of the worker processes."""
    _G.update(state)


def decoder_directions(E: dict, rows: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Direction for every row: stage 2 (EEG on the residuals of music plus controls) fitted on all the rows of the
    participant, penalty from the inner cross-validation by piece; coefficients in input units, norm 1."""
    W = np.zeros_like(E["X"])
    mc = np.hstack([E["music"], E["ctrl"]])
    X = E["X"]
    for s in np.unique(E["subject"][rows]):
        idx = rows[E["subject"][rows] == s]
        inner = group_folds(idx, E["group"], E["strata"], E["trial"], 5, seed)
        a1 = _best_alpha(mc, y, inner, ALPHAS)
        f1 = ridge_path(mc[idx], y[idx], mc[idx], np.array([a1]))[:, 0]
        r = np.zeros(len(y))
        r[idx] = y[idx] - f1
        a2 = _best_alpha(X, r, inner, ALPHAS)
        mu, sd = X[idx].mean(0), X[idx].std(0)
        sd[sd == 0] = 1.0
        A = (X[idx] - mu) / sd
        coef = np.linalg.solve(A.T @ A + a2 * np.eye(A.shape[1]), A.T @ (r[idx] - r[idx].mean()))
        w = coef / sd
        W[idx] = w / np.linalg.norm(w)
    return W


def prepare_state(E: dict, seed: int) -> dict:
    """State of the calibrated battery for the arousal of the same listener."""
    y0 = E["y_a"]
    rows = np.flatnonzero(np.isfinite(y0) & np.isfinite(E["X"]).all(1) & np.isfinite(E["music"]).all(1)
                          & np.isfinite(E["ctrl"]).all(1))
    y = np.where(np.isfinite(y0), y0, 0.0)
    F = within_folds(E["subject"], E["group"], E["strata"], E["trial"], rows, seed)
    mc = np.hstack([E["music"], E["ctrl"]])
    caches = [stage1_cache(None, y, F), stage1_cache(E["music"], y, F), stage1_cache(mc, y, F)]
    refs = [stage1_only(c, F, len(y)) for c in caches]
    W = decoder_directions(E, rows, y, seed)
    C = {}
    for e, col in ENC_COL.items():
        v = E[f"{col}_a"].astype(float)
        z = np.zeros(len(v))
        z[rows] = np.nan_to_num(zgroup(v[rows], E["sess"][rows]), nan=0.0)
        C[e] = z
    return {"E": E, "rows": rows, "y": y, "F": F, "caches": caches, "refs": refs, "W": W, "C": C}


def _noise(seed: int) -> tuple[np.ndarray, float]:
    E, rows, W = _G["E"], _G["rows"], _G["W"]
    rng = np.random.default_rng(seed)
    perm = np.arange(len(E["X"]))
    key = E["subject"][rows] + "|" + E["run"][rows]
    for g in np.unique(key):
        ix = rows[key == g]
        perm[ix] = ix[rng.permutation(len(ix))]
    Xn = E["X"][perm]
    return Xn, float((Xn[rows] * W[rows]).sum(1).std())


def _eval(Xn: np.ndarray, sw: float, enc: str, s: float, boot: bool) -> dict:
    E, rows, y, F, caches, refs, W, C = (_G[k] for k in ("E", "rows", "y", "F", "caches", "refs", "W", "C"))
    Xs = Xn if enc == "none" or s == 0 else Xn + (s * sw / np.sqrt(1 - s**2)) * C[enc][:, None] * W
    pt = two_stage_multi(Xs, y, F, caches, ALPHAS)
    preds = {"const": refs[0][rows], "music": refs[1][rows], "mc": refs[2][rows], "alone": pt[rows, 0],
             "bm": pt[rows, 1], "bmc": pt[rows, 2]}
    out = {}
    if boot:
        sse, _ = audio_bootstrap(y[rows], preds, E["audio"][rows], N_BOOT, 27015)
        for test, (mod, ref) in TESTS:
            est, lo, hi, p = ci_p((sse[ref] - sse[mod]) / sse["const"])
            out[test] = (est, p, bool(p < ALPHA_E and est > 0))
    else:
        sse = {k: float(((y[rows] - v) ** 2).sum()) for k, v in preds.items()}
        for test, (mod, ref) in TESTS:
            out[test] = ((sse[ref] - sse[mod]) / sse["const"], np.nan, False)
    return out


def calibrate(args: tuple[str, str, float]) -> dict:
    """Bisection on s of the mean realized gain beyond music and controls (20 dedicated replicates, the same at every s)."""
    enc, level, target = args
    noises = [_noise(27012 + r) for r in range(1, 21)]
    hist = []

    def f(s: float) -> float:
        m = float(np.mean([_eval(Xn, sw, enc, s, False)["beyond_controls"][0] for Xn, sw in noises]))
        hist.append((round(s, 5), m))
        return m

    lo, hi = 0.0, 0.9
    if f(hi) < target:
        return {"encoding": enc, "level": level, "target": target, "s": float("nan"), "reachable": False, "history": hist}
    for _ in range(12):
        mid = (lo + hi) / 2
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return {"encoding": enc, "level": level, "target": target, "s": (lo + hi) / 2, "reachable": True, "history": hist}


def calibrated_replicate(b: int) -> list[dict]:
    """Replicate ``b``: positive encodings for b <= 200, negative control in every replicate."""
    out = []
    cal = _G["cal"]
    if b <= 200:
        Xn, sw = _noise(27013 + b)
        for (enc, level), s in cal.items():
            r = _eval(Xn, sw, enc, s, True)
            out += [{"rep": b, "kind": "positive", "encoding": enc, "level": level, "s": s, "test": t, "est": v[0],
                     "p": v[1], "success": v[2]} for t, v in r.items()]
    Xn, sw = _noise(27014 + b)
    for level in (["primary"] if b > 200 else list(LEVELS)):
        s = cal.get(("level", level))
        if s is None:
            continue
        r = _eval(Xn, sw, "negative", s, True)
        out += [{"rep": b, "kind": "negative", "encoding": "negative", "level": level, "s": s, "test": t, "est": v[0],
                 "p": v[1], "success": v[2]} for t, v in r.items()]
    return out


def summarize_calibrated(R: pd.DataFrame) -> pd.DataFrame:
    """Detection rates with Clopper-Pearson intervals per kind, encoding, level and test."""
    rows = []
    for (kind, enc, level, test), g in R.groupby(["kind", "encoding", "level", "test"]):
        k, n = int(g.success.sum()), len(g)
        lo, hi = clopper_pearson(k, n)
        rows.append({"kind": kind, "encoding": enc, "level": level, "target": LEVELS[level], "s": float(g.s.iloc[0]),
                     "test": test, "n": n, "successes": k, "rate": k / n, "cp_lo": lo, "cp_hi": hi,
                     "mean_est": float(g.est.mean())})
    return pd.DataFrame(rows)
