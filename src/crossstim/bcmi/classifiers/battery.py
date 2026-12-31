"""Battery of injected signals for the classifiers of the quadrant, run before any model sees the real data.

Every replicate permutes the EEG rows within participant and run (whole segments, the windows follow their segment),
which removes any relation with the labels and keeps the statistics of the signal, and then adds a known signal; the
labels are the real ones.

- Injected signal: for each axis of the quadrant (valence, arousal), a constant shift of the 34 log powers (ROI x band,
  z-scored per session) within each segment, proportional to the side of the axis (z-scored per session), along a
  direction of that space: the literature (valence: frontal-midline theta plus frontal alpha asymmetry; arousal:
  frontal beta minus alpha minus posterior alpha) or two random orthonormal directions. The amplitude makes the
  correlation between the side and the projection of the segment means on the direction equal to ``r``,
  ``a = r sd(proj) / sqrt(1 - r^2)``; the shift reaches every summary of the segment (SR) and every window (PW) in
  their own units.
- A replicate succeeds when the mean balanced accuracy per participant exceeds chance 1/K (hierarchical bootstrap
  over participants and pieces, one-sided p < 0.05). Sensitivity: 200 replicates per condition at r = 0.10, 0.15, 0.20,
  stopped as soon as the decision at 0.8 is fixed; 100 replicates at r = 0, where at most 5 successes are allowed.
- Choice of the primary scheme per target and validation: per model the minimum over the directions, then the maximum
  over the models; the lowest strength with a sensitivity of at least 0.8; ties by sensitivity, then SR, PW, CW.
- False positives of the kinematics, for the chosen schemes: the kinematic code alone is injected and the test asks
  whether controls plus EEG lower the per-participant log-loss of the controls alone; 1,000 replicates, accepted when
  the upper 95% Clopper-Pearson limit stays at or below 7.5% (at most 58 successes).
- Ladder of feature reduction for the category of the piece within participant, where no scheme with all its
  columns reached 0.8: L1 keeps mean, SD and slope of the segment summaries (102 columns) or DE and DASM of the
  windows (52); L2 the means (34) or DE (34). A level is examined only if the previous one chose nothing, and a model
  with more than 5/100 successes at r = 0 is not admitted.

Hyperparameters are tuned once per condition with Optuna (TPE, 20 trials) on a dedicated replicate at r = 0.15 along
the literature direction, then kept fixed.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from crossstim.bcmi.classifiers import core as C

SCHEMES = [("SR", "within"), ("PW", "within"), ("CW", "cw"), ("SR", "loso"), ("PW", "loso")]
MODELS = ("lgbm", "enet")
DIRS = ("literature", "random")
ENCODINGS = ("positive", "kinematic", "kinematic_residual")
STRENGTHS = (0.10, 0.15, 0.20)
N_POS, N_ZERO, N_FP = 200, 100, 1000
N_BOOT = 1000
N_TUNE = 20
PASS = 0.8
ZERO_MAX = 5  # successes out of 100 at r = 0
FP_KMAX = 58  # largest k with Clopper-Pearson upper limit (95%) <= 7.5% at n = 1 000
LADDER_TARGET = "stim_quad"
LADDER_SCHEMES = [("SR", "within"), ("PW", "within"), ("CW", "cw")]
LEVELS = ("L1", "L2")
SR_STATS = {"L1": ("mean", "sd", "slope"), "L2": ("mean",)}
PW_FAMS = {"L1": ("DE", "DASM"), "L2": ("DE",)}
KEYS = ["target", "scheme", "valid", "model", "encoding", "direction", "r"]
_G: dict = {}


# ------------------------------------------------------------------------------------------------ preparation
def directions(series: list[str]) -> dict[str, np.ndarray]:
    """Directions ``(34, 2)`` in the space of the z-scored log powers: literature (valence, arousal) and random."""
    j = {n: i for i, n in enumerate(series)}

    def e(*names: str) -> np.ndarray:
        v = np.zeros(len(series))
        for n in names:
            v[j[n]] += 1.0
        return v

    def u(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    fm = e("DE_FM_theta")
    faa = e("DE_FR_alpha") - e("DE_FL_alpha")
    fba = np.mean([e(f"DE_{r}_beta_low") - e(f"DE_{r}_alpha") for r in ("FL", "FR", "FM")], axis=0)
    pa = np.mean([e(f"DE_{r}_alpha") for r in ("P", "O")], axis=0)
    lit = np.column_stack([u(u(fm) + u(faa)), u(u(fba) - u(pa))])
    g = np.random.default_rng(int(C.SEEDS["e3_direction"])).normal(size=(len(series), 2))
    q, _ = np.linalg.qr(g)
    return {"literature": lit, "random": q}


def zsess_rows(v: np.ndarray, sess: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v))
    s = pd.Series(v[rows])
    g = s.groupby(sess[rows])
    m, sd = g.transform("mean").to_numpy(), g.transform("std").to_numpy()
    out[rows] = np.nan_to_num((v[rows] - m) / np.where(np.isfinite(sd) & (sd > 0), sd, 1.0))
    return out


def prepare(S: dict) -> dict:
    n = len(S["subject"])
    slot = np.round(S["w"] - 2).astype(int)
    wi = np.full((n, 17), -1)
    wi[S["seg_of_win"], slot] = np.arange(len(slot))
    series, sr_cols = S["de_series"], S["sr_cols"]
    jj = np.array([j for j, nm in enumerate(series) for _ in C.LEVEL_STATS])
    cc = np.array([sr_cols.index(f"{nm}__{st}") for nm in series for st in C.LEVEL_STATS])
    pw_de = np.array([S["pw_cols"].index(nm) for nm in series])
    P = {"S": S, "slot": slot, "wi": wi, "Mz": S["SRz"][:, S["mean_idx"]], "jj": jj, "cc": cc, "pw_de": pw_de,
         "ratio_sr": S["SRsd"][:, S["mean_idx"][jj]] / S["SRsd"][:, cc],
         "ratio_pw": S["SRsd"][S["seg_of_win"]][:, S["mean_idx"]] / S["PWsd"][:, pw_de], "dirs": directions(series), "T": {}}
    key = np.char.add(np.char.add(S["subject"].astype(str), "|"), S["run"].astype(str))
    P["perm_groups"] = [np.flatnonzero(key == g) for g in np.unique(key)]
    for t in C.TARGETS:
        rows = C.target_rows(S, t)
        y = S["T"][t]
        sv, sa = S["sides"][t]
        cls = np.where(np.isfinite(y), y, -1)
        kin = (zsess_rows(S["kin"]["v"], S["sess"], rows), zsess_rows(S["kin"]["a"], S["sess"], rows))
        res = []
        for k in kin:  # kinematics without its mean per session and class
            r_ = k.copy()
            r_[rows] = k[rows] - pd.Series(k[rows]).groupby([S["sess"][rows], cls[rows]]).transform("mean").to_numpy()
            res.append(zsess_rows(r_, S["sess"], rows))
        codes = {"positive": (zsess_rows(sv, S["sess"], rows), zsess_rows(sa, S["sess"], rows)), "kinematic": kin,
                 "kinematic_residual": tuple(res)}
        P["T"][t] = {"rows": rows, "y": y, "classes": np.unique(y[rows]), "codes": codes,
                     "folds": {v: C.outer_folds(S, t, v) for v in ("within", "loso", "cw")}}
    return P


def init_state(S: dict, params_file: Path) -> None:
    """Prepared data and tuned hyperparameters in the worker process."""
    warnings.filterwarnings("ignore")
    _G["P"] = prepare(S)
    _G["params"] = json.loads(params_file.read_text(encoding="utf-8")) if params_file.exists() else {}


# ------------------------------------------------------------------------------------------------ one replicate
def noisy_inputs(t: str, enc: str, d: str, r: float, seed_key: tuple) -> tuple[np.ndarray, np.ndarray]:
    """EEG permuted within participant x run plus the known signal (SR and PW, both z-scored)."""
    P = _G["P"]
    S, Tt = P["S"], P["T"][t]
    rng = np.random.default_rng(np.random.SeedSequence([int(C.SEEDS["e3_battery"]), *seed_key]))
    perm = np.arange(len(S["subject"]))
    for ix in P["perm_groups"]:
        perm[ix] = ix[rng.permutation(len(ix))]
    SRn = S["SRz"][perm]
    PWn = S["PWz"][P["wi"][perm[S["seg_of_win"]], P["slot"]]]
    if r > 0:
        Mn = P["Mz"][perm]
        rows = Tt["rows"]
        D = P["dirs"][d]
        du = np.zeros((len(perm), D.shape[0]))
        for ax in range(2):
            c = Tt["codes"][enc][ax]
            proj = Mn[rows] @ D[:, ax]
            a = r * proj.std() / np.sqrt(1 - r**2)
            assert np.isfinite(a) and a > 0, a
            du += a * c[:, None] * D[:, ax][None, :]
        SRn[:, P["cc"]] += du[:, P["jj"]] * P["ratio_sr"]
        PWn[:, P["pw_de"]] += du[S["seg_of_win"]] * P["ratio_pw"]
    return SRn, PWn


def columns(name: str, S: dict) -> np.ndarray:
    """Columns of a scheme (``SR``, ``PW``, ``CW``, or a ladder level such as ``CW@L2``) in the SR or PW space."""
    sc, _, lv = name.partition("@")
    if sc == "PW":
        cols = S["pw_cols"]
        return np.arange(len(cols)) if not lv else np.array([j for j, c in enumerate(cols) if c.split("_")[0] in PW_FAMS[lv]])
    cols = S["sr_cols"]
    return np.arange(len(cols)) if not lv else np.array([j for j, c in enumerate(cols) if c.split("__")[-1] in SR_STATS[lv]])


def proba(name: str, valid: str, model: str, t: str, prm: dict, SRn: np.ndarray, PWn: np.ndarray,
          ctrl: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold probabilities of the EEG of a scheme, with the control columns first when ``ctrl`` is given."""
    S, Tt = _G["P"]["S"], _G["P"]["T"][t]
    sc = name.split("@")[0]
    ix = columns(name, S)
    nf = 0 if ctrl is None else ctrl.shape[1]
    if sc == "PW":
        Xs, Xw = None, PWn[:, ix] if ctrl is None else np.hstack([ctrl[S["seg_of_win"]], PWn[:, ix]])
    else:
        Xs, Xw = (SRn[:, ix] if ctrl is None else np.hstack([ctrl, SRn[:, ix]])), None
    return C.cv_proba(sc, model, prm, S, Xs, Xw, Tt["y"], Tt["folds"][valid], Tt["classes"], n_fixed=nf)


def controls(t: str) -> np.ndarray:
    """Kinematic, ocular and muscular controls; for the rating also the design of the music."""
    S = _G["P"]["S"]
    return S["ctrl"] if t.startswith("stim") else np.hstack([S["ctrl"], S["Mu"]])


def mean_subject_logloss(Pr: np.ndarray, t: str) -> float:
    Tt, S = _G["P"]["T"][t], _G["P"]["S"]
    m = np.isfinite(Pr).all(1)
    ll = C.log_loss_rows(Pr[m], Tt["y"][m], Tt["classes"])
    return float(pd.Series(ll).groupby(S["subject"][m]).mean().mean())


def pos_rep(cond: tuple) -> dict:
    """One replicate with the EEG alone: success = balanced accuracy per participant above chance 1/K."""
    name, valid, model, t, enc, d, r, b = cond
    Tt, S = _G["P"]["T"][t], _G["P"]["S"]
    SRn, PWn = noisy_inputs(t, enc, d, r, (C.TARGETS.index(t), ENCODINGS.index(enc), DIRS.index(d), int(round(r * 100)), b))
    Pr = proba(name, valid, model, t, _G["params"][f"{name}|{valid}|{model}|{t}"], SRn, PWn)
    m = np.isfinite(Pr).all(1)
    pred = Tt["classes"][Pr[m].argmax(1)]
    res = C.success_vs_chance(Tt["y"][m], pred, S["subject"][m], S["audio"][m], N_BOOT, int(C.SEEDS["e3_boot"]) + b)
    ba = C.per_subject_ba(Tt["y"][m], pred, S["subject"][m])
    return {"scheme": name, "valid": valid, "model": model, "target": t, "encoding": enc, "direction": d, "r": r, "rep": b,
            **res, "ba_mean": float(np.mean(list(ba.values()))), "n_subjects": len(ba), "n_rows": int(m.sum())}


def fp_rep(cond: tuple) -> dict:
    """One replicate with the full kinematic code injected: success = per-participant log-loss of controls plus EEG
    below that of the controls alone."""
    name, valid, model, t, r, b = cond
    Tt, S = _G["P"]["T"][t], _G["P"]["S"]
    SRn, PWn = noisy_inputs(t, "kinematic", "literature", r, (C.TARGETS.index(t), 9, 0, int(round(r * 100)), b))
    ctrl = controls(t)
    Pc = _G.setdefault("ctrl_cache", {}).get((valid, model, t))
    if Pc is None:
        Pc = C.cv_proba("SR", model, _G["params"][f"ctrl|{valid}|{model}|{t}"], S, ctrl, None, Tt["y"], Tt["folds"][valid],
                        Tt["classes"], n_fixed=ctrl.shape[1])
        _G["ctrl_cache"][(valid, model, t)] = Pc
    Pf = proba(name, valid, model, t, _G["params"][f"{name}|{valid}|{model}|{t}|secondary"], SRn, PWn, ctrl)
    m = np.isfinite(Pc).all(1) & np.isfinite(Pf).all(1)
    llc = C.log_loss_rows(Pc[m], Tt["y"][m], Tt["classes"])
    llf = C.log_loss_rows(Pf[m], Tt["y"][m], Tt["classes"])
    res = C.success_logloss(llc, llf, S["subject"][m], S["audio"][m], N_BOOT, int(C.SEEDS["e3_boot"]) + 50000 + b)
    return {"scheme": name, "valid": valid, "model": model, "target": t, "encoding": "kinematic_secondary",
            "direction": "literature", "r": r, "rep": b, **res, "n_rows": int(m.sum())}


# ------------------------------------------------------------------------------------------------ tuning
def space(trial, model: str, scheme: str, valid: str, n_cols: int | None = None) -> dict:
    """Search space; on a ladder level (``n_cols``) the number of selected columns is capped at the columns."""
    if scheme == "PW":
        k = None
    elif n_cols is not None:
        k = trial.suggest_categorical("k", sorted({min(k, n_cols) for k in (25, 50, 100)}))
        k = None if k >= n_cols else k
    elif valid == "within":
        k = trial.suggest_categorical("k", [25, 50, 100])
    else:
        k = trial.suggest_categorical("k", [25, 50, 100, 200, 0])
        k = None if k == 0 else k
    if model == "enet":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True), "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0), "k": k}
    return {"n_estimators": trial.suggest_int("n_estimators", 50, 300, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64), "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.05, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True), "k": k}


def param_name(spec: tuple) -> str:
    name, valid, model, t, kind = spec
    return {"eeg": f"{name}|{valid}|{model}|{t}", "ctrl": f"ctrl|{valid}|{model}|{t}",
            "secondary": f"{name}|{valid}|{model}|{t}|secondary"}[kind]


def tune_job(spec: tuple) -> tuple[str, dict]:
    """Optuna on the tuning replicate. ``spec = (scheme, valid, model, target, kind)``, kind in {eeg, ctrl, secondary}."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    name, valid, model, t, kind = spec
    Tt, S = _G["P"]["T"][t], _G["P"]["S"]
    sc = name.split("@")[0]
    n_cols = len(columns(name, S)) if "@" in name else None
    ctrl = controls(t)
    if kind == "eeg":
        SRn, PWn = noisy_inputs(t, "positive", "literature", 0.15, (C.TARGETS.index(t), 7, 7, 15, 0))
    elif kind == "secondary":
        SRn, PWn = noisy_inputs(t, "kinematic", "literature", 0.15, (C.TARGETS.index(t), 8, 8, 15, 0))

    def objective(trial) -> float:
        if kind == "ctrl":  # controls: no selection of columns
            prm = space(trial, model, "PW", valid)
            Pr = C.cv_proba("SR", model, prm, S, ctrl, None, Tt["y"], Tt["folds"][valid], Tt["classes"], n_fixed=ctrl.shape[1])
        else:
            prm = space(trial, model, sc, valid, n_cols)
            Pr = proba(name, valid, model, t, prm, SRn, PWn, ctrl if kind == "secondary" else None)
        return mean_subject_logloss(Pr, t)

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=int(C.SEEDS["e3_optuna"])))
    st.optimize(objective, n_trials=N_TUNE)
    fixed = optuna.trial.FixedTrial(st.best_params)
    best = space(fixed, model, "PW", valid) if kind == "ctrl" else space(fixed, model, sc, valid, n_cols)
    return param_name(spec), best


# ------------------------------------------------------------------------------------------------ scheduling
def run_conditions(ex: ProcessPoolExecutor, conds: list[tuple], fn, n_max: int, stop, out: Path, batch: int) -> pd.DataFrame:
    """Replicates ``1..n_max`` of every condition, in rounds of ``batch`` per open condition, until ``stop(successes,
    failures)`` fixes its decision. Every replicate is deterministic, so a saved file is resumed where it stopped."""
    rows = pd.read_parquet(out).to_dict("records") if out.exists() else []
    done: dict[tuple, dict[int, bool]] = {c: {} for c in conds}
    for r in rows:
        c = next((c for c in conds if fn is fp_rep and (r["scheme"], r["valid"], r["model"], r["target"], r["r"]) == c
                  or fn is pos_rep and tuple(r[k] for k in ("scheme", "valid", "model", "target", "encoding", "direction", "r")) == c),
                 None)
        if c is not None:
            done[c][int(r["rep"])] = bool(r["success"])

    def open_(c):
        k = sum(done[c].values())
        return len(done[c]) < n_max and not stop(k, len(done[c]) - k)

    while active := [c for c in conds if open_(c)]:
        jobs = [(*c, b) for c in active for b in [b for b in range(1, n_max + 1) if b not in done[c]][:batch]]
        for job, r in zip(jobs, ex.map(fn, jobs), strict=True):
            rows.append(r)
            done[tuple(job[:-1])][job[-1]] = bool(r["success"])
        pd.DataFrame(rows).to_parquet(out, index=False)
    return pd.DataFrame(rows)


def summarise(B: pd.DataFrame, keys: list[str] = KEYS) -> pd.DataFrame:
    """Success rate per condition with its 95% Clopper-Pearson interval."""
    out = []
    for k_, g in B.groupby(keys):
        k, n = int(g.success.sum()), len(g)
        lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
        out.append({**dict(zip(keys, k_, strict=True)), "n": n, "successes": k, "rate": k / n, "cp_lo": lo, "cp_hi": hi,
                    "mean_est": float(g.est.mean()), "mean_ba": float(g.ba_mean.mean()) if "ba_mean" in g else np.nan})
    return pd.DataFrame(out)


def pos_stop(k: int, f: int) -> bool:
    # >= 160 successes, or 40 failures: (1 - 0.8) * 200 is 39.99... in floating point, so a condition stops at 40
    # failures, when only a run of successes in all the remaining replicates could still give exactly 0.8
    return k >= PASS * N_POS or f > (1 - PASS) * N_POS


def choose(T: pd.DataFrame, Z: pd.DataFrame | None = None) -> pd.DataFrame:
    """Primary scheme per target and validation (rule in the module docstring); the models with more than 5/100
    successes at r = 0 in ``Z`` are not admitted."""
    bad = set() if Z is None else {tuple(x) for x in Z.loc[Z.successes > ZERO_MAX, ["target", "scheme", "valid", "model"]].to_numpy()}
    pos = T[(T.encoding == "positive") & (T.r > 0)]
    pos = pos[[k not in bad for k in zip(pos.target, pos.scheme, pos.valid, pos.model, strict=True)]]
    rows = []
    for (t, sc, va, r), g in pos.groupby(["target", "scheme", "valid", "r"]):
        per_model = g.groupby("model").rate.min()
        rows.append({"target": t, "scheme": sc, "valid": va, "r": r, "sensitivity": float(per_model.max()),
                     "models_passing": ",".join(sorted(per_model.index[per_model >= PASS]))})
    A = pd.DataFrame(rows)
    A["validation"] = np.where(A.valid == "loso", "loso", "within")
    order = {"SR": 0, "PW": 1, "CW": 2}
    out = []
    for (t, vv), g in A.groupby(["target", "validation"]):
        ok = g[g.sensitivity >= PASS]
        if ok.empty:
            out.append({"target": t, "validation": vv, "primary_scheme": None, "r": None,
                        "sensitivity": float(g[g.r == g.r.max()].sensitivity.max()), "models_passing": "",
                        "status": "no scheme reaches 0.8"})
            continue
        rmin = ok.r.min()
        cand = ok[ok.r == rmin].assign(o=lambda d: d.scheme.map(lambda s: order[s.split("@")[0]]))
        c = cand.sort_values(["sensitivity", "o"], ascending=[False, True]).iloc[0]
        out.append({"target": t, "validation": vv, "primary_scheme": c.scheme, "r": float(rmin),
                    "sensitivity": float(c.sensitivity), "models_passing": c.models_passing, "status": "chosen"})
    return pd.DataFrame(out)


def tune(ex: ProcessPoolExecutor, specs: list[tuple], params_file: Path) -> dict:
    """Tune the missing hyperparameters and add them to ``params_file``; the workers read the file at start."""
    params = json.loads(params_file.read_text(encoding="utf-8")) if params_file.exists() else {}
    todo = [s for s in specs if param_name(s) not in params]
    for name, best in ex.map(tune_job, todo):
        params[name] = best
        params_file.write_text(json.dumps(params, indent=1), encoding="utf-8")
    return params


def false_positives(ex: ProcessPoolExecutor, chosen: pd.DataFrame, out: Path, batch: int) -> pd.DataFrame:
    """Kinematic false positives of the chosen schemes, with the criterion on the upper Clopper-Pearson limit."""
    sel = [(c.primary_scheme, "cw" if c.primary_scheme.startswith("CW") else c.validation, m, c.target, float(c.r))
           for c in chosen.itertuples() for m in MODELS]
    F = run_conditions(ex, sel, fp_rep, N_FP, lambda k, f: k > FP_KMAX, out, batch)
    T = summarise(F.assign(ba_mean=np.nan))
    T["fp_criterion_ok"] = T.cp_hi <= 0.075
    return T


def sensitivity(ex: ProcessPoolExecutor, conds_at, pairs: set, folder: Path, tag: str, batch: int,
                Z: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strengths in increasing order, each only for the (target, validation) pairs not yet decided."""
    Bs, ch = [], pd.DataFrame()
    for r in STRENGTHS:
        if not pairs:
            break
        Bs.append(run_conditions(ex, conds_at(r, pairs), pos_rep, N_POS, pos_stop, folder / f"{tag}_r{int(round(r * 100)):03d}.parquet", batch))
        ch = choose(summarise(pd.concat(Bs)), Z)
        pairs = pairs - {(c.target, c.validation) for c in ch.itertuples() if c.status == "chosen"}
    return summarise(pd.concat(Bs)), ch
