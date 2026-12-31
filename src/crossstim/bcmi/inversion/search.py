"""Inversion: search of the generator configurations whose predicted rating is closest to a target.

Steps (outputs under ``<work>/derived/inversion`` and ``<work>/reports/inversion``):

1. ``reference``: 200 twin pieces per preset (100 seeds x 2 velocity treatments) define the support
   (:class:`crossstim.bcmi.inversion.support.Support`);
2. ``twin_to_kong``: per quantity, the line from the twin to the transcription scale, fitted on the nine presets
   (validated categories only);
3. ``fit``: the mixed models ``E2`` and ``E2h`` on all development rows;
4. ``tpe``: multivariate TPE with 400 evaluations per state, target and series; the loss is the distance from the
   target (prediction clipped to [0, 9]) plus the SD of the draws of the fixed effects plus a support penalty
   (heard 0, interpolated ``penalty``, extrapolated 10, never recommended); the presets and the solutions of earlier
   searches are queued first;
5. ``map_elites``: 2 800 evaluations per series, cells of 0.25 x 0.25 on the clipped predictions, Gaussian mutation
   0.1 and mode change with probability 0.1; separate archives per target and label; the reachable region of a label
   is the number of its cells times the cell area;
6. ``uncertainty``: two-way bootstrap of the models (subjects and pieces, 200 draws) and the 90% predictive interval
   of a new piece for every solution;
7. ``table``: the recommended solution per state and target and the sensitivities per musical unit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.inversion import space as W
from crossstim.bcmi.inversion.engine import ENGINE_FOR, FEATS, GAIN_DB, SEED_BASE, ContEngine, gain_db, preset_points
from crossstim.bcmi.inversion.model import Linear, design, fit_mixed, run_r
from crossstim.bcmi.inversion.support import FEATURES, Support, piece_features
from crossstim.bcmi.music import twin as T

STATES = {"HV-HA": (7.5, 7.5), "HV-LA": (7.5, 1.5), "LV-HA": (1.5, 7.5), "LV-LA": (1.5, 1.5), "neutral": (4.5, 4.5)}
KAPPA, N_TPE, N_MAP, CELL = 1.0, 400, 2800, 0.25
EXTRAP_PEN = 10.0
TARGETS = ("final", "mean")
N_REFERENCE_SEEDS = 100
UNITS = {"X_onset_rate_nopause": (1.0, "+1 note/s"), "X_pitch_median": (1.0, "+1 semitone of median pitch"),
         "X_pitch_range": (1.0, "+1 semitone of pitch range"), "X_pc_entropy": (0.1, "+0.1 bit of pitch-class entropy"),
         "X_pause_total_s": (1.0, "+1 s of pause"), "X_rms_db": (1.0, "+1 dB of playback volume"),
         "X_scale_chromatic_atonal": (1.0, "chromatic (atonal) vs major"),
         "X_scale_harmonic_minor": (1.0, "harmonic minor vs major"), "X_scale_pentatonic": (1.0, "pentatonic vs major"),
         "X_scale_unquantized": (1.0, "unquantized vs major")}


def derived(*parts: str) -> Path:
    return paths.derived("inversion", *parts)


def folder(name: str) -> Path:
    p = paths.work_root() / "derived" / "inversion" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_reference(ev: W.TwinMeter) -> Support:
    """Twin pieces at the presets and the support fitted on them."""
    pieces, scales = {}, {}
    for c in range(1, 10):
        kn = ev.tw.presets[c]
        raws = ev.pieces(kn, c, [W.config_seed(kn, 30_000 + k) for k in range(N_REFERENCE_SEEDS)])
        pieces[c] = np.vstack([piece_features(r) for r in raws])
        scales[c] = W.MODE_SCALE[int(kn["mode"])]
    S = Support.fit(pieces, scales)
    S.to_json(derived("support.json"))
    np.savez_compressed(derived("reference_pieces.npz"), **{str(c): X for c, X in pieces.items()})
    return S


def twin_to_kong(S: Support, p_final: pd.DataFrame) -> dict:
    """Line ``kong = alpha + beta x twin`` per quantity, on the presets of the validated categories."""
    cal = p_final[p_final.phase == "calibration"]
    col = {"onset_rate_nopause": "onset_rate_nopause", "pause_frac": "pause_total_s", "pitch_median": "pitch_median",
           "pitch_range": "pitch_range", "pc_entropy": "pc_entropy"}
    out = {}
    for j, f in enumerate(FEATURES):
        x = np.array([S.centroids[c][j] for c in range(1, 10)])
        k = np.array([cal[cal.state == c][f"{col[f]}_raw"].mean() / (20.0 if f == "pause_frac" else 1.0) for c in range(1, 10)])
        ok = np.array([bool(cal[cal.state == c][f"{col[f]}_valid"].all()) for c in range(1, 10)])
        if np.ptp(x[ok]) > 0:
            b, a = np.polyfit(x[ok], k[ok], 1)
            out[f] = {"alpha": float(a), "beta": float(b), "n": int(ok.sum())}
        else:
            out[f] = {"alpha": 0.0, "beta": 1.0, "n": 0}
    derived("twin_to_kong.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def fit_models(rows: pd.DataFrame, kmap: dict) -> dict[str, dict]:
    """Mixed models of the mean (``E2``) and final (``E2h``) rating on the development rows."""
    return {e: fit_mixed(rows, e, derived("fits", f"{e}.json"), kmap) for e in ("E2", "E2h")}


def engine() -> ContEngine:
    """Engine from the stored support, line map and fits."""
    ev = W.TwinMeter()
    sup = Support.from_json(derived("support.json"))
    kmap = json.loads(derived("twin_to_kong.json").read_text(encoding="utf-8"))
    fits = {e: json.loads(derived("fits", f"{e}.json").read_text(encoding="utf-8")) for e in ("E2", "E2h")}
    return ContEngine(ev, sup, kmap, fits)


def warm_points(ev: W.TwinMeter) -> list[tuple[int, list[float]]]:
    """The nine presets followed by the solutions of earlier searches, without duplicates."""
    pts = [(m, list(map(float, u))) for m, u in preset_points(ev)]
    earlier = json.loads(paths.config("inversion_warm_start.json").read_text(encoding="utf-8"))["points"]
    pts += [(int(p["mode"]), list(map(float, p["u"]))) for p in earlier]
    seen, out = set(), []
    for m, u in pts:
        k = json.dumps([m, [round(x, 6) for x in u]])
        if k not in seen:
            seen.add(k)
            out.append((m, u))
    return out


def pen_of(label: str, p: float) -> float:
    return {"heard": 0.0, "interpolated": p, "extrapolated": EXTRAP_PEN}[label]


def best_by_label(evals: list[dict], t) -> dict:
    out = {}
    for lab in ("heard", "interpolated", "extrapolated"):
        cand = [o for o in evals if o["label"] == lab]
        if cand:
            b = min(cand, key=lambda o: np.hypot(o["v"] - t[0], o["a"] - t[1]) + KAPPA * o["sd"])
            out[lab] = {**b, "dist": float(np.hypot(b["v"] - t[0], b["a"] - t[1]))}
    return out


def tpe(eng: ContEngine, state: str, series: int, penalty: float) -> dict:
    """TPE search for one target state, for the final and the mean rating."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t = STATES[state]
    warm = warm_points(eng.ev)
    res = {}
    for tgt in TARGETS:
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=25045 + series, multivariate=True))
        for m, u in warm:
            study.enqueue_trial({"mode": m, **dict(zip(W.NAMES, u, strict=True))})
        evals = []

        def f(trial, tgt=tgt, evals=evals) -> float:
            m = trial.suggest_categorical("mode", list(W.MODES))
            u = np.array([trial.suggest_float(k, 0.0, 1.0) for k in W.NAMES])
            o = eng.evaluate(m, u, tgt)
            o["loss"] = float(np.hypot(o["v"] - t[0], o["a"] - t[1]) + KAPPA * o["sd"] + pen_of(o["label"], penalty))
            evals.append(o)
            return o["loss"]

        study.optimize(f, n_trials=N_TPE)
        rec = min((o for o in evals if o["label"] != "extrapolated"), key=lambda o: o["loss"], default=None)
        res[tgt] = {"recommended": rec, "best_by_label": best_by_label(evals, t), "n_warm": len(warm),
                    "labels": {lab: sum(o["label"] == lab for o in evals) for lab in ("heard", "interpolated", "extrapolated")},
                    "evals": [{k: o[k] for k in ("mode", "u", "v", "a", "v_raw", "a_raw", "sd", "label", "loss")}
                              | {"twin": [o["twin"][f] for f in FEATS]} for o in evals]}
    derived("tpe", f"tpe_{state}_s{series}_p{penalty}.json").write_text(json.dumps(res, default=float) + "\n",
                                                                       encoding="utf-8")
    return res


def map_elites(eng: ContEngine, series: int) -> dict:
    """MAP-Elites archive of the reachable predictions, per target and support label."""
    rng = np.random.default_rng(25070 + series)
    arch = {(tgt, lab): {} for tgt in TARGETS for lab in ("heard", "interpolated", "extrapolated")}
    parents: list[tuple[int, np.ndarray]] = []

    def add(m: int, u: np.ndarray) -> None:
        for tgt in TARGETS:
            o = eng.evaluate(m, u, tgt)
            k = (int(np.floor(o["v"] / CELL)), int(np.floor(o["a"] / CELL)))
            a = arch[(tgt, o["label"])]
            if k not in a or o["sd"] < a[k]["sd"]:
                a[k] = {key: o[key] for key in ("mode", "u", "v", "a", "sd", "label")}
        parents.append((m, u))

    for m, u in warm_points(eng.ev):
        add(m, np.array(u))
    for _ in range(100):
        add(int(rng.choice(W.MODES)), rng.random(W.D))
    while len(parents) < N_MAP:
        m, u = parents[rng.integers(len(parents))]
        m = int(rng.choice(W.MODES)) if rng.random() < 0.1 else m
        add(m, np.clip(u + rng.normal(0, 0.1, W.D), 0, 1))
    out = {}
    for tgt in TARGETS:
        cells = {lab: sorted(arch[(tgt, lab)]) for lab in ("heard", "interpolated", "extrapolated")}
        heard = set(cells["heard"])
        interp = heard | set(cells["interpolated"])
        out[tgt] = {"cells": {lab: [list(c) for c in v] for lab, v in cells.items()}, "n_heard": len(heard),
                    "n_heard_or_interpolated": len(interp), "area_heard": len(heard) * CELL**2,
                    "area_heard_or_interpolated": len(interp) * CELL**2,
                    "elites": {lab: list(arch[(tgt, lab)].values()) for lab in ("heard", "interpolated")}}
    derived("map", f"map_s{series}.json").write_text(json.dumps(out, default=float) + "\n", encoding="utf-8")
    return out


def solutions(penalty: float = 0.5) -> list[dict]:
    """Best heard and best interpolated solution of every TPE series."""
    out = []
    for f in sorted(folder("tpe").glob(f"tpe_*_p{penalty}.json")):
        st, ser = f.stem.split("_")[1], int(f.stem.split("_")[2][1:])
        d = json.loads(f.read_text(encoding="utf-8"))
        for tgt in TARGETS:
            rec = d[tgt]["recommended"]
            for lab in ("heard", "interpolated"):
                b = d[tgt]["best_by_label"].get(lab)
                if b is None:
                    continue
                same = rec is not None and rec["mode"] == b["mode"] and np.allclose(rec["u"], b["u"])
                out.append({"state": st, "series": ser, "target": tgt, "label": lab, "recommended": bool(same),
                            "mode": int(b["mode"]), "u": b["u"], "v": b["v"], "a": b["a"], "loss": b.get("loss", np.nan),
                            "best": b, "twin": [b["twin"][k] for k in FEATS]})
    return out


def bootstrap_fits(rows: pd.DataFrame, kmap: dict, n_boot: int = 200, seed: int = 25102) -> None:
    """Two-way bootstrap (subjects and pieces) of the four models, in R."""
    fits = {e: json.loads(derived("fits", f"{e}.json").read_text(encoding="utf-8")) for e in ("E2", "E2h")}
    for tgt, e in ENGINE_FOR.items():
        full = fits[e]
        X = design(rows, e, kmap)
        cols = list(full["mu"])
        fr = pd.DataFrame({c: X[c[2:]].to_numpy(float) for c in cols})
        for ax in ("valence", "arousal"):
            out = derived("bootstrap", f"{tgt}_{ax}.json")
            if out.exists():
                continue
            f2 = fr.copy()
            f2["y"] = rows[f"{tgt}_{ax}"].to_numpy(float)
            f2["subject"], f2["audio_id"] = rows.subject.to_numpy(), rows.audio_id.to_numpy()
            mu = pd.DataFrame({"col": cols, "mu": [full["mu"][c] for c in cols], "sd": [full["sd"][c] for c in cols]})
            mp = derived("bootstrap", f"mu_{tgt}_{ax}.csv")
            mu.to_csv(mp, index=False, lineterminator="\n")
            run_r("lmm_bootstrap.R", ["{data}", str(mp), "{out}", str(n_boot), str(seed)], f2, keep=out)


def uncertainty(eng: ContEngine) -> pd.DataFrame:
    """90% predictive interval of the rating of a new piece and of the distance from the target, per solution.

    Each bootstrap draw combines a draw of the fixed effects, one of the 16 twin pieces of the configuration and an
    effect of the piece from N(0, SD of the piece).
    """
    boot = {(tgt, ax): json.loads(derived("bootstrap", f"{tgt}_{ax}.json").read_text(encoding="utf-8"))
            for tgt in ENGINE_FOR for ax in ("valence", "arousal")}
    rng = np.random.default_rng(25103)
    rows = []
    for s in solutions():
        u = W.snap(np.array(s["u"]))
        kn, _ = W.knobs(s["mode"], u)
        cat = eng.ev.category_of(kn)
        P = np.vstack([piece_features(eng.ev.piece_raw(T.generate(eng.ev.tw, [(kn, W.DUR)], W.config_seed(kn, k, SEED_BASE), vm), cat))
                       for k in range(eng.K) for vm in W.VMODES])
        g = gain_db(u[7])
        xs = [eng.design(s["mode"], {"kong": {f: (eng.to_kong(f, v) if f != "pause_frac" else float(v))
                                              for f, v in zip(FEATS, p, strict=True)}}, g) for p in P]
        xm = eng.design(s["mode"], {"kong": {f: (eng.to_kong(f, v) if f != "pause_frac" else float(v))
                                             for f, v in zip(FEATS, np.nanmean(P, 0), strict=True)}}, g)
        pred, conf = {}, {}
        for ax in ("valence", "arousal"):
            bt = boot[(s["target"], ax)]
            cols = bt["cols"]
            mu, sd = np.array(bt["mu"]), np.array(bt["sd"])
            Bm = np.array(bt["fixef"], float)  # (B, 1 + p), standardized with the full-data mu/sd
            sda = np.array(bt["sd_audio"], float)
            ok = np.isfinite(Bm).all(1) & np.isfinite(sda)
            Bm, sda = Bm[ok], sda[ok]
            Zp = np.array([np.r_[1.0, (np.array([x[c] for c in cols]) - mu) / sd] for x in xs])
            zm = np.r_[1.0, (np.array([xm[c] for c in cols]) - mu) / sd]
            j = rng.integers(0, len(Zp), len(Bm))
            pred[ax] = np.einsum("bk,bk->b", Bm, Zp[j]) + rng.normal(0, 1, len(Bm)) * sda
            conf[ax] = Bm @ zm
        t = STATES[s["state"]]
        dist = np.hypot(np.clip(pred["valence"], 0, 9) - t[0], np.clip(pred["arousal"], 0, 9) - t[1])
        rec = {k: s[k] for k in ("state", "series", "target", "label", "recommended", "mode")} | {
            "v_point": s["v"], "a_point": s["a"], "dist_point": float(np.hypot(s["v"] - t[0], s["a"] - t[1]))}
        for ax in ("valence", "arousal"):
            rec[f"{ax}_pi90_lo"], rec[f"{ax}_pi90_hi"] = np.percentile(pred[ax], [5, 95])
        rec["dist_pi90_lo"], rec["dist_median"], rec["dist_pi90_hi"] = np.percentile(dist, [5, 50, 95])
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(paths.reports("inversion", "uncertainty.csv"), index=False, lineterminator="\n")
    return out


def recommended_table(unc: pd.DataFrame) -> pd.DataFrame:
    """Per state and target, the recommended solution of the series with the lowest loss (thesis table)."""
    rows = []
    for st in STATES:
        for tgt in TARGETS:
            cands = [s for s in solutions() if s["state"] == st and s["target"] == tgt and s["recommended"]]
            if not cands:
                continue
            s = min(cands, key=lambda c: c["loss"])
            b = s["best"]
            u = unc[(unc.state == st) & (unc.series == s["series"]) & (unc.target == tgt) & (unc.label == s["label"])].iloc[0]
            rows.append({"state": st, "target": tgt, "series": s["series"], "label": s["label"], "scale": b["scale"],
                         "notes_per_s_twin": b["twin"]["onset_rate_nopause"], "pitch_median_twin": b["twin"]["pitch_median"],
                         "v": b["v"], "a": b["a"], "dist_point": u.dist_point, "dist_pi90_lo": u.dist_pi90_lo,
                         "dist_pi90_hi": u.dist_pi90_hi})
    out = pd.DataFrame(rows)
    out.to_csv(paths.reports("inversion", "recommended.csv"), index=False, lineterminator="\n")
    return out


def sensitivities(kmap: dict) -> pd.DataFrame:
    """Change of the predicted rating per musical unit, with 95% intervals from 2 000 draws of the fixed effects."""
    rows = []
    for tgt, e in ENGINE_FOR.items():
        fit = json.loads(derived("fits", f"{e}.json").read_text(encoding="utf-8"))
        for ax in ("valence", "arousal"):
            yk = f"y_{tgt}_{ax}"
            lin = Linear(fit, yk, n_ens=2)
            D = np.random.default_rng(25080).multivariate_normal(lin.b, np.array(fit[yk]["vcov"]), 2000)[:, 1:] / lin.sd
            for j, c in enumerate(lin.cols):
                if c not in UNITS:
                    continue
                u, lab = UNITS[c]
                est = lin.b[1 + j] / lin.sd[j] * u
                lo, hi = np.percentile(D[:, j] * u, [2.5, 97.5])
                rec = {"target": tgt, "engine": e, "axis": ax, "change": lab, "delta": est, "ci_lo": lo, "ci_hi": hi}
                if c == "X_onset_rate_nopause":
                    rec["delta_per_twin_unit"] = est * kmap["onset_rate_nopause"]["beta"]
                if c == "X_pitch_median":
                    rec["delta_per_twin_unit"] = est * kmap["pitch_median"]["beta"]
                rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(paths.reports("inversion", "sensitivities.csv"), index=False, lineterminator="\n")
    return out


def reachable_area() -> dict:
    """Area of the rating plane reachable with heard configurations, per series and target."""
    out = {}
    for f in sorted(folder("map").glob("map_s*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for tgt in TARGETS:
            out.setdefault(tgt, []).append({k: d[tgt][k] for k in ("n_heard", "area_heard", "area_heard_or_interpolated")})
    return out


__all__ = ["GAIN_DB", "STATES", "build_reference", "twin_to_kong", "fit_models", "engine", "tpe", "map_elites",
           "bootstrap_fits", "uncertainty", "recommended_table", "sensitivities", "reachable_area"]
