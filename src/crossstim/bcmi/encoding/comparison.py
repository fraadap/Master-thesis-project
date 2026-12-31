"""Encoding of the shared response with different representations of the EEG (thesis table of the representations).

For every representation the target is built within each outer fold from that representation (correlated components
of the raw representation, normalized per run on the training rows, kinematics removed) and predicted from the
10 dynamic parameters of the music (family ``e4``) with an MLP per patch (``A2``). The outer cross-validation has
5 folds by piece for each of 3 fold seeds, on the development pieces only.

- Representations: the slow EEG between 1 and 4 Hz (no model), REVE-Base at layer 22, LaBraM-Base and CBraMod at
  layer 12, each with its pretrained weights and with random weights (seed 1).
- Injected signal (S1): before the real data, each representation must recover a signal of known strength. The
  envelope of the music one patch earlier, standardized, is added along a random direction scaled by the SD of
  every dimension, with gain ``0.004 sqrt(13824 / D)`` (D = dimensions per patch); one fold seed and a budget of
  0.4 GPU hours. The check passes when the per-participant 2AFC exceeds 0.5 (one-sided Wilcoxon, p < 0.05).
- Statistics: for every fold seed, the median over participants of the per-participant 2AFC, computed from the
  held-out predictions of all folds; the table reports the mean over the 3 seeds with a 95% interval from a
  bootstrap over the pieces (2,000 multinomial draws with seed 24090, the same draws for all representations and
  seeds). Paired differences between two representations use the same draws; the one-sided p is the share of
  draws at or below zero.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from crossstim.bcmi import paths
from crossstim.bcmi.encoding import data as wd
from crossstim.bcmi.encoding.extraction import slow_dir
from crossstim.bcmi.encoding.models import aggregate, build_features, evaluate, outer_folds
from crossstim.bcmi.encoding.nets import fit_predict_net
from crossstim.bcmi.encoding.targets import build_target

DEVICE = wd.DEVICE
FAMILIES = ["e4"]
DIMS = [64, 128, 256, 512, 1024]
TARGET_SEED = 18018
N_TRIALS = 30
BUDGET_H = 4.0
CHECK_BUDGET_H = 0.4
B = 2000
BOOT_SEED = 24090

# name -> (label, model, layer, init); the slow EEG has no model
REPRESENTATIONS = {
    "slow_1_4": ("Slow EEG (1-4 Hz)", None, None, None),
    "reve_L22": ("REVE layer 22", "reve-base", 22, "pretrained"),
    "reve_random_L22": ("REVE random, layer 22", "reve-base", 22, "random"),
    "labram_L12": ("LaBraM layer 12", "labram-base", 12, "pretrained"),
    "labram_random_L12": ("LaBraM random, layer 12", "labram-base", 12, "random"),
    "cbramod_L12": ("CBraMod layer 12", "cbramod", 12, "pretrained"),
    "cbramod_random_L12": ("CBraMod random, layer 12", "cbramod", 12, "random"),
}
NOT_EVALUATED = ("cbramod_random_L12",)
DIFFERENCES = [("reve_L22", "slow_1_4"), ("labram_L12", "slow_1_4"), ("cbramod_L12", "slow_1_4"),
               ("reve_random_L22", "reve_L22"), ("labram_random_L12", "labram_L12")]


def representation_dir(name: str) -> Path:
    _label, model, layer, init = REPRESENTATIONS[name]
    return slow_dir() if model is None else wd.token_dir(model, layer, init)


def injection_gain(D: int) -> float:
    return 0.004 * float(np.sqrt(13824 / D))


def inject(X: torch.Tensor, store: dict, sim: int, gain: float) -> torch.Tensor:
    """EEG plus the envelope of the previous patch along a random direction (S1)."""
    rng = np.random.default_rng([TARGET_SEED, sim, 7])
    env = store["f0extra"][:, :, 1, 0]  # envelope of the window one patch earlier (lag 1)
    env = (env - env.mean()) / env.std()
    w = torch.as_tensor(rng.normal(size=X.shape[2]), device=X.device, dtype=X.dtype)
    sd = X.reshape(-1, X.shape[2]).std(dim=0)
    return X + gain * env[..., None].to(X.dtype) * (w / w.norm() * sd * np.sqrt(X.shape[2]))


def cv_encode(name: str, idx: wd.TokenIndex, p_final: pd.DataFrame, seeds: tuple[int, ...] = (0, 1, 2),
              check: bool = False, sim: int = 0) -> dict:
    """Outer cross-validation of the encoding of one representation.

    With ``check`` the EEG carries the injected signal and the fold targets are not cached. Returns the
    per-participant table, the held-out predictions of every fold (centred on the training mean) and the audio and
    participant of every row.
    """
    t0 = time.time()
    folder = representation_dir(name)
    rows = wd.select(idx)
    st = wd.structure(rows)
    subjects = np.array(sorted(rows.subject.unique()))
    X = torch.as_tensor(wd.load_raw(idx, folder), device=DEVICE)
    R = torch.as_tensor(wd.motor_rows(rows, folder), device=DEVICE)
    store = wd.load_store(rows, FAMILIES, p_final)
    if check:
        X = inject(X, store, sim, injection_gain(X.shape[2]))
    folds = outer_folds(rows, list(seeds))
    timeout = (CHECK_BUDGET_H if check else BUDGET_H) * 3600 / len(folds)
    cache = paths.work_root() / "derived" / "encoding" / "targets" / name
    n_subj = int(st.subject.max()) + 1
    per, saved = [], []
    for s, f, est, held in folds:
        f_cache = cache / f"s{s}_f{f}.pt"
        if not check and f_cache.exists():
            tgt = torch.load(f_cache, weights_only=False)
        else:
            tgt = build_target(X, st, rows, R, est, held, DIMS, 5, TARGET_SEED + 1000 * s + f, True)
            tgt = {k: tgt[k] for k in ("tr", "te", "T_tr", "T_te", "d")}
            if not check:
                f_cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(tgt, f_cache)
        audio_tr = rows.audio.to_numpy()[tgt["tr"]]
        Ftr, Fte, _bands, _choice = build_features(store, FAMILIES, R, st, tgt["tr"], tgt["te"], tgt["T_tr"], audio_tr,
                                                   1000 * s + f)
        pred, _inf = fit_predict_net(Ftr, tgt["T_tr"], st.subject[tgt["tr"]], audio_tr, Fte, st.subject[tgt["te"]],
                                     n_subj, False, 1000 * s + f, N_TRIALS, timeout)
        mu = tgt["T_tr"].mean(dim=(0, 1))
        saved.append({"seed": s, "fold": f, "te": tgt["te"], "pred_c": (pred - mu).float().cpu(),
                      "obs_c": (tgt["T_te"] - mu).float().cpu()})
        met = evaluate(pred, tgt, rows, st, subjects, None)
        per.append(met.assign(seed=s, fold=f))
        print(f"  {name} seed {s} fold {f}: afc {met.afc.median():.4f} ({time.time() - t0:.0f} s)", flush=True)
    by = aggregate(pd.concat(per, ignore_index=True))
    return {"per_subject": by, "folds": saved, "subject_of_row": st.subject, "audio": rows.audio.to_numpy()}


def check_passes(per_subject: pd.DataFrame) -> tuple[float, float, bool]:
    """(median 2AFC, one-sided Wilcoxon p against 0.5, pass) of an injected-signal run."""
    from scipy.stats import wilcoxon

    p = float(wilcoxon(per_subject.afc - 0.5, alternative="greater").pvalue)
    return float(per_subject.afc.median()), p, p < 0.05


# ------------------------------------------------------------------------------------------------ statistics
def _row_standardise(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(1, keepdims=True)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(n > 0, x / np.where(n > 0, n, 1), 0)


def comparison_mats(pred: dict) -> dict[int, list[dict]]:
    """Per fold seed and participant, the 2AFC comparisons of every held-out presentation with every other one."""
    subj, aud = np.asarray(pred["subject_of_row"]), np.asarray(pred["audio"]).astype(str)
    out: dict[int, list[dict]] = {}
    for fd in pred["folds"]:
        te = np.asarray(fd["te"])
        P, Ob = fd["pred_c"].numpy(), fd["obs_c"].numpy()
        for s in np.unique(subj[te]):
            m = np.flatnonzero(subj[te] == s)
            if len(m) < 3:
                continue
            C = _row_standardise(P[m].reshape(len(m), -1)) @ _row_standardise(Ob[m].reshape(len(m), -1)).T
            d = np.diag(C)[:, None]
            out.setdefault(int(fd["seed"]), []).append({"subject": int(s), "cmp": (d > C).astype(float) + 0.5 * (d == C),
                                                         "audio": aud[te][m]})
    return out


def afc_weighted(mats: list[dict], w: dict | None) -> dict:
    """Per-participant 2AFC over the pairs of different pieces, with the pieces weighted by ``w`` (bootstrap counts)."""
    acc: dict = {}
    for m in mats:
        wa = np.ones(len(m["audio"])) if w is None else np.array([w.get(a, 0) for a in m["audio"]], float)
        diff = m["audio"][:, None] != m["audio"][None, :]
        den, num = (diff * wa[None]).sum(1), (diff * m["cmp"] * wa[None]).sum(1)
        ok = (den > 0) & (wa > 0)
        if ok.any():
            t = acc.setdefault(m["subject"], [0.0, 0.0])
            t[0] += float((num[ok] / den[ok] * wa[ok]).sum())
            t[1] += float(wa[ok].sum())
    return {s: v[0] / v[1] for s, v in acc.items() if v[1] > 0}


def _median(mats: list[dict], w: dict | None) -> float:
    return float(np.median(list(afc_weighted(mats, w).values())))


def _draws(audios: np.ndarray):
    rng = np.random.default_rng(BOOT_SEED)
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, len(audios), len(audios)), minlength=len(audios))
        yield dict(zip(audios, cnt, strict=True))


def table_row(ms: dict[int, list[dict]], audios: np.ndarray) -> dict:
    """Mean over the fold seeds of the median 2AFC, SD between seeds and bootstrap interval over the pieces."""
    seeds = sorted(ms)
    med = [_median(ms[s], None) for s in seeds]
    boot = [np.mean([_median(ms[s], w) for s in seeds]) for w in _draws(audios)]
    return {"median_by_seed": med, "afc": float(np.mean(med)),
            "sd_seeds": float(np.std(med, ddof=1)) if len(med) > 1 else float("nan"),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))}


def compare(ma: dict[int, list[dict]], mb: dict[int, list[dict]], audios: np.ndarray) -> dict:
    """Paired difference ``a - b`` of the mean median 2AFC, with the same bootstrap draws."""
    seeds = sorted(set(ma) & set(mb))
    d_seed = [_median(ma[s], None) - _median(mb[s], None) for s in seeds]
    boot = np.array([np.mean([_median(ma[s], w) - _median(mb[s], w) for s in seeds]) for w in _draws(audios)])
    return {"diff": float(np.mean(d_seed)), "diff_sd_seeds": float(np.std(d_seed, ddof=1)) if len(d_seed) > 1 else float("nan"),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
            "p_one_sided": float((1 + (boot <= 0).sum()) / (1 + B))}


def summary(preds: dict[str, dict], checks: dict[str, bool]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table of the representations and paired differences, from the held-out predictions of :func:`cv_encode`.

    Only the representations that passed the injected-signal check and are not in ``NOT_EVALUATED`` enter the table
    and the differences.
    """
    mats = {k: comparison_mats(v) for k, v in preds.items() if checks.get(k) and k not in NOT_EVALUATED}
    audios = np.unique(np.concatenate([x["audio"] for x in mats["slow_1_4"][min(mats["slow_1_4"])]]))
    rows = []
    for name, (label, *_rest) in REPRESENTATIONS.items():
        r = table_row(mats[name], audios) if name in mats else {}
        rows.append({"representation": name, "label": label, "check_passed": bool(checks.get(name)), "evaluated": name in mats, **r,
                     "median_by_seed": ";".join(f"{x:.4f}" for x in r.get("median_by_seed", []))})
    diffs = [{"a": a, "b": b, **compare(mats[a], mats[b], audios)} for a, b in DIFFERENCES if a in mats and b in mats]
    return pd.DataFrame(rows), pd.DataFrame(diffs)
