"""Rating labels of every segment, from FEELTRACE and the category of the audio file only.

No EEG, skin conductance or heart signal enters the labels. All times are relative to the start of the segment; the
cursor is read at its native rate (1000 Hz) from the step coding of the 100 Hz cache.

For every segment the module computes five candidate summaries of the rating, per axis:

- ``M``: mean of the cursor over the 20 s of the segment;
- ``M_a``: mean of the trajectory aligned to the delay of the report of the participant (the label used in the
  thesis);
- ``R``, ``Q``: mean and median of the aligned trajectory after the initial movement of the cursor (the first time
  from which the cursor stays at least half of its final distance from the start for a whole second, or 2 s when the
  cursor never leaves the starting region);
- ``P``: mean over the samples in which the cursor is still.

The candidate was chosen, before any link with the EEG was examined, by the reliability of the rating across
listeners of the same piece (:func:`choose_target`): ``M_a`` won on both axes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CENTRE = 4.5
EDGES = (3.0, 6.0)
STILL_S = 0.5  # cursor still if no change on either axis for at least 0.5 s
RAMP_HOLD_S = 1.0
STILL_RADIUS = 0.5
NO_RAMP_START_S = 2.0
SEG_S = 20.0
WIN_S = 2.0
WIN_STARTS = np.arange(0.0, SEG_S - WIN_S + 1e-9, 0.5)
TERTILE_Z = 0.4307
TARGETS = ("M", "M_a", "R", "Q", "P")
AXES = ("valence", "arousal")


def still_mask(
    x: np.ndarray, y: np.ndarray, fs: float, still_s: float = STILL_S
) -> np.ndarray:
    """True where neither x nor y changed during the last ``still_s`` seconds (native steps)."""
    n = x.size
    ch = np.zeros(n, bool)
    ch[1:] = (np.diff(x) != 0) | (np.diff(y) != 0)
    ch[0] = True
    last = np.maximum.accumulate(np.where(ch, np.arange(n), 0))
    return (np.arange(n) - last) >= int(round(still_s * fs))


def first_hold(ok: np.ndarray, hold: int) -> int | None:
    """First index i with ``ok[i : i + hold + 1]`` all true (a stretch of ``hold`` whole samples), otherwise None."""
    n = ok.size
    if n < hold + 1:
        return None
    c = np.r_[0, np.cumsum(ok.astype(np.int64))]
    full = (
        c[hold + 1 :] - c[: n - hold]
    ) == hold + 1  # window [i, i + hold] all True, i = 0 .. n - hold - 1
    idx = np.flatnonzero(full)
    return int(idx[0]) if idx.size else None


def window_end(phase: str, segment: str, d: float) -> float:
    """End of the window in music time (relative to the start of the segment) with the delay ``d``."""
    if phase == "calibration":
        return min(SEG_S, 21.0 - d)
    if segment == "s1":
        return SEG_S
    return SEG_S - d


def segment_labels(x: np.ndarray, y: np.ndarray, still: np.ndarray, fs: float, start: int, phase: str, segment: str,
                   d_v: float, d_a: float) -> dict:
    """Candidate summaries, initial movement and per-window quantities of a segment (``start`` = first sample)."""
    end_v, end_a = window_end(phase, segment, d_v), window_end(phase, segment, d_a)
    E = min(end_v, end_a)
    iv, ia = start + int(round(d_v * fs)), start + int(round(d_a * fs))
    nE = int(round(E * fs))
    xa = x[iv : iv + int(round(end_v * fs))]
    ya = y[ia : ia + int(round(end_a * fs))]
    # 2D aligned trajectory on the common span [0, E]
    px, py = xa[:nE], ya[:nE]
    S = (
        (CENTRE, CENTRE)
        if (phase == "calibration" or segment == "s1")
        else (float(px[0]), float(py[0]))
    )
    dist = np.hypot(px - S[0], py - S[1])
    D = float(dist[-1])
    if dist.max() < STILL_RADIUS:
        status, t_ramp = "still", np.nan
    else:
        i0 = first_hold(dist >= D / 2.0, int(round(RAMP_HOLD_S * fs)))
        status, t_ramp = ("ok", i0 / fs) if i0 is not None else ("late", np.nan)
    t0 = t_ramp if status == "ok" else NO_RAMP_START_S
    out = {"end_valence": end_v, "end_arousal": end_a, "end_common": E, "S_valence": S[0], "S_arousal": S[1], "D": D,
           "t_ramp": t_ramp, "ramp_status": status, "max_dist_S": float(dist.max())}
    real = slice(start, start + int(round(SEG_S * fs)))
    out["trial_still_frac"] = float(still[real].mean())
    for ax, raw, al, d in (("valence", x, xa, d_v), ("arousal", y, ya, d_a)):
        out[f"M_{ax}"] = float(raw[real].mean())
        out[f"M_a_{ax}"] = float(al.mean())
        tail = al[int(round(t0 * fs)) :]
        out[f"R_{ax}"] = float(tail.mean()) if tail.size else np.nan
        out[f"Q_{ax}"] = float(np.median(tail)) if tail.size else np.nan
        if status == "ok":
            j = start + int(round(d * fs))
            st = still[j + int(round(t0 * fs)) : j + al.size]
            out[f"P_{ax}"] = float(tail[st].mean()) if st.any() else np.nan
            out[f"P_n_{ax}"] = int(st.sum())
        else:
            out[f"P_{ax}"] = np.nan
            out[f"P_n_{ax}"] = 0
    # windows (EEG time = music time; cursor targets on the aligned trajectory)
    w_rows = []
    c_win = (t0 - 1e-9 <= WIN_STARTS) & (WIN_STARTS + WIN_S <= E + 1e-9)
    if not c_win.any():
        last = np.flatnonzero(WIN_STARTS + WIN_S <= E + 1e-9)
        if last.size:
            c_win[last[-1]] = True
    for w, inc in zip(WIN_STARTS, c_win, strict=True):
        a, b = int(round(w * fs)), int(round((w + WIN_S) * fs))
        sr = still[start + a : start + b]
        row = {
            "w": float(w),
            "in_c": bool(inc),
            "still_frac": float(sr.mean()),
            "win_still": bool(sr.all()),
        }
        for ax, al, end in (("valence", xa, end_v), ("arousal", ya, end_a)):
            row[f"traj_{ax}"] = (
                float(al[a:b].mean()) if w + WIN_S <= end + 1e-9 else np.nan
            )
        w_rows.append(row)
    out["n_c_windows"] = int(c_win.sum())
    out["windows"] = w_rows
    return out


def band_level(v: np.ndarray, edges: tuple[float, float] = EDGES) -> np.ndarray:
    """-1 low (< 3), 0 neutral (3-6 inclusive), 1 high (> 6); NaN stays NaN."""
    v = np.asarray(v, float)
    out = np.where(v < edges[0], -1.0, np.where(v > edges[1], 1.0, 0.0))
    out[~np.isfinite(v)] = np.nan
    return out


def quadrant_side(v: np.ndarray) -> np.ndarray:
    """Side of the neutral point 4.5 (-1 or 1; exactly 4.5 or NaN gives NaN)."""
    v = np.asarray(v, float)
    out = np.sign(v - CENTRE)
    out[(out == 0) | ~np.isfinite(v)] = np.nan
    return out


def tertile(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Tertiles at +-0.4307 SD of the z-score within group (descriptive)."""
    s = pd.Series(np.asarray(v, float))
    z = (s - s.groupby(groups).transform("mean")) / s.groupby(groups).transform("std")
    z = z.to_numpy()
    out = np.where(z < -TERTILE_Z, -1.0, np.where(z > TERTILE_Z, 1.0, 0.0))
    out[~np.isfinite(z)] = np.nan
    return out


def agreement(
    status_still: np.ndarray,
    cell_v: np.ndarray,
    cell_a: np.ndarray,
    cat_v: np.ndarray,
    cat_a: np.ndarray,
) -> np.ndarray:
    """Agreement class of every segment with the category: still, concordant, divergent, partial or undefined."""
    out = np.empty(len(cell_v), object)
    for i in range(len(cell_v)):
        if status_still[i]:
            out[i] = "still"
        elif not (
            np.isfinite(cat_v[i])
            and np.isfinite(cat_a[i])
            and np.isfinite(cell_v[i])
            and np.isfinite(cell_a[i])
        ):
            out[i] = "undefined"
        else:
            dv, da = abs(cell_v[i] - cat_v[i]), abs(cell_a[i] - cat_a[i])
            if dv + da <= 1:
                out[i] = "concordant"
            elif dv == 2 or da == 2:
                out[i] = "divergent"
            else:
                out[i] = "partial"
    return out


def wcorr(x: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted Pearson correlation for every row of W (B x n)."""
    sw = W.sum(1, keepdims=True)
    mx, my = (W * x).sum(1, keepdims=True) / sw, (W * y).sum(1, keepdims=True) / sw
    cxy = (W * (x - mx) * (y - my)).sum(1)
    cxx, cyy = (W * (x - mx) ** 2).sum(1), (W * (y - my) ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return cxy / np.sqrt(cxx * cyy)


def split_half_rel(v: np.ndarray, subject: np.ndarray, audio: np.ndarray, run: np.ndarray, auds: np.ndarray,
                   W: np.ndarray, splits: list[np.ndarray], subs: np.ndarray) -> np.ndarray:
    """Reliability of a summary across listeners of the same piece.

    Values centered within run; mean per piece in each half of the subjects; correlation across pieces with the weights
    of every row of ``W`` (row 0 = unit weights, the others bootstrap weights over pieces); Spearman-Brown; mean over the
    random splits of the subjects.
    """
    vc = v - pd.Series(v).groupby(run).transform("mean").to_numpy()
    si = np.searchsorted(subs, subject)
    ai = np.searchsorted(auds, audio)
    S = np.zeros((len(subs), len(auds)))
    N = np.zeros_like(S)
    np.add.at(S, (si, ai), vc)
    np.add.at(N, (si, ai), 1.0)
    bs = []
    for h in splits:
        n0, n1 = N[~h].sum(0), N[h].sum(0)
        m = (n0 > 0) & (n1 > 0)
        x, yv = S[~h][:, m].sum(0) / n0[m], S[h][:, m].sum(0) / n1[m]
        r = wcorr(x, yv, W[:, m])
        bs.append(2 * r / (1 + r))
    return np.mean(bs, axis=0)


N_SPLIT, N_BOOT = 100, 1000
SEED_SPLITS, SEED_BOOT = 26010, 26011


def run_labels(x: np.ndarray, y: np.ndarray, fs: float, phase: str, segs: list[dict],
               lags: dict[str, tuple[float, float]]) -> list[dict]:
    """Labels of the segments of one run (``segs``: segment_id, segment, start) with the delays of the participant.

    The same summaries are also computed with the group delay of 1 s on both axes (columns ``*_glag``).
    """
    still = still_mask(x, y, fs)
    out = []
    for s in segs:
        dv, da = lags[s["segment_id"]]
        r = segment_labels(x, y, still, fs, s["start"], phase, s["segment"], dv, da)
        g = segment_labels(x, y, still, fs, s["start"], phase, s["segment"], 1.0, 1.0)
        rec = {"segment_id": s["segment_id"], **{k: v for k, v in r.items() if k != "windows"}}
        for t in ("M_a", "R", "Q", "P"):
            for ax in AXES:
                rec[f"{t}_{ax}_glag"] = g[f"{t}_{ax}"]
        rec["windows"] = r["windows"]
        out.append(rec)
    return out


def choose_target(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Choice of the label among the five candidates, per axis.

    Rows: calibration segments and first training segments with a usable rating and a known piece. The reliability
    of every candidate across listeners (:func:`split_half_rel`, 100 random splits of the subjects) is compared with
    that of ``M`` on the rows where both are defined, with 95% intervals from 1 000 bootstrap draws over pieces. The
    candidate with the highest reliability among those whose interval of the difference from ``M`` excludes zero wins;
    otherwise ``M``.
    """
    base = d[d.ft_usable & d.audio_known & ((d.dataset == "calibration") | (d.segment == "s1"))].reset_index(drop=True)
    subs = np.array(sorted(base.subject.unique()))
    auds = np.array(sorted(base.audio_id.unique()))
    rs = np.random.default_rng(SEED_SPLITS)
    splits = []
    for _ in range(N_SPLIT):
        h = np.zeros(len(subs), bool)
        h[rs.permutation(len(subs))[len(subs) // 2 :]] = True
        splits.append(h)
    rb = np.random.default_rng(SEED_BOOT)
    W = np.vstack([np.ones(len(auds))] + [np.bincount(rb.integers(0, len(auds), len(auds)), minlength=len(auds))
                                          for _ in range(N_BOOT)]).astype(float)

    def rel(t: str, ax: str, mask: np.ndarray) -> np.ndarray:
        b = base[mask]
        return split_half_rel(b[f"{t}_{ax}"].to_numpy(float), b.subject.to_numpy(), b.audio_id.to_numpy(),
                              b.run_id.to_numpy(), auds, W, splits, subs)

    def ci(v: np.ndarray) -> list[float]:
        return [float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]

    res, table = {}, []
    for ax in AXES:
        own = {}
        for t in TARGETS:
            m = np.isfinite(base[f"{t}_{ax}"].to_numpy(float))
            own[t] = rel(t, ax, m)
            table.append({"axis": ax, "target": t, "n_rows": int(m.sum()), "reliability": float(own[t][0]),
                          "ci_lo": ci(own[t])[0], "ci_hi": ci(own[t])[1]})
        diffs = {}
        for t in TARGETS[1:]:
            m = np.isfinite(base[f"{t}_{ax}"].to_numpy(float)) & np.isfinite(base[f"M_{ax}"].to_numpy(float))
            dv = rel(t, ax, m) - rel("M", ax, m)
            diffs[f"{t}-M"] = {"diff": float(dv[0]), "ci": ci(dv), "n_rows": int(m.sum())}
        ok = [t for t in TARGETS[1:] if diffs[f"{t}-M"]["ci"][0] > 0]
        chosen = max(ok, key=lambda t: own[t][0]) if ok else "M"
        res[ax] = {"chosen": chosen, "eligible": ok, "reliability": {t: float(own[t][0]) for t in TARGETS},
                   "diffs": diffs, "n_rows": int(len(base)), "n_audio": int(len(auds)), "n_subjects": int(len(subs))}
    return res, pd.DataFrame(table)
