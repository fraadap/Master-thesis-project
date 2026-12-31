"""The FEELTRACE cursor: native trajectories, trials and kinematics.

The cursor is read from the step coding of the 100 Hz cache at the native rate (``x = VA1``, ``y = 9 - VA2``).
Between trials the software holds the sentinel VA1 = VA2 = 0 (``x = 0``, ``y = 9``); at the start of a trial the
cursor jumps to the center (4.5, 4.5) and at the end it returns to the sentinel. These jumps belong to the software,
not to the hand, so the kinematics are computed within each trial.

Kinematics: positions at 100 Hz (means over blocks of 10 ms); velocity ``(vx, vy)`` from a Savitzky-Golay derivative
(window 0.25 s, order 2); acceleration from a second Savitzky-Golay derivative (window 0.45 s, order 2), of which the
magnitude is used; movement when the cursor moves by more than 0.02 units within 200 ms. Every segment is described
by the 12 quantities of :data:`SEGMENT_FEATURES`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from crossstim.bcmi.data.feeltrace import FT_MAX, moving_mask, step_decode

KIN_FS = 100
VEL_WINDOW_S, VEL_ORDER = 0.25, 2
ACC_WINDOW_S, ACC_ORDER = 0.45, 2
MOVE_WINDOW_S, MOVE_THRESHOLD, MIN_STILL_S = 0.2, 0.02, 0.5
DIR_SPEED = MOVE_THRESHOLD / MOVE_WINDOW_S  # 0.1 units/s
DISP_EDGE_S = 0.2
SEGMENT_FEATURES = ("speed_mean", "speed_max", "path_length", "disp_x", "disp_y", "moving_frac", "n_episodes",
                    "acc_mean", "dur_up", "dur_down", "dur_left", "dur_right")
UNSIGNED_FEATURES = ("speed_mean", "speed_max", "path_length", "moving_frac", "n_episodes", "acc_mean")
NO_LOG = ("disp_x", "disp_y", "moving_frac")
PATCH_FEATURES = ("vx", "vy", "speed", "acc")
LAGS = (-2, -1, 0, 1, 2)
STEP_S, PATCH_S = 0.9, 1.0


def cursor(raw100_dir: Path, phase: str, run: str) -> tuple[float, np.ndarray, np.ndarray]:
    """``(native rate, x, y)`` of the cursor of a run, with the corrected arousal ``y = 9 - VA2``."""
    z = np.load(Path(raw100_dir) / phase / f"{run}.npz")
    meta = json.loads(str(z["meta"]))
    n, fs = int(meta["n_native"]), float(meta["fs_native"])
    x = step_decode(z["va1_idx"], z["va1_val"], n).astype(float)
    y = FT_MAX - step_decode(z["va2_idx"], z["va2_val"], n).astype(float)
    return fs, x, y


def _odd(n: float) -> int:
    k = int(round(n))
    return k if k % 2 else k + 1


def sg_series(x: np.ndarray, y: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """Series at 100 Hz: positions (block means), velocity, magnitudes of velocity and acceleration (Savitzky-Golay)."""
    b = int(round(fs / KIN_FS))
    m = len(x) // b
    xs = np.asarray(x[: m * b], float).reshape(m, b).mean(axis=1)
    ys = np.asarray(y[: m * b], float).reshape(m, b).mean(axis=1)
    dt = 1.0 / KIN_FS
    wv, wa = _odd(VEL_WINDOW_S * KIN_FS), _odd(ACC_WINDOW_S * KIN_FS)
    vx = savgol_filter(xs, wv, VEL_ORDER, deriv=1, delta=dt, mode="interp")
    vy = savgol_filter(ys, wv, VEL_ORDER, deriv=1, delta=dt, mode="interp")
    ax = savgol_filter(xs, wa, ACC_ORDER, deriv=2, delta=dt, mode="interp")
    ay = savgol_filter(ys, wa, ACC_ORDER, deriv=2, delta=dt, mode="interp")
    return {"x": xs, "y": ys, "vx": vx, "vy": vy, "speed": np.hypot(vx, vy), "acc": np.hypot(ax, ay)}


def segment_features(x: np.ndarray, y: np.ndarray, fs: float, series: dict[str, np.ndarray], moving: np.ndarray,
                     start: int, n: int) -> dict[str, float]:
    """The 12 quantities of :data:`SEGMENT_FEATURES` on the segment ``[start, start + n)`` (native samples).

    ``series`` and ``moving`` are computed on the whole run (:func:`sg_series`, ``moving_mask``), so that the edges of
    the segment are not affected by the edges of the filters.
    """
    b = int(round(fs / KIN_FS))
    a, e = -(-start // b), (start + n) // b  # whole 10-ms blocks inside the segment
    s = {k: v[a:e] for k, v in series.items()}
    if not np.isfinite(s["speed"]).all():
        raise ValueError(f"segment at sample {start} is not inside a single FEELTRACE trial")
    xn, yn = np.asarray(x[start : start + n], float), np.asarray(y[start : start + n], float)
    mv = moving[start : start + n]
    d = np.diff(mv.astype(np.int8))
    rises, falls = np.flatnonzero(d == 1) + 1, np.flatnonzero(d == -1) + 1
    still_from = np.r_[0, falls][np.searchsorted(falls, rises)]
    edge = int(round(DISP_EDGE_S * KIN_FS))
    dt = 1.0 / KIN_FS
    return {
        "speed_mean": float(s["speed"].mean()),
        "speed_max": float(s["speed"].max()),
        "path_length": float(np.hypot(np.diff(xn), np.diff(yn)).sum()),
        "disp_x": float(s["x"][-edge:].mean() - s["x"][:edge].mean()),
        "disp_y": float(s["y"][-edge:].mean() - s["y"][:edge].mean()),
        "moving_frac": float(mv.mean()),
        "n_episodes": float(np.sum(rises - still_from >= int(round(MIN_STILL_S * fs)))),
        "acc_mean": float(s["acc"].mean()),
        "dur_up": float((s["vy"] > DIR_SPEED).sum() * dt),
        "dur_down": float((s["vy"] < -DIR_SPEED).sum() * dt),
        "dur_left": float((s["vx"] < -DIR_SPEED).sum() * dt),
        "dur_right": float((s["vx"] > DIR_SPEED).sum() * dt),
    }


def episodes(x: np.ndarray, y: np.ndarray, ft_max: float = 9.0) -> np.ndarray:
    """Stretches ``[a, b)`` (native samples) in which FEELTRACE is active.

    Between two trials the sentinel VA1 = VA2 = 0 holds (``x = 0``, ``y = 9``); at the start of a trial the cursor
    jumps to the center (4.5, 4.5) and at the end it returns to the sentinel: jumps of the software, not movements of
    the hand.
    """
    active = ~((np.asarray(x) == 0) & (np.asarray(y) == ft_max))
    d = np.diff(np.r_[0, active.astype(np.int8), 0])
    return np.column_stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)])


def run_kinematics(x: np.ndarray, y: np.ndarray, fs: float) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Kinematic series of a run computed within each trial.

    Returns the Savitzky-Golay series at 100 Hz (NaN outside the trials), the movement mask (native rate, false outside
    the trials) and the trial of every sample at 100 Hz (-1 outside). The jumps from and to the sentinel never enter the
    filters.
    """
    b = int(round(fs / KIN_FS))
    m = len(x) // b
    series = {k: np.full(m, np.nan) for k in ("x", "y", "vx", "vy", "speed", "acc")}
    moving = np.zeros(len(x), bool)
    ep100 = np.full(m, -1)
    for i, (a, e) in enumerate(episodes(x, y)):
        a100, e100 = -(-a // b), e // b  # whole 10-ms blocks inside the trial
        if e100 - a100 < _odd(ACC_WINDOW_S * KIN_FS):
            continue
        s = sg_series(x[a100 * b : e100 * b], y[a100 * b : e100 * b], fs)
        for k, v in s.items():
            series[k][a100:e100] = v
        moving[a:e] = moving_mask(x[a:e], y[a:e], fs, MOVE_WINDOW_S, MOVE_THRESHOLD)
        ep100[a100:e100] = i
    return series, moving, ep100


def zscore_by_run(x: np.ndarray, runs: np.ndarray) -> np.ndarray:
    """z-score of every column within run (constant columns -> 0); ``x`` of shape ``(n, ...)``."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for r in np.unique(runs):
        m = runs == r
        mu, sd = x[m].mean(axis=0), x[m].std(axis=0)
        out[m] = (x[m] - mu) / np.where(sd > 0, sd, 1.0)
    return out


def transform_segment(F: np.ndarray, runs: np.ndarray, names: tuple[str, ...] = SEGMENT_FEATURES) -> np.ndarray:
    """``log1p`` of the non-negative quantities (except ``moving_frac``), then z-score within run."""
    F = np.array(F, float, copy=True)
    for j, nme in enumerate(names):
        if nme not in NO_LOG:
            F[:, j] = np.log1p(F[:, j])
    return zscore_by_run(F, runs)


def _trial_bounds(ep100: np.ndarray, t0_run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last+1 sample at 100 Hz of the trial that contains the center of every patch.

    The patches lie on the 200 Hz grid and can start a few ms before the first block of the trial.
    """
    i0 = np.clip(np.round((t0_run + PATCH_S / 2) * KIN_FS).astype(int), 0, len(ep100) - 1)
    ep = ep100[i0]
    if (ep < 0).any():
        raise ValueError(f"{int((ep < 0).sum())} patches start outside a FEELTRACE trial")
    starts = {e: int(np.flatnonzero(ep100 == e)[0]) for e in np.unique(ep)}
    ends = {e: int(np.flatnonzero(ep100 == e)[-1]) + 1 for e in np.unique(ep)}
    return np.array([starts[e] for e in ep]), np.array([ends[e] for e in ep])


def patch_regressors(series: dict[str, np.ndarray], ep100: np.ndarray, t0_run: np.ndarray) -> np.ndarray:
    """``(n, len(LAGS) * 4)``: means of vx, vy, speed and acceleration magnitude on ``[t0 + 0.9 lag, t0 + 0.9 lag + 1]``
    s, with the intervals cut at the edges of the trial.
    """
    lo, hi = _trial_bounds(ep100, t0_run)
    out = np.empty((len(t0_run), len(LAGS), len(PATCH_FEATURES)))
    cs = {k: np.r_[0.0, np.cumsum(np.nan_to_num(series[k]))] for k in PATCH_FEATURES}
    for li, lag in enumerate(LAGS):
        a = np.clip(np.round((t0_run + lag * STEP_S) * KIN_FS).astype(int), lo, hi - 1)
        e = np.clip(a + int(PATCH_S * KIN_FS), a + 1, hi)
        for fi, f in enumerate(PATCH_FEATURES):
            out[:, li, fi] = (cs[f][e] - cs[f][a]) / (e - a)
    return out.reshape(len(t0_run), -1)


def patch_regressor_names() -> list[str]:
    return [f"{f}_lag{lag:+d}" for lag in LAGS for f in PATCH_FEATURES]


def trial_trajectories(x: np.ndarray, y: np.ndarray, fs: float, starts: list[int], dur_s: float) -> list[dict]:
    """Native trajectories from the onset of each trial to ``dur_s`` seconds, relative to the recorded start.

    Values are 4.5 plus the displacement from the first sample of the trial; ``starts`` are the native samples at
    which the trials start (the starts of their first segments).
    """
    ep = episodes(x, y)
    out = []
    for s in starts:
        k = np.flatnonzero(ep[:, 0] == s)
        if len(k) != 1:
            raise ValueError(f"no FEELTRACE trial at onset {s}")
        a, b = ep[k[0]]
        i_end = a + int(np.floor(dur_s * fs + 1e-9))
        if i_end >= b:
            raise ValueError(f"trial at onset {s} shorter than {dur_s} s")
        out.append({"fs": fs, "valence": (4.5 + (x[a : i_end + 1] - x[a])).astype(float),
                    "arousal": (4.5 + (y[a : i_end + 1] - y[a])).astype(float)})
    return out


def grid(series: np.ndarray, fs: float, t_lo: float, t_hi: float, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Values of a native series on a regular grid: the last native sample at or before every grid time."""
    t = np.round(np.arange(t_lo, t_hi + step / 2, step), 6)
    idx = np.minimum(np.floor(t * fs + 1e-9).astype(int), len(series) - 1)
    return t, series[idx]
