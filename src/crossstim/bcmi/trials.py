"""EEG indices, decoding features and control covariates of every segment.

``L`` is the matrix ``(n_channels, n_bands)`` of the natural logarithm of the mean PSD in each band, over the
windows of a span. The span of a segment is formed by the windows of 2 s (steps of 0.5 s) that start after the initial
movement of the cursor (``in_c`` in the label windows); the variant ``still`` keeps only the windows in which the
cursor does not move.

The indices proposed in the literature are frontal-midline theta, frontal alpha asymmetry, posterior alpha and frontal
beta minus alpha, with absolute and relative (to the 1-30 Hz power) variants. The decoder of the rating uses 123 log
powers: theta, alpha and low beta on the 33 channels and high beta on the 24 channels that are not peripheral.

No statistic between EEG and labels is computed here: the module only writes tables of quantities.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.cursor import cursor, run_kinematics
from crossstim.bcmi.data.cache import raw100_dir
from crossstim.bcmi.ocular import run_ocular

CHANNELS33 = ["FP1", "FPz", "FP2", "F7", "F3", "Fz", "F4", "F8", "FT9", "FC5", "FC1", "FC2", "FC6", "FT10", "T7", "C3",
              "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2", "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "O1", "O2", "FCz"]
BETA_HIGH_EXCLUDED = ["T7", "T8", "FT9", "FT10", "TP9", "TP10", "FP1", "FPz", "FP2"]
NONPERIPHERAL = [c for c in CHANNELS33 if c not in BETA_HIGH_EXCLUDED]
E_COLUMNS = [f"{c}_{b}" for c in CHANNELS33 for b in ("theta", "alpha", "beta_low")] + [
    f"{c}_beta_high" for c in NONPERIPHERAL
]
PRIMARY = ("Fmtheta", "FAA", "Palpha", "FbetaA")
SECONDARY = ("Ftheta_lat", "Ftheta_lat_noF7F8")
INDEX_NAMES = (
    *PRIMARY,
    "FAA_F8F7",
    "FAA_FC6FC5",
    *SECONDARY,
    "Fmtheta_rel",
    "FAA_rel",
    "Palpha_rel",
    "Ftheta_lat_rel",
)
EXPECTED_SIGN = {
    ("Fmtheta", "valence"): 1,
    ("FAA", "valence"): 1,
    ("Palpha", "arousal"): -1,
    ("FbetaA", "arousal"): 1,
}


def indices_from_ln(
    L: np.ndarray, ci: dict[str, int], bi: dict[str, int]
) -> dict[str, float]:
    """Indices from ``L`` (natural logarithm of the mean PSD in each band)."""

    def m(chs: list[str], band: str, rel: bool = False) -> float:
        if any(c not in ci for c in chs):  # montage without the channel (27-channel variant)
            return float("nan")
        v = [L[ci[c], bi[band]] - (L[ci[c], bi["total"]] if rel else 0.0) for c in chs]
        return float(np.mean(v))

    th, al, bl = "theta", "alpha", "beta_low"
    out = {
        "Fmtheta": m(["Fz", "FCz", "FC1", "FC2"], th),
        "FAA": m(["F4"], al) - m(["F3"], al),
        "Palpha": m(["P3", "Pz", "P4", "O1", "O2"], al),
        "FbetaA": m(["F3", "F4", "FC1", "FC2"], bl) - m(["F3", "F4", "FC1", "FC2"], al),
        "FAA_F8F7": m(["F8"], al) - m(["F7"], al),
        "FAA_FC6FC5": m(["FC6"], al) - m(["FC5"], al),
        "Ftheta_lat": m(["F3", "F4", "F7", "F8", "FC5", "FC6"], th),
        "Ftheta_lat_noF7F8": m(["F3", "F4", "FC5", "FC6"], th),
        "Fmtheta_rel": m(["Fz", "FCz", "FC1", "FC2"], th, True),
        "FAA_rel": m(["F4"], al, True) - m(["F3"], al, True),
        "Palpha_rel": m(["P3", "Pz", "P4", "O1", "O2"], al, True),
        "Ftheta_lat_rel": m(["F3", "F4", "F7", "F8", "FC5", "FC6"], th, True),
    }
    return out


def e_features(L: np.ndarray, ci: dict[str, int], bi: dict[str, int]) -> np.ndarray:
    """The 123 log powers of the decoder of the rating, in the order of :data:`E_COLUMNS`."""
    out = [L[ci[c], bi[b]] for c in CHANNELS33 for b in ("theta", "alpha", "beta_low")]
    out += [L[ci[c], bi["beta_high"]] for c in NONPERIPHERAL]
    return np.asarray(out, float)


FP3 = ["FP1", "FPz", "FP2"]
TEMPORAL6 = ["T7", "T8", "FT9", "FT10", "TP9", "TP10"]
KIN_FS = 100
FRAME_COLUMNS = ["segment_id", "w", "in_c", "still_frac", "win_still", "traj_valence", "traj_arousal"]


def span_controls(series: dict, moving: np.ndarray, oc: dict, s100: int, a_s: float, b_s: float, fs_native: float) -> dict:
    """Motor and ocular controls on the span [a_s, b_s) (seconds from the start of the segment)."""
    i, j = s100 + int(round(a_s * KIN_FS)), s100 + int(round(b_s * KIN_FS))
    sl = slice(i, j)
    x, y = series["x"][sl], series["y"][sl]
    k = int(round(fs_native / KIN_FS))
    mv = moving[i * k : j * k]
    return {"vx": float(np.nanmean(series["vx"][sl])), "vy": float(np.nanmean(series["vy"][sl])),
            "speed": float(np.nanmean(series["speed"][sl])), "acc": float(np.nanmean(series["acc"][sl])),
            "path": float(np.nansum(np.hypot(np.diff(x), np.diff(y)))),
            "moving_frac": float(mv.mean()) if mv.size else np.nan, "pos_valence": float(np.nanmean(x)),
            "pos_arousal": float(np.nanmean(y)), "heog": float(oc["heog"][sl].mean()), "veog": float(oc["veog"][sl].mean()),
            "blink_rate": float(((oc["peaks"] >= i) & (oc["peaks"] < j)).sum() / max(b_s - a_s, 1e-9))}


def run_trials(phase: str, run: str, rule: str, lab: pd.DataFrame, win: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Per-segment and per-window quantities of one run, from the band powers of the preprocessing."""
    z = np.load(paths.derived("preproc", "feat", f"{run}.npz"), allow_pickle=False)
    chs = [str(c) for c in z["channels"]]
    bands = [str(b) for b in z["bands"]]
    segs = json.loads(str(z["segments"]))
    seg_index = {s["segment_id"]: k for k, s in enumerate(segs)}
    bp = {"rule": z[f"bp_{rule}"].astype(np.float64), "noica": z["bp_noica"].astype(np.float64)}
    ci = {c: i for i, c in enumerate(chs)}
    bi = {b: i for i, b in enumerate(bands)}
    fs, x, y = cursor(raw100_dir(), phase, run)
    series, moving, _ = run_kinematics(x, y, fs)
    r100 = np.load(raw100_dir() / phase / f"{run}.npz", allow_pickle=False)
    meta = json.loads(str(r100["meta"]))
    oc = run_ocular(r100["eeg"].astype(np.float64), meta["eeg_channels"], 100.0)
    trials, wrows = [], []
    for row in lab.itertuples():
        k = seg_index[row.segment_id]
        s100 = int(round(row.start / (fs / KIN_FS)))
        w = win[win.segment_id == row.segment_id].sort_values("w")
        assert np.allclose(w.w.to_numpy(), z["win_starts"]), row.segment_id
        rec = {"segment_id": row.segment_id}
        for tag, mask in (("c", w.in_c.to_numpy()), ("still", (w.in_c & w.win_still).to_numpy())):
            rec[f"n_win_{tag}"] = int(mask.sum())
            if not mask.any():
                continue
            for ver in ("rule", "noica"):
                L = np.log(bp[ver][k][mask].mean(axis=0))  # (n_ch, n_bands)
                for name, v in indices_from_ln(L, ci, bi).items():
                    rec[f"{name}_{ver}_{tag}"] = v
            Lr = np.log(bp["rule"][k][mask].mean(axis=0))
            pre = "e_" if tag == "c" else "es_"
            for col, v in zip(E_COLUMNS, e_features(Lr, ci, bi), strict=True):
                rec[f"{pre}{col}"] = v
            Ln = np.log(bp["noica"][k][mask].mean(axis=0))
            rec[f"fp_delta_{tag}"] = float(np.mean([Ln[ci[c], bi["delta"]] for c in FP3]))
            rec[f"emg_{tag}"] = float(np.mean([Ln[ci[c], bi["emg"]] for c in TEMPORAL6]))
            ws = w.w.to_numpy()[mask]
            # controls: mean of the per-window values over the windows of the span
            per = [span_controls(series, moving, oc, s100, a, a + 2.0, fs) for a in ws]
            for key in per[0]:
                rec[f"{key}_{tag}"] = float(np.nanmean([p[key] for p in per]))
            for ax in ("valence", "arousal"):
                tv = w[f"traj_{ax}"].to_numpy()[mask]
                rec[f"traj_{ax}_{tag}"] = float(np.nanmean(tv)) if np.isfinite(tv).any() else np.nan
            if tag == "c":
                rec["still_frac_c"] = float(w.win_still.to_numpy()[mask].mean())
        trials.append(rec)
        Lw = np.log(bp["rule"][k])  # (n_win, n_ch, n_bands)
        Ln_w = np.log(bp["noica"][k])
        for j, wr in enumerate(w.itertuples()):
            ctl = span_controls(series, moving, oc, s100, wr.w, wr.w + 2.0, fs)
            vals = indices_from_ln(Lw[j], ci, bi)
            wrows.append({"segment_id": row.segment_id, "w": wr.w,
                          **{f"e_{c}": v for c, v in zip(E_COLUMNS, e_features(Lw[j], ci, bi), strict=True)},
                          **{n: vals[n] for n in INDEX_NAMES}, **ctl,
                          "fp_delta": float(np.mean([Ln_w[j, ci[c], bi["delta"]] for c in FP3])),
                          "emg": float(np.mean([Ln_w[j, ci[c], bi["emg"]] for c in TEMPORAL6]))})
    return trials, wrows


def all_windows(lab: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Label windows of every segment.

    The EEG analyses also use segments without a usable rating (e.g. the calibration of the participant with
    duplicated channels, which still has the category of its audio): they get windows on the regular grid with the
    span starting at 2 s and no information on stillness.
    """
    missing = lab[~lab.segment_id.isin(win.segment_id)]
    grid = np.arange(0.0, 18.0 + 1e-9, 0.5)
    extra = pd.DataFrame([{"segment_id": r.segment_id, "w": w, "in_c": bool(w >= 2.0), "still_frac": np.nan,
                           "win_still": False, "traj_valence": np.nan, "traj_arousal": np.nan}
                          for r in missing.itertuples() for w in grid])
    return pd.concat([win[FRAME_COLUMNS], extra], ignore_index=True)


def trials_c27(lab: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Indices from the 27-channel variant (FCz added, average over 28, ICA with 27 components, chosen rule).

    Indices that need FP1, FPz, FP2, F7 or F8 stay empty.
    """
    wmap = {sid: g.sort_values("w") for sid, g in win.groupby("segment_id")}
    grid = np.arange(0.0, 18.0 + 1e-9, 0.5)
    rows = []
    for run, g in lab.groupby("run_id"):
        z = np.load(paths.derived("preproc", "feat_c27", f"{run}.npz"), allow_pickle=False)
        chs = [str(c) for c in z["channels"]]
        bands = [str(b) for b in z["bands"]]
        ci, bi = {c: i for i, c in enumerate(chs)}, {b: i for i, b in enumerate(bands)}
        segs = {s["segment_id"]: k for k, s in enumerate(json.loads(str(z["segments"])))}
        bp = z["bp"].astype(np.float64)
        for sid in g.segment_id:
            k = segs[sid]
            if sid in wmap:
                w = wmap[sid]
                masks = {"c": w.in_c.to_numpy(), "still": (w.in_c & w.win_still).to_numpy()}
            else:
                masks = {"c": grid >= 2.0, "still": np.zeros(len(grid), bool)}
            rec = {"segment_id": sid}
            for tag, mk in masks.items():
                if not mk.any():
                    continue
                for name, v in indices_from_ln(np.log(bp[k][mk].mean(axis=0)), ci, bi).items():
                    rec[f"{name}_c27_{tag}"] = v
            rows.append(rec)
    return pd.DataFrame(rows)
