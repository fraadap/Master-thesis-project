"""Physiological measures as an independent validation of the labels.

Per segment, on the span of the label windows (real time equals music time):

- skin conductance (arbitrary units, z-score within run at 50 Hz): slope of the tonic level (low-pass 1 Hz) and mean
  amplitude of the phasic responses (NeuroKit2 ``eda_phasic`` with the high-pass method and ``eda_peaks``; 0 when there
  is no response), and their number;
- heart rate: mean over the plausible RR intervals (0.33-1.5 s) of the ECG (NeuroKit2). For the runs with fewer than
  90% plausible intervals a second detector (``hamilton2002``) is tried; runs still below 90% lose the heart rate.

The measures are standardized within participant and session and tested with the mixed models of the index tests,
always with the kinematics of the cursor as covariates, against the category of the piece, the continuous rating and
its classes (low, neutral, high), both axes together; Holm correction per set of predictors over the three measures
and two axes, two-sided tests.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from crossstim.bcmi.data.bids import read_edf_physical
from crossstim.bcmi.rating.table import zgroup
from crossstim.bcmi.rstats import holm, rscript

RR_OK = (0.33, 1.5)
MOTOR = ["k_vx", "k_vy", "k_speed", "k_acc", "k_path", "k_mov"]
MEASURES = ("scl_slope", "scr_amp", "hr")


def ecg_peaks(ecg1000: np.ndarray, method: str) -> tuple[np.ndarray, float, bool]:
    """R peaks (s) of the ECG resampled to 250 Hz, duration and whether the signal was inverted."""
    import neurokit2 as nk
    from scipy.signal import resample_poly

    fe = 250
    ecg = resample_poly(ecg1000, 1, 4)
    inv, inverted = nk.ecg_invert(ecg, sampling_rate=fe, show=False)
    clean = nk.ecg_clean(inv, sampling_rate=fe)
    _, info = nk.ecg_peaks(clean, sampling_rate=fe, method=method)
    return np.asarray(info["ECG_R_Peaks"], int) / fe, float(len(ecg) / fe), bool(inverted)


def ecg_check(edf: str, method: str) -> dict:
    """Share of plausible RR intervals of a run with a given detector."""
    data, _, _ = read_edf_physical(Path(edf), ["ECG"])
    rpk, _, _ = ecg_peaks(data[0], method)
    rr = np.diff(rpk)
    ok = (rr >= RR_OK[0]) & (rr <= RR_OK[1])
    return {"method": method, "rr_plausible_frac": float(ok.mean()), "hr_median": float(60 / np.median(rr)),
            "n_beats": int(rpk.size)}


def run_physio(edf: str, segs: list[tuple[str, int, float, float]], method: str) -> list[dict]:
    """Measures of the segments of one run: ``segs`` = (segment_id, native start, span start s, span end s)."""
    import neurokit2 as nk
    from scipy.signal import butter, resample_poly, sosfiltfilt

    data, chs, fs = read_edf_physical(Path(edf), ["GSR", "ECG"])
    gsr = resample_poly(data[chs.index("GSR")], 1, 20)
    g50 = (gsr - gsr.mean()) / gsr.std()
    tonic = sosfiltfilt(butter(4, 1.0, btype="low", fs=50, output="sos"), g50)
    ph_sig = nk.eda_phasic(g50, sampling_rate=50, method="highpass")["EDA_Phasic"].to_numpy()
    _, pk = nk.eda_peaks(ph_sig, sampling_rate=50)
    p_idx = np.asarray(pk["SCR_Peaks"], int)
    p_amp = np.asarray(pk["SCR_Amplitude"], float)
    rpk, _, _ = ecg_peaks(data[chs.index("ECG")], method)
    rr = np.diff(rpk)
    ok = (rr >= RR_OK[0]) & (rr <= RR_OK[1])
    rows = []
    for seg_id, start, a_s, b_s in segs:
        t0 = start / fs
        ta, tb = t0 + a_s, t0 + b_s
        i, j = int(round(ta * 50)), int(round(tb * 50))
        tt = np.arange(i, j) / 50.0
        slope = float(np.polyfit(tt - tt.mean(), tonic[i:j], 1)[0]) if j - i > 10 else np.nan
        inp = (p_idx >= i) & (p_idx < j)
        amp = float(np.nanmean(p_amp[inp])) if inp.any() else 0.0
        m = (rpk[:-1] >= ta) & (rpk[1:] <= tb) & ok
        hr = float(60.0 / rr[m].mean()) if m.sum() >= 3 else np.nan
        rows.append({"segment_id": seg_id, "scl_slope": slope, "scr_amp": amp, "scr_n": int(inp.sum()), "hr": hr,
                     "rr_n": int(m.sum())})
    return rows


def physio_tests(D: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Mixed models of the physiological measures (``P`` indexed by segment) against the labels."""
    P = P.set_index("segment_id").reindex(D.segment_id)
    D = D.copy()
    for m in MEASURES:
        D[m] = zgroup(P[m].to_numpy(float), D.sess.to_numpy())
    sets = {"audio_cat": ["cat_v", "cat_a"], "ybeh": ["y_v", "y_a"], "ybeh_class": ["cell_v", "cell_a"]}
    models = [{"name": f"{m}__{sname}", "resp": m, "terms": [*pred, "phase", *MOTOR], "coefs": pred}
              for m in MEASURES for sname, pred in sets.items()]
    cols = {"subject", "audio", "phase", "sess", *MOTOR, *MEASURES, *[c for v in sets.values() for c in v]}
    with tempfile.TemporaryDirectory() as tmp:
        data, sp, out = Path(tmp) / "d.csv", Path(tmp) / "s.json", Path(tmp) / "o.json"
        D[sorted(cols)].to_csv(data, index=False, lineterminator="\n")
        sp.write_text(json.dumps({"models": models}), encoding="utf-8")
        r = rscript(["index_models.R", str(data), str(sp), str(out)])
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-3000:])
        res = json.loads(out.read_text(encoding="utf-8"))
    rows = []
    for mdl in models:
        fr = res[mdl["name"]]
        for c in mdl["coefs"]:
            rows.append({"measure": mdl["resp"], "predictors": mdl["name"].split("__")[1], "coef": c, "n": fr["n"],
                         **fr["coefs"][c]})
    T = pd.DataFrame(rows)
    T["p_holm"] = np.nan
    for _s, g in T.groupby("predictors"):
        T.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    return T
