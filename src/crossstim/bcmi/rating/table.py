"""Per-segment table of the index tests and of the rating decoder.

Indices and controls are standardized within participant and session (or within participant across sessions); the
standardizations never use the labels. The table also carries the encodings of the injected signals used by the
batteries of known strength.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AXES = ("valence", "arousal")
AX = {"valence": "v", "arousal": "a"}
INDICES = ("Fmtheta", "FAA", "Palpha", "FbetaA", "Ftheta_lat", "Ftheta_lat_noF7F8")
COMPOSITES = {"valence_eeg": (("Fmtheta", 1), ("FAA", 1)), "arousal_eeg": (("FbetaA", 1), ("Palpha", -1))}
CONTROLS = {"k_vx": "vx", "k_vy": "vy", "k_speed": "speed", "k_acc": "acc", "k_path": "path", "k_mov": "moving_frac",
            "o_heog": "heog", "o_veog": "veog", "o_blink": "blink_rate", "o_fpd": "fp_delta", "m_emg": "emg"}
EXPECTED = {("Fmtheta", "valence"): 1, ("FAA", "valence"): 1, ("Palpha", "arousal"): -1, ("FbetaA", "arousal"): 1,
            ("valence_eeg", "valence"): 1, ("arousal_eeg", "arousal"): 1}


def zgroup(v: pd.Series | np.ndarray, groups: np.ndarray) -> np.ndarray:
    """z-score within group (NaN excluded from the computation; constant groups -> 0)."""
    s = pd.Series(np.asarray(v, float))
    g = s.groupby(groups)
    m, sd = g.transform("mean"), g.transform("std")
    z = ((s - m) / sd).to_numpy().copy()
    z[np.isfinite(s.to_numpy()) & ~np.isfinite(z)] = 0.0
    return z


def centre_group(v: pd.Series | np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Values centered within group."""
    s = pd.Series(np.asarray(v, float))
    return (s - s.groupby(groups).transform("mean")).to_numpy()


def build(
    lab: pd.DataFrame, tr: pd.DataFrame, rule_tag: str = "rule", zmode: str = "session"
) -> pd.DataFrame:
    """Per-segment table. ``zmode``: ``session`` (participant x session, primary) or ``subject`` (across sessions)."""
    d = lab.merge(tr, on="segment_id", how="left")
    out = pd.DataFrame(
        {
            "segment_id": d.segment_id,
            "subject": d.subject,
            "run_id": d.run_id,
            "dataset": d.dataset,
            "segment": d.segment,
        }
    )
    out["sess"] = d.subject + "|" + d.session
    out["phase"] = np.where(
        d.dataset == "calibration", "cal", np.where(d.segment == "s1", "tr_s1", "tr_s2")
    )
    out["audio"] = d.audio_id.astype(object).where(
        d.audio_id.notna(), "unk_" + d.segment_id
    )
    out["audio_known"] = d.audio_known.to_numpy()
    for c in ("flagged", "in_encoding_heldout", "ft_usable"):
        out[c] = d[c].astype(int).to_numpy()
    zg = out.sess.to_numpy() if zmode == "session" else out.subject.to_numpy()
    sess = out.sess.to_numpy()
    for ax in AXES:
        k = AX[ax]
        out[f"cat_{k}"] = d[f"cat_{ax}"].to_numpy(float)
        out[f"y_{k}"] = centre_group(d[f"y_{ax}"], sess)
        out[f"yraw_{k}"] = d[f"y_{ax}"].to_numpy(float)
        out[f"cell_{k}"] = d[f"cell_{ax}"].to_numpy(float)
        out[f"quad_{k}"] = d[f"quad_{ax}"].to_numpy(float)
    agr = d.agreement.astype(object).where(d.agreement.notna(), None)
    out["divergent"] = (agr == "divergent").astype(int).to_numpy()
    out["agreement"] = agr.to_numpy()
    for tag, suf in (("c", ""), ("still", "_still")):
        for name in INDICES:
            out[f"{name}{suf}"] = zgroup(d[f"{name}_{rule_tag}_{tag}"], zg)
            out[f"{name}_noica{suf}"] = zgroup(d[f"{name}_noica_{tag}"], zg)
        for rel in ("Fmtheta_rel", "FAA_rel", "Palpha_rel", "Ftheta_lat_rel"):
            out[f"{rel}{suf}"] = zgroup(d[f"{rel}_{rule_tag}_{tag}"], zg)
        for comp, parts in COMPOSITES.items():
            out[f"{comp}{suf}"] = np.mean(
                [sg * out[f"{p}{suf}"] for p, sg in parts], axis=0
            )
            out[f"{comp}_noica{suf}"] = np.mean(
                [sg * out[f"{p}_noica{suf}"] for p, sg in parts], axis=0
            )
        for col, src in CONTROLS.items():
            out[f"{col}{suf}"] = zgroup(d[f"{src}_{tag}"], sess)
        for ax in AXES:
            k = AX[ax]
            vk = "vx" if ax == "valence" else "vy"
            out[f"enc_lag_{k}{suf}"] = d[f"traj_{ax}_{tag}"].to_numpy(float)
            parts = [
                zgroup(d[f"pos_{ax}_{tag}"], sess),
                zgroup(d[f"{vk}_{tag}"], sess),
                zgroup(d[f"acc_{tag}"], sess),
            ]
            out[f"enc_neg_{k}{suf}"] = zgroup(np.sum(parts, axis=0), sess)
            (
                out[f"enc_negpos_{k}{suf}"],
                out[f"enc_negvel_{k}{suf}"],
                out[f"enc_negacc_{k}{suf}"],
            ) = parts
        out[f"n_win{suf}"] = d[f"n_win_{tag}"].to_numpy(float)
    for ax in AXES:
        k = AX[ax]
        zy = zgroup(d[f"y_{ax}"], sess)
        out[f"enc_level_{k}"] = d[f"y_{ax}"].to_numpy(float)
        out[f"enc_stillonly_{k}"] = zy * d["still_frac_c"].to_numpy(float)
        out[f"enc_stillonly_{k}_still"] = zy
        out[f"enc_cat_{k}"] = d[f"cat_{ax}"].to_numpy(float)
    out["has_still"] = (out.n_win_still > 0).astype(int)
    return out
