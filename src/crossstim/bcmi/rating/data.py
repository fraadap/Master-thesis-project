"""Data of the rating decoder: EEG matrices (123 log powers), music design, controls, targets, cross-validation groups."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crossstim.bcmi.rating.table import CONTROLS, zgroup
from crossstim.bcmi.trials import E_COLUMNS

SCALES_NONREF = ["chromatic_atonal", "harmonic_minor", "pentatonic", "unquantized"]
E2_TOTAL = ["onset_rate_nopause", "pause_total_s", "pitch_median", "pitch_range", "pc_entropy"]
MUSIC_COLUMNS = ["phase_training", *[f"scale_{s}" for s in SCALES_NONREF], *E2_TOTAL, "rms_db"]
PATTERN = {  # injection pattern of the battery: signs of the indices of the literature
    "valence": {**{f"{c}_theta": 1.0 for c in ("Fz", "FCz", "FC1", "FC2")}, "F4_alpha": 1.0, "F3_alpha": -1.0},
    "arousal": {**{f"{c}_beta_low": 1.0 for c in ("F3", "F4", "FC1", "FC2")},
                **{f"{c}_alpha": -1.0 for c in ("F3", "F4", "FC1", "FC2")},
                **{f"{c}_alpha": -1.0 for c in ("P3", "Pz", "P4", "O1", "O2")}},
}


def parameter_keys(lab: pd.DataFrame) -> list[str]:
    """Key ``<wav>|<unit>`` of the music parameters of every segment (calibration: ``all``; training: ``seg1``/``seg2``)."""
    keys = []
    for ds, ses, seg, wav, pair in zip(lab.dataset, lab.session, lab.segment, lab.wav, lab.pair, strict=True):
        keys.append(f"{wav}|all" if ds == "calibration" else f"{pair}_{ses.split('-')[1]}.wav|seg{seg[1]}")
    return keys


def music_design(lab: pd.DataFrame, p_final: pd.DataFrame) -> pd.DataFrame:
    """Music design of every segment from the parameter table; NaN where the piece is unknown."""
    pf = p_final.set_index(p_final.wav + "|" + p_final.segment)
    P = pf.reindex(parameter_keys(lab))
    X = pd.DataFrame({"phase_training": (lab.dataset == "training").astype(float).to_numpy()})
    for s in SCALES_NONREF:
        X[f"scale_{s}"] = (P.scale_type.to_numpy() == s).astype(float)
    for f in E2_TOTAL:
        X[f] = P[f"{f}_raw"].to_numpy(float)
    X["rms_db"] = P["rms_db_within"].to_numpy(float)
    bad = ~lab.audio_known.to_numpy() | P.state.isna().to_numpy()
    X.loc[bad, :] = np.nan
    return X


def assemble(lab: pd.DataFrame, tr: pd.DataFrame, D: pd.DataFrame, p_final: pd.DataFrame) -> dict:
    """Matrices aligned with the rows of ``lab`` (same order as ``D``)."""
    assert (D.segment_id.to_numpy() == lab.segment_id.to_numpy()).all()
    t = lab[["segment_id"]].merge(tr, on="segment_id", how="left")
    sess = D.sess.to_numpy()
    Xe = np.column_stack([zgroup(t[f"e_{c}"], sess) for c in E_COLUMNS])
    Xs = np.column_stack([zgroup(t[f"es_{c}"], sess) if f"es_{c}" in t else np.full(len(t), np.nan) for c in E_COLUMNS])
    M = music_design(lab, p_final).to_numpy(float)
    C = D[list(CONTROLS)].to_numpy(float)
    Cs = D[[f"{c}_still" for c in CONTROLS]].to_numpy(float)
    group = lab.group_audio.astype(object).where(lab.group_audio.notna(), "unk_" + lab.segment_id).to_numpy()
    out = {"segment_id": lab.segment_id.to_numpy(), "subject": lab.subject.to_numpy(), "sess": sess,
           "run": lab.run_id.to_numpy(), "trial": lab.trial_key.astype(object).fillna("t_" + lab.segment_id).to_numpy(),
           "group": group, "audio": D.audio.to_numpy(),
           "strata": np.nan_to_num(lab.cat_state.to_numpy(float), nan=0).astype(int),
           "flagged": lab.flagged.to_numpy(bool), "encoding_heldout": lab.in_encoding_heldout.to_numpy(bool),
           "phase": D.phase.to_numpy(), "X": Xe, "X_still": Xs, "music": M, "ctrl": C, "ctrl_still": Cs,
           "has_still": D.has_still.to_numpy(bool)}
    for ax, k in (("valence", "v"), ("arousal", "a")):
        y = lab[f"y_{ax}"].to_numpy(float)
        out[f"y_{k}"] = y
        out[f"quad_{k}"] = lab[f"quad_{ax}"].to_numpy(float)
        out[f"cat_{k}"] = lab[f"cat_{ax}"].to_numpy(float)
        # consensus: mean rating of the other participants on the same piece
        df = pd.DataFrame({"a": lab.audio_id.to_numpy(), "s": lab.subject.to_numpy(), "y": y})
        ok = df.a.notna() & np.isfinite(df.y)
        tot = df[ok].groupby("a").y.agg(["sum", "count"])
        own = df[ok].groupby(["a", "s"]).y.agg(["sum", "count"])
        cons = np.full(len(df), np.nan)
        for i in np.flatnonzero(ok.to_numpy()):
            a_, s_ = df.a.iat[i], df.s.iat[i]
            n_o = tot.loc[a_, "count"] - own.loc[(a_, s_), "count"]
            if n_o > 0:
                cons[i] = (tot.loc[a_, "sum"] - own.loc[(a_, s_), "sum"]) / n_o
        out[f"cons_{k}"] = cons
        for enc in ("enc_level", "enc_lag", "enc_stillonly", "enc_cat", "enc_neg"):
            out[f"{enc}_{k}"] = D[f"{enc}_{k}"].to_numpy(float)
        w = np.array([PATTERN[ax].get(c, 0.0) for c in E_COLUMNS])
        out[f"w_{k}"] = w / np.linalg.norm(w)
    return out
