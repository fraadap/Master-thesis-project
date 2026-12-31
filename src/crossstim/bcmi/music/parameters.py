"""Musical parameters of every stimulus segment, measured on the recorded audio.

Each WAV is transcribed with the piano model of Kong et al. (:mod:`crossstim.bcmi.music.transcription`); the
transcribed notes are reduced to a monophonic line (rule ``ii``, the note of highest velocity within 20 ms, capped at
half of the shortest inter-onset interval the generator can produce in the state) and measured in the windows of the
segments: [0, 21) s for a calibration WAV, [0, 20) and [20, 40) s for a training WAV.

The transcription was validated per state on renders of the reconstructed generator before measuring the stimuli.
The tempo (and therefore the pauses) could not be validated in the two fastest states, low and neutral valence with
high arousal, where the model misses fast low notes; the pitch content could not be validated in the state low
valence with neutral arousal; the register was validated everywhere. A parameter that is not validated in a state
takes the category level (best available estimate) and no deviation within the category.

The final table has, for every parameter, a raw form (category level plus deviation), the deviation within phase
and category, and a validity flag that is never used as a predictor.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from crossstim.bcmi.music.features import pause_features, rms_db, window_features
from crossstim.bcmi.music.notes import dedup, segment_cap

LABELS = {"LVLA": 1, "NVLA": 2, "HVLA": 3, "LVNA": 4, "NVNA": 5, "HVNA": 6, "LVHA": 7, "NVHA": 8, "HVHA": 9}
CODE_SCALE = {0: "chromatic_atonal", 1: "pentatonic", 2: "major", 3: "harmonic_minor"}
DEDUP_RULE, DEDUP_W = "ii", 0.020
# half of the shortest inter-onset interval predicted for the state (over the tempo hypotheses)
DEDUP_CAP = {**{s: 0.052 for s in range(1, 7)}, 7: 0.02288, 8: 0.01976, 9: 0.03094}
# pause threshold: max(3 s, 1.25 x the longest inter-onset interval the chain can produce in the state)
PAUSE_THRESHOLD = {**{s: 5.512 for s in range(1, 7)}, 7: 3.0, 8: 3.0, 9: 3.0}
TEMPO_VALID = {s: s not in (7, 8) for s in range(1, 10)}
CONTENT_VALID = {s: s != 4 for s in range(1, 10)}
REGISTER_VALID = {s: True for s in range(1, 10)}
# note rate of the generator sampler in the states whose tempo is not validated (divided by the global factor)
SAMPLER_ONSET_RATE = {7: 6.313555555555555, 8: 8.121222222222222}
GLOBAL_TEMPO = 1.1914
PRIMARY_WINDOWS = {"calibration": [("all", 0.0, 21.0)], "training": [("seg1", 0.0, 20.0), ("seg2", 20.0, 40.0)]}
# predictions of the generator per state (first-order reading of training.mid through the formulas of the preset):
# median pitch (nominal register) and geometric mean of the inter-onset intervals under the truncating sliders
REGISTER_NOM = {1: 45.0, 2: 54.0, 3: 56.0, 4: 38.0, 5: 55.0, 6: 44.0, 7: 33.0, 8: 49.0, 9: 56.0}
IOI_LOGMEAN_CODE = {**{s: 0.5246806339336554 for s in range(1, 7)}, 7: 0.1232511458483827, 8: 0.09968932044739447,
                    9: 0.08919570776872143}  # state 9 without the 14/8 factor of repeat
FEATS = ["ioi_logmean_nopause", "onset_rate_nopause", "pause_total_s", "pitch_median", "pitch_range", "pc_entropy",
         "rms_db"]
VALID_OF = {"ioi_logmean_nopause": TEMPO_VALID, "onset_rate_nopause": TEMPO_VALID, "pause_total_s": TEMPO_VALID,
            "pitch_median": REGISTER_VALID, "pitch_range": REGISTER_VALID, "pc_entropy": CONTENT_VALID}


def clip_states(phase: str, stem: str) -> list[tuple[str, int, float, float]]:
    """Windows of a WAV with the state each one was generated for: ``(segment, state, t0, t1)``."""
    if phase == "calibration":
        st = LABELS[re.sub(r"\d+$", "", stem).upper()]
        return [(seg, st, t0, t1) for seg, t0, t1 in PRIMARY_WINDOWS[phase]]
    a, b = (int(x) for x in stem.split("_")[0].split("-"))
    return [(seg, st, t0, t1) for (seg, t0, t1), st in zip(PRIMARY_WINDOWS[phase], (a, b), strict=True)]


def monophonic(notes: pd.DataFrame, phase: str, stem: str) -> pd.DataFrame:
    """Transcribed notes reduced to one note per beat; in a training WAV the cap of state A holds before 20 s."""
    wins = clip_states(phase, stem)
    w = segment_cap([(t0, min(DEDUP_W, DEDUP_CAP[st])) for _, st, t0, _ in wins])
    return dedup(notes, DEDUP_RULE, w)


def clip_rms(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Frame RMS (2048 samples, hop 512) of the audio at 22 050 Hz mono, and the frame times."""
    import librosa

    y, sr = librosa.load(str(path), sr=22050, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    return rms.astype(np.float32), t.astype(np.float32)


def measure_clip(phase: str, stem: str, notes: pd.DataFrame, rms: np.ndarray, times: np.ndarray,
                 templates: dict) -> list[dict]:
    """Parameters of every window of a WAV from its de-duplicated notes and its frame RMS."""
    rows = []
    for seg, st, t0, t1 in clip_states(phase, stem):
        f = window_features(notes, t0, t1, templates)
        pz = pause_features(notes.onset_s.to_numpy(float), t0, t1, PAUSE_THRESHOLD[st])
        rows.append({"wav": f"{stem}.wav", "phase": phase, "segment": seg, "state": st, "t0": t0, "t1": t1,
                     "valence_level": (st - 1) % 3 + 1, "arousal_level": (st - 1) // 3 + 1, **f, **pz,
                     "rms_db": rms_db(rms, times, t0, t1)})
    return rows


def final_table(measured: pd.DataFrame) -> pd.DataFrame:
    """Raw form, deviation within phase and category, level and validity of every parameter.

    The level of a category is the mean of its validated values. Where a parameter is not validated, the level is
    the best declared estimate (tempo predicted by the generator, note rate of the generator sampler, no pauses, or
    the measured mean of the category)
    and the deviation is 0.
    """
    u = measured.reset_index(drop=True)
    pf = u[["wav", "phase", "segment", "state", "valence_level", "arousal_level"]].copy()
    if "audio_id" in u:
        pf["audio_id"] = u.audio_id
    pf["scale_type"] = [u.scale_type.iloc[i] if s == 4 else CODE_SCALE[_preset_mode(s)] for i, s in enumerate(u.state)]
    pf["register_nom"] = u.state.map(REGISTER_NOM).astype(float)
    pf["arousal_high"] = (u.state >= 7).astype(int)
    cat = (u.phase + "|" + u.state.astype(str)).to_numpy()
    for f in FEATS:
        valid = np.ones(len(u), bool) if f == "rms_db" else np.array([VALID_OF[f][int(s)] for s in u.state])
        x = u[f].to_numpy(float)
        valid &= np.isfinite(x)
        level = np.full(len(u), np.nan)
        for c in np.unique(cat):
            m = cat == c
            st = int(c.split("|")[1])
            if (valid & m).any():
                level[m] = x[valid & m].mean()
            elif f == "ioi_logmean_nopause":
                level[m] = IOI_LOGMEAN_CODE[st] * GLOBAL_TEMPO
            elif f == "onset_rate_nopause":
                level[m] = SAMPLER_ONSET_RATE[st] / GLOBAL_TEMPO
            elif f == "pause_total_s":
                level[m] = 0.0  # the chain produces no pauses
            else:
                level[m] = np.nanmean(x[m])
        dev = np.where(valid, x - level, 0.0)
        pf[f"{f}_level"], pf[f"{f}_within"], pf[f"{f}_raw"], pf[f"{f}_valid"] = level, dev, level + dev, valid
    return pf


def _preset_mode(state: int) -> int:
    """Scale index of the preset of a state (``configs/bcmi/generator.yaml``)."""
    return {1: 0, 2: 3, 3: 1, 4: 4, 5: 1, 6: 2, 7: 0, 8: 1, 9: 2}[int(state)]
