"""Static facts about FACED and where each one comes from.

- Clip-to-category map: ``preprocessing/preprocessing_faced.py`` of the official CBraMod
  repository and ``_EMOTION_DICT`` in TorchEEG (``torcheeg/datasets/emotion_recognition/faced.py``):
  0 anger, 1 disgust, 2 fear, 3 sadness, 4 neutral, 5 amusement, 6 inspiration, 7 joy, 8 tenderness.
- Valence of the clips: 1-12 negative, 13-16 neutral, 17-28 positive (``_VALENCE_DICT`` in TorchEEG).
- Order of the first 30 (EEG) channels: ``FACEDDataset.channels`` in TorchEEG. Channels 31 and 32 are
  the two mastoids. The released ``.pkl`` arrays carry no channel names, and the order of the two
  mastoids is not documented; they are called A1, A2 here.
- Amplitude scale used by CBraMod: ``datasets/faced_dataset.py`` returns ``data / 100``.
- Resampling used by CBraMod: ``scipy.signal.resample(array, 6000, axis=2)`` on the whole 30 s
  segment, then three non-overlapping windows of 10 s.
- Subject split used by CBraMod and REVE: sorted files, ``[:80]`` train, ``[80:100]`` validation,
  ``[100:]`` test.
"""
from __future__ import annotations

N_SUBJECTS = 123
N_CLIPS = 28
FS_PROCESSED = 250
FS_TARGET = 200
N_SAMPLES_PROCESSED = 7500  # 30 s at 250 Hz
N_SAMPLES_TARGET = 6000     # 30 s at 200 Hz

CHANNELS = [
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "FC1",
    "FC2", "FC5", "FC6", "CZ", "C3", "C4", "T7", "T8",
    "CP1", "CP2", "CP5", "CP6", "PZ", "P3", "P4", "P7",
    "P8", "PO3", "PO4", "OZ", "O1", "O2",
    "A1", "A2",
]
EEG_CHANNELS = CHANNELS[:30]

# Old 10-20 names mapped to the 10-10 names used throughout the code.
CHANNEL_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

CATEGORIES = ["anger", "disgust", "fear", "sadness", "neutral",
              "amusement", "inspiration", "joy", "tenderness"]
CLIP_LABELS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8]
NEUTRAL_CLASS = 4
# Valence of each clip: -1 negative, 0 neutral, +1 positive.
CLIP_VALENCE = [-1] * 12 + [0] * 4 + [1] * 12


def clip_index_in_category(labels=CLIP_LABELS) -> list[int]:
    """Position of each clip within its category (0, 1, 2 and, for neutral, 3)."""
    out, seen = [], {}
    for lab in labels:
        out.append(seen.get(lab, 0))
        seen[lab] = seen.get(lab, 0) + 1
    return out


# Left/right symmetric pairs, used for DASM/RASM and for the hemispheric layout of TSception.
SYMMETRIC_PAIRS = [
    ("FP1", "FP2"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"), ("FC1", "FC2"),
    ("T7", "T8"), ("C3", "C4"), ("CP5", "CP6"), ("CP1", "CP2"), ("P7", "P8"),
    ("P3", "P4"), ("PO3", "PO4"), ("O1", "O2"), ("A1", "A2"),
]
EEG_SYMMETRIC_PAIRS = [p for p in SYMMETRIC_PAIRS if p[0] != "A1"]

# Border channels, the most exposed to muscle and ocular activity (Goncharova et al. 2003).
BORDER_CHANNELS = ["FP1", "FP2", "F7", "F8", "FC5", "FC6", "T7", "T8"]
# Pool for the matched random-channel control: symmetric pairs that are not on the border. The
# mastoids and P7/P8 are left out because they are lateral; four pairs are drawn, so the control
# removes eight channels with the same left-right structure as the border set.
CONTROL_PAIR_POOL = [("F3", "F4"), ("FC1", "FC2"), ("C3", "C4"), ("CP1", "CP2"),
                     ("CP5", "CP6"), ("P3", "P4"), ("PO3", "PO4"), ("O1", "O2")]


def canonical_channel(name: str) -> str:
    n = name.strip().upper()
    return CHANNEL_ALIASES.get(n, n)
