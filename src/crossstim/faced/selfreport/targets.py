"""Targets built from the self-report ratings, one label per subject and clip (never from the EEG).

Tasks (classification; -1 marks an excluded trial):

- ``sr_val_bin``, ``sr_aro_bin``: rating of valence or arousal split at its median within each subject over
  the 28 clips (14 clips per class);
- ``sr_val_bintr``: as ``sr_val_bin``, but z-score and median computed only on the training clips of the fold;
- ``sr_argmax8``: the discrete emotion rated highest among eight (FACED categories without neutral).

Control models are trained with the individual deviations permuted within each clip: the two-way residuals of
the ratings of the training subjects are permuted across subjects within every clip, the ratings are rebuilt
(clip mean + subject mean + permuted residual) and the labels recomputed. The clip means are kept and the
individual information is destroyed.
"""
from __future__ import annotations

import numpy as np

from .. import meta as FM

ARGMAX8_CLASSES = [c for c in range(len(FM.CATEGORIES)) if c != FM.NEUTRAL_CLASS]
SR_TASKS = {
    "sr_val_bin": {"item": "valence", "kind": "bin", "n_classes": 2},
    "sr_aro_bin": {"item": "arousal", "kind": "bin", "n_classes": 2},
    "sr_val_bintr": {"item": "valence", "kind": "bin_trainclips", "n_classes": 2},
    "sr_argmax8": {"item": "valence", "kind": "argmax8", "n_classes": 8},
}


def is_sr(task: str) -> bool:
    return task in SR_TASKS


def matrix(ratings, col: str, n_slots: int) -> np.ndarray:
    """(n_slots, 28) from the long table; NaN where missing."""
    M = np.full((n_slots, FM.N_CLIPS), np.nan)
    s = ratings["subject"].to_numpy(int)
    c = ratings["clip"].to_numpy(int)
    M[s, c] = ratings[col].to_numpy(float)
    return M


def _median_split(Zrow: np.ndarray, clips, rng) -> np.ndarray:
    v = Zrow[clips]
    out = np.full(len(Zrow), -1)
    if np.isnan(v).any() or np.nanstd(v) == 0:
        return out
    order = np.argsort(v + rng.uniform(0, 1e-6, len(v)), kind="stable")
    b = np.zeros(len(v), dtype=int)
    b[order[len(v) // 2:]] = 1
    out[np.asarray(clips)] = b
    return out


def permute_train_residuals(Z: np.ndarray, split, perm: int) -> np.ndarray:
    """Ratings of the training subjects rebuilt with the two-way residuals permuted within every clip. The
    other subjects are unchanged; the row and column means over the training clips are preserved."""
    rng = np.random.default_rng(515_151 + 1000 * perm + split.fold)
    tr = [s for s in split.train_subjects if not np.isnan(Z[s, split.train_clips]).any()]
    clips = list(split.train_clips)
    B = Z[np.ix_(tr, clips)]
    E = B - B.mean(1, keepdims=True) - B.mean(0, keepdims=True) + B.mean()
    Ep = np.empty_like(E)
    for j in range(E.shape[1]):
        Ep[:, j] = E[rng.permutation(E.shape[0]), j]
    Ep -= Ep.mean(1, keepdims=True)      # re-centered by row: subject and clip means unchanged
    Zp = Z.copy()
    Zp[np.ix_(tr, clips)] = B - E + Ep
    return Zp


def label_matrix(task: str, ratings, n_slots: int, split=None, perm: int | None = None) -> np.ndarray:
    """(n_slots, 28) integer labels, -1 = excluded. ``split`` is needed by the fold-dependent targets and by
    the permuted controls."""
    spec = SR_TASKS[task]
    kind, item = spec["kind"], spec["item"]
    rng = np.random.default_rng(97_531 + (perm or 0))
    if kind == "argmax8":
        assert perm is None, "sr_argmax8: no within-clip permutation is defined"
        am = matrix(ratings, "argmax8", n_slots)
        lut = {c: k for k, c in enumerate(ARGMAX8_CLASSES)}
        return np.vectorize(lambda v: lut.get(int(v), -1) if not np.isnan(v) else -1)(am).astype(int)
    if perm is None and kind == "bin":
        M = matrix(ratings, f"{item}_bin", n_slots)
        return np.where(np.isnan(M), -1, M).astype(int)
    Z = matrix(ratings, f"{item}_z", n_slots)
    if kind == "bin_trainclips":
        raw = matrix(ratings, item, n_slots)
        clips = list(split.train_clips)
        mu, sd = np.nanmean(raw[:, clips], 1, keepdims=True), np.nanstd(raw[:, clips], 1, keepdims=True)
        Z = np.where(sd > 0, (raw - mu) / np.where(sd > 0, sd, 1), np.nan)
    if perm is not None:
        assert split is not None
        Z = permute_train_residuals(Z, split, perm)
    if kind == "bin_trainclips":
        # z-score and median from the training clips of the fold, applied to all the clips of the subject
        out = np.full(Z.shape, -1)
        clips = list(split.train_clips)
        for s in range(n_slots):
            v = Z[s]
            if np.isnan(v[clips]).all():
                continue
            med = np.nanmedian(v[clips])
            out[s] = np.where(np.isnan(v) | (v == med), -1, (v > med).astype(int))
        return out
    # permuted binary target: true labels for validation and test, labels recomputed on the rebuilt ratings
    # (median over the training clips) for the training subjects
    out = label_matrix(task, ratings, n_slots)
    for s in split.train_subjects:
        if not np.isnan(Z[s, split.train_clips]).any():
            out[s] = _median_split(Z[s], list(split.train_clips), rng)
    return out
