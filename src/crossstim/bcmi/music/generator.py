"""Formulas of the stimulus generator, read statically from its Max patch.

The generator that produced the stimuli of the corpus is distributed as a Max patch (``ds002723/code``). Its
parameters are not stored with the stimuli, so they were reconstructed from the patch: each function names the
object of the patch it reproduces (``alg`` is the subpatch ``p algocomp_timbre``). The numerical constants of the
patch (scales, presets, slider sizes) are in ``configs/bcmi/generator.yaml``.
"""

from __future__ import annotations

import numpy as np

PIANO_LOW, PIANO_HIGH = 21, 108  # MIDI range of an 88-key piano (notes outside are assumed silent)


def slider_out(x: float, size: int, minimum: int, clip: bool) -> int:
    """Output of an integer ``slider`` (mult 1) for a number received in its inlet.

    ``clip=False``: Max 8 reference (numbers received in the inlet are not limited, then the offset is added), i.e.
    ``x + min``. ``clip=True``: input truncated to ``0..size-1``, then ``+ min``.
    """
    v = int(x)
    if clip:
        v = min(max(v, 0), size - 1)
    return v + minimum


def cascade(x: float, size: int, minimum: int, clip: bool, n: int = 2) -> int:
    """``n`` sliders in cascade (main patch -> ``alg``), as for tempo and staccato/legato."""
    for _ in range(n):
        x = slider_out(x, size, minimum, clip)
    return int(x)


def notes_table(row: list[int], previous: list[int] | None = None) -> list[int]:
    """Table pitch class -> played class (``coll notes``).

    The row of ``coll scales`` is written over the previous table, so missing positions (e.g. position 11 of the
    pentatonic scale) remain.
    """
    table = list(previous) if previous is not None else list(range(12))
    for i, v in enumerate(row):
        table[i] = int(v)
    return table


def rescale_pitch(p: np.ndarray, pmin: int, pmax: int) -> np.ndarray:
    """``scale 0 127 min max`` with integer arguments (alg/obj-224): truncated output, unbounded input."""
    return np.trunc(np.asarray(p, float) * (pmax - pmin) / 127.0 + pmin).astype(int)


def map_pitch(p: np.ndarray, pmin: int, pmax: int, table: list[int], key: int, atonal_add: np.ndarray | int = 0) -> np.ndarray:
    """Played pitch: ``12 * (floor(p'/12) - 1) + table[p' mod 12] + key`` (plus a random semitone in mode 0).

    Order of the patch: rescaling (obj-224), octave (``/ 12``, ``- 1``, ``* 12``) and class (``% 12`` -> ``coll
    notes``), ``+ key`` (obj-64), ``+ octave`` (obj-67), ``switch``.
    """
    q = rescale_pitch(p, pmin, pmax)
    octave = q // 12 - 1
    pc = np.asarray([table[int(c)] for c in q % 12], int)
    return octave * 12 + pc + int(key) + np.asarray(atonal_add, int)


def velocity(
    u: np.ndarray, markov_vel: np.ndarray | int, hardness: float
) -> np.ndarray:
    """Velocity before ``noteout``.

    ``random`` (u in ``0..timbre-1``) plus the Markov velocity, ``/ 2`` (integer), ``* hardness``, integer, then
    ``scale 0 127 1 127`` (truncated, not bounded).
    """
    a = (np.asarray(u, int) + np.asarray(markov_vel, int)) // 2
    c = np.trunc(a * float(hardness)).astype(int)
    return np.trunc(c * 126.0 / 127.0 + 1.0).astype(int)


def velocity_out(v: np.ndarray, mode: str) -> np.ndarray:
    """Treatment of a velocity above 127 at the MIDI output: ``clip`` (at 127) or ``wrap`` (7 bits)."""
    v = np.asarray(v, int)
    if mode == "clip":
        return np.minimum(v, 127)
    if mode == "wrap":
        return v & 127
    raise ValueError(mode)
