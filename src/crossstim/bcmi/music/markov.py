"""Markov chains of the generator.

Static reading of ``p markovAnalysis`` / ``p markovSynthesis`` in the patch, with the following assumptions:

- four independent first-order chains (pitch, velocity, duration, interval); the successors of a state are a list
  with multiplicity (``coll merge``) and the choice is uniform over the list;
- durations and intervals are integers in ms read at 8x speed (``floor``);
- in the middle of a session the lists also contain the boundary pair last -> first value, because the parsing is
  repeated at every ``go`` without clearing the lists: the chain is "circular";
- a state without successors leaves state and output unchanged (``coll`` emits nothing).
"""

from __future__ import annotations

import numpy as np

CHAINS = ("pitch", "velocity", "duration", "delta")  # draw order per note


def quantize_ms8(values_s: np.ndarray) -> np.ndarray:
    """Values in seconds -> integers in ms read at 8x speed (truncation of the integer number box)."""
    return np.floor(np.asarray(values_s, float) * 1000.0 / 8.0 + 1e-9).astype(int)


def successor_lists(seq: list[int], circular: bool = True) -> dict[int, np.ndarray]:
    """Lists of successors (with multiplicity) of a sequence; with ``circular`` also last -> first.

    The spurious pair (0, first value) of ``p pair`` is omitted: its weight vanishes and the state 0 is not reachable
    (no value 0 in the sequences of ``training.mid``).
    """
    succ: dict[int, list[int]] = {}
    for a, b in zip(seq[:-1], seq[1:], strict=True):
        succ.setdefault(int(a), []).append(int(b))
    if circular and len(seq) > 0:
        succ.setdefault(int(seq[-1]), []).append(int(seq[0]))
    return {k: np.asarray(v, int) for k, v in succ.items()}


def step(succ: dict[int, np.ndarray], state: int, rng: np.random.Generator) -> tuple[int, int | None]:
    """One step: ``(new state, output)``; a state without successors gives ``(state, None)``."""
    nxt = succ.get(int(state))
    if nxt is None or len(nxt) == 0:
        return int(state), None
    v = int(nxt[int(rng.integers(len(nxt)))])
    return v, v
