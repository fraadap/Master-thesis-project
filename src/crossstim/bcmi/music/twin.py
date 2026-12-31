"""Digital twin of the stimulus generator.

A complete Python generator built from the static reading of the Max patch, which reproduces the documented
behaviors because they are those of the stimuli:

- four independent first-order Markov chains from ``training.mid`` (pitch, velocity, duration, interval; values in ms
  at 8x speed; circular regime for pitch, velocity and duration);
- the pause counter is not reset: at every ``go`` (0 and 21 s from the start of the trial) the parsing restarts and
  the chain of the intervals receives, as successor of the last interval, the real pause between two parsings
  (``GAP``); when the chain draws it, the stimulus stays silent until the next ``go``, then restarts from the first
  interval;
- truncated tempo: two sliders in cascade with truncation, so the presets 300, 501, ... become 100;
- ``repeat`` has no effect in the high-valence high-arousal state (estimated from the data: no factor 14/8);
- velocity above 127: ``velocity_mode`` ``clip`` (cut at 127) or ``wrap`` (7 bits; velocity 0 is a note-off);
- scale index 4 (low valence, neutral arousal): no quantization (majority of the WAVs);
- global tempo factor 1.1914 on intervals and durations, estimated from the WAVs;
- explicit mode of the training session: two groups of parameters in sequence, switching at 20 s; the chains continue
  without restarting.

The knobs of a piece are a dictionary like the presets (tempo, stcleg, mode, key, pitchrangemin, pitchrangemax,
timbre, hardness, repeat). The output is a table of the notes that sound (pitch 21-108, velocity > 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from crossstim.bcmi import paths
from crossstim.bcmi.music.generator import PIANO_HIGH, PIANO_LOW, cascade, map_pitch, notes_table, velocity, velocity_out
from crossstim.bcmi.music.markov import CHAINS, quantize_ms8, step, successor_lists
from crossstim.bcmi.music.midi import read_notes

GAP = -1  # interval state of the pause between two parsings
GLOBAL_TEMPO = 1.1914  # global factor of the truncated tempo, estimated from the WAVs
GO_S = (0.0, 21.0)  # go messages from the start of the trial (start and 21 000 ms)
BURN_IN = 1000
KNOBS = ("tempo", "stcleg", "mode", "key", "pitchrangemin", "pitchrangemax", "timbre", "hardness", "repeat")


def training_mid() -> Path:
    """MIDI file from which the generator builds its chains (released with the test session)."""
    return paths.data_root() / "ds002723" / "code" / "training.mid"


@dataclass
class Twin:
    gen: dict
    presets: dict[int, dict]
    chains: dict
    first: dict
    train: dict


def load(s3: bool = True) -> Twin:
    """Constants of the patch and presets (``configs/bcmi/generator.yaml``) and chains from ``training.mid``."""
    cfg = yaml.safe_load(paths.config("generator.yaml").read_text(encoding="utf-8"))["generator"]
    train = read_notes(training_mid())
    seqs = {
        "pitch": np.asarray(train["pitch"], int),
        "velocity": np.asarray(train["velocity"], int),
        "duration": quantize_ms8(train["dur_s"]),
        "delta": quantize_ms8(np.diff(np.asarray(train["onset_s"], float))),
    }
    chains = {k: successor_lists(v.tolist(), circular=True) for k, v in seqs.items()}
    if s3:  # the pause between parsings replaces the circular boundary of the interval chain: last -> GAP -> first
        d = seqs["delta"].tolist()
        succ = successor_lists(d, circular=False)
        succ[int(d[-1])] = np.r_[succ.get(int(d[-1]), np.array([], int)), GAP]
        succ[GAP] = np.array([int(d[0])])
        chains["delta"] = succ
    presets = {int(k): {kk: v[kk] for kk in KNOBS} for k, v in cfg["presets"].items()}
    return Twin(
        gen=cfg,
        presets=presets,
        chains=chains,
        first={k: int(v[0]) for k, v in seqs.items()},
        train=train,
    )


def effective(knobs: dict, gen: dict) -> dict:
    """Effective values of the knobs: tempo and stcleg after the truncating sliders, scale table, time factors."""
    t_eff = float(
        cascade(
            knobs["tempo"],
            gen["tempo_slider"]["size"],
            gen["tempo_slider"]["min"],
            clip=True,
        )
    )
    s_eff = float(
        cascade(
            knobs["stcleg"],
            gen["stcleg_slider"]["size"],
            gen["stcleg_slider"]["min"],
            clip=True,
        )
    )
    mode = int(knobs["mode"])
    table = (
        notes_table(gen["scales"][mode])
        if mode < len(gen["scales"])
        else list(range(12))
    )  # mode 4: no quantization
    m = gen["time_base"]  # repeat without effect
    return {"t_eff": t_eff, "s_eff": s_eff, "table": table, "atonal": mode == 0,
            "ioi_ms_per_q": m * t_eff * gen["tempo_scale"] * GLOBAL_TEMPO,
            "dur_ms_per_q": m * s_eff * GLOBAL_TEMPO}


def generate(
    tw: Twin, segments: list[tuple[dict, float]], seed: int, velocity_mode: str = "clip"
) -> pd.DataFrame:
    """One trial: ``segments`` = [(knobs, duration in s), ...] in sequence from time 0.

    The draws follow a fixed order (pitch, velocity, duration, interval, semitone, jitter), so ``clip`` and ``wrap``
    with the same seed give the same notes except for the velocity.
    """
    rng = np.random.default_rng(seed)
    state = dict(tw.first)
    for _ in range(BURN_IN):
        for k in CHAINS:
            state[k], _ = step(tw.chains[k], state[k], rng)
    bounds = np.cumsum([d for _, d in segments])
    eff = [effective(kn, tw.gen) for kn, _ in segments]
    last, rows, t = dict(state), [], 0.0
    while t < bounds[-1]:
        j = int(np.searchsorted(bounds, t, side="right"))
        kn, e = segments[j][0], eff[j]
        out = {}
        for k in CHAINS:
            state[k], o = step(tw.chains[k], state[k], rng)
            out[k] = last[k] if o is None else o
        last = out
        add = int(rng.integers(0, 2)) if e["atonal"] else 0
        u = int(rng.integers(0, max(int(kn["timbre"]), 1)))
        p = int(
            map_pitch(
                np.array([out["pitch"]]),
                kn["pitchrangemin"],
                kn["pitchrangemax"],
                e["table"],
                kn["key"],
                add,
            )[0]
        )
        v = int(
            velocity_out(
                velocity(np.array([u]), np.array([out["velocity"]]), kn["hardness"]),
                velocity_mode,
            )[0]
        )
        rows.append((t, p, out["duration"] * e["dur_ms_per_q"] / 1000.0, v))
        if out["delta"] == GAP:  # silent until the next go
            nxt = [g for g in GO_S if g > t + 1e-9]
            t = nxt[0] if nxt else bounds[-1]
        else:
            t += out["delta"] * e["ioi_ms_per_q"] / 1000.0
    a = pd.DataFrame(rows, columns=["onset_s", "pitch", "dur_s", "velocity"])
    a = a[(a.pitch >= PIANO_LOW) & (a.pitch <= PIANO_HIGH) & (a.velocity > 0)]
    a = a.assign(offset_s=a.onset_s + a.dur_s)[
        ["onset_s", "offset_s", "pitch", "velocity"]
    ]
    return a.reset_index(drop=True)
