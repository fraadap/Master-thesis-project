"""MIDI reading and writing (``mido``) in a column format: onset_s, pitch, dur_s, velocity."""

from __future__ import annotations

import io
from pathlib import Path

import mido
import numpy as np


def read_notes(path: Path | str) -> dict[str, np.ndarray]:
    """Notes of a MIDI file in seconds (tempo map applied by ``mido``), sorted by onset.

    A note is closed by the first note-off (or note-on with velocity 0) of the same pitch and channel. Also returns
    ``tempo_bpm`` (first set_tempo, 120 if absent) and ``time_signature``.
    """
    mf = mido.MidiFile(str(path))
    t, active, rows = 0.0, {}, []
    tempo, ts = None, None
    for msg in mf:  # iteration yields messages with .time in seconds
        t += msg.time
        if msg.type == "set_tempo" and tempo is None:
            tempo = msg.tempo
        elif msg.type == "time_signature" and ts is None:
            ts = (msg.numerator, msg.denominator)
        elif msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = (t, msg.velocity)
        elif msg.type in ("note_off", "note_on") and (msg.channel, msg.note) in active:
            t0, v = active.pop((msg.channel, msg.note))
            rows.append((t0, msg.note, t - t0, v))
    rows.sort()
    a = np.array(rows, float).reshape(-1, 4)
    return {"onset_s": a[:, 0], "pitch": a[:, 1].astype(int), "dur_s": a[:, 2], "velocity": a[:, 3].astype(int),
            "tempo_bpm": 60e6 / tempo if tempo else 120.0, "time_signature": ts}


def notes_to_midi_bytes(onset_s: np.ndarray, pitch: np.ndarray, dur_s: np.ndarray, velocity: np.ndarray,
                        ticks_per_beat: int = 960, tempo_us: int = 500000, program: int = 0) -> bytes:
    """Type-0 MIDI file (bytes) with the given notes; deterministic (no time metadata).

    Overlapping notes of the same pitch: every note-on is followed by its own note-off; simultaneous events are
    ordered with the note-offs first.
    """
    sec_per_tick = tempo_us / 1e6 / ticks_per_beat
    ev = []
    for o, p, d, v in zip(onset_s, pitch, dur_s, velocity, strict=True):
        on = int(round(o / sec_per_tick))
        off = max(on + 1, int(round((o + d) / sec_per_tick)))
        ev.append((on, 1, int(p), int(v)))
        ev.append((off, 0, int(p), 0))
    ev.sort()
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    tr.append(mido.Message("program_change", program=program, time=0))
    last = 0
    for tick, kind, p, v in ev:
        dt, last = tick - last, tick
        tr.append(
            mido.Message(
                "note_on" if kind else "note_off",
                note=p,
                velocity=v if kind else 0,
                time=dt,
            )
        )
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    mf.tracks.append(tr)
    buf = io.BytesIO()
    mf.save(file=buf)
    return buf.getvalue()
