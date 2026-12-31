"""Rendering of generated notes to audio with FluidSynth and a sampled grand piano.

The command-line renderer of FluidSynth (version 2.6.1 was used) plays the MIDI file at 44.1 kHz with reverb and
chorus off and gain 0.5; the output is averaged to mono, normalized to a peak of -0.1 dBFS and cut or padded to the
length of the piece. The piano was the YDP grand piano soundfont (``YDP-GrandPiano-20160804.sf2``). Neither
FluidSynth nor the soundfont is part of the repository; the executable is found on the path or through the
``FLUIDSYNTH`` environment variable.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from crossstim.bcmi.music.midi import notes_to_midi_bytes

SR = 44100
PEAK_DBFS = -0.1


def write_midi(notes: pd.DataFrame, path: Path) -> None:
    """MIDI file of notes with columns ``onset_s``, ``offset_s``, ``pitch``, ``velocity``."""
    n = notes.sort_values(["onset_s", "pitch"]).reset_index(drop=True)
    vel = np.clip(np.round(n.velocity.to_numpy(float)), 1, 127).astype(int)
    Path(path).write_bytes(notes_to_midi_bytes(n.onset_s.to_numpy(float), n.pitch.to_numpy(int),
                                               (n.offset_s - n.onset_s).to_numpy(float), vel))


def render(midi: Path, sf2: Path, out_wav: Path, n_samples: int, sr: int = SR) -> None:
    """WAV of a MIDI file, mono, peak-normalized, exactly ``n_samples`` long."""
    exe = os.environ.get("FLUIDSYNTH", "fluidsynth")
    tmp = Path(out_wav).with_suffix(".raw.wav")
    subprocess.run([exe, "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.5", "-r", str(sr), "-F", str(tmp), str(sf2), str(midi)],
                   check=True, capture_output=True)
    x, fs = sf.read(tmp, always_2d=True)
    tmp.unlink()
    x = x.mean(axis=1)
    peak = np.abs(x).max()
    if peak > 0:
        x = x / peak * 10 ** (PEAK_DBFS / 20)
    x = np.pad(x, (0, max(0, n_samples - len(x))))[:n_samples]
    part = Path(out_wav).with_suffix(".part.wav")
    sf.write(part, x.astype(np.float32), fs, subtype="PCM_16")
    os.replace(part, out_wav)
