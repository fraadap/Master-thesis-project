"""Piano transcription of the stimuli with the model of Kong et al. (``piano_transcription_inference``).

The model runs on the CPU at 16 kHz mono and returns note events (onset, offset, MIDI pitch, velocity). The notes
of every clip are written to ``<out>/<clip_id>.csv``; existing files are skipped, so a long list can be resumed.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import pandas as pd

COLUMNS = ["onset_s", "offset_s", "pitch", "velocity"]


def load_model(checkpoint: Path):
    """Kong et al. piano transcription model on the CPU."""
    import torch
    from piano_transcription_inference import PianoTranscription

    with contextlib.redirect_stdout(io.StringIO()):
        return PianoTranscription(device=torch.device("cpu"), checkpoint_path=str(checkpoint))


def kong_notes(model, path: Path, midi_out: Path) -> pd.DataFrame:
    """Transcribed notes of one audio file (the MIDI file is written as well)."""
    import librosa

    audio, _ = librosa.load(str(path), sr=16000, mono=True)
    with contextlib.redirect_stdout(io.StringIO()):
        res = model.transcribe(audio, str(midi_out))
    ev = res["est_note_events"]
    return pd.DataFrame({"onset_s": [e["onset_time"] for e in ev], "offset_s": [e["offset_time"] for e in ev],
                         "pitch": [int(e["midi_note"]) for e in ev], "velocity": [float(e["velocity"]) for e in ev]},
                        columns=COLUMNS)


def transcribe_clips(clips: pd.DataFrame, out: Path, checkpoint: Path) -> None:
    """Transcribe every clip of ``clips`` (columns ``clip_id``, ``path``) into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint)
    for r in clips.itertuples():
        target = out / f"{r.clip_id}.csv"
        if target.exists():
            continue
        notes = kong_notes(model, Path(r.path), out / f"{r.clip_id}.mid")
        tmp = target.with_suffix(".part")
        notes.to_csv(tmp, index=False)
        os.replace(tmp, target)
