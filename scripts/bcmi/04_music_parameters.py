"""Musical parameters of every stimulus segment from the recorded audio (Kong et al. piano transcription).

Steps: transcription of every WAV (``--transcribe``, needs the checkpoint of the model), monophonic reduction,
measurement of the windows of the segments, frame RMS, and the final table with raw values, deviations within
category and validity flags: ``<work>/derived/music/p_final.parquet``. The reduced notes of every WAV, used by the
dynamic parameters of the encoding, are kept in ``<work>/derived/music/notes``.

Usage:
    python scripts/bcmi/04_music_parameters.py --transcribe --checkpoint <kong.pth>
    python scripts/bcmi/04_music_parameters.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from crossstim.bcmi import paths
from crossstim.bcmi.data.audio_identity import stimulus_clips
from crossstim.bcmi.music import twin
from crossstim.bcmi.music.features import scale_templates
from crossstim.bcmi.music.midi import read_notes
from crossstim.bcmi.music.parameters import clip_rms, final_table, measure_clip, monophonic


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcribe", action="store_true")
    ap.add_argument("--checkpoint", type=Path)
    a = ap.parse_args()
    clips = stimulus_clips()
    notes_dir = paths.work_root() / "derived" / "music" / "kong"
    if a.transcribe:
        from crossstim.bcmi.music.transcription import transcribe_clips

        transcribe_clips(clips, notes_dir, a.checkpoint)
    gen = yaml.safe_load(paths.config("generator.yaml").read_text(encoding="utf-8"))["generator"]
    templates = scale_templates(read_notes(twin.training_mid())["pitch"], gen["scales"])
    rows = []
    for c in clips.itertuples():
        stem = c.clip_id.split("__", 1)[1]
        notes = monophonic(pd.read_csv(notes_dir / f"{c.clip_id}.csv"), c.source, stem)
        notes.to_csv(paths.derived("music", "notes", f"{c.clip_id}.csv"), index=False)
        rms, times = clip_rms(c.path)
        rows += measure_clip(c.source, stem, notes, rms, times, templates)
    measured = pd.DataFrame(rows)
    units = pd.read_csv(paths.derived("audio", "audio_units.csv"))
    aid = {(w, s): x for w, s, x in zip(units.wav, units.segment, units.audio_id, strict=True)}
    measured["audio_id"] = [aid.get((w, s)) for w, s in zip(measured.wav, measured.segment, strict=True)]
    measured.to_parquet(paths.derived("music", "measured.parquet"), index=False)
    pf = final_table(measured)
    pf.to_parquet(paths.derived("music", "p_final.parquet"), index=False)
    print(pf.groupby(["phase", "state"]).size().unstack(0))


if __name__ == "__main__":
    main()
