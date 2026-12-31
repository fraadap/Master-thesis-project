"""Identity of the audio content of the stimuli and the counts of the sessions (thesis table of the dataset).

Writes ``<work>/derived/audio/audio_units.csv`` (identifiers renamed to the frozen ones), the pairs compared by
the waveform method, and ``<work>/reports/dataset/sessions.csv``.

Usage: python scripts/bcmi/02_audio_identity.py
"""

from __future__ import annotations

import json

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.data.audio_identity import audio_identity, frozen_names, load_units, stimulus_clips, summary
from crossstim.bcmi.data.cache import all_runs, segment_table
from crossstim.bcmi.data.inventory import run_summary, session_table


def main() -> None:
    units, pairs = audio_identity(load_units(stimulus_clips()))
    units = frozen_names(units, segment_table())
    units.to_csv(paths.derived("audio", "audio_units.csv"), index=False)
    pairs.to_csv(paths.derived("audio", "audio_pairs.csv"), index=False)
    print(json.dumps(summary(units), indent=1))
    runs = pd.DataFrame([run_summary(r) for r in all_runs()])
    table = session_table(runs, units)
    table.to_csv(paths.reports("dataset", "sessions.csv"))
    print(table.to_string())


if __name__ == "__main__":
    main()
