"""Inversion of the model from the parameters of the music to the rating (thesis table of the inversion).

Usage:
    python scripts/bcmi/15_inversion.py prepare                       # support, line map, mixed models (R)
    python scripts/bcmi/15_inversion.py tpe --state HV-HA --series 0  # one target state and series
    python scripts/bcmi/15_inversion.py map --series 0                # MAP-Elites, reachable region
    python scripts/bcmi/15_inversion.py bootstrap                     # two-way bootstrap of the models (R)
    python scripts/bcmi/15_inversion.py table                         # recommended solutions, intervals, slopes
    python scripts/bcmi/15_inversion.py render --soundfont <YDP-GrandPiano-20160804.sf2>  # audio of the proposals

The proposals are rendered from the first draw of the generator twin (the same notes on which the search measured
them first), with FluidSynth and a sampled grand piano.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.inversion import search as S
from crossstim.bcmi.inversion import space as W


def render_proposals(soundfont: Path, penalty: float) -> None:
    """MIDI and WAV of every recommended solution of the TPE series."""
    from crossstim.bcmi.inversion.engine import SEED_BASE
    from crossstim.bcmi.music import twin as T
    from crossstim.bcmi.music.render import SR, render, write_midi

    tw = T.load(s3=False)
    for s in S.solutions(penalty):
        if not s["recommended"]:
            continue
        kn = s["best"]["knobs"]
        notes = T.generate(tw, [(kn, W.DUR)], W.config_seed(kn, 0, SEED_BASE), "clip")
        mid = paths.reports("inversion", "audio", f"{s['state']}_{s['target']}_s{s['series']}.mid")
        write_midi(notes, mid)
        render(mid, soundfont, mid.with_suffix(".wav"), int(W.DUR * SR))
        print(mid.with_suffix(".wav"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "tpe", "map", "bootstrap", "table", "render"])
    ap.add_argument("--state", default="neutral", choices=list(S.STATES))
    ap.add_argument("--series", type=int, default=0)
    ap.add_argument("--penalty", type=float, default=0.5)
    ap.add_argument("--soundfont", type=Path)
    a = ap.parse_args()
    if a.cmd == "render":
        render_proposals(a.soundfont, a.penalty)
        return
    rows = pd.read_parquet(paths.derived("labels", "development_rows.parquet"))
    if a.cmd == "prepare":
        sup = S.build_reference(W.TwinMeter())
        kmap = S.twin_to_kong(sup, pd.read_parquet(paths.derived("music", "p_final.parquet")))
        S.fit_models(rows, kmap)
        return
    if a.cmd == "bootstrap":
        S.bootstrap_fits(rows, json.loads(S.derived("twin_to_kong.json").read_text(encoding="utf-8")))
        return
    eng = S.engine()
    if a.cmd == "tpe":
        res = S.tpe(eng, a.state, a.series, a.penalty)
        for tgt, r in res.items():
            rec = r["recommended"]
            print(a.state, tgt, None if rec is None else (rec["label"], round(rec["v"], 2), round(rec["a"], 2)))
    elif a.cmd == "map":
        out = S.map_elites(eng, a.series)
        print({t: (v["n_heard"], v["area_heard"]) for t, v in out.items()})
    else:
        unc = S.uncertainty(eng)
        print(S.recommended_table(unc).round(2).to_string(index=False))
        print(S.sensitivities(eng.map).round(3).to_string(index=False))
        print(json.dumps(S.reachable_area(), indent=1))


if __name__ == "__main__":
    main()
