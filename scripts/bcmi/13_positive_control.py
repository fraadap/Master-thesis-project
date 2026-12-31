"""Positive control: forward TRF from the envelope of the music and identification of the calibration pieces.

All 19 participants are included (the exclusion of the two participants concerns the analyses that use the music
as a predictor of the ratings, not this control).

Usage: python scripts/bcmi/13_positive_control.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.data.cache import segment_table
from crossstim.bcmi.data.exclusions import excluded_by, load_exclusions
from crossstim.bcmi.positive_control import envelopes, forward_phase, identify_calibration, trial_eeg


def trial_tables() -> dict[str, list[tuple[str, list[dict]]]]:
    """Calibration trials with a WAV and training trials whose two segments pass the EEG exclusions."""
    seg = segment_table()
    excl = load_exclusions(paths.exclusions_file())
    seg["eeg_ok"] = [not excluded_by(excl, {"eeg"}, dataset=r.dataset, subject=r.subject, run=r.run,
                                     session=r.session or None, onset_s=float(r.onset_s),
                                     stimulus=(r.stimulus or None) if isinstance(r.stimulus, str) else None)
                     for r in seg.itertuples()]
    out: dict[str, list] = {"calibration": [], "training": []}
    for (phase, run), g in seg.groupby(["dataset", "run_id"]):
        if phase == "calibration":
            tr = g[(g.segment == "s1") & g.eeg_ok & g.stimulus.fillna("").str.endswith(".wav")]
            trials = [{"trial_id": r.trial_id, "stimulus": r.stimulus, "group": r.group, "onset_s": r.onset_s,
                       "start": int(r.start), "subject": r.subject} for r in tr.itertuples()]
        else:
            ok = g.groupby("trial_id").eeg_ok.all()
            s1 = g[g.segment == "s1"]
            trials = [{"trial_id": r.trial_id, "stimulus": r.pair, "group": r.group, "onset_s": r.onset_s,
                       "start": int(r.start), "subject": r.subject} for r in s1.itertuples() if ok.get(r.trial_id, False)]
        out[phase].append((run, trials))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    envs = envelopes()
    summary = {}
    for phase, jobs in trial_tables().items():
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(trial_eeg, [r for r, _ in jobs], [t for _, t in jobs], [phase] * len(jobs)))
        rows, eeg = [], []
        for (X, meta, chs) in res:
            for k, m in enumerate(meta):
                rows.append(m)
                eeg.append(X[k])
        d = pd.DataFrame(rows)
        r, s = forward_phase(d, eeg, chs, envs, phase)
        r.to_csv(paths.reports("positive_control", f"forward_{phase}.csv"), index=False)
        summary[phase] = s
        if phase == "calibration":
            sj, si = identify_calibration(d, eeg, envs, s["latency_ms"])
            sj.to_csv(paths.reports("positive_control", "identification_subjects.csv"), index=False)
            summary["identification"] = si
    paths.reports("positive_control", "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
