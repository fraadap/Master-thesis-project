"""Heart rate and skin conductance as an independent validation of the labels.

Usage: python scripts/bcmi/09_physiology.py [--workers 8]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.data.cache import load_meta, raw100_files
from crossstim.bcmi.physiology import ecg_check, physio_tests, run_physio
from crossstim.bcmi.rating.table import build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    edf = {f.stem: load_meta(f)["edf"] for ph in paths.PHASES for f in raw100_files(ph)}
    runs = sorted(edf)
    with ProcessPoolExecutor(a.workers) as ex:
        first = dict(zip(runs, ex.map(ecg_check, [edf[r] for r in runs], ["neurokit"] * len(runs)), strict=True))
        bad = [r for r in runs if first[r]["rr_plausible_frac"] < 0.9]
        second = dict(zip(bad, ex.map(ecg_check, [edf[r] for r in bad], ["hamilton2002"] * len(bad)), strict=True))
    checks = pd.DataFrame([{"run": r, **first[r]} for r in runs] + [{"run": r, **second[r]} for r in bad])
    checks.to_csv(paths.reports("physiology", "ecg_detectors.csv"), index=False)
    still_bad = {r for r in bad if second[r]["rr_plausible_frac"] < 0.9}
    method = {r: ("hamilton2002" if r in second and r not in still_bad else "neurokit") for r in runs}
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    win = pd.read_parquet(paths.derived("labels", "labels_windows.parquet"))
    span = win[win.in_c].groupby("segment_id").w.agg(["min", "max"])
    jobs = []
    for run, g in lab.groupby("run_id"):
        segs = [(sid, int(st), *((float(span.loc[sid, "min"]), float(span.loc[sid, "max"]) + 2.0)
                                 if sid in span.index else (2.0, 20.0)))
                for sid, st in zip(g.segment_id, g.start, strict=True)]
        jobs.append((edf[run], segs, method[run]))
    with ProcessPoolExecutor(a.workers) as ex:
        P = pd.DataFrame([r for x in ex.map(run_physio, *zip(*jobs, strict=True)) for r in x])
    P["hr_excluded"] = lab.set_index("segment_id").reindex(P.segment_id).run_id.isin(still_bad).to_numpy()
    P.loc[P.hr_excluded, "hr"] = np.nan
    P.to_parquet(paths.derived("physiology", "physio_trials.parquet"), index=False)
    tr = pd.read_parquet(paths.derived("trials", "trials.parquet"))
    T = physio_tests(build(lab, tr), P)
    T.to_csv(paths.reports("physiology", "tests.csv"), index=False)
    print("runs without heart rate:", sorted(still_bad))
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
