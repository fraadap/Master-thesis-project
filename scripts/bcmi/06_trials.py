"""Per-segment tables of EEG indices, decoding features and control covariates.

- ``trials.parquet`` and ``windows.parquet``: the windows after the initial movement of the cursor (decoder of the
  rating, index tests, physiology);
- ``trials_c27.parquet``: the indices of the 27-channel montage;
- ``trials_fixed.parquet``: the same quantities on the fixed window [2, 20] s (classifiers of the quadrant).

Usage: python scripts/bcmi/06_trials.py [--rule R1] [--workers 8]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.trials import all_windows, run_trials, trials_c27


def build(lab: pd.DataFrame, win: pd.DataFrame, rule: str, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    jobs = [(ph, run, rule, g, win[win.segment_id.isin(g.segment_id)]) for (ph, run), g in lab.groupby(["dataset", "run_id"])]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(run_trials, *zip(*jobs, strict=True)))
    tr = lab[["segment_id"]].merge(pd.DataFrame([t for r in res for t in r[0]]), on="segment_id", how="left")
    wn = pd.DataFrame([w for r in res for w in r[1]])
    return tr, wn.astype({c: np.float32 for c in wn.columns if c != "segment_id"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rule", default="R1", choices=["R0", "R1", "R2"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    win = all_windows(lab, pd.read_parquet(paths.derived("labels", "labels_windows.parquet")))
    tr, wn = build(lab, win, a.rule, a.workers)
    tr.to_parquet(paths.derived("trials", "trials.parquet"), index=False)
    wn.to_parquet(paths.derived("trials", "windows.parquet"), index=False)
    trials_c27(lab, win).to_parquet(paths.derived("trials", "trials_c27.parquet"), index=False)
    fixed = win.assign(in_c=win.w.to_numpy() >= 2.0 - 1e-9)  # fixed window [2, 20] s for every segment
    trf, _ = build(lab, fixed, a.rule, a.workers)
    trf.to_parquet(paths.derived("trials", "trials_fixed.parquet"), index=False)
    print(len(tr), "segments")


if __name__ == "__main__":
    main()
