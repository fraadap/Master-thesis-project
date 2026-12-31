"""Calibrated battery for the arousal decoder of the same listener: sensitivity at the observed gain and false
positives of the kinematics alone (1 000 replicates, Clopper-Pearson intervals).

Usage: python scripts/bcmi/11_arousal_checks.py [--workers 12]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.rating import battery as B
from crossstim.bcmi.rating.analysis import SEED_FOLDS
from crossstim.bcmi.rating.data import assemble
from crossstim.bcmi.rating.table import build


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    tr = pd.read_parquet(paths.derived("trials", "trials.parquet"))
    E = assemble(lab, tr, build(lab, tr), pd.read_parquet(paths.derived("music", "p_final.parquet")))
    state = B.prepare_state(E, SEED_FOLDS)
    jobs = [(e, lv, t) for lv, t in B.LEVELS.items() for e in B.POS]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(jobs)), initializer=B.init_state, initargs=(state,)) as ex:
        cal = list(ex.map(B.calibrate, jobs))
    paths.reports("arousal_checks", "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
    state["cal"] = {(c["encoding"], c["level"]): c["s"] for c in cal if c["reachable"]}
    with ProcessPoolExecutor(max_workers=a.workers, initializer=B.init_state, initargs=(state,)) as ex:
        R = pd.DataFrame([r for x in ex.map(B.calibrated_replicate, range(1, 1001), chunksize=4) for r in x])
    R.to_parquet(paths.derived("arousal_checks", "reps.parquet"), index=False)
    T = B.summarize_calibrated(R)
    T.to_csv(paths.reports("arousal_checks", "battery.csv"), index=False)
    neg = T[(T.kind == "negative") & (T.level == "primary")]
    print(neg[["test", "s", "n", "successes", "rate", "cp_lo", "cp_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
