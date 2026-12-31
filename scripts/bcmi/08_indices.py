"""EEG indices of the literature: battery of injected signals, reliability across listeners and mixed-model tests.

Usage:
    python scripts/bcmi/08_indices.py battery --reps 200      # before the real data
    python scripts/bcmi/08_indices.py tests                    # reliability, tests with Holm families, r_hat
    python scripts/bcmi/08_indices.py battery --observed       # at the observed strength of every test
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.rating import battery as B
from crossstim.bcmi.rating import indices as I
from crossstim.bcmi.rating.table import build
from crossstim.bcmi.rating.tests import PAIRS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["tests", "battery"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--observed", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    tr = pd.read_parquet(paths.derived("trials", "trials.parquet"))
    D = build(lab, tr, zmode="session")
    if a.part == "battery":
        tag = "observed" if a.observed else "pre"
        outdir = paths.work_root() / "derived" / "indices" / f"battery_{tag}"
        outdir.mkdir(parents=True, exist_ok=True)
        base = {"seed": B.SEED_BATTERY, "n_reps": a.reps, "strengths": a.strengths}
        if a.observed:
            rh = pd.read_csv(paths.reports("indices", "r_hat.csv"))
            base["obs"] = {f"{r['index']}|{r.axis}|{r.test}|{r.coef}": max(abs(r.r_hat), 0.10)
                           for _, r in rh.iterrows() if np.isfinite(r.r_hat)}
        jobs = [(PAIRS.index(p), p[0], p[1], D, base, outdir / f"{p[0]}__{p[1]}.json") for p in PAIRS]
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for r in ex.map(lambda j: B.index_battery(*j), jobs):
                print(r.get("index"), r.get("axis"), "ERROR" if "error" in r else "ok", flush=True)
        B.collect_index_battery(outdir).to_csv(paths.reports("indices", f"battery_{tag}.csv"), index=False)
        return
    D2 = build(lab, tr, zmode="subject")
    T1, C1 = I.d1(D, lab, I.SEED_SPLITS, I.SEED_BOOT)
    T1.to_csv(paths.reports("indices", "reliability.csv"), index=False)
    C1.to_csv(paths.reports("indices", "eeg_minus_rating_reliability.csv"), index=False)
    c27 = I.c27_columns(D, lab, pd.read_parquet(paths.derived("trials", "trials_c27.parquet")))
    jobs = I.variants(D, D2, c27)
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        res = list(ex.map(lambda j: I.run_models(j[1], j[0], PAIRS, j[2], j[3]), jobs))
    T = I.add_holm(pd.DataFrame([r for x in res for r in x]))
    T.to_csv(paths.reports("indices", "tests.csv"), index=False)
    I.r_hat(D).to_csv(paths.reports("indices", "r_hat.csv"), index=False)
    print(T1.round(3).to_string(index=False))
    print(T[T.significant].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
