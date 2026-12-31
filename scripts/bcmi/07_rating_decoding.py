"""Variance of the rating explained by the music and by the EEG (thesis table), and the battery of the decoder.

Usage:
    python scripts/bcmi/07_rating_decoding.py battery --reps 200   # before the real data: known-strength signals
    python scripts/bcmi/07_rating_decoding.py tests                 # real data, Holm per scheme
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.rating import battery as B
from crossstim.bcmi.rating.analysis import SEED_FOLDS, VARIANTS, holm_by_scheme, music_eeg_tests
from crossstim.bcmi.rating.data import assemble
from crossstim.bcmi.rating.table import build

TARGETS = ("y", "cons", "quad", "cat")
_E: dict = {}


def load() -> dict:
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    tr = pd.read_parquet(paths.derived("trials", "trials.parquet"))
    pf = pd.read_parquet(paths.derived("music", "p_final.parquet"))
    return assemble(lab, tr, build(lab, tr), pf)


def _init() -> None:
    _E["E"] = load()


def _tests(job):
    return music_eeg_tests(_E["E"], *job)


def _battery(job):
    k, t, b, strengths = job
    if (k, t) not in _E:
        _E[(k, t)] = B.decoder_prepare(_E["E"], k, t, SEED_FOLDS)
    return B.decoder_replicate(_E["E"], _E[(k, t)], k, t, b, strengths, B.SEED_BATTERY + 500000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["tests", "battery"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        if a.part == "tests":
            jobs = [(t, k, v) for t in TARGETS for k in ("v", "a") for v in VARIANTS]
            T = holm_by_scheme(pd.DataFrame([r for x in ex.map(_tests, jobs) for r in x]))
            T.to_csv(paths.reports("rating", "music_eeg_tests.csv"), index=False)
            main_rows = T[(T.target == "y") & T.test.isin(["music_vs_const", "alone", "beyond_music", "beyond_controls"])]
            print(main_rows[["axis", "variant", "scheme", "test", "est", "lo", "hi", "p", "p_holm"]].round(4).to_string())
        else:
            jobs = [(k, t, b, a.strengths) for b in range(1, a.reps + 1) for k in ("v", "a") for t in ("y", "cons")]
            R = pd.DataFrame([r for x in ex.map(_battery, jobs, chunksize=1) for r in x])
            R.to_parquet(paths.derived("rating", "battery_reps.parquet"), index=False)
            S = R.groupby(["axis", "target", "scheme", "test", "encoding", "s"]).agg(
                rate=("success", "mean"), n=("success", "size"), mean_est=("est", "mean")).reset_index()
            S.to_csv(paths.reports("rating", "battery.csv"), index=False)
            print(S.to_string())


if __name__ == "__main__":
    main()
