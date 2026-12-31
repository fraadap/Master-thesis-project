"""Figures of the affective BCMI case study.

Usage:
    python scripts/bcmi/16_figures.py classifiers
    python scripts/bcmi/16_figures.py feeltrace --trials <run_id>:<segment_id> [...]
"""

from __future__ import annotations

import argparse

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.cursor import cursor, episodes
from crossstim.bcmi.data.cache import load_segments, raw100_dir
from crossstim.bcmi.figures import classifiers_figure, feeltrace_panels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=["classifiers", "feeltrace"])
    ap.add_argument("--trials", nargs="*", default=[])
    a = ap.parse_args()
    if a.figure == "classifiers":
        V = classifiers_figure(pd.read_csv(paths.reports("classifiers", "summary.csv")),
                               paths.reports("figures", "daly_classifiers"))
        print(V[["panel", "condition", "model", "ba_mean", "ba_ci_lo", "ba_ci_hi"]].round(3).to_string(index=False))
        return
    xy, titles = [], []
    for spec in a.trials:
        run, seg_id = spec.split(":")
        phase = run.split("_")[0]
        seg = {s["segment_id"]: s for s in load_segments(run)}[seg_id]
        fs, x, y = cursor(raw100_dir(), phase, run)
        ep = episodes(x, y)
        a0, b0 = ep[ep[:, 0] == int(seg["start"])][0]
        xy.append((x[a0:b0], y[a0:b0]))
        titles.append(f"{seg.get('wav', seg_id)}")
    feeltrace_panels(xy, titles, paths.reports("figures", "feeltrace_trajectory"))


if __name__ == "__main__":
    main()
