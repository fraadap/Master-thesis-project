"""Build the 100 Hz cache and the canonical segments of every calibration and training run.

Usage: python scripts/bcmi/01_cache.py [--workers 4]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

from crossstim.bcmi.data.cache import all_runs, build_raw100, raw100_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    runs = all_runs()
    out = raw100_dir()
    with ProcessPoolExecutor(a.workers) as ex:
        for path in ex.map(build_raw100, runs, [out] * len(runs)):
            print(path.name, flush=True)
    print(f"{len(runs)} runs in {out}")


if __name__ == "__main__":
    main()
