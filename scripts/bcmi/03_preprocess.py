"""EEG preprocessing of every run (final pipeline), choice of the ICLabel rule and the 27-channel variant.

Usage:
    python scripts/bcmi/03_preprocess.py --workers 8              # 33 channels, rules R0-R2, quality metrics
    python scripts/bcmi/03_preprocess.py --choose                 # rule from the quality metrics
    python scripts/bcmi/03_preprocess.py --variant c27 --rule R1  # 27 channels plus FCz, chosen rule
"""

from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.data.cache import raw100_files
from crossstim.bcmi.preprocessing import choose, process_c27, process_run


def _safe(fn, *args) -> dict:
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001 - reported per run, the others go on
        return {"run": args[0], "error": traceback.format_exc()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--variant", choices=["c27"])
    ap.add_argument("--rule", default="R1")
    a = ap.parse_args()
    quality = paths.reports("preprocessing", "quality_runs.csv")
    if a.choose:
        out = choose(pd.read_csv(quality))
        paths.reports("preprocessing", "choice.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return
    runs = a.runs or [f.stem for ph in paths.PHASES for f in raw100_files(ph)]
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_safe, process_c27, r, a.rule) if a.variant == "c27" else ex.submit(_safe, process_run, r)
                for r in runs]
        for fu in as_completed(futs):
            r = fu.result()
            res.append(r)
            print(r["run"], "ERROR" if "error" in r else "ok", flush=True)
    for r in res:
        if "error" in r:
            print(r["error"])
    if a.variant is None:
        q = pd.DataFrame([row for r in res if "error" not in r for row in r["rows"]])
        q.sort_values(["run", "version"]).to_csv(quality, index=False)


if __name__ == "__main__":
    main()
