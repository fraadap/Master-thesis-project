"""Decoding of the continuous rating with and without the movement of the cursor (thesis table of the hand).

Usage:
    python scripts/bcmi/10_hand.py features --workers 8
    python scripts/bcmi/10_hand.py segment
    python scripts/bcmi/10_hand.py power --gain 0.3 --n 100 [--all-seeds]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from crossstim.bcmi import paths
from crossstim.bcmi.hand import design, hand_features, run_s3, run_segment, s3_power


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["features", "segment", "power"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gain", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--all-seeds", action="store_true")
    a = ap.parse_args()
    lab = pd.read_parquet(paths.derived("labels", "labels.parquet"))
    feat_file = paths.derived("hand", "features.npz")
    if a.part == "features":
        ok = lab[np.isfinite(lab.end_valence) & np.isfinite(lab.end_arousal)]
        runs = sorted(lab.run_id.unique())
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(hand_features, runs, [ok[ok.run_id == r] for r in runs]))
        np.savez(feat_file, eeg_key=np.array(sum([r["eeg_keys"] for r in res], [])),
                 lnp=np.concatenate([r["lnp"] for r in res]), channels=np.array(res[0]["channels"]),
                 kin_key=np.array(sum([r["kin_keys"] for r in res], [])), kin=np.concatenate([r["kin"] for r in res]))
        return
    z = np.load(feat_file, allow_pickle=False)
    D = design(lab, {k: z[k] for k in z.files})
    if a.part == "segment":
        per, summ = run_segment(D)
        per.to_csv(paths.reports("hand", "per_subject_seed.csv"), index=False)
        paths.reports("hand", "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print(json.dumps(summ, indent=1))
    else:
        R = run_s3(D, a.gain, range(a.n), a.all_seeds)
        f = paths.reports("hand", f"power_g{a.gain:g}{'_allseeds' if a.all_seeds else ''}.csv")
        R.to_csv(f, index=False)
        print(json.dumps(s3_power(f), indent=1))


if __name__ == "__main__":
    main()
