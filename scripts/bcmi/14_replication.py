"""Replication of Daly et al. (2018) on the calibration session, with the music-only models.

The participant whose two FEELTRACE channels are identical is excluded, which leaves 18 participants.

Usage:
    python scripts/bcmi/14_replication.py features --workers 8   # earlier ICA and 1 s sub-trials of every run
    python scripts/bcmi/14_replication.py run
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from crossstim.bcmi import paths
from crossstim.bcmi.data.cache import raw100_files, segment_table
from crossstim.bcmi.data.exclusions import excluded_by, load_exclusions
from crossstim.bcmi.replication import (
    EXTENSION,
    PUBLISHED,
    REGIONS,
    REJECT_UV,
    SUBTRIAL_S,
    fit_earlier_ica,
    music_models_subject,
    region_mean,
    replicate_subject,
    subtrials,
    wil_greater,
)

TARGETS = ("ft_valence", "ft_arousal")


def _features(run: str):
    ica, exclude = fit_earlier_ica(run)
    rows, bp, chs = subtrials(run, ica, exclude)
    return rows.assign(run_id=run), bp, chs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["features", "run"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    feat = paths.derived("replication", "subtrials.npz")
    if a.cmd == "features":
        runs = [f.stem for f in raw100_files("calibration")]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(_features, runs))
        sub = pd.concat([r[0] for r in res], ignore_index=True)
        np.savez(feat, bp=np.concatenate([r[1] for r in res]), channels=np.array(res[0][2]))
        sub.to_parquet(paths.derived("replication", "subtrials.parquet"), index=False)
        return
    z = np.load(feat, allow_pickle=False)
    sub = pd.read_parquet(paths.derived("replication", "subtrials.parquet"))
    reg, _ = region_mean(z["bp"], [str(c) for c in z["channels"]], REGIONS)
    F = np.log(reg).reshape(len(sub), -1)  # 10 regions x 10 bands
    seg = segment_table()
    seg = seg[seg.dataset == "calibration"]
    excl = load_exclusions(paths.exclusions_file())
    seg["ft_ok"] = [not excluded_by(excl, {"feeltrace"}, dataset=r.dataset, subject=r.subject, run=r.run,
                                    session=r.session or None, onset_s=float(r.onset_s), stimulus=r.stimulus or None)
                    for r in seg.itertuples()]
    sub = sub.merge(seg[["run_id", "segment_id", "subject", "run", "onset_s", "stimulus", "group", "trial_id", "ft_ok"]],
                    on=["run_id", "segment_id"], how="left", validate="many_to_one")
    sub["valid"] = sub.ft_ok & (sub.maxabs_uv <= REJECT_UV)
    order = seg.sort_values(["run_id", "onset_s"])
    order["prev_stimulus"] = order.groupby("run_id").stimulus.shift(1)
    sub = sub.merge(order[["run_id", "segment_id", "prev_stimulus"]], on=["run_id", "segment_id"], how="left")
    bins = np.asarray(EXTENSION["time_bins_s"], float)
    sub["bin"] = np.clip(np.digitize(sub.k * SUBTRIAL_S, bins) - 1, 0, len(bins) - 2)
    rows, ext = [], []
    for si, s in enumerate(sorted(sub.loc[sub.valid, "subject"].unique())):
        ss = sub[(sub.subject == s) & sub.valid]
        se = ss[ss.prev_stimulus.notna() & ss.stimulus.str.endswith(".wav") & ss.prev_stimulus.str.endswith(".wav")]
        for t in TARGETS:
            rows.append({"subject": s, **replicate_subject(ss, F, t, si)})
            ext.append({"subject": s, **music_models_subject(se, F, t, si)})
            print(s, t, round(rows[-1]["accuracy"], 3), flush=True)
    R, X = pd.DataFrame(rows), pd.DataFrame(ext)
    R.to_csv(paths.reports("replication", "subjects.csv"), index=False)
    X.to_csv(paths.reports("replication", "music_models.csv"), index=False)
    p = {t: wil_greater((R[R.target == t].accuracy - R[R.target == t].chance_perm).to_numpy()) for t in TARGETS}
    ph = dict(zip(TARGETS, multipletests([p[t] for t in TARGETS], method="holm")[1], strict=True))
    summ = {t: {"n_subjects": int((R.target == t).sum()), "accuracy_mean": float(R[R.target == t].accuracy.mean()),
                "majority_rate_mean": float(R[R.target == t].majority_rate.mean()),
                "balanced_accuracy_mean": float(R[R.target == t].balanced_accuracy.mean()),
                "published": PUBLISHED[t], "p_above_chance_holm": float(ph[t]),
                "music_auc_median": {m: float(X[X.target == t][f"auc_{m}"].median()) for m in ("D1", "D2")},
                "music_plus_eeg_gain_median": {m: float(X[X.target == t][f"dauc_eeg_given_{m}"].median())
                                               for m in ("D1", "D2")}} for t in TARGETS}
    paths.reports("replication", "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
