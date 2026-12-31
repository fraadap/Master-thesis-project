"""Rating labels of every segment, fixed before any link with the EEG is examined.

1. Rows: the calibration and training segments with their keys, piece and category, and the exclusions of
   ``configs/bcmi/exclusions.yaml``.
2. Development rows (calibration segments and first training segments with a usable rating and a known piece, not
   held out for encoding, without the two participants whose ratings do not follow the music): trajectories of the
   cursor on a grid of 0.1 s and the delay of the report per participant and axis
   (:func:`crossstim.bcmi.delays.subject_delays`); the other participants take the median delay of the 17.
3. Per segment: aligned trajectory, initial movement, candidate summaries and per-window quantities.
4. Choice of the label among the candidates by the reliability across listeners.

Outputs: ``<work>/derived/labels/labels.parquet``, ``labels_windows.parquet``, ``development_rows.parquet`` and the
reports in ``<work>/reports/labels``.

Usage: python scripts/bcmi/05_labels.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from crossstim.bcmi import paths
from crossstim.bcmi.cursor import cursor, grid, trial_trajectories
from crossstim.bcmi.data.audio_identity import segment_groups
from crossstim.bcmi.data.cache import raw100_dir, segment_table
from crossstim.bcmi.data.events import vatarg_levels, wav_levels
from crossstim.bcmi.data.groups import load_audio_units
from crossstim.bcmi.delays import subject_delays
from crossstim.bcmi.inversion.model import design
from crossstim.bcmi.labels import AXES, TARGETS, agreement, band_level, choose_target, quadrant_side, run_labels, tertile
from crossstim.bcmi.rating.data import parameter_keys

FLAGGED = ("sub-06", "sub-19")


def label_rows() -> pd.DataFrame:
    """Segment rows with keys, piece, category and the exclusions that concern the rating."""
    seg = segment_table()
    seg = seg[seg.dataset.isin(paths.PHASES)].reset_index(drop=True)
    d = pd.DataFrame({"dataset": seg.dataset, "run_id": seg.run_id, "subject": seg.subject,
                      "session": seg.session.replace("", "cal"), "run": seg.run, "segment_id": seg.segment_id,
                      "segment": seg.segment, "onset_s": seg.onset_s, "start": seg.start.astype(int),
                      "wav": seg.get("wav", pd.Series([""] * len(seg))).fillna(""),
                      "pair": seg.get("pair", pd.Series([""] * len(seg))).fillna(""), "vatarg": seg.vatarg})
    excl = yaml.safe_load(paths.exclusions_file().read_text(encoding="utf-8"))["exclusions"]
    drop, ft_bad = np.zeros(len(d), bool), np.zeros(len(d), bool)
    for e in excl:
        if e["status"] != "applied":
            continue
        if e["unit"] == "trials" and e["scope"] == "all":
            drop |= ((d.dataset == e["dataset"]) & (d.subject == e["subject"]) & (d.run == e["run"])
                     & (d.onset_s <= e["max_onset_s"])).to_numpy()
        if e["unit"] == "subject" and e["scope"] in ("feeltrace", "all") and e["dataset"] != "*":
            ft_bad |= ((d.dataset == e["dataset"]) & (d.subject == e["subject"])).to_numpy()
    d = d[~drop].reset_index(drop=True)
    d["ft_usable"] = ~ft_bad[~drop]
    g = segment_groups(seg[~drop].reset_index(drop=True), load_audio_units(paths.derived("audio", "audio_units.csv")))
    d["row_key"] = (d.dataset + "|" + d.segment_id).to_numpy()
    g = g.set_index("row_key").reindex(d.row_key)
    d["trial_key"], d["audio_id"], d["group_audio"] = g.trial_key.to_numpy(), g.audio_id.to_numpy(), g.group_audio.to_numpy()
    d["audio_known"] = d.audio_id.notna()
    held = set(yaml.safe_load(paths.config("encoding_heldout.yaml").read_text(encoding="utf-8"))["audio_ids"])
    d["in_encoding_heldout"] = d.audio_id.isin(held)
    d["flagged"] = d.subject.isin(FLAGGED)
    cv, ca = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for i, r in d.iterrows():
        if not r.audio_known:
            continue
        if r.dataset == "calibration":
            v, a = wav_levels(r.wav)
        else:
            A, B = (int(x) for x in r.pair.split("-"))
            v, a = vatarg_levels(A if r.segment == "s1" else B)
        cv[i], ca[i] = v - 1.0, a - 1.0
    d["cat_valence"], d["cat_arousal"] = cv, ca
    d["cat_state"] = np.where(np.isfinite(cv), 3 * (ca + 1) + (cv + 1) + 1, np.nan)
    return d


def development_rows(d: pd.DataFrame, p_final: pd.DataFrame) -> pd.DataFrame:
    """Rows of the music model and of the delay model, with the parameters of the piece of every segment."""
    first = (d.dataset == "calibration") | (d.segment == "s1")
    held_trials = set(d.trial_key[d.in_encoding_heldout])
    m = first & d.ft_usable & d.audio_known & ~d.in_encoding_heldout & ~d.trial_key.isin(held_trials) & ~d.flagged
    D = d[m].reset_index(drop=True)
    pf = p_final.set_index(p_final.wav + "|" + p_final.segment)
    P = pf.reindex(parameter_keys(D))
    for c in ("state", "scale_type", "onset_rate_nopause_valid", "rms_db_within",
              *[f"{f}_raw" for f in ("onset_rate_nopause", "pause_total_s", "pitch_median", "pitch_range", "pc_entropy")]):
        D[c] = P[c].to_numpy()
    return D


def trajectories(D: pd.DataFrame) -> np.ndarray:
    """Cursor trajectories from the start of every development segment, on a grid of 0.1 s over 20 s: (n, 201, 2)."""
    G = np.zeros((len(D), 201, 2))
    for (phase, run), g in D.groupby(["dataset", "run_id"], sort=False):
        fs, x, y = cursor(raw100_dir(), phase, run)
        tr = trial_trajectories(x, y, fs, g.start.tolist(), 20.0)
        for pos, t in zip(g.index, tr, strict=True):
            for j, ax in enumerate(AXES):
                G[pos, :, j] = grid(t[ax], fs, 0.0, 20.0)[1]
    return G


def _run_job(args):
    phase, run, segs, lags = args
    fs, x, y = cursor(raw100_dir(), phase, run)
    return run_labels(x, y, fs, phase, segs, lags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = label_rows()
    p_final = pd.read_parquet(paths.derived("music", "p_final.parquet"))
    D = development_rows(d, p_final)
    G = trajectories(D)
    X = design(D, "E2").to_numpy(float)
    lags = {}
    for j, ax in enumerate(AXES):
        t = subject_delays(G[:, :, j], X, D.subject.to_numpy())
        t.to_csv(paths.reports("labels", f"delays_{ax}.csv"), index=False)
        lags[ax] = dict(zip(t.subject, t.d_s, strict=True))
    group = {ax: float(np.median(list(lags[ax].values()))) for ax in AXES}
    d["d_valence"] = [lags["valence"].get(s, group["valence"]) for s in d.subject]
    d["d_arousal"] = [lags["arousal"].get(s, group["arousal"]) for s in d.subject]
    D["final_valence"], D["final_arousal"] = G[:, -1, 0], G[:, -1, 1]
    jobs = []
    for (ph, run), g in d[d.ft_usable].groupby(["dataset", "run_id"]):
        jobs.append((ph, run, g[["segment_id", "segment", "start"]].to_dict("records"),
                     {r.segment_id: (r.d_valence, r.d_arousal) for r in g.itertuples()}))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = [r for chunk in ex.map(_run_job, jobs) for r in chunk]
    lab = pd.DataFrame([{k: v for k, v in r.items() if k != "windows"} for r in res])
    win = pd.DataFrame([{"segment_id": r["segment_id"], **w} for r in res for w in r["windows"]])
    d = d.merge(lab, on="segment_id", how="left")
    rule, rel = choose_target(d)
    rel.to_csv(paths.reports("labels", "target_reliability.csv"), index=False)
    paths.reports("labels", "target_choice.json").write_text(json.dumps(rule, indent=1), encoding="utf-8")
    for ax in AXES:
        t = rule[ax]["chosen"]
        d[f"target_{ax}"] = t
        d[f"y_{ax}"] = d[f"{t}_{ax}"]
        d[f"cell_{ax}"] = band_level(d[f"y_{ax}"])
        d[f"quad_{ax}"] = quadrant_side(d[f"y_{ax}"])
        d[f"tert_{ax}_descriptive"] = tertile(d[f"y_{ax}"], d.subject.to_numpy())
    d["cell"] = np.where(d.cell_valence.notna() & d.cell_arousal.notna(),
                         3 * (d.cell_arousal + 1) + (d.cell_valence + 1), np.nan)
    d["agreement"] = agreement((d.ramp_status == "still").to_numpy(), d.cell_valence.to_numpy(),
                               d.cell_arousal.to_numpy(), d.cat_valence.to_numpy(), d.cat_arousal.to_numpy())
    d.loc[~d.ft_usable, "agreement"] = None
    for c in ("ramp_status", "agreement", "target_valence", "target_arousal", "audio_id", "trial_key", "group_audio"):
        d[c] = d[c].astype(object).where(d[c].notna(), None).astype("string")
    D = D.merge(d[["segment_id", "dataset", "M_valence", "M_arousal"]], on=["dataset", "segment_id"], how="left")
    D = D.rename(columns={"M_valence": "mean_valence", "M_arousal": "mean_arousal"})
    win = d[["segment_id", "dataset", "subject", "session", "run_id", "segment", "audio_id"]].merge(win, on="segment_id")
    d.to_parquet(paths.derived("labels", "labels.parquet"), index=False)
    win.to_parquet(paths.derived("labels", "labels_windows.parquet"), index=False)
    D.to_parquet(paths.derived("labels", "development_rows.parquet"), index=False)
    print(json.dumps({"n_rows": len(d), "n_windows": len(win), "n_development": len(D),
                      "chosen": {ax: rule[ax]["chosen"] for ax in AXES},
                      "reliability": {ax: rule[ax]["reliability"] for ax in AXES}}, indent=1))
    assert set(TARGETS) >= {rule[ax]["chosen"] for ax in AXES}


if __name__ == "__main__":
    main()
