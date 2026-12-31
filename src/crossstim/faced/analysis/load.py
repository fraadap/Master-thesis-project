"""Loading of the results written by the jobs, from state directories or result archives.

Each source is either a state directory (``faced_state``), a folder containing state directories, or a zip
archive produced at the end of a notebook. Rows (one per test subject, condition and job) are de-duplicated by
their key, keeping the most recent; job records likewise.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROW_KEY = ["config", "protocol", "fold", "seed", "variant", "test_condition", "task", "subject"]


def _parse_lines(lines) -> list[dict]:
    out = []
    for line in lines:
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # truncated line (full disk during a write)
                pass
    return out


def load_results(sources) -> tuple[pd.DataFrame, list[dict]]:
    """Result rows (DataFrame) and job records (one per job) from all the sources."""
    rows, jobs = [], []
    for p in map(Path, sources):
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if re.search(r"results/rows_.*\.jsonl$", n):
                        rows += _parse_lines(io.TextIOWrapper(z.open(n)).read().splitlines())
                    elif re.search(r"results/jobs_.*\.jsonl$", n):
                        jobs += _parse_lines(io.TextIOWrapper(z.open(n)).read().splitlines())
        elif p.is_dir():
            for f in p.rglob("rows_*.jsonl"):
                rows += _parse_lines(f.read_text().splitlines())
            for f in p.rglob("jobs_*.jsonl"):
                jobs += _parse_lines(f.read_text().splitlines())
    df = pd.DataFrame(rows)
    if not df.empty:
        if "t" in df.columns:   # for equal keys the most recent row wins
            df = df.sort_values("t", na_position="first", kind="stable")
        df = df.drop_duplicates(subset=ROW_KEY, keep="last").reset_index(drop=True)
    jobs.sort(key=lambda j: (j.get("t") is not None, j.get("t") or 0))
    jobs = list({j["job_id"]: j for j in jobs}.values())
    return df, jobs


def iter_preds(sources) -> dict:
    """Window-level predictions saved by the jobs (``artifacts/preds/<job>.npz``): job id -> location."""
    best = {}
    for p in map(Path, sources):
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if re.search(r"artifacts/preds/[^/]+\.npz$", i.filename):
                        jid = Path(i.filename).stem
                        if jid not in best or i.date_time > best[jid][0]:
                            best[jid] = (i.date_time, ("zip", str(p), i.filename))
        elif p.is_dir():
            for f in p.rglob("artifacts/preds/*.npz"):
                t = tuple(__import__("time").localtime(f.stat().st_mtime)[:6])
                if f.stem not in best or t > best[f.stem][0]:
                    best[f.stem] = (t, ("file", str(f), None))
    return {jid: src for jid, (_, src) in best.items()}


def load_pred(src) -> dict:
    kind, path, member = src
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            d = np.load(io.BytesIO(z.read(member)))
            return {k: d[k] for k in d.files}
    d = np.load(path)
    return {k: d[k] for k in d.files}


def subject_scores(df, config, protocol="split_fm", cond="all", variant="base", task="emo9",
                   metric="ba_win") -> pd.Series | None:
    """Score of every test subject, averaged over seeds and folds."""
    d = df[(df.config == config) & (df.protocol == protocol) & (df.test_condition == cond)
           & (df.variant.astype(str) == variant) & (df.task == task)]
    return d.groupby("subject")[metric].mean() if not d.empty else None


def fold_scores(df, config, protocol, cond="all", variant="base", task="emo9") -> pd.DataFrame | None:
    """Ten-fold protocols: score of every subject with its subject fold, averaged over clip folds and seeds."""
    d = df[(df.config == config) & (df.protocol == protocol) & (df.task == task) & (df.variant == variant)
           & (df.test_condition == cond)]
    if d.empty:
        return None
    d = d.assign(sfold=d.fold // 3 if protocol.endswith(("_lco", "_sizematched")) else d.fold)
    return d.groupby(["subject", "sfold"]).ba_win.mean().reset_index()


SUMMARY_KEYS = ["config", "protocol", "task", "variant", "test_condition"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over the subjects of the per-subject metrics averaged over seeds and folds, with the standard
    deviation between subjects and between seeds."""
    if df.empty:
        return df
    v = df.variant.astype(str)
    df = df[~v.str.contains(r"(?:^|_)perm\d+", regex=True)]
    rows = []
    for key, g in df.groupby(SUMMARY_KEYS):
        per_subj = g.groupby("subject")[["ba_win", "ba_trial", "kappa", "f1w"]].mean()
        per_seed = g.groupby("seed")["ba_win"].mean()
        rows.append({**dict(zip(SUMMARY_KEYS, key)), "n_subjects": len(per_subj), "n_seeds": g.seed.nunique(),
                     "n_folds": g.fold.nunique(), "ba_win": per_subj.ba_win.mean(),
                     "ba_win_sd_subjects": per_subj.ba_win.std(),
                     "ba_win_sd_seeds": per_seed.std() if len(per_seed) > 1 else np.nan,
                     "ba_trial": per_subj.ba_trial.mean(), "kappa": per_subj.kappa.mean(), "f1w": per_subj.f1w.mean()})
    return pd.DataFrame(rows)
