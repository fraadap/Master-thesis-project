"""Analysis of the decoders trained on the self-report ratings.

Sources are state directories or result archives containing ``artifacts/srpreds/<job>.npz`` (trial-level
predictions) and the ratings table ``selfreport/selfreport.parquet``.

Folds are merged per seed: in leave-clip-out every (subject, clip) pair is unseen in exactly one fold (an
assertion checks it), and a seen pair takes the mean over the folds in which it is seen. The metrics are
computed on the subjects x clips matrix of each condition for every seed and averaged over the seeds;
intervals and p values are computed on the prediction averaged over the seeds.
"""
from __future__ import annotations

import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ... import stats
from .. import meta as FM
from ..splits import heldout_sets
from . import components as M
from .ratings import ITEMS
from .targets import SR_TASKS, label_matrix

JOB_RE = re.compile(r"^(?P<config>.+?)__(?P<protocol>[a-z0-9_]+?)__f(?P<fold>\d+)__s(?P<seed>\d+)__"
                    r"(?P<task>[a-z0-9_]+?)__(?P<variant>.+)$")


# ------------------------------------------------------------------ reading
def iter_npz(sources, sub: str):
    """(job_id, dict of arrays) from state directories or result archives; ``sub`` is 'srpreds' or 'preds'."""
    seen = set()
    for src in map(Path, sources):
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if f"/artifacts/{sub}/" in n and n.endswith(".npz"):
                        jid = Path(n).stem
                        if jid not in seen:
                            seen.add(jid)
                            with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as d:
                                yield jid, {k: d[k] for k in d.files}
        else:
            for f in sorted(src.rglob(f"artifacts/{sub}/*.npz")):
                if f.stem not in seen:
                    seen.add(f.stem)
                    with np.load(f, allow_pickle=False) as d:
                        yield f.stem, {k: d[k] for k in d.files}


def find_ratings(sources) -> pd.DataFrame | None:
    for src in map(Path, sources):
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if n.endswith("selfreport/selfreport.parquet"):
                        return pd.read_parquet(io.BytesIO(z.read(n)))
        else:
            for f in src.rglob("selfreport/selfreport.parquet"):
                return pd.read_parquet(f)
    return None


def parse_job(jid: str) -> dict | None:
    m = JOB_RE.match(jid)
    return {**m.groupdict(), "fold": int(m["fold"]), "seed": int(m["seed"])} if m else None


# ------------------------------------------------------------------ merging the folds
def merge_folds(recs: list[dict], key: str = "p") -> dict:
    """``recs``: [{fold, subject, clip, cond, <key>}] of one (configuration, protocol, task, variant, seed).
    Returns condition -> DataFrame(subject, clip, v) for the conditions all, seen, unseen and tk0..2."""
    by = defaultdict(list)
    for r in recs:
        for cond in np.unique(r["cond"]):
            m = r["cond"] == cond
            by[str(cond)].append(pd.DataFrame({"subject": r["subject"][m], "clip": r["clip"][m],
                                               "v": np.asarray(r[key])[m], "fold": r["fold"]}))
    out = {}
    for cond, dfs in by.items():
        df = pd.concat(dfs, ignore_index=True)
        if cond == "unseen":
            dup = df.duplicated(["subject", "clip"]).sum()
            assert dup == 0, f"unseen: {dup} (subject, clip) pairs unseen in more than one fold"
            out[cond] = df[["subject", "clip", "v"]]
        else:
            out[cond] = df.groupby(["subject", "clip"], as_index=False)["v"].mean()
    if "all" in out:      # T_k within the shared clips (same definition as the size-matched decomposition)
        for k, clips in heldout_sets().items():
            out[f"tk{k}"] = out["all"][out["all"]["clip"].isin(clips)]
    return out


def to_matrices(dfv: pd.DataFrame, Zfull: np.ndarray):
    """Matrices P and Z restricted to the subjects with a complete row and a defined rating."""
    P = dfv.pivot(index="subject", columns="clip", values="v")
    P = P.dropna(axis=0, how="any")
    Z = Zfull[P.index.to_numpy()][:, P.columns.to_numpy()]
    ok = ~np.isnan(Z).any(1)
    return P.to_numpy()[ok], Z[ok], P.index.to_numpy()[ok], P.columns.to_numpy()


def zmatrix(ratings: pd.DataFrame, item: str) -> np.ndarray:
    Z = np.full((int(ratings.subject.max()) + 1, FM.N_CLIPS), np.nan)
    Z[ratings["subject"].to_numpy(int), ratings["clip"].to_numpy(int)] = ratings[f"{item}_z"].to_numpy(float)
    return Z


# ------------------------------------------------------------------ metrics of one group
def group_metrics(P_by_seed: list[np.ndarray], Z: np.ndarray, n_boot: int = 2000, n_perm: int = 5000,
                  seed: int = 0, labels: np.ndarray | None = None) -> dict:
    per_seed = [M.all_metrics(P, Z) for P in P_by_seed]
    Pm = np.mean(P_by_seed, 0)
    out = {k: float(np.mean([d[k] for d in per_seed])) for k in M.METRICS}
    out["n_subjects"], out["n_clips"], out["n_seeds"] = int(Z.shape[0]), int(Z.shape[1]), len(P_by_seed)
    if n_boot:
        out["ci_crossed"] = M.bootstrap_ci(Pm, Z, n=n_boot, seed=seed, crossed=True)
        out["ci_subjects"] = M.bootstrap_ci(Pm, Z, n=n_boot, seed=seed + 1, crossed=False)
    if n_perm:
        out["perm"] = M.perm_test(Pm, Z, n=n_perm, seed=seed)
        rng = np.random.default_rng(seed + 2)        # null of the between-clip correlation: permuted clips
        nb = [float(M.between_clip(Pm[:, rng.permutation(Pm.shape[1])], Z)) for _ in range(min(n_perm, 2000))]
        out["p_between_clip"] = (1 + sum(v >= out["between_clip"] for v in nb)) / (1 + len(nb))
    out["ceiling_residual_share"] = float(M.anova2(Z)["share_residual"])
    if labels is not None:            # binary BA per subject: prediction = log-odds > 0
        out["ba_bin"] = float(np.nanmean([_ba(Pm[i] > 0, labels[i]) for i in range(len(Pm))]))
    return out


def _ba(pred, lab) -> float:
    lab = np.asarray(lab, float)
    ok = lab >= 0
    if ok.sum() == 0 or len(np.unique(lab[ok])) < 2:
        return np.nan
    return float(np.mean([np.mean(pred[ok][lab[ok] == k] == k) for k in (0, 1)]))


def load_sr_groups(sources) -> dict:
    """(configuration, protocol, task, variant) -> seed -> list of per-fold records."""
    groups = defaultdict(lambda: defaultdict(list))
    for jid, d in iter_npz(sources, "srpreds"):
        meta = parse_job(jid)
        if meta is None:
            continue
        groups[(meta["config"], meta["protocol"], meta["task"], meta["variant"])][meta["seed"]].append({**meta, **d})
    return groups


def analyze_sr(sources, ratings, n_boot=2000, n_perm=5000, conds=("all", "seen", "unseen"), log=print) -> list[dict]:
    """Between-clip and within-clip agreement of every self-report model, by condition."""
    out = []
    n_slots = int(ratings.subject.max()) + 1
    for (config, protocol, task, variant), by_seed in sorted(load_sr_groups(sources).items()):
        spec = SR_TASKS.get(task)
        if spec is None or spec["kind"] == "argmax8":
            continue
        Zfull = zmatrix(ratings, spec["item"])
        L = label_matrix(task, ratings, n_slots) if spec["kind"] == "bin" else None
        # only the seeds with all the folds, so that the matrices of the seeds cover the same clips
        nmax = max(len(r) for r in by_seed.values())
        incomplete = sorted(s for s, r in by_seed.items() if len(r) < nmax)
        if incomplete:
            log(f"[selfreport] {config}|{protocol}|{task}|{variant}: seeds {incomplete} have missing folds, excluded")
        by_seed = {s: r for s, r in by_seed.items() if len(r) == nmax}
        merged = {s: merge_folds(recs) for s, recs in by_seed.items()}
        perm_merged = {}
        for s, recs in by_seed.items():          # models refitted with the permuted deviations (features)
            if all("perm_p" in r for r in recs):
                K = recs[0]["perm_p"].shape[1]
                perm_merged[s] = [merge_folds([{**r, "pk": r["perm_p"][:, k]} for r in recs], key="pk")
                                  for k in range(K)]
        for cond in conds:
            mats = [to_matrices(m[cond], Zfull) for m in merged.values() if cond in m]
            if not mats:
                continue
            clips = mats[0][3]
            mats = [x for x in mats if np.array_equal(x[3], clips)]
            subj = sorted(set.intersection(*[set(x[2]) for x in mats]))
            Ps = [x[0][np.isin(x[2], subj)] for x in mats]
            Z = mats[0][1][np.isin(mats[0][2], subj)]
            lab = L[np.asarray(subj)][:, clips] if L is not None else None
            g = group_metrics(Ps, Z, n_boot, n_perm, labels=lab)
            if perm_merged:
                pv = {"resid_corr": [], "within_clip": []}
                for pm_list in perm_merged.values():
                    for pm in pm_list:
                        if cond in pm:
                            Pk, Zk, _, _ = to_matrices(pm[cond], Zfull)
                            for mname in pv:
                                pv[mname].append(float(M.METRICS[mname](Pk, Zk)))
                g["train_perm"] = {m: {"mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)),
                                       "p": (1 + sum(x >= g[m] for x in v)) / (1 + len(v)), "n": len(v)}
                                   for m, v in pv.items() if v}
            out.append({"config": config, "protocol": protocol, "task": task, "variant": variant, "cond": cond, **g})
            log(f"[selfreport] {config} {protocol} {task} {variant} {cond}: residuals {g['resid_corr']:+.3f}, "
                f"within clip {g['within_clip']:+.3f}, between clips {g['between_clip']:+.3f}")
    return out


def selfreport_tests(sr_results: list[dict], rows: pd.DataFrame | None = None, config: str = "de_asym_lr_zsub",
                     protocol: str = "lnso10_lco") -> dict:
    """Holm-corrected group of the four one-sided tests on the self-reports, with the decoder fixed before
    the analysis (DE with z-score on the ten folds): individual component of valence and of arousal on unseen
    clips, between-clip component of valence on unseen clips, rated valence against the valence of the category."""
    def get(task):
        return next((r for r in sr_results if r["config"] == config and r["protocol"] == protocol
                     and r["task"] == task and r["variant"] == "base" and r["cond"] == "unseen"), None)
    out = {}
    v, a = get("sr_val_bin"), get("sr_aro_bin")
    if v and "perm" in v:
        out["valence_within_clip_unseen"] = {"stat": v["resid_corr"], "p": v["perm"]["resid_corr"]["p"],
                                             "ci_crossed": v.get("ci_crossed", {}).get("resid_corr")}
        out["valence_between_clip_unseen"] = {"stat": v["between_clip"], "p": v["p_between_clip"],
                                              "ci_crossed": v.get("ci_crossed", {}).get("between_clip")}
    if a and "perm" in a:
        out["arousal_within_clip_unseen"] = {"stat": a["resid_corr"], "p": a["perm"]["resid_corr"]["p"],
                                             "ci_crossed": a.get("ci_crossed", {}).get("resid_corr"),
                                             "train_perm_mean": a.get("train_perm", {}).get("within_clip", {}).get("mean")}
    if rows is not None and len(rows):
        sel = (rows.config == config) & (rows.protocol == protocol) & (rows.variant == "base") & \
              (rows.test_condition == "unseen")
        sr = rows[sel & (rows.task == "sr_val_bin")].groupby("subject")["ba_win"].mean()
        cat = rows[sel & (rows.task == "val2")].groupby("subject")["ba_win"].mean()
        idx = sr.index.intersection(cat.index)
        if len(idx):
            t = stats.paired_test(sr[idx].values, cat[idx].values, alternative="greater")
            out["rated_vs_category_valence_unseen"] = {"stat": t["mean_diff"], "p": t["p"], "n": t["n"],
                                                       "ci95": t.get("ci95")}
    adj = stats.holm({k: v["p"] for k, v in out.items()})
    for k in out:
        out[k]["p_holm"] = adj[k]
    return out


def variance_components(ratings: pd.DataFrame) -> pd.DataFrame:
    """Share of the variance of every rated item due to the clip, the subject and their interaction
    (the latter also contains measurement error), on the raw ratings of the subjects with complete rows."""
    rows = []
    for it in ITEMS:
        Y = ratings.pivot(index="subject", columns="clip", values=it).dropna()
        a = M.anova2(Y.to_numpy(float))
        rows.append({"item": it, "share_clip": a["share_clip"], "share_subject": a["share_subject"],
                     "share_interaction": a["share_residual"], "icc2_k": a["icc2_k"], "n_subjects": len(Y)})
    return pd.DataFrame(rows)
