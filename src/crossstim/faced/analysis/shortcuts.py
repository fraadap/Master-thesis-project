"""Measures of the reliance on the clip: memorization with permuted labels, size-matched decomposition of the
drop from shared to unseen clips, and effects of the band and channel ablations.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ... import stats


def n_classes_of(task: str) -> int:
    """Number of classes of a task (chance is 1/K)."""
    return {"emo9": 9, "clip28": 28, "sr_argmax8": 8}.get(task, 2)


def memorization(df: pd.DataFrame, config: str, protocol: str, metric: str = "ba_win",
                 base_variant: str = "base", task: str = "emo9") -> dict:
    """Memorization and emotional gain on seen clips, per subject (mean over folds and seeds).

    memorization = BA_seen of the models with permuted labels - 1/K
    emotional gain = BA_seen (true labels) - BA_seen (permuted labels)

    Both are corrected with respect to chance. Subtracting the seen-unseen drop of the permuted models would be
    biased: with permuted labels an unseen clip tends to receive the label of the seen clips that resemble it,
    which matches its own permuted label with probability (m - 1) / (N - 1) = 2/27 for nine classes of three
    clips, below 1/K, so the accuracy of the permuted models on unseen clips falls below chance by construction.
    """
    d = df[(df.config == config) & (df.protocol == protocol) & (df.task == task)]
    if d.empty:
        return {}
    K = n_classes_of(task)

    def per_subject(sub):
        piv = sub.pivot_table(index=["subject", "fold", "seed"], columns="test_condition", values=metric)
        if not {"seen", "unseen"} <= set(piv.columns):
            return None
        return piv[["seen", "unseen"]].groupby("subject").mean()

    tv = per_subject(d[d.variant == base_variant])
    if tv is None:
        return {}
    pattern = r"perm\d+" if base_variant == "base" else re.escape(base_variant) + r"_perm\d+"
    pv = d[d.variant.str.fullmatch(pattern)]
    out = {"subjects": tv.index.tolist(), "seen_mean": float(tv["seen"].mean()),
           "unseen_mean": float(tv["unseen"].mean()), "chance": 1 / K,
           "n_perm_runs": int(pv[["variant", "seed"]].drop_duplicates().shape[0])}
    pp = per_subject(pv) if not pv.empty else None
    if pp is not None:
        pp = pp.reindex(tv.index)
        memo = pp["seen"] - 1 / K
        out.update({"seen_perm_mean": float(pp["seen"].mean()), "unseen_perm_mean": float(pp["unseen"].mean()),
                    "memorization": memo.values.tolist(), "memorization_mean": float(memo.mean()),
                    "emotion_gain": (tv["seen"] - pp["seen"]).values.tolist(),
                    "emotion_gain_mean": float((tv["seen"] - pp["seen"]).mean()),
                    "paired_corr": (tv["seen"] - tv["unseen"] - memo).values.tolist()})
    return out


def _per_subject_k(d: pd.DataFrame, cond_of_k, metric: str) -> pd.DataFrame:
    """Subjects x clip folds table, averaged over seeds and draws."""
    d = d.copy()
    d["k"] = d.apply(cond_of_k, axis=1)
    d = d[d.k.notna()]
    if d.empty:
        return pd.DataFrame()
    return d.pivot_table(index="subject", columns="k", values=metric, aggfunc="mean")


def size_decomposition(df: pd.DataFrame, config: str, base_protocol: str = "split_fm", metric: str = "ba_win",
                       task: str = "emo9") -> dict:
    """Per-subject decomposition of the drop from shared to unseen clips (mean over the clip folds k):

        BA_full - BA_unseen = (BA_full - BA_size) + (BA_size - BA_unseen)
                               amount of data       novelty of the clip

    BA_full: model with shared clips evaluated on T_k (condition ``tk{k}``); BA_size: size-matched model on T_k;
    BA_unseen: leave-clip-out model on T_k. The corrected novelty subtracts the accuracy above chance of the
    size-matched models with permuted labels: novelty - (BA_size_perm - 1/K).

    The per-subject values are stored rounded to four decimals; the summary statistics of every component are
    computed on the unrounded values.
    """
    K = n_classes_of(task)
    lco, sm = base_protocol + "_lco", base_protocol + "_sizematched"
    d = df[(df.config == config) & (df.task == task)]
    v = d.variant.astype(str)

    def k_from_cond(r):
        c = str(r.test_condition)
        return int(c[2:]) if c.startswith("tk") and c[2:].isdigit() else None

    full = _per_subject_k(d[(d.protocol == base_protocol) & (v == "base")], k_from_cond, metric)
    size = _per_subject_k(d[(d.protocol == sm) & v.str.fullmatch(r"draw\d+")], k_from_cond, metric)
    sperm = _per_subject_k(d[(d.protocol == sm) & v.str.fullmatch(r"draw\d+_perm\d+")], k_from_cond, metric)
    un = d[(d.protocol == lco) & (v == "base") & (d.test_condition == "unseen")]
    if full.empty or size.empty or un.empty:
        return {}
    unseen = _per_subject_k(un, lambda r: int(r.fold) % 3, metric)
    ks = sorted(set(full.columns) & set(size.columns) & set(unseen.columns))
    if not ks:
        return {}
    unseen_m = unseen[ks].mean(axis=1)
    subj = sorted(set(full.index) & set(size.index) & set(unseen_m.index))
    f, s_, u = full.loc[subj, ks].mean(axis=1), size.loc[subj, ks].mean(axis=1), unseen_m.loc[subj]
    comp = {"total": f - u, "data_quantity": f - s_, "novelty": s_ - u}
    out = {"subjects": subj, "folds_k": ks, "ba_full": float(f.mean()), "ba_size": float(s_.mean()),
           "ba_unseen": float(u.mean()), "chance": 1 / K}
    if not sperm.empty and set(ks) <= set(sperm.columns):
        sp_ = sperm.reindex(subj)[ks].mean(axis=1)
        comp["novelty_corr"] = comp["novelty"] - (sp_ - 1 / K)
        out["ba_size_perm"] = float(sp_.mean())
    for name, x in comp.items():
        x = x.astype(float)
        ok = x.notna()
        out[name] = {"per_subject": np.round(x.values, 4).tolist(),
                     **stats.paired_test(x[ok].values, np.zeros(int(ok.sum())))}
    return out


ABLATIONS = {
    "bp4_30": r"bp4-30", "border8": r"noborder8", "bp4_30_border8": r"bp4-30_noborder8",
    "rand8": r"norand8d\d+", "bp4_30_rand8": r"bp4-30_norand8d\d+", "bp4_47": r"bp4-47", "bp0_30": r"bp0-30",
    "bp0_4": r"bp0-4", "bp1_47": r"bp1-47", "bp2_47": r"bp2-47",
    "frontal4": r"nofrontal4", "temporal4": r"notemporal4", "rand4": r"norand4d\d+",
}


def ablation_scores(df: pd.DataFrame, config: str, protocol: str = "split_fm", metric: str = "ba_win",
                    task: str = "emo9") -> dict:
    """Per-subject scores with all channels on the full band and under every ablation (random draws averaged),
    aligned on the subjects of the full band."""
    d = df[(df.config == config) & (df.protocol == protocol) & (df.task == task) & (df.test_condition == "all")]
    if d.empty:
        return {}
    full = d[d.variant == "base"].groupby("subject")[metric].mean()
    if full.empty:
        return {}
    out = {"full": full}
    for name, pattern in ABLATIONS.items():
        x = d[d.variant.astype(str).str.fullmatch(pattern)]
        if not x.empty:
            out[name] = x.groupby("subject")[metric].mean().reindex(full.index)
    return out
