"""Tables and statistical tests of the FACED benchmark (Chapters 5 and 6 of the thesis).

Conventions. Balanced accuracy is computed over the windows of each test subject, averaged over folds and
seeds for every subject, then over subjects. With the 23 test subjects of the published split, intervals are
bootstrap intervals over subjects and comparisons use the Wilcoxon signed-rank test (or the exact sign-flipping
test below 20 subjects). On the ten subject folds that cover all 123 subjects, the tests use the corrected
resampled t-test on the ten fold means, each subject being first averaged over the clip folds and the seeds,
and the intervals come from a hierarchical bootstrap over folds and subjects with 10,000 replicates. Every
bootstrap starts from a new generator with the same seed, so each interval can be recomputed on its own; as a
Monte Carlo estimate it can differ in the third decimal from the values printed in the thesis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ... import stats
from ..splits import make_split
from .load import fold_scores, subject_scores, summarize
from .shortcuts import ablation_scores, memorization, size_decomposition

CHANCE = {"emo9": 1 / 9, "val2": 0.5, "clip28": 1 / 28, "sr_val_bin": 0.5, "sr_aro_bin": 0.5,
          "sr_val_bintr": 0.5, "sr_argmax8": 1 / 8}
BOOT_SEED, N_BOOT = 20261222, 10_000
VALIDATION_SUBJECTS = set(range(80, 100))   # validation subjects of the published split (81-100)
NAMES = {
    "const_majority": "Majority class", "de_asym_lr": "DE", "de_asym_lr_zsub": "DE + z-score",
    "tsception_ding_ea": "TSception + EA (original, 10 s)", "tsception_ea": "TSception + EA (tuned, 6 s)",
    "tsception_noalign": "TSception (tuned, 6 s)", "eegnet_lawhern_ea": "EEGNet + EA (original, 10 s)",
    "eegnet_lawhern": "EEGNet (original, 10 s)", "eegnet_ea": "EEGNet + EA (tuned, 4 s)", "reve_base": "REVE",
    "reve_base_lora16": "REVE (LoRA)", "cbramod_ft_official": "CBraMod", "cbramod_lora_r2": "CBraMod (LoRA)",
}
DECODERS_23 = ["de_asym_lr", "de_asym_lr_zsub", "tsception_ding_ea", "tsception_ea", "eegnet_lawhern_ea", "eegnet_ea",
               "reve_base", "cbramod_ft_official", "cbramod_lora_r2"]
DECODERS_123 = ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official",
                "cbramod_lora_r2"]


def name(config: str) -> str:
    return NAMES.get(config, config)


def _rng():
    return np.random.default_rng(BOOT_SEED)


def vs_chance(s: pd.Series, chance: float) -> dict:
    """One-sided paired test of the subject scores against chance, with the bootstrap interval of the mean."""
    r = stats.paired_test(s.values, np.full(len(s), chance), alternative="greater")
    return {"mean": float(s.mean()), "ci_low": r["ci95"][0] + chance, "ci_high": r["ci95"][1] + chance,
            "p": r["p"], "n": len(s)}


def paired(a: pd.Series | None, b: pd.Series | None, alternative: str = "two-sided") -> dict | None:
    if a is None or b is None:
        return None
    idx = a.index.intersection(b.index)
    return stats.paired_test(a[idx].values, b[idx].values, alternative=alternative) if len(idx) else None


# ---------------------------------------------------------------- ten subject folds
def fold_sizes(protocol: str = "lnso10_lco", keep=None) -> tuple[float, float]:
    """Average numbers of training (validation excluded) and test subjects per subject fold."""
    keep = set(range(123)) if keep is None else set(keep)
    n1, n2 = [], []
    for k in range(10):
        sp = make_split(protocol, k * 3 if protocol.endswith(("_lco", "_sizematched")) else k)
        k2 = len([s for s in sp.test_subjects if s in keep])
        if k2:
            n1.append(len(sp.train_subjects))
            n2.append(k2)
    return float(np.mean(n1)), float(np.mean(n2))


def tenfold(x: pd.DataFrame, alternative: str = "two-sided", protocol: str = "lnso10_lco", keep=None) -> dict:
    """Corrected resampled t-test and hierarchical bootstrap on a table with columns subject, sfold and v."""
    if keep is not None:
        x = x[x.subject.isin(keep)]
    n1, n2 = fold_sizes(protocol, keep)
    t = stats.corrected_resampled_t(x.groupby("sfold").v.mean().values, n1, n2, alternative)
    lo, hi = stats.hierarchical_bootstrap([g.v.values for _, g in x.groupby("sfold")], N_BOOT, _rng())
    return {"mean": float(x.v.mean()), "ci_low": lo, "ci_high": hi, "t": t["t"], "df": t["df"], "p": t["p"],
            "n": int(x.subject.nunique())}


def tenfold_vs_chance(df, config, cond, task="emo9", protocol="lnso10_lco", keep=None) -> dict | None:
    s = fold_scores(df, config, protocol, cond, task=task)
    if s is None:
        return None
    ch = CHANCE[task]
    r = tenfold(s.assign(v=s.ba_win - ch), "greater", protocol, keep)
    return {**r, "mean": r["mean"] + ch, "ci_low": r["ci_low"] + ch, "ci_high": r["ci_high"] + ch}


def tenfold_paired(df, a, b, cond="unseen", task="emo9", protocol="lnso10_lco", variant_a="base",
                   variant_b="base", keep=None) -> dict | None:
    sa = fold_scores(df, a, protocol, cond, variant=variant_a, task=task)
    sb = fold_scores(df, b, protocol, cond, variant=variant_b, task=task)
    if sa is None or sb is None:
        return None
    x = sa.merge(sb, on=["subject", "sfold"])
    return tenfold(x.assign(v=x.ba_win_x - x.ba_win_y), "two-sided", protocol, keep)


def with_holm(rows: list[dict], key: str = "p") -> pd.DataFrame:
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = stats.holm(out[key].values)
    return out


# ================================================================ Chapter 5
def reproduction(jobs: list[dict]) -> pd.DataFrame:
    """Pooled balanced accuracy over all the test windows of the published split, for every seed, as in the
    official evaluations (on this split it equals the balanced accuracy averaged over subjects)."""
    rows = []
    for cfg, ref, groups in (("cbramod_ft_official", 0.5509, [("3 seeds", None)]),
                             ("reve_base", 0.5646, [("seeds 42-46", range(42, 47)), ("seeds 42-51", range(42, 52))])):
        v = {int(j["job_id"].split("__")[3][1:]): j["pooled_all"]["ba_win"] for j in jobs
             if j.get("config") == cfg and "__split_fm__" in j["job_id"] and j["job_id"].endswith("__emo9__base")
             and "pooled_all" in j}
        for label, seeds in groups:
            x = [v[s] for s in sorted(v) if seeds is None or s in seeds]
            if x:
                rows.append({"model": cfg, "seeds": label, "per_seed": [round(a, 4) for a in x],
                             "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
                             "published": ref})
    return pd.DataFrame(rows)


def seed_variability(df: pd.DataFrame) -> pd.DataFrame:
    """Standard deviation between seeds of the mean balanced accuracy, for every configuration and protocol."""
    s = summarize(df[df.task == "emo9"])
    return s[s.n_seeds > 1][["config", "protocol", "variant", "test_condition", "n_seeds", "ba_win", "ba_win_sd_seeds"]]


def without_validation_subjects(df: pd.DataFrame) -> pd.DataFrame:
    """Ten-fold estimates on unseen clips with and without the 20 validation subjects of the published split,
    on which the hyperparameters were selected."""
    rows = []
    keep103 = set(range(123)) - VALIDATION_SUBJECTS
    for c in DECODERS_123:
        for cond in ("seen", "unseen"):
            a, b = tenfold_vs_chance(df, c, cond), tenfold_vs_chance(df, c, cond, keep=keep103)
            if a and b:
                rows.append({"decoder": name(c), "condition": cond, "ba_123": a["mean"], "ba_103": b["mean"],
                             "p_123": a["p"], "p_103": b["p"]})
    return pd.DataFrame(rows)


# ================================================================ Section 6.2.1 shared clips
def shared_clips(df: pd.DataFrame) -> pd.DataFrame:
    """Nine-class performance with shared clips on the 23 test subjects."""
    s = summarize(df)
    s = s[(s.protocol == "split_fm") & (s.task == "emo9") & (s.variant == "base") & (s.test_condition == "all")]
    order = ["const_majority", "de_asym_lr", "de_asym_lr_zsub", "tsception_ding_ea", "tsception_ea", "eegnet_lawhern_ea",
             "eegnet_ea", "reve_base", "reve_base_lora16", "cbramod_ft_official", "cbramod_lora_r2"]
    s = s.set_index("config").reindex([c for c in order if c in set(s.config)]).reset_index()
    s.insert(0, "model", s.config.map(name))
    return s[["model", "config", "ba_win", "ba_trial", "kappa", "f1w", "n_subjects", "n_seeds"]]


def lora_vs_official(df: pd.DataFrame) -> dict | None:
    return paired(subject_scores(df, "cbramod_lora_r2"), subject_scores(df, "cbramod_ft_official"))


# ================================================================ Section 6.2.2 unseen clips
def unseen_clips_23(df: pd.DataFrame) -> pd.DataFrame:
    """Seen and unseen clips with the 23 test subjects; interval and one-sided Wilcoxon test against chance."""
    rows = []
    for c in DECODERS_23:
        seen, un = subject_scores(df, c, "split_fm_lco", "seen"), subject_scores(df, c, "split_fm_lco", "unseen")
        if seen is None or un is None:
            continue
        r = vs_chance(un, CHANCE["emo9"])
        rows.append({"model": name(c), "config": c, "seen": float(seen.mean()), "unseen": r["mean"],
                     "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p": r["p"], "n": r["n"]})
    return pd.DataFrame(rows)


def unseen_clips_123(df: pd.DataFrame, keep=None) -> pd.DataFrame:
    """Seen and unseen clips with all 123 subjects; one-sided corrected t-test against chance on unseen clips,
    with the Holm correction over the six decoders."""
    rows = []
    for c in DECODERS_123:
        seen, un = tenfold_vs_chance(df, c, "seen", keep=keep), tenfold_vs_chance(df, c, "unseen", keep=keep)
        if seen and un:
            rows.append({"model": name(c), "config": c, "seen": seen["mean"], "seen_ci_low": seen["ci_low"],
                         "seen_ci_high": seen["ci_high"], "unseen": un["mean"], "ci_low": un["ci_low"],
                         "ci_high": un["ci_high"], "t": un["t"], "p": un["p"], "n": un["n"]})
    return with_holm(rows)


PAIRS_123 = [("de_asym_lr_zsub", "tsception_ea"), ("de_asym_lr_zsub", "reve_base"), ("de_asym_lr_zsub", "cbramod_lora_r2"),
             ("de_asym_lr_zsub", "cbramod_ft_official"), ("tsception_ea", "reve_base"), ("reve_base", "cbramod_lora_r2"),
             ("reve_base", "cbramod_ft_official"), ("cbramod_ft_official", "cbramod_lora_r2")]
PAIRS_123 += [(a, "eegnet_lawhern_ea") for a in ("de_asym_lr_zsub", "tsception_ea", "reve_base", "cbramod_lora_r2",
                                                 "cbramod_ft_official")]


def unseen_pairs_123(df: pd.DataFrame, keep=None) -> pd.DataFrame:
    """Paired comparisons of the decoders on unseen clips with 123 subjects, Holm over the 13 pairs."""
    rows = []
    for a, b in PAIRS_123:
        r = tenfold_paired(df, a, b, keep=keep)
        if r:
            rows.append({"pair": f"{name(a)} - {name(b)}", "diff_points": 100 * r["mean"], "ci_low": 100 * r["ci_low"],
                         "ci_high": 100 * r["ci_high"], "t": r["t"], "p": r["p"]})
    return with_holm(rows)


def smallest_detectable_difference(df: pd.DataFrame, keep=None) -> dict:
    """Smallest difference detectable with power 0.8 by the corrected test, on the pair TSception - DE of the
    ten folds with shared clips: (t_0.975 + t_0.80) * sqrt((1/J + n2/n1) var(d_k))."""
    a, b = fold_scores(df, "tsception_ea", "lnso10"), fold_scores(df, "de_asym_lr", "lnso10")
    x = a.merge(b, on=["subject", "sfold"])
    if keep is not None:
        x = x[x.subject.isin(keep)]
    dk = (x.ba_win_x - x.ba_win_y).groupby(x.sfold).mean()
    n1, n2 = fold_sizes("lnso10", keep)
    se = np.sqrt(dk.var(ddof=1) * (1 / len(dk) + n2 / n1))
    k = sps.t.ppf(0.975, len(dk) - 1) + sps.t.ppf(0.80, len(dk) - 1)
    return {"J": len(dk), "n_train": n1, "n_test": n2, "difference": float(k * se)}


def share_above_chance(df: pd.DataFrame) -> pd.DataFrame:
    """Share of the 123 subjects above chance on seen and unseen clips."""
    rows = []
    for c in DECODERS_123:
        for cond in ("seen", "unseen"):
            s = subject_scores(df, c, "lnso10_lco", cond)
            if s is not None:
                rows.append({"decoder": name(c), "condition": cond, "n": len(s), "mean": float(s.mean()),
                             "median": float(s.median()), "share_above_chance": float((s > CHANCE["emo9"]).mean())})
    return pd.DataFrame(rows)


def subject_groups(df: pd.DataFrame, cut: int = 61) -> pd.DataFrame:
    """Accuracy of the two groups of subjects of FACED (subjects 1-61 and 62-123, recorded in two periods):
    Mann-Whitney test between the groups and Holm over the decoders for every protocol and condition."""
    rows = []
    rng = _rng()
    d = df[(df.task == "emo9") & (df.variant == "base") & (
        ((df.protocol == "lnso10_lco") & df.test_condition.isin(["seen", "unseen"])) |
        ((df.protocol == "lnso10") & (df.test_condition == "all")))]
    for (c, p), g in d.groupby(["config", "protocol"]):
        if g.subject.nunique() < 100 or c == "const_majority":
            continue
        per = g.groupby(["subject", "test_condition"]).ba_win.mean().unstack()
        for cond in per.columns:
            v = per[cond].dropna()
            first, second = v[v.index < cut].values, v[v.index >= cut].values
            p_mw = sps.mannwhitneyu(first, second, alternative="two-sided").pvalue
            rows.append({"decoder": name(c), "config": c, "protocol": p, "condition": cond,
                         "mean_1_61": float(first.mean()), "mean_62_123": float(second.mean()),
                         "ci_1_61": stats.bootstrap_ci(first, N_BOOT, rng), "ci_62_123": stats.bootstrap_ci(second, N_BOOT, rng),
                         "diff_points": 100 * float(first.mean() - second.mean()), "p": float(p_mw)})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, g in out.groupby(["protocol", "condition"]):
        out.loc[g.index, "p_holm"] = stats.holm(g.p.values)
    return out


# ================================================================ Section 6.2.3 what the accuracy on seen clips is made of
DECOMPOSITION_DECODERS = ["de_asym_lr_zsub", "tsception_ea", "tsception_ding_ea", "eegnet_lawhern_ea", "cbramod_lora_r2",
                          "reve_base"]


def memorization_23(df: pd.DataFrame) -> pd.DataFrame:
    """Memorization (seen clips, permuted labels, above chance), emotional gain (true minus permuted labels,
    one-sided test above zero, Holm over the six decoders) and accuracy above chance on unseen clips, in points."""
    rows = []
    for c in DECOMPOSITION_DECODERS:
        d = memorization(df, c, "split_fm_lco")
        if "memorization" not in d:
            continue
        gain = np.array(d["emotion_gain"], float)
        r = stats.paired_test(gain, np.zeros_like(gain), alternative="greater")
        per_perm = df[(df.config == c) & (df.protocol == "split_fm_lco") & (df.task == "emo9")
                      & df.variant.str.fullmatch(r"perm\d+") & (df.test_condition == "seen")].groupby("variant").ba_win.mean()
        rows.append({"model": name(c), "config": c, "n_permutations": d["n_perm_runs"],
                     "memorization_points": 100 * d["memorization_mean"],
                     "emotion_gain_points": 100 * r["mean_diff"], "gain_ci_low": 100 * r["ci95"][0],
                     "gain_ci_high": 100 * r["ci95"][1], "p": r["p"],
                     "unseen_above_chance_points": 100 * (d["unseen_mean"] - CHANCE["emo9"]),
                     "sd_between_permutations": float(per_perm.std(ddof=1)) if len(per_perm) > 1 else np.nan})
    return with_holm(rows)


def memorization_123(df: pd.DataFrame, keep=None) -> pd.DataFrame:
    """Memorization and emotional gain with 123 subjects (corrected t-test, Holm over the three decoders)."""
    rows = []
    for c in ("de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea"):
        seen = fold_scores(df, c, "lnso10_lco", "seen")
        d = df[(df.config == c) & (df.protocol == "lnso10_lco") & (df.task == "emo9")
               & df.variant.str.fullmatch(r"perm\d+") & (df.test_condition == "seen")]
        if seen is None or d.empty:
            continue
        pm = d.assign(sfold=d.fold // 3).groupby(["subject", "sfold"]).ba_win.mean().reset_index()
        m = tenfold(pm.assign(v=pm.ba_win - CHANCE["emo9"]), "greater", keep=keep)
        x = seen.merge(pm, on=["subject", "sfold"])
        g = tenfold(x.assign(v=x.ba_win_x - x.ba_win_y), "greater", keep=keep)
        rows.append({"model": name(c), "n_permutations": d.variant.nunique(),
                     "memorization_points": 100 * m["mean"], "p_memorization": m["p"],
                     "emotion_gain_points": 100 * g["mean"], "p": g["p"]})
    out = with_holm(rows)
    if len(out):
        out["p_holm_memorization"] = stats.holm(out.p_memorization.values)
    return out


def clip_identity(df: pd.DataFrame) -> pd.DataFrame:
    """Balanced accuracy in recognizing which of the 28 clips a test subject is watching (published split),
    next to the balanced accuracy on the emotion of seen clips (leave-clip-out)."""
    rows = []
    for c in ("de_asym_lr_zsub", "tsception_ding_ea", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official"):
        s = subject_scores(df, c, task="clip28")
        e = subject_scores(df, c, "split_fm_lco", "seen")
        if s is not None:
            m, h = stats.t_interval(s)
            me, he = stats.t_interval(e) if e is not None else (np.nan, np.nan)
            rows.append({"model": name(c), "clip_identity": m, "clip_identity_half_ci": h,
                         "emotion_seen": me, "emotion_seen_half_ci": he})
    return pd.DataFrame(rows)


LADDER_STEPS = [("same subject, same clip", "split_fm_within", "all"), ("other subjects, shared clips", "split_fm", "all"),
                ("other subjects, unseen clips", "split_fm_lco", "unseen")]


def protocol_ladder(df: pd.DataFrame) -> pd.DataFrame:
    """The three protocols on the same 23 test subjects, with the gains of having seen the subject and the clip."""
    rows = []
    for c in ("de_asym_lr_zsub", "tsception_ding_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official"):
        v = [subject_scores(df, c, p, cond) for _, p, cond in LADDER_STEPS]
        if any(x is None for x in v):
            continue
        m = [float(x.mean()) for x in v]
        rows.append({"model": name(c), "seen_subject": m[0], "shared_clips": m[1], "unseen_clips": m[2],
                     "gain_of_subject_points": 100 * (m[0] - m[1]), "gain_of_clip_points": 100 * (m[1] - m[2])})
    return pd.DataFrame(rows)


SIZE_DECODERS = ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_lora_r2"]


def size_matched_23(df: pd.DataFrame) -> pd.DataFrame:
    """Decomposition of the drop from shared to unseen clips at matched training size, 23 subjects; Wilcoxon test
    of the corrected novelty and Holm over the five decoders."""
    rows = []
    for c in SIZE_DECODERS:
        d = size_decomposition(df, c, "split_fm")
        if "novelty_corr" not in d:
            continue
        x = d["novelty_corr"]
        rows.append({"model": name(c), "all_clips": d["ba_full"], "matched_size": d["ba_size"], "unseen": d["ba_unseen"],
                     "matched_size_permuted": d["ba_size_perm"], "amount_points": 100 * d["data_quantity"]["mean_diff"],
                     "novelty_points": 100 * d["novelty"]["mean_diff"],
                     "novelty_share": d["novelty"]["mean_diff"] / d["total"]["mean_diff"],
                     "novelty_corr_points": 100 * x["mean_diff"], "ci_low": 100 * x["ci95"][0],
                     "ci_high": 100 * x["ci95"][1], "p": x["p"]})
    return with_holm(rows)


def size_matched_123(df: pd.DataFrame) -> pd.DataFrame:
    """The same decomposition with 123 subjects: corrected t-test on the per-subject corrected novelty."""
    sps_ = [make_split("lnso10_sizematched", 3 * k) for k in range(10)]
    sfold = {s: k for k, sp in enumerate(sps_) for s in sp.test_subjects}
    n1 = float(np.mean([len(sp.train_subjects) for sp in sps_]))
    n2 = float(np.mean([len(sp.test_subjects) for sp in sps_]))
    rows = []
    for c in ("de_asym_lr_zsub", "tsception_ea"):
        d = size_decomposition(df, c, "lnso10")
        if "novelty_corr" not in d:
            continue
        v = pd.Series(d["novelty_corr"]["per_subject"], index=d["subjects"])
        x = pd.DataFrame({"subject": v.index, "sfold": [sfold[s] for s in v.index], "v": v.values})
        t = stats.corrected_resampled_t(x.groupby("sfold").v.mean().values, n1, n2)
        lo, hi = stats.hierarchical_bootstrap([g.v.values for _, g in x.groupby("sfold")], N_BOOT, _rng())
        rows.append({"model": name(c), "all_clips": d["ba_full"], "matched_size": d["ba_size"], "unseen": d["ba_unseen"],
                     "matched_size_permuted": d["ba_size_perm"], "amount_points": 100 * d["data_quantity"]["mean_diff"],
                     "novelty_points": 100 * d["novelty"]["mean_diff"], "novelty_corr_points": 100 * x.v.mean(),
                     "ci_low": 100 * lo, "ci_high": 100 * hi, "t": t["t"], "p": t["p"]})
    return with_holm(rows)


# ================================================================ Section 6.2.4 where the clip signature lies
BAND_DECODERS = ["cbramod_lora_r2", "reve_base", "eegnet_lawhern_ea", "tsception_ea"]
BAND_VARIANTS = {"full band": "base", "high-pass 1 Hz": "bp1-47", "high-pass 2 Hz": "bp2-47", "high-pass 4 Hz": "bp4-47",
                 "0-4 Hz only": "bp0-4", "0-30 Hz only": "bp0-30", "4-30 Hz only": "bp4-30"}


def band_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Balanced accuracy with shared clips after band filtering, and the share of the drop at 4 Hz that happens
    below 1 Hz."""
    rows = []
    for c in BAND_DECODERS:
        r = {"model": name(c)}
        for label, v in BAND_VARIANTS.items():
            s = subject_scores(df, c, variant=v)
            r[label] = float(s.mean()) if s is not None else np.nan
        if np.isfinite([r["full band"], r["high-pass 1 Hz"], r["high-pass 4 Hz"]]).all():
            r["share_of_drop_below_1hz"] = (r["full band"] - r["high-pass 1 Hz"]) / (r["full band"] - r["high-pass 4 Hz"])
        rows.append(r)
    return pd.DataFrame(rows)


def unseen_above_4hz(df: pd.DataFrame) -> pd.DataFrame:
    """Unseen clips after removing the activity below 4 Hz, against the full band."""
    rows = []
    for c in ("eegnet_lawhern_ea", "cbramod_lora_r2"):
        a = subject_scores(df, c, "split_fm_lco", "unseen", variant="bp4-47")
        b = subject_scores(df, c, "split_fm_lco", "unseen")
        r = paired(a, b)
        if r:
            rows.append({"model": name(c), "unseen_4_47hz": float(a.mean()), "unseen_full": float(b.mean()), "p": r["p"]})
    return pd.DataFrame(rows)


def channel_ablations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Removal of the eight border channels against eight random channels in symmetric pairs, on the full band
    and between 4 and 30 Hz; the tests compare each condition with its reference and the border with the random
    channels between 4 and 30 Hz."""
    table, tests = [], []
    for c in ("cbramod_lora_r2", "eegnet_lawhern_ea", "reve_base", "tsception_ea"):
        a = ablation_scores(df, c)
        if not a:
            continue
        r = {"model": name(c)}
        for label, key in (("all channels, full band", "full"), ("without border, full band", "border8"),
                           ("without random 8, full band", "rand8"), ("all channels, 4-30 Hz", "bp4_30"),
                           ("without border, 4-30 Hz", "bp4_30_border8"), ("without random 8, 4-30 Hz", "bp4_30_rand8"),
                           ("without frontal 4", "frontal4"), ("without temporal 4", "temporal4"),
                           ("without random 4", "rand4")):
            r[label] = float(a[key].mean()) if key in a else np.nan
        table.append(r)
        for label, x, y in (("border, full band", "border8", "full"), ("random 8, full band", "rand8", "full"),
                            ("4-30 Hz", "bp4_30", "full"), ("border, 4-30 Hz", "bp4_30_border8", "bp4_30"),
                            ("random 8, 4-30 Hz", "bp4_30_rand8", "bp4_30"),
                            ("random minus border, 4-30 Hz", "bp4_30_rand8", "bp4_30_border8")):
            if x in a and y in a:
                t = stats.paired_test(a[x].values, a[y].values)
                tests.append({"model": name(c), "contrast": label, "diff_points": 100 * t["mean_diff"],
                              "ci_low": 100 * t["ci95"][0], "ci_high": 100 * t["ci95"][1], "p": t["p"]})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm_model"] = np.nan
        for _, g in tests.groupby("model"):
            tests.loc[g.index, "p_holm_model"] = stats.holm(g.p.values)
    return pd.DataFrame(table), tests


WINDOW_CONFIGS = {"de_asym_lr_zsub": {2: "de_asym_lr_zsub_w2", 4: "de_asym_lr_zsub_w4", 10: "de_asym_lr_zsub"},
                  "tsception_ding_ea": {2: "tsception_ding_ea_w2", 4: "tsception_ding_ea_w4", 10: "tsception_ding_ea"},
                  "eegnet_lawhern_ea": {4: "eegnet_lawhern_ea_w4", 10: "eegnet_lawhern_ea"},
                  "reve_base": {4: "reve_base_w4", 10: "reve_base"},
                  "cbramod_ft_official": {4: "cbramod_ft_official_w4", 10: "cbramod_ft_official"}}


def window_length(df: pd.DataFrame) -> pd.DataFrame:
    """Seen and unseen clips with windows of 2, 4 and 10 s (leave-clip-out, 23 subjects)."""
    rows = []
    for base, by_len in WINDOW_CONFIGS.items():
        for length, c in by_len.items():
            for cond in ("seen", "unseen"):
                s = subject_scores(df, c, "split_fm_lco", cond)
                if s is not None:
                    rows.append({"model": name(base), "window_s": length, "condition": cond, "ba": float(s.mean())})
    return pd.DataFrame(rows).pivot_table(index="model", columns=["condition", "window_s"], values="ba")


# ================================================================ Section 6.2.5 pretraining and alignment
def best_by_validation(jobs: list[dict], configs: list[str], protocol: str = "split_fm") -> str | None:
    """Configuration with the best mean validation metric (base jobs, nine classes)."""
    sc = {}
    for j in jobs:
        if j.get("config") in configs and f"__{protocol}__" in j["job_id"] and j["job_id"].endswith("__emo9__base") \
                and "val_best" in j:
            sc.setdefault(j["config"], []).append(j["val_best"])
    return max(sc, key=lambda c: np.mean(sc[c])) if sc else None


def pretraining_recipes(jobs: list[dict]) -> tuple[str, str]:
    """For each initialization, the recipe with the best validation metric."""
    pre = best_by_validation(jobs, ["cbramod_ft_official", "cbramod_ft_official_warmup"]) or "cbramod_ft_official"
    scr = best_by_validation(jobs, ["cbramod_scratch_ft", "cbramod_scratch_ft_warmup"]) or "cbramod_scratch_ft_warmup"
    return pre, scr


def pretraining(df: pd.DataFrame, jobs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Effect of pretraining on CBraMod with 23 test subjects: the two initializations with the recipes selected
    on the validation set, the official recipe with the warm-up and the two-phase recipe."""
    pre, scr = pretraining_recipes(jobs)
    conds = {"shared": ("split_fm", "all"), "seen": ("split_fm_lco", "seen"), "unseen": ("split_fm_lco", "unseen")}
    rows = []
    for label, c in (("Pretrained, official recipe", "cbramod_ft_official"),
                     ("Random, official recipe with warm-up", "cbramod_scratch_ft_warmup"),
                     ("Pretrained, official recipe with warm-up", "cbramod_ft_official_warmup"),
                     ("Pretrained, two-phase recipe", "cbramod_twophase_pre"),
                     ("Random, official recipe", "cbramod_scratch_ft")):
        r = {"initialization and recipe": label}
        for k, (p, cond) in conds.items():
            s = subject_scores(df, c, p, cond)
            r[k] = float(s.mean()) if s is not None else np.nan
        rows.append(r)
    diffs = []
    for k, (p, cond) in conds.items():
        t = paired(subject_scores(df, pre, p, cond), subject_scores(df, scr, p, cond))
        if t:
            diffs.append({"condition": k, "pair": f"{pre} - {scr}", "diff_points": 100 * t["mean_diff"],
                          "ci_low": 100 * t["ci95"][0], "ci_high": 100 * t["ci95"][1], "p": t["p"]})
    t = paired(subject_scores(df, "cbramod_ft_official_warmup"), subject_scores(df, "cbramod_ft_official"))
    if t:
        diffs.append({"condition": "shared", "pair": "warm-up cost for the pretrained weights",
                      "diff_points": 100 * t["mean_diff"], "ci_low": 100 * t["ci95"][0], "ci_high": 100 * t["ci95"][1],
                      "p": t["p"]})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def planned_comparisons(df: pd.DataFrame, jobs: list[dict], best: str = "cbramod_lora_r2") -> dict:
    """The two groups of comparisons fixed before the analysis, each with the Holm correction over its four tests.

    Benchmark: pretraining with shared clips (two initializations with the recipes selected on validation),
    Euclidean alignment of TSception, corrected novelty of the size-matched protocol on the best model, border
    against random channels between 4 and 30 Hz on the best model.
    Extensions: pretraining on unseen clips, two-phase CBraMod above chance on unseen clips, REVE above chance on
    unseen clips, dependence of REVE on the content outside 4-30 Hz.
    """
    pre, scr = pretraining_recipes(jobs)
    first = {}
    r = paired(subject_scores(df, pre), subject_scores(df, scr))
    if r:
        first["pretraining, shared clips"] = r
    r = paired(subject_scores(df, "tsception_ea"), subject_scores(df, "tsception_noalign"))
    if r:
        first["Euclidean alignment, TSception"] = r
    dec = size_decomposition(df, best, "split_fm")
    if "novelty_corr" in dec:
        c = np.array(dec["novelty_corr"]["per_subject"], float)
        c = c[~np.isnan(c)]
        first["corrected novelty, size-matched"] = stats.paired_test(c, np.zeros_like(c))
    a = ablation_scores(df, best)
    if "bp4_30_rand8" in a and "bp4_30_border8" in a:
        first["border against random channels, 4-30 Hz"] = stats.paired_test(a["bp4_30_rand8"].values,
                                                                             a["bp4_30_border8"].values)
    second = {}
    r = paired(subject_scores(df, pre, "split_fm_lco", "unseen"), subject_scores(df, scr, "split_fm_lco", "unseen"))
    if r:
        second["pretraining, unseen clips"] = r
    for label, c in (("two-phase CBraMod above chance, unseen clips", "cbramod_twophase_pre"),
                     ("REVE above chance, unseen clips", "reve_base")):
        s = subject_scores(df, c, "split_fm_lco", "unseen")
        if s is not None:
            second[label] = stats.paired_test(s.values, np.full(len(s), CHANCE["emo9"]), alternative="greater")
    r = paired(subject_scores(df, "reve_base"), subject_scores(df, "reve_base", variant="bp4-30"), alternative="greater")
    if r:
        second["REVE outside 4-30 Hz"] = r
    for group in (first, second):
        for k, p in stats.holm({k: v["p"] for k, v in group.items()}).items():
            group[k]["p_holm"] = p
    return {"benchmark": first, "extensions": second}


ALIGNMENT_PAIRS = [("Differential entropy: per-subject z-score", "de_asym_lr_zsub", "de_asym_lr"),
                   ("TSception: Euclidean alignment", "tsception_ea", "tsception_noalign"),
                   ("EEGNet: Euclidean alignment", "eegnet_lawhern_ea", "eegnet_lawhern"),
                   ("CBraMod: per-subject z-score", "cbramod_lora_r2_zsub", "cbramod_lora_r2"),
                   ("CBraMod: Euclidean alignment", "cbramod_lora_r2_ea", "cbramod_lora_r2"),
                   ("REVE: per-subject z-score", "reve_base_zsub", "reve_base"),
                   ("REVE: Euclidean alignment", "reve_base_ea", "reve_base")]


def alignment_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Paired change of the balanced accuracy with shared clips when per-subject alignment is added."""
    rows = []
    for label, a, b in ALIGNMENT_PAIRS:
        t = paired(subject_scores(df, a), subject_scores(df, b))
        if t:
            rows.append({"alignment": label, "diff_points": 100 * t["mean_diff"], "ci_low": 100 * t["ci95"][0],
                         "ci_high": 100 * t["ci95"][1], "p": t["p"]})
    return pd.DataFrame(rows)


def alignment_seen_unseen(df: pd.DataFrame) -> pd.DataFrame:
    """Where the alignment helps: seen and unseen clips with and without it, and the per-subject batch
    normalization statistics of TSception (n0 chosen on the validation subjects)."""
    rows = []
    for label, a, b in (("EEGNet: Euclidean alignment", "eegnet_lawhern_ea", "eegnet_lawhern"),
                        ("DE: per-subject z-score", "de_asym_lr_zsub", "de_asym_lr"),
                        ("CBraMod (LoRA): Euclidean alignment", "cbramod_lora_r2_ea", "cbramod_lora_r2")):
        for cond in ("seen", "unseen"):
            sa, sb = subject_scores(df, a, "split_fm_lco", cond), subject_scores(df, b, "split_fm_lco", cond)
            t = paired(sa, sb)
            if t:
                rows.append({"method": label, "condition": cond, "with": float(sa.mean()), "without": float(sb.mean()),
                             "p": t["p"]})
    sa = subject_scores(df, "tsception_ea_bnalpha", "split_fm_lco", "unseen", variant="bnalpha_session_n0sel")
    sb = subject_scores(df, "tsception_ea", "split_fm_lco", "unseen")
    t = paired(sa, sb)
    if t:
        rows.append({"method": "TSception: batch normalization statistics", "condition": "unseen",
                     "with": float(sa.mean()), "without": float(sb.mean()), "p": t["p"]})
    return pd.DataFrame(rows)


def seen_only_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-subject statistics estimated on the seen clips only (or on the neutral clips seen in training), against
    the statistics of the whole session; Wilcoxon with 23 subjects, corrected t-test with 123."""
    rows = []
    for tag, c in (("zsubseen", "de_asym_lr_zsub"), ("zsubneutral", "de_asym_lr_zsub"),
                   ("easeen", "tsception_ding_ea"), ("easeen", "eegnet_lawhern_ea")):
        for p in ("split_fm_lco", "lnso10_lco"):
            for cond in ("seen", "unseen"):
                if p == "lnso10_lco":
                    r = tenfold_paired(df, c, c, cond, protocol=p, variant_a=tag)
                    if r is None:
                        continue
                    a = subject_scores(df, c, p, cond, variant=tag)
                    b = subject_scores(df, c, p, cond)
                    rows.append({"variant": tag, "model": name(c), "protocol": p, "condition": cond,
                                 "with_variant": float(a.mean()), "whole_session": float(b.mean()),
                                 "diff_points": 100 * r["mean"], "p": r["p"], "test": "corrected t"})
                else:
                    a, b = subject_scores(df, c, p, cond, variant=tag), subject_scores(df, c, p, cond)
                    t = paired(a, b)
                    if t:
                        rows.append({"variant": tag, "model": name(c), "protocol": p, "condition": cond,
                                     "with_variant": float(a.mean()), "whole_session": float(b.mean()),
                                     "diff_points": 100 * t["mean_diff"], "p": t["p"], "test": t["test"]})
    return pd.DataFrame(rows)


# ================================================================ Section 6.2.6 binary valence
def binary_valence(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive against negative categories with 23 subjects: seen and unseen clips, unseen against chance and
    paired comparisons on unseen clips; DE with z-score with 123 subjects."""
    rows, pairs_ = [], []
    cfgs = ["de_asym_lr", "de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official"]
    for c in cfgs:
        seen, un = subject_scores(df, c, "split_fm_lco", "seen", task="val2"), subject_scores(df, c, "split_fm_lco", "unseen", task="val2")
        if seen is None or un is None:
            continue
        r = vs_chance(un, 0.5)
        rows.append({"model": name(c), "seen": float(seen.mean()), "unseen": r["mean"], "ci_low": r["ci_low"],
                     "ci_high": r["ci_high"], "p": r["p"]})
    four = ["cbramod_ft_official", "reve_base", "de_asym_lr_zsub", "eegnet_lawhern_ea"]
    for i, a in enumerate(four):
        for b in four[i + 1:] + (["tsception_ea"] if a == "eegnet_lawhern_ea" else []):
            t = paired(subject_scores(df, a, "split_fm_lco", "unseen", task="val2"),
                       subject_scores(df, b, "split_fm_lco", "unseen", task="val2"))
            if t:
                pairs_.append({"pair": f"{name(a)} - {name(b)}", "diff_points": 100 * t["mean_diff"], "p": t["p"]})
    r = tenfold_vs_chance(df, "de_asym_lr_zsub", "unseen", task="val2")
    if r:
        rows.append({"model": "DE + z-score, 123 subjects", "seen": np.nan, "unseen": r["mean"], "ci_low": r["ci_low"],
                     "ci_high": r["ci_high"], "p": r["p"]})
    return pd.DataFrame(rows), pd.DataFrame(pairs_)


# ================================================================ Section 6.2.7 self-reports as labels
SR_TASKS_TABLE = {"valence": "sr_val_bin", "arousal": "sr_aro_bin", "most rated emotion": "sr_argmax8"}


def self_reports_23(df: pd.DataFrame) -> pd.DataFrame:
    """Balanced accuracy with the self-report ratings as labels, leave-clip-out with 23 subjects."""
    rows = []
    for c in ("de_asym_lr_zsub", "tsception_ding_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official"):
        r = {"model": name(c)}
        for label, task in SR_TASKS_TABLE.items():
            for cond in ("seen", "unseen"):
                s = subject_scores(df, c, "split_fm_lco", cond, task=task)
                r[f"{label}, {cond}"] = float(s.mean()) if s is not None else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def self_reports_123(df: pd.DataFrame) -> pd.DataFrame:
    """Rated valence and arousal with 123 subjects; corrected t-test against chance and Holm over the three
    decoders for every task and condition."""
    out = []
    for task in ("sr_val_bin", "sr_aro_bin"):
        for cond in ("seen", "unseen"):
            rows = []
            for c in ("de_asym_lr_zsub", "tsception_ding_ea", "cbramod_ft_official"):
                r = tenfold_vs_chance(df, c, cond, task=task)
                if r:
                    rows.append({"task": task, "condition": cond, "model": name(c), "ba": r["mean"], "p": r["p"]})
            out.append(with_holm(rows))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ================================================================ checks reported in the limitations and Section 6.3
def artifact_check(df: pd.DataFrame) -> pd.DataFrame:
    """DE with z-score without the seven subjects with large artifacts and with every channel clipped at
    +-200 microvolts, against the original analysis."""
    rows = []
    for tag in ("noart7", "clip200"):
        for p, cond in (("split_fm", "all"), ("split_fm_lco", "seen"), ("split_fm_lco", "unseen")):
            a = subject_scores(df, "de_asym_lr_zsub", p, cond, variant=tag)
            b = subject_scores(df, "de_asym_lr_zsub", p, cond)
            t = paired(a, b)
            if t:
                rows.append({"variant": tag, "protocol": p, "condition": cond, "with_variant": float(a[a.index.intersection(b.index)].mean()),
                             "original": float(b[a.index.intersection(b.index)].mean()), "n": t["n"],
                             "diff_points": 100 * t["mean_diff"], "p": t["p"]})
    return pd.DataFrame(rows)


def disgust_check(jobs: list[dict]) -> pd.DataFrame:
    """Recall of disgust on unseen clips for DE with z-score without the band 30-45 Hz, without the border
    channels or both, against random channels; from the confusion matrices summed over folds."""
    variants = ["base", "nohigh", "noborder8", "noborder8_nohigh"] + \
        [f"norand8d{k}{s}" for k in range(3) for s in ("", "_nohigh")]
    rows = []
    for p in ("lnso10_lco", "split_fm_lco"):
        for var in variants:
            C = None
            for j in jobs:
                q = j["job_id"].split("__")
                if len(q) == 6 and q[0] == "de_asym_lr_zsub" and q[1] == p and q[4] == "emo9" and q[5] == var \
                        and "confusion_unseen" in j:
                    M = np.asarray(j["confusion_unseen"], float)
                    C = M if C is None else C + M
            if C is not None:
                other = [k for k in range(9) if k != 1]
                rows.append({"protocol": p, "variant": var, "disgust_recall_pct": 100 * C[1, 1] / C[1].sum(),
                             "others_as_disgust_pct": 100 * C[other, 1].sum() / C[other].sum()})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summary of five decoders with 23 test subjects: shared, seen and unseen clips, memorization (points) and
    clip identity. The memorization of CBraMod is measured on its LoRA variant."""
    rows = []
    for c, mem_cfg in (("de_asym_lr_zsub", "de_asym_lr_zsub"), ("tsception_ea", "tsception_ea"),
                       ("eegnet_lawhern_ea", "eegnet_lawhern_ea"), ("reve_base", "reve_base"),
                       ("cbramod_ft_official", "cbramod_lora_r2")):
        shared = subject_scores(df, c)
        seen, un = subject_scores(df, c, "split_fm_lco", "seen"), subject_scores(df, c, "split_fm_lco", "unseen")
        ident = subject_scores(df, c, task="clip28")
        m = memorization(df, mem_cfg, "split_fm_lco")
        rows.append({"model": name(c), "shared": float(shared.mean()) if shared is not None else np.nan,
                     "seen": float(seen.mean()) if seen is not None else np.nan,
                     "unseen": float(un.mean()) if un is not None else np.nan,
                     "memorization_points": 100 * m.get("memorization_mean", np.nan),
                     "clip_identity": float(ident.mean()) if ident is not None else np.nan})
    return pd.DataFrame(rows)
