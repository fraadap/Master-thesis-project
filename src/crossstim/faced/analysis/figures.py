"""Figures of the FACED benchmark (Chapter 6 of the thesis).

Each function takes the result rows (and, where needed, the job records or the window-level predictions),
draws one figure and returns the numbers shown in it.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from ... import stats
from ...plotting import AQUA, BLUE, GRID, MAGENTA, ORANGE, TEXT, TEXT2, VIOLET, YELLOW, chance_line, diverging_cmap, save, sequential_cmap, setup
from .. import meta as FM
from ..splits import make_split
from .load import fold_scores, load_pred, subject_scores
from .shortcuts import memorization
from .tables import ALIGNMENT_PAIRS, BOOT_SEED, N_BOOT, paired

CHANCE9 = 1 / 9
MODELS = {
    "de_asym_lr": ("Differential entropy", BLUE),
    "de_asym_lr_zsub": ("Differential entropy + z-score", BLUE),
    "tsception_noalign": ("TSception", ORANGE),
    "tsception_ea": ("TSception + Euclidean alignment", ORANGE),
    "tsception_ding_ea": ("TSception + Euclidean alignment (10-s windows)", ORANGE),
    "eegnet_lawhern": ("EEGNet", AQUA),
    "eegnet_lawhern_ea": ("EEGNet + Euclidean alignment", AQUA),
    "cbramod_ft_official": ("CBraMod", VIOLET),
    "cbramod_lora_r2": ("CBraMod (LoRA)", VIOLET),
    "cbramod_scratch_ft_warmup": ("CBraMod, no pretraining", VIOLET),
    "reve_base": ("REVE", MAGENTA),
}
CLASS_NAMES = [c.capitalize() for c in FM.CATEGORIES]


def label(cfg: str) -> str:
    return MODELS.get(cfg, (cfg, TEXT2))[0]


def wrapped(cfg: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(label(cfg), width))


def color(cfg: str) -> str:
    return MODELS.get(cfg, (cfg, TEXT2))[1]


def hierarchical_ci(df, config, protocol, cond, task="emo9"):
    """Mean and 95% interval from the hierarchical bootstrap over subject folds and subjects."""
    s = fold_scores(df, config, protocol, cond, task=task)
    if s is None:
        return None
    lo, hi = stats.hierarchical_bootstrap([g.ba_win.values for _, g in s.groupby("sfold")], N_BOOT,
                                          np.random.default_rng(BOOT_SEED))
    return float(s.ba_win.mean()), lo, hi


# ---------------------------------------------------------------- seen against unseen clips
SEEN_UNSEEN_PANELS = [
    ("23 test subjects (80 for training)", "split_fm_lco",
     ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "cbramod_ft_official", "reve_base"]),
    ("All 123 subjects (10 subject folds)", "lnso10_lco",
     ["de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "cbramod_ft_official", "cbramod_lora_r2", "reve_base"]),
]


def fig_seen_vs_unseen(df, out) -> dict:
    """Seen (filled) and unseen (hollow) clips for each decoder, 23 subjects (Student t intervals) and 123
    subjects (hierarchical bootstrap)."""
    plt = setup()
    panels = [(t, p, [c for c in cs if subject_scores(df, c, p, "unseen") is not None]) for t, p, cs in SEEN_UNSEEN_PANELS]
    panels = [x for x in panels if x[2]]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 0.55 * max(len(x[2]) for x in panels) + 1.6),
                             squeeze=False, gridspec_kw={"wspace": 0.68})
    nums = {}
    for ax, (title, proto, cfgs) in zip(axes[0], panels):
        for i, c in enumerate(cfgs[::-1]):
            if proto.startswith("lnso10"):
                ms, sl, sh = hierarchical_ci(df, c, proto, "seen")
                mu, ul, uh = hierarchical_ci(df, c, proto, "unseen")
            else:
                ms, hs = stats.t_interval(subject_scores(df, c, proto, "seen"))
                mu, hu = stats.t_interval(subject_scores(df, c, proto, "unseen"))
                sl, sh, ul, uh = ms - hs, ms + hs, mu - hu, mu + hu
            ax.plot([mu, ms], [i, i], color=GRID, lw=3, zorder=2, solid_capstyle="round")
            ax.errorbar(ms, i, xerr=[[ms - sl], [sh - ms]], fmt="o", color=color(c), ms=8, capsize=0, zorder=3)
            ax.errorbar(mu, i, xerr=[[mu - ul], [uh - mu]], fmt="o", mfc="white", mec=color(c), mew=2, color=color(c),
                        ms=8, capsize=0, zorder=3)
            ax.text(sh + 0.012, i, f"{ms:.2f}", va="center", fontsize=8, color=TEXT2)
            ax.text(min(ul, CHANCE9) - 0.012, i, f"{mu:.2f}", va="center", ha="right", fontsize=8, color=TEXT2)
            nums[f"{label(c)} ({proto})"] = {"seen": [ms, sl, sh], "unseen": [mu, ul, uh]}
        ax.set_yticks(range(len(cfgs)), [label(c) for c in cfgs[::-1]])
        ax.set_xlim(0.0, max(0.8, ax.get_xlim()[1]))
        ax.grid(axis="y", visible=False)
        chance_line(ax, CHANCE9, text="")
        ax.set_xlabel("Balanced accuracy")
        ax.set_title(title, loc="left")
    from matplotlib.lines import Line2D
    xc = (axes[0][0].get_position().x0 + axes[0][-1].get_position().x1) / 2
    fig.legend([Line2D([], [], marker="o", ls="", color=TEXT2, ms=7),
                Line2D([], [], marker="o", ls="", mfc="white", mec=TEXT2, mew=2, ms=7),
                Line2D([], [], color=TEXT2, ls="--", lw=1)],
               ["Seen clips", "Unseen clips", "Chance level (1/9)"], loc="upper center", ncol=3,
               bbox_to_anchor=(xc, 1.06))
    save(fig, out, "fig01_seen_vs_new_clips")
    return nums


# ---------------------------------------------------------------- what the accuracy is made of
DECOMPOSITION = [("de_asym_lr_zsub", "split_fm_lco"), ("tsception_ea", "split_fm_lco"),
                 ("tsception_ding_ea", "split_fm_lco"), ("eegnet_lawhern_ea", "split_fm_lco"),
                 ("cbramod_lora_r2", "split_fm_lco"), ("reve_base", "split_fm_lco")]


def fig_accuracy_decomposition(df, out) -> dict:
    """Memorization of the clip, emotional gain on seen clips and generalization to unseen clips, in points above
    chance, with Student t intervals over the 23 subjects."""
    plt = setup()
    comps = []
    for c, p in DECOMPOSITION:
        d = memorization(df, c, p)
        if "memorization" not in d:
            continue
        sub = pd.Index(d["subjects"])
        memo = np.array(d["memorization"])
        emo = subject_scores(df, c, p, "seen").reindex(sub).values - (memo + CHANCE9)
        gen = subject_scores(df, c, p, "unseen").reindex(sub).values - CHANCE9
        comps.append((c, stats.t_interval(memo), stats.t_interval(emo), stats.t_interval(gen)))
    names = ["Clip memorization\n(seen clips, permuted labels)",
             "Emotion beyond clip memorization\n(seen clips, true minus permuted labels)",
             "Generalization to unseen clips\n(above chance)"]
    cols = [YELLOW, ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(1.45 * len(comps) + 2.5, 3.8))
    w = 0.26
    x = np.arange(len(comps))
    for k in range(3):
        m = np.array([cc[1 + k][0] for cc in comps]) * 100
        h = np.array([cc[1 + k][1] for cc in comps]) * 100
        ax.bar(x + (k - 1) * w, m, w * 0.92, yerr=h, color=cols[k], label=names[k],
               error_kw={"elinewidth": 1, "ecolor": TEXT2}, zorder=2)
    nums = {label(cc[0]): {"memorization": cc[1][0] * 100, "emotion_gain_seen": cc[2][0] * 100,
                           "unseen_above_chance": cc[3][0] * 100} for cc in comps}
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(x, [wrapped(cc[0], 15) for cc in comps], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Balanced accuracy points above chance")
    ax.legend(loc="upper left", fontsize=7.5, ncol=3, bbox_to_anchor=(0, -0.2))
    save(fig, out, "fig03_accuracy_decomposition")
    return nums


# ---------------------------------------------------------------- slow activity
def fig_slow_activity(df, out) -> dict:
    """Shared clips after a high-pass filter at increasing cut-off (left) and after keeping one band (right)."""
    plt = setup()
    cuts = [(0, "base"), (1, "bp1-47"), (2, "bp2-47"), (4, "bp4-47")]
    cfgs = ["cbramod_lora_r2", "reve_base", "eegnet_lawhern_ea", "tsception_ea"]
    lines = {}
    for c in cfgs:
        pts = [(hz, *stats.t_interval(s)) for hz, v in cuts if (s := subject_scores(df, c, variant=v)) is not None]
        if len(pts) >= 2:
            lines[c] = pts
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    nums = {}
    for c, pts in lines.items():
        x, m, h = zip(*pts)
        a1.errorbar(x, m, yerr=h, color=color(c), marker="o", ms=7, capsize=0, elinewidth=1, label=label(c))
        nums[label(c)] = {f"highpass_{hz}Hz": mm for hz, mm in zip(x, m)}
    a1.set_xticks([0, 1, 2, 4], ["None", "1 Hz", "2 Hz", "4 Hz"])
    a1.set_xlabel("High-pass cut-off (slow activity removed below it)")
    a1.set_ylabel("Balanced accuracy, shared clips")
    chance_line(a1, CHANCE9, axis="y")
    a1.set_ylim(0, None)
    a1.set_title("Removing slow activity", loc="left", fontsize=9)
    a1.legend(loc="upper right")
    bands = [("base", "Full\nband"), ("bp0-4", "0-4 Hz\nonly"), ("bp4-47", "4-47 Hz\nonly"), ("bp0-30", "0-30 Hz\nonly")]
    bc = [c for c in cfgs if subject_scores(df, c, variant="bp0-4") is not None
          or subject_scores(df, c, variant="bp0-30") is not None]
    w = 0.8 / max(1, len(bc))
    for i, c in enumerate(bc):
        for j, (v, _) in enumerate(bands):
            s = subject_scores(df, c, variant=v)
            if s is None:
                continue
            m, h = stats.t_interval(s)
            a2.bar(j + (i - (len(bc) - 1) / 2) * w, m, w * 0.9, yerr=h, color=color(c),
                   label=label(c) if j == 0 else None, error_kw={"elinewidth": 1, "ecolor": TEXT2}, zorder=2)
            nums.setdefault(label(c), {})[v] = m
    a2.set_xticks(range(len(bands)), [b[1] for b in bands])
    a2.grid(axis="x", visible=False)
    chance_line(a2, CHANCE9, axis="y", text="")
    a2.set_title("Keeping one band", loc="left", fontsize=9)
    a2.set_ylim(0, a1.get_ylim()[1])
    save(fig, out, "fig04_slow_activity_highpass")
    return nums


# ---------------------------------------------------------------- distribution over subjects
def fig_per_subject(df, out, cond="unseen") -> dict:
    """Balanced accuracy of each of the 123 subjects, with boxes and the share of subjects above chance."""
    plt = setup()
    cfgs = [c for c in ("de_asym_lr_zsub", "tsception_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_lora_r2",
                        "cbramod_ft_official") if subject_scores(df, c, "lnso10_lco", cond) is not None]
    fig, ax = plt.subplots(figsize=(1.6 * len(cfgs) + 1.8, 3.8))
    rng = np.random.default_rng(0)
    nums = {}
    for i, c in enumerate(cfgs):
        s = subject_scores(df, c, "lnso10_lco", cond).values
        ax.boxplot(s, positions=[i], widths=0.5, showfliers=False, medianprops={"color": TEXT, "lw": 1.5},
                   boxprops={"color": TEXT2}, whiskerprops={"color": TEXT2}, capprops={"color": TEXT2})
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s, s=10, color=color(c), alpha=0.75, lw=0, zorder=3)
        nums[label(c)] = {"mean": float(s.mean()), "share_above_chance": float((s > CHANCE9).mean()), "n": len(s)}
    ax.set_xticks(range(len(cfgs)), [f"{wrapped(c, 22)}\n{nums[label(c)]['share_above_chance']:.0%} of subjects\nabove chance"
                                     for c in cfgs])
    ax.grid(axis="x", visible=False)
    chance_line(ax, CHANCE9, axis="y")
    ax.set_ylabel(f"Balanced accuracy, {cond} clips (per subject)")
    save(fig, out, "fig05_seen_clips_per_subject" if cond == "seen" else "fig05_new_clips_per_subject")
    return nums


# ---------------------------------------------------------------- alignment
def fig_alignment(df, out) -> dict:
    """Paired change of the balanced accuracy with shared clips when per-subject alignment is added."""
    plt = setup()
    res = [(n, a if a in MODELS else b, paired(subject_scores(df, a), subject_scores(df, b))) for n, a, b in ALIGNMENT_PAIRS]
    res = [r for r in res if r[2]]
    fig, ax = plt.subplots(figsize=(6.0, 0.5 * len(res) + 1.3))
    nums = {}
    for i, (n, a, d) in enumerate(res[::-1]):
        m, (lo, hi) = d["mean_diff"] * 100, np.array(d["ci95"]) * 100
        ax.barh(i, m, 0.6, color=color(a), zorder=2)
        ax.plot([lo, hi], [i, i], color=TEXT2, lw=1, zorder=3)
        ax.text((hi + 0.6) if m >= 0 else (lo - 0.6), i, f"{m:+.1f}", va="center", ha="left" if m >= 0 else "right",
                fontsize=8, color=TEXT2)
        nums[n] = {"diff_points": m, "p": d["p"]}
    ax.set_yticks(range(len(res)), [r[0] for r in res[::-1]])
    los = [np.array(r[2]["ci95"])[0] * 100 for r in res] + [0]
    his = [np.array(r[2]["ci95"])[1] * 100 for r in res] + [0]
    ax.set_xlim(min(los) - 6, max(his) + 6)
    ax.axvline(0, color=TEXT2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in balanced accuracy with per-subject alignment (points, shared clips)")
    save(fig, out, "fig08_alignment_effect")
    return nums


# ---------------------------------------------------------------- ladder of protocols and clip identity
LADDER = ["de_asym_lr_zsub", "tsception_ding_ea", "eegnet_lawhern_ea", "reve_base", "cbramod_ft_official"]


def fig_protocol_ladder(df, out) -> dict:
    """The same decoders under three protocols with the same 23 test subjects."""
    plt = setup()
    cfgs = [c for c in LADDER if subject_scores(df, c, "split_fm_within", "all") is not None]
    steps = [("Same subject,\nsame clip", "split_fm_within", "all"), ("Other subjects,\nshared clips", "split_fm", "all"),
             ("Other subjects,\nunseen clips", "split_fm_lco", "unseen")]
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    nums = {}
    for c in cfgs:
        pts = [(k, *stats.t_interval(s)) for k, (_, p, cond) in enumerate(steps)
               if (s := subject_scores(df, c, p, cond)) is not None]
        k, m, h = zip(*pts)
        ax.errorbar(k, m, yerr=h, marker="o", color=color(c), ms=7, capsize=0, elinewidth=1, label=label(c))
        nums[label(c)] = {steps[i][1]: mm for i, mm in zip(k, m)}
    ax.set_xticks(range(3), [s[0] for s in steps])
    ax.grid(axis="x", visible=False)
    chance_line(ax, CHANCE9, axis="y")
    ax.set_ylabel("Balanced accuracy")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, out, "fig09_protocol_ladder")
    return nums


def fig_clip_identity(df, out) -> dict:
    """Recognition of the clip among 28 (shared clips) against emotion recognition on seen clips."""
    plt = setup()
    cfgs = [c for c in list(dict.fromkeys(LADDER + ["tsception_ea", "reve_base"]))
            if subject_scores(df, c, task="clip28") is not None]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    nums = {}
    for c in cfgs:
        x, hx = stats.t_interval(subject_scores(df, c, task="clip28"))
        seen = subject_scores(df, c, "split_fm_lco", "seen")
        y, hy = stats.t_interval(seen if seen is not None else subject_scores(df, c))
        ax.errorbar(x, y, xerr=hx, yerr=hy, fmt="o", color=color(c), ms=8, mec="white", mew=1.5, elinewidth=1)
        dx, dy = {"tsception_ding_ea": (6, -12), "tsception_ea": (45, 8), "de_asym_lr_zsub": (6, 12)}.get(c, (6, 4))
        ax.annotate(label(c), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    ha="right" if dx < 0 else "left", va="center",
                    arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.6} if abs(dx) > 20 else None)
        nums[label(c)] = {"clip_identity": x, "emotion_seen": y}
    ax.axvline(1 / 28, color=TEXT2, ls="--", lw=1)
    ax.text(1 / 28, 0.5, " Chance (1/28)", transform=ax.get_xaxis_transform(), fontsize=8, color=TEXT2, va="center",
            rotation=90)
    chance_line(ax, CHANCE9, axis="y", text="Chance (1/9)")
    ax.set_xlabel("Balanced accuracy on clip recognition")
    ax.set_ylabel("Balanced accuracy on emotion recognition of seen clips")
    save(fig, out, "fig10_clip_identity_vs_emotion")
    return nums


# ---------------------------------------------------------------- qualitative analysis
def clip_order():
    lab = np.asarray(FM.CLIP_LABELS)
    order = [c for k in range(len(FM.CATEGORIES)) for c in np.where(lab == k)[0]]
    idx = FM.clip_index_in_category(FM.CLIP_LABELS)
    names = [f"{CLASS_NAMES[lab[c]]} {idx[c] + 1}" for c in order]
    return order, names


def window_index(subject, clip) -> np.ndarray:
    """Position of each window in its trial: the test windows are saved by trial and then in time."""
    key = np.asarray(subject).astype(np.int64) * 1000 + np.asarray(clip).astype(np.int64)
    out = np.zeros(len(key), dtype=int)
    seen: dict = {}
    for i, k in enumerate(key):
        out[i] = seen.get(k, 0)
        seen[k] = out[i] + 1
    return out


def heat_table(preds: dict, config: str, protocol: str) -> dict | None:
    """Percentage of windows classified correctly for every (clip, window), averaged within each subject and then
    over subjects (and over folds and seeds), separately for seen and unseen clips."""
    acc = {"seen": {}, "new": {}}
    n_jobs = 0
    for jid, src in preds.items():
        p = jid.split("__")
        if len(p) != 6 or p[0] != config or p[1] != protocol or p[4] != "emo9" or p[5] != "base":
            continue
        unseen = set(make_split(protocol, int(p[2][1:])).unseen_clips)
        d = load_pred(src)
        w = window_index(d["subject"], d["clip"])
        ok = (d["probs"].astype(np.float32).argmax(1) == d["label"]).astype(float)
        n_jobs += 1
        for cond, m in (("new", np.isin(d["clip"], list(unseen))), ("seen", ~np.isin(d["clip"], list(unseen)))):
            f = pd.DataFrame({"s": d["subject"][m], "c": d["clip"][m], "w": w[m], "ok": ok[m]})
            for (c, wi), v in f.groupby(["c", "w"]).ok:
                acc[cond].setdefault((int(c), int(wi)), []).append(v.groupby(f.loc[v.index, "s"]).mean())
    if not n_jobs:
        return None
    out = {"n_jobs": n_jobs}
    for cond, dd in acc.items():
        n_w = max(w for _, w in dd) + 1 if dd else 3
        M = np.full((28, n_w), np.nan)
        for (c, wi), lst in dd.items():
            M[c, wi] = pd.concat(lst, axis=1).mean(axis=1).mean() * 100
        out[cond] = M
    return out


def fig_heatmap(preds, out, config, protocol) -> dict | None:
    """Clip x window heatmap of the correct windows, seen clips on the left and unseen clips on the right; white
    is chance and the color scale is the same for every decoder."""
    plt = setup()
    from matplotlib.colors import TwoSlopeNorm
    t = heat_table(preds, config, protocol)
    if t is None:
        return None
    order, names = clip_order()
    n_w = t["seen"].shape[1]
    vmax = 100
    norm = TwoSlopeNorm(vmin=0, vcenter=CHANCE9 * 100, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 7.6), sharey=True)
    for ax, cond, title in ((axes[0], "seen", "Seen clips"), (axes[1], "new", "Unseen clips")):
        M = t[cond][order]
        im = ax.imshow(M, cmap=diverging_cmap(), norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(n_w):
                if not np.isnan(M[i, j]):
                    v = M[i, j]
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if (v > 0.75 * vmax or v < 3) else TEXT)
        wl = 30 / n_w
        ax.set_xticks(range(n_w), [f"{j * wl:g}-{(j + 1) * wl:g} s" for j in range(n_w)],
                      fontsize=8 if n_w <= 3 else 7, rotation=0 if n_w <= 3 else 45)
        ax.set_title(title, fontsize=9)
        ax.grid(False)
        for k in range(1, len(FM.CATEGORIES)):
            ax.axhline(sum(np.asarray(FM.CLIP_LABELS) < k) - 0.5, color="white", lw=1.5)
    axes[0].set_yticks(range(28), names, fontsize=7)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.03)
    cb.set_label("Windows classified correctly (%, mean over subjects)\nwhite = chance (11%)", fontsize=8)
    save(fig, out, f"fig11_heatmap_clip_window_{config}")
    return {"seen_mean_pct": float(np.nanmean(t["seen"])), "unseen_mean_pct": float(np.nanmean(t["new"])),
            "by_window_pct": {c: np.nanmean(t[c], axis=0).tolist() for c in ("seen", "new")},
            "cells": {c: pd.DataFrame(t[c][order], index=names) for c in ("seen", "new")}}


def confusion_sum(jobs, config, protocol, cond):
    M = None
    for j in jobs:
        p = j["job_id"].split("__")
        if len(p) == 6 and p[0] == config and p[1] == protocol and p[4] == "emo9" and p[5] == "base" \
                and f"confusion_{cond}" in j:
            C = np.asarray(j[f"confusion_{cond}"], float)
            M = C if M is None else M + C
    return M


def fig_confusion(jobs, out, config, protocol) -> dict | None:
    """Window-level confusion matrices normalized by row, seen and unseen clips, summed over folds and seeds."""
    plt = setup()
    Ms = {c: confusion_sum(jobs, config, protocol, c) for c in ("seen", "unseen")}
    if any(m is None for m in Ms.values()):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    nums = {}
    for ax, (cond, title) in zip(axes, (("seen", "Seen clips"), ("unseen", "Unseen clips"))):
        R = Ms[cond] / Ms[cond].sum(1, keepdims=True) * 100
        im = ax.imshow(R, cmap=sequential_cmap(), vmin=0, vmax=100)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if R[i, j] > 35 else TEXT)
        ax.set_xticks(range(9), CLASS_NAMES, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(9), CLASS_NAMES if cond == "seen" else [""] * 9, fontsize=7.5)
        ax.set_xlabel("Predicted class")
        if cond == "seen":
            ax.set_ylabel("True class")
        ax.set_title(title, fontsize=9)
        ax.grid(False)
        nums[cond] = pd.DataFrame(R, index=CLASS_NAMES, columns=CLASS_NAMES)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("% of windows of the true class", fontsize=8)
    save(fig, out, f"fig_confusion_{config}")
    return nums


def make_all(df, jobs, preds, out: Path) -> dict:
    """All the FACED figures of the thesis."""
    out = Path(out)
    res = {"fig01": fig_seen_vs_unseen(df, out), "fig03": fig_accuracy_decomposition(df, out),
           "fig04": fig_slow_activity(df, out), "fig05_seen": fig_per_subject(df, out, "seen"),
           "fig05_unseen": fig_per_subject(df, out, "unseen"), "fig08": fig_alignment(df, out),
           "fig09": fig_protocol_ladder(df, out), "fig10": fig_clip_identity(df, out)}
    for c in ("cbramod_ft_official", "de_asym_lr_zsub"):
        res[f"fig11_{c}"] = fig_heatmap(preds, out, c, "lnso10_lco")
        res[f"confusion_{c}"] = fig_confusion(jobs, out, c, "lnso10_lco")
    return res
