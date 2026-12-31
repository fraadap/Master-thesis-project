"""Figures of the affective BCMI case study: paths of the FEELTRACE cursor and the classifiers of the quadrant."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["path.simplify"] = False  # draw every cursor position exactly
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, MUTED, GRID = "#222222", "#6b6b6b", "#d9d9d9"
LINE, END = "#3b6ea8", "#c4572a"
BLUE = "#1c5cab"
MODELS = [("enet", "Elastic-net"), ("rf", "Random forest"), ("et", "Extra trees"), ("hgb", "Histogram boosting"),
          ("lgbm", "LightGBM"), ("xgb", "XGBoost"), ("cat", "CatBoost")]
SAME, NEW = "Same listener, unseen pieces", "New listener, unseen pieces"
# panel, target, condition, phase, scheme, validation
SELECTION = [("Listener's rating", "vote_quad", SAME, 2, "PW", "within"),
             ("Listener's rating", "vote_quad", NEW, 2, "PW", "loso"),
             ("Category of the piece", "stim_quad", SAME, 3, "CW@L2", "cw"),
             ("Category of the piece", "stim_quad", NEW, 2, "PW", "loso")]


def _frame(ax) -> None:
    for e in (3.0, 6.0):
        ax.axvline(e, color=GRID, lw=0.8, ls="--", zorder=0)
        ax.axhline(e, color=GRID, lw=0.8, ls="--", zorder=0)
    ax.plot([4.5], [4.5], marker="+", color=MUTED, ms=8, mew=1.0, zorder=1)
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.tick_params(labelsize=8, colors=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def feeltrace_panels(paths_xy: list[tuple[np.ndarray, np.ndarray]], titles: list[str], out: Path) -> None:
    """One panel per trial: the cursor path (valence, corrected arousal) with its start and end."""
    fig, axs = plt.subplots(1, len(paths_xy), figsize=(3.2 * len(paths_xy), 3.6))
    for ax, (v, w), title in zip(np.atleast_1d(axs), paths_xy, titles, strict=True):
        keep = np.r_[True, (np.diff(v) != 0) | (np.diff(w) != 0)]
        keep[-1] = True
        v, w = v[keep], w[keep]
        _frame(ax)
        ax.plot(v[0], w[0], "o", ms=9, mfc="none", mec=MUTED, mew=1.5, zorder=2)
        ax.plot(v[-1], w[-1], "s", ms=9, mfc="none", mec=END, mew=2, zorder=2)
        ax.plot(v, w, color=LINE, lw=1.6, solid_joinstyle="round", zorder=3)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Valence")
    np.atleast_1d(axs)[0].set_ylabel("Arousal")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)


def classifiers_figure(summary: pd.DataFrame, out: Path, xlim: tuple[float, float] = (0.20, 0.40)) -> pd.DataFrame:
    """Balanced accuracy of the seven classifiers with hierarchical-bootstrap intervals; returns the plotted values."""
    rows = []
    for panel, t, cond, phase, scheme, valid in SELECTION:
        s = summary[(summary.phase == phase) & (summary.target == t) & (summary.scheme == scheme) & (summary.valid == valid)]
        if set(s.model) != {m for m, _ in MODELS}:
            raise ValueError(f"{t} {scheme} {valid}: models {sorted(s.model)}")
        rows.append(s.assign(panel=panel, condition=cond))
    V = pd.concat(rows, ignore_index=True)
    lo, hi = V.ba_ci_lo.min(), V.ba_ci_hi.max()
    xlim = (min(xlim[0], lo - 0.005), max(xlim[1], hi + 0.005))
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 8})
    ypos = {"enet": 0.0}  # elastic net at the top, a gap, then the six ensembles of trees
    for i, (m, _) in enumerate(MODELS[1:]):
        ypos[m] = 1.5 + i
    off = {SAME: -0.17, NEW: 0.17}
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.4), sharey=True)
    for ax, panel in zip(axs, ["Listener's rating", "Category of the piece"], strict=True):
        ax.axvline(0.25, color="#8a8984", ls=(0, (4, 3)), lw=0.9, zorder=1)
        ax.axhline(0.75, color="#b5b4af", lw=0.6, zorder=1)
        for cond in (SAME, NEW):
            d = V[(V.panel == panel) & (V.condition == cond)]
            y = d.model.map(ypos).to_numpy() + off[cond]
            ax.hlines(y, d.ba_ci_lo, d.ba_ci_hi, color=BLUE, lw=1.1, zorder=2)
            ax.plot(d.ba_mean, y, "o", ms=4.8, mec=BLUE, mew=1.1, mfc=BLUE if cond == SAME else "white", zorder=3, ls="none")
        ax.set_xlim(*xlim)
        ax.set_title(panel, loc="left", fontsize=9, pad=4)
        ax.set_xlabel("Balanced accuracy")
        ax.grid(axis="x", color="#e4e3df", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([ypos[m] for m, _ in MODELS], [lab for _, lab in MODELS])
    axs[0].set_ylim(ypos["cat"] + 0.6, -0.9)
    axs[1].text(0.2515, -0.68, "Chance (1/4)", fontsize=7.5, color="#52514e", ha="left", va="center")
    handles = [Line2D([], [], marker="o", ls="-", lw=1.1, color=BLUE, mfc=BLUE, mec=BLUE, ms=4.8, label=SAME),
               Line2D([], [], marker="o", ls="-", lw=1.1, color=BLUE, mfc="white", mec=BLUE, ms=4.8, label=NEW)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=2.2,
               columnspacing=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return V
