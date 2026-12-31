"""Common style of the figures of the thesis.

Every decoder family keeps the same color in all the figures; labels are in English and figures carry no
title (the caption of the thesis describes them). Figures are saved as vector PDF and as PNG at 300 dpi.
"""
from __future__ import annotations

from pathlib import Path

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#efefef"


def setup():
    """Matplotlib with the non-interactive backend and the style of the thesis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42, "lines.linewidth": 2,
    })
    return plt


def save(fig, out: Path, name: str) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for ext in ("pdf", "png"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        files.append(p.name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return files


def chance_line(ax, value: float, axis: str = "x", text: str = "Chance"):
    (ax.axvline if axis == "x" else ax.axhline)(value, color=TEXT2, ls="--", lw=1, zorder=1)
    if text:
        if axis == "x":
            ax.text(value, 0.01, f" {text}", transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=8,
                    va="bottom", ha="left")
        else:
            ax.text(0.01, value, text, transform=ax.get_yaxis_transform(), color=TEXT2, fontsize=8,
                    va="bottom", ha="left")


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", "#338ced", "#9dc8f7", NEUTRAL,
                                                          "#f6b3b3", RED, "#8f1d1e"])


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac",
                                                       "#0e3d7e"])
