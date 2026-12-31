"""Calls to R for the mixed models (lme4, lmerTest).

R scripts live in ``r/`` at the root of the repository. ``Rscript`` is taken from the ``RSCRIPT`` environment
variable, or from the PATH.
"""

from __future__ import annotations

import os
import subprocess

from crossstim.bcmi import paths

R_DIR = paths.REPO_ROOT / "r"


def rscript(args: list[str], **kw) -> subprocess.CompletedProcess:
    """Run Rscript with ``args`` (the first being a script in ``r/`` or an absolute path)."""
    exe = os.environ.get("RSCRIPT", "Rscript")
    first = args[0] if os.path.isabs(args[0]) else str(R_DIR / args[0])
    return subprocess.run([exe, first, *args[1:]], capture_output=True, text=True, **kw)


def holm(p) -> list[float]:
    """Holm-adjusted p values, in the order of ``p``."""
    import numpy as np

    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj
