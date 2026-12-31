"""Ceiling metrics over time and their nulls.

On the courses ``Z (n_pres, K, q)`` of held-out presentations, already projected on the components:

- leave-one-subject-out ISC per component: for every presentation, correlation over time (K positions) with the mean
  of the units of the other participants of the same group; mean over the presentations of the unit, then over the
  participants, then over the groups (groups with at least two participants). Zero variance gives 0;
- share bound to the stimulus (pairwise ICC(1) per group and position).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from crossstim.bcmi.encoding.corrca import Structure, unit_codes, unit_means


@dataclass
class GroupStats:
    """Statistics per group (groups with at least two participants), to be aggregated across folds."""

    group: np.ndarray  # (G,) group codes
    stratum: np.ndarray  # (G,)
    isc: np.ndarray  # (G, q)
    b: np.ndarray  # (G, q) between-subject cross-products
    w: np.ndarray  # (G, q) single-presentation variance


def _corr_time(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlation along axis 1 (time) of ``(n, K, q)``; zero variance gives 0."""
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    num = (a * b).sum(dim=1)
    den = torch.sqrt((a * a).sum(dim=1) * (b * b).sum(dim=1))
    return torch.where(den > 0, num / torch.where(den > 0, den, torch.ones_like(den)), torch.zeros_like(num))


def group_stats(Z: torch.Tensor, st: Structure) -> GroupStats:
    """Leave-one-subject-out ISC, ``b`` and ``w`` per group; ``Z (n_pres, K, q)``."""
    K = Z.shape[1]
    unit, ug, _ = unit_codes(st)
    gk, g_of_u = np.unique(ug, return_inverse=True)
    n_g = np.bincount(g_of_u)
    U, _ = unit_means(Z, unit, len(ug))
    S, _ = unit_means(U, g_of_u, len(gk))
    S = S * torch.as_tensor(n_g, dtype=Z.dtype, device=Z.device).view(-1, 1, 1)
    gu = torch.as_tensor(g_of_u, device=Z.device)
    up = torch.as_tensor(unit, device=Z.device)
    ng_p = torch.as_tensor(n_g[g_of_u[unit]], dtype=Z.dtype, device=Z.device)
    others = (S[gu[up]] - U[up]) / (ng_p - 1).clamp_min(1).view(-1, 1, 1)
    r_p = _corr_time(Z, others)  # (n_pres, q)
    r_u, _ = unit_means(r_p, unit, len(ug))
    v_p = (Z**2).mean(dim=1)
    v_u, _ = unit_means(v_p, unit, len(ug))
    isc_g, _ = unit_means(r_u, g_of_u, len(gk))
    w_g, _ = unit_means(v_u, g_of_u, len(gk))
    cross = ((S**2).sum(dim=1) - torch.zeros_like(S[:, 0]).index_add_(0, gu, (U**2).sum(dim=1))) / K
    pairs = torch.as_tensor(n_g * (n_g - 1), dtype=Z.dtype, device=Z.device).clamp_min(
        1
    )
    b_g = cross / pairs.view(-1, 1)
    keep = n_g >= 2
    stratum_g = np.zeros(len(gk), int)
    stratum_g[g_of_u[unit]] = st.stratum
    return GroupStats(group=gk[keep], stratum=stratum_g[keep], isc=isc_g.cpu().numpy()[keep],
                      b=b_g.cpu().numpy()[keep], w=w_g.cpu().numpy()[keep])


def concat(stats: list[GroupStats]) -> GroupStats:
    return GroupStats(*(np.concatenate([getattr(s, f) for s in stats]) for f in ("group", "stratum", "isc", "b", "w")))


def summarise(gs: GroupStats, k: int = 5, strata: np.ndarray | None = None) -> dict:
    """Aggregates with every group of equal weight; ``strata`` restricts to the groups of those strata."""
    sel = (
        np.ones(len(gs.group), bool) if strata is None else np.isin(gs.stratum, strata)
    )
    if not sel.any():
        return {"n_groups": 0}
    isc = gs.isc[sel].mean(axis=0)
    b, w = gs.b[sel].mean(axis=0), gs.w[sel].mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_c = np.where(w > 0, b / np.where(w > 0, w, 1), 0.0)
    wk = w[:k].sum()
    return {"n_groups": int(sel.sum()), "isc": isc.tolist(),
            "frac_weighted": float(b[:k].sum() / wk) if wk > 0 else 0.0,
            "frac_unweighted": float(frac_c[:k].mean()), "frac_per_component": frac_c.tolist()}


def circular_shift(Z: torch.Tensor, st: Structure, rng: np.random.Generator, min_shift: int) -> torch.Tensor:
    """Every unit (participant x group) shifted circularly by r in [min_shift, K - min_shift]."""
    K = Z.shape[1]
    if 2 * min_shift + 1 > K:
        raise ValueError(f"K={K} too short for min_shift={min_shift}")
    unit, ug, _ = unit_codes(st)
    r = rng.integers(min_shift, K - min_shift + 1, size=len(ug))
    idx = (np.arange(K)[None, :] + r[unit][:, None]) % K  # (n_pres, K)
    it = torch.as_tensor(idx, device=Z.device).unsqueeze(-1).expand(-1, -1, Z.shape[2])
    return Z.gather(1, it)


def permute_groups(st: Structure, rng: np.random.Generator) -> Structure:
    """For every participant, a permutation of its groups within stratum: the data of group h go to group pi_s(h).

    Participants per group and number of units are unchanged.
    """
    new_group = st.group.copy()
    for s in np.unique(st.subject):
        for k in np.unique(st.stratum[st.subject == s]):
            m = (st.subject == s) & (st.stratum == k)
            gs = np.unique(st.group[m])
            perm = dict(zip(gs, rng.permutation(gs), strict=True))
            new_group[m] = [perm[g] for g in st.group[m]]
    return Structure(st.subject, new_group, st.stratum)


def within_subject(Z: torch.Tensor, st: Structure) -> dict:
    """Descriptive within participant: units with repeated presentations; correlation over time between pairs of
    presentations of the same unit and the share ``cross / var``, averaged over units.
    """
    unit, _, _ = unit_codes(st)
    cnt = np.bincount(unit)
    rs, fr = [], []
    for u in np.flatnonzero(cnt >= 2):
        P = Z[torch.as_tensor(np.flatnonzero(unit == u), device=Z.device)]  # (m, K, q)
        m = P.shape[0]
        ii, jj = np.triu_indices(m, 1)
        a, b = P[ii], P[jj]
        rs.append(_corr_time(a, b).mean(dim=0))
        cross = (a * b).mean(dim=1).mean(dim=0)
        var = (P**2).mean(dim=1).mean(dim=0)
        fr.append(torch.where(var > 0, cross / var, torch.zeros_like(var)))
    if not rs:
        return {"n_units": 0}
    return {"n_units": len(rs), "isc": torch.stack(rs).mean(dim=0).cpu().tolist(),
            "frac_per_component": torch.stack(fr).mean(dim=0).cpu().tolist()}
