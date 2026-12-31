"""Statistical tests shared by the two case studies.

- :func:`paired_test`: paired comparison over subjects, with the Wilcoxon signed-rank test when at least 20
  subjects are available and the exact sign-flipping permutation test otherwise, plus a bootstrap interval of
  the mean difference.
- :func:`holm`: Holm-Bonferroni correction within a group of tests.
- :func:`corrected_resampled_t` and :func:`hierarchical_bootstrap`: inference on the ten subject folds of
  FACED, where the subjects of a fold share one model and the training sets of the folds overlap. The
  corrected resampled t-test (Nadeau and Bengio, 2003) is applied to the fold means, and the interval comes
  from a bootstrap that resamples the folds and then the subjects within each fold.
- :func:`clopper_pearson`: exact binomial interval, used for the false-positive rates of the simulations.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def paired_test(a, b, n_boot: int = 10_000, seed: int = 0, alternative: str = "two-sided") -> dict:
    """Paired comparison of ``a`` against ``b`` (same subjects, same order).

    Returns the number of pairs, mean and median difference, standardized effect ``dz``, share of subjects
    with a negative difference, 95% bootstrap interval of the mean difference and the p value.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()) if n else float("nan"),
           "median_diff": float(np.median(d)) if n else float("nan")}
    if n < 2:
        return out
    sd = d.std(ddof=1)
    out["dz"] = float(d.mean() / sd) if sd > 0 else float("nan")
    out["frac_worse"] = float(np.mean(d < 0))
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
    out["ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    if n >= 20:
        if np.all(d == 0):
            out["p"], out["test"] = 1.0, "wilcoxon"
        else:
            out["p"] = float(stats.wilcoxon(d, zero_method="wilcox", alternative=alternative).pvalue)
            out["test"] = "wilcoxon" if alternative == "two-sided" else f"wilcoxon ({alternative})"
    else:
        p2 = sign_flip_exact(d)
        if alternative == "two-sided":
            out["p"] = p2
        else:   # one-sided p from the symmetric two-sided one
            out["p"] = p2 / 2 if (d.mean() > 0) == (alternative == "greater") else 1 - p2 / 2
        out["test"] = "exact sign flip" + ("" if alternative == "two-sided" else f" ({alternative})")
    return out


def sign_flip_exact(d) -> float:
    """Exact two-sided p value of the sign-flipping permutation test on the mean difference."""
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((signs * d).mean(1))
    return float(np.mean(null >= obs - 1e-12))


def holm(pvals):
    """Holm-Bonferroni correction. Accepts a dict {name: p} (returns a dict) or a sequence (returns an array)."""
    if isinstance(pvals, dict):
        items = sorted(pvals.items(), key=lambda kv: kv[1])
        m = len(items)
        adj, running = {}, 0.0
        for i, (k, p) in enumerate(items):
            running = max(running, min(1.0, (m - i) * p))
            adj[k] = running
        return adj
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    out, running = np.empty_like(p), 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        out[k] = running
    return out


def t_interval(values) -> tuple[float, float]:
    """Mean and half-width of the 95% interval based on the Student t distribution."""
    s = np.asarray(values, float)
    s = s[~np.isnan(s)]
    if len(s) < 2:
        return float(np.mean(s)) if len(s) else float("nan"), 0.0
    return float(s.mean()), float(stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s)))


def bootstrap_ci(values, n_boot: int = 10_000, rng=None) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling the values."""
    v = np.asarray(values, float)
    rng = rng if rng is not None else np.random.default_rng(0)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def corrected_resampled_t(fold_means, n_train: float, n_test: float, alternative: str = "two-sided") -> dict:
    """Corrected resampled t-test (Nadeau and Bengio, 2003) on the means of J folds:

        t = mean(d) / sqrt((1/J + n_test/n_train) var(d)),  with J - 1 degrees of freedom,

    where ``n_train`` and ``n_test`` are the average numbers of training and test subjects per fold.
    """
    d = np.asarray(fold_means, float)
    J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    t = d.mean() / np.sqrt(var)
    df = J - 1
    p = stats.t.sf(t, df) if alternative == "greater" else 2 * stats.t.sf(abs(t), df)
    return {"J": J, "mean": float(d.mean()), "t": float(t), "df": df, "p": float(p)}


def hierarchical_bootstrap(groups: list[np.ndarray], n_boot: int = 10_000, rng=None) -> tuple[float, float]:
    """95% interval of the overall mean, resampling the groups (folds) and then the values within each group."""
    rng = rng if rng is not None else np.random.default_rng(0)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        fs = rng.integers(0, len(groups), len(groups))
        boots[b] = np.concatenate([groups[f][rng.integers(0, len(groups[f]), len(groups[f]))] for f in fs]).mean()
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mde_paired(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest mean paired difference detectable with the given power (t approximation)."""
    if n < 3 or not np.isfinite(sd_diff):
        return float("nan")
    t_a = stats.t.ppf(1 - alpha / 2, n - 1)
    t_b = stats.t.ppf(power, n - 1)
    return float((t_a + t_b) * sd_diff / np.sqrt(n))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval of a binomial proportion k / n."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi
