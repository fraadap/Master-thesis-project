"""Per-subject alignment, metrics and the shared statistics."""

import numpy as np
from scipy import stats

from crossstim import stats as ST
from crossstim.faced import alignment as AL
from crossstim.faced import metrics as ME


def test_euclidean_alignment_whitens_the_mean_covariance():
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(8, 8))
    trials = np.einsum("cd,ndt->nct", mix, rng.normal(size=(28, 8, 2000))).astype(np.float32)
    aligned = AL.align_subject(trials, "ea", win_len=200)
    # the reference is the mean of the shrunk (Ledoit-Wolf) covariances of the windows of the subject
    R = AL.lw_cov(AL.subject_windows(trials, 200)).mean(0)
    W = AL.ea_matrix(AL.subject_windows(trials, 200))
    assert np.allclose(W @ R @ W.T, np.eye(8), atol=1e-6)
    assert np.allclose(aligned, np.einsum("cd,ndt->nct", W, trials), atol=1e-4)


def test_zscore_alignment():
    rng = np.random.default_rng(1)
    trials = (3.0 + 5.0 * rng.normal(size=(10, 4, 500))).astype(np.float32)
    z = AL.align_subject(trials, "zscore", win_len=100)
    assert np.allclose(z.mean(axis=(0, 2)), 0, atol=1e-4)
    assert np.allclose(z.std(axis=(0, 2)), 1, atol=1e-3)


def test_balanced_accuracy():
    y = np.array([0, 0, 0, 0, 1, 1])
    assert ME.balanced_accuracy(y, y) == 1.0
    assert ME.balanced_accuracy(y, np.zeros_like(y)) == 0.5


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(ST.holm(p), [0.04, 0.09, 0.09, 0.2])
    assert ST.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


def test_clopper_pearson():
    lo, hi = ST.clopper_pearson(58, 1000)
    assert hi <= 0.075 < ST.clopper_pearson(59, 1000)[1]
    assert np.isclose(lo, stats.beta.ppf(0.025, 58, 943))
    assert ST.clopper_pearson(0, 100)[0] == 0.0 and ST.clopper_pearson(100, 100)[1] == 1.0
