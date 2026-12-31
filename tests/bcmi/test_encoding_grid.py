"""Token grid, windows of the foundation models and the slow EEG."""

import numpy as np

from crossstim.bcmi.encoding import grid
from crossstim.bcmi.encoding.extraction import POS
from crossstim.bcmi.encoding.inputs import segment_windows


def test_patch_grid():
    assert grid.n_patches(2000) == 11
    starts = grid.patch_starts(np.array([0.0, 10.0]), 11)
    assert np.allclose(starts[1], 10.0 + 0.9 * np.arange(11))


def test_windows_inside_segments():
    assert segment_windows(20.0) == [(0.0, 10.0), (10.0, 20.0)]
    assert segment_windows(21.0) == [(0.0, 10.0), (11.0, 21.0)]
    assert len(segment_windows(40.0)) == 4
    assert segment_windows(9.5) == []


def test_reve_positions_from_one_second_patches():
    # position k starts at 0.9 k s and takes the 1-s patch that contains its centre
    assert POS.tolist() == [0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9]
    centres = 0.9 * np.arange(11) + 0.5
    assert np.all((POS <= centres) & (centres < POS + 1))


def test_slow_eeg_keeps_the_delta_band():
    t = np.arange(2000) / grid.SFREQ
    x = np.stack([np.sin(2 * np.pi * 2.0 * t), np.sin(2 * np.pi * 20.0 * t)])[None]  # 2 Hz and 20 Hz channels
    out = grid.band_wave_patches(x)
    assert out.shape == (1, 2, 11, 10)
    assert out[0, 0].std() > 0.5
    assert out[0, 1].std() < 0.05 * out[0, 0].std()  # what is left of 20 Hz is the transient at the window edges
