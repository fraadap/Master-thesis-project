"""Evaluation protocols of FACED: sizes, clip folds and absence of leakage."""

import numpy as np
import pytest

from crossstim.faced import meta as FM
from crossstim.faced import splits as SP


def test_shared_clips_split():
    sp = SP.make_split("split_fm")
    assert (len(sp.train_subjects), len(sp.val_subjects), len(sp.test_subjects)) == (80, 20, 23)
    assert sp.train_clips == list(range(FM.N_CLIPS))
    assert not sp.is_lco
    assert sp.eval_conditions() == {"all": list(range(FM.N_CLIPS))}


def test_leave_clip_out_folds_partition_the_clips():
    lab = np.asarray(FM.CLIP_LABELS)
    unseen = []
    for k in range(SP.n_folds("split_fm_lco")):
        sp = SP.make_split("split_fm_lco", k)
        assert not set(sp.train_clips) & set(sp.unseen_clips)
        # one clip of every emotional category per fold, the four neutral clips split two, one and one
        counts = np.bincount(lab[sp.unseen_clips], minlength=9)
        assert counts[FM.NEUTRAL_CLASS] == (2 if k == 0 else 1)
        assert all(counts[c] == 1 for c in range(9) if c != FM.NEUTRAL_CLASS)
        unseen += sp.unseen_clips
    assert sorted(unseen) == list(range(FM.N_CLIPS))


def test_ten_subject_folds_cover_every_subject_once():
    tests = [SP.make_split("lnso10", k).test_subjects for k in range(SP.n_folds("lnso10"))]
    sizes = sorted(len(t) for t in tests)
    assert sizes == [12] * 9 + [15]
    assert sorted(s for t in tests for s in t) == list(range(FM.N_SUBJECTS))
    for k in range(SP.n_folds("lnso10")):
        sp = SP.make_split("lnso10", k)
        assert len(sp.val_subjects) == round(0.1 * (FM.N_SUBJECTS - len(sp.test_subjects)))


@pytest.mark.parametrize("fold", [0, 1, 2])
def test_size_matched_training_matches_leave_clip_out(fold):
    lco = SP.make_split("split_fm_lco", fold)
    sm = SP.make_split("split_fm_sizematched", fold)
    assert sm.heldout_clips == lco.unseen_clips
    lab = np.asarray(FM.CLIP_LABELS)
    target = np.bincount(lab[lco.train_clips], minlength=9)
    for s in sm.train_subjects:
        assert np.array_equal(np.bincount(lab[sm.subject_train_clips(s)], minlength=9), target)
    # the held-out clips are seen by part of the training subjects, unlike leave-clip-out
    seen_by = SP.coverage(sm)
    assert all(0 < n < len(sm.train_subjects) for n in seen_by.values())


def test_leakage_is_detected():
    sp = SP.make_split("split_fm")
    sp.test_subjects = sp.test_subjects + [sp.train_subjects[0]]
    with pytest.raises(AssertionError, match="LEAKAGE"):
        SP.check_split(sp)
    with pytest.raises(AssertionError, match="LEAKAGE"):
        SP.check_windows_in_split([0, 1, 200], [0, 1, 2], range(123), range(28), "test")


def test_permuted_labels_keep_class_sizes():
    lab = np.asarray(FM.CLIP_LABELS)
    perm = SP.permute_clip_labels(lab, seed=3)
    assert not np.array_equal(perm, lab)
    assert np.array_equal(np.bincount(perm), np.bincount(lab))
