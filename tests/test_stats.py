import numpy as np
import pytest

from reattn_v2.stats import bootstrap_ci, paired_diff_ci


def test_constant_scores_have_zero_width():
    m, lo, hi = bootstrap_ci([50.0] * 200)
    assert m == lo == hi == 50.0


def test_ci_contains_mean_and_is_reproducible():
    x = np.random.default_rng(1).uniform(0, 100, 200)
    a = bootstrap_ci(x, seed=3)
    b = bootstrap_ci(x, seed=3)
    assert a == b
    assert a[1] <= a[0] <= a[2]


def test_binary_scores_width_matches_theory():
    # 12 of 200 correct (passage_retrieval_en in job 270989), score scale 0-100.
    x = np.array([100.0] * 12 + [0.0] * 188)
    m, lo, hi = bootstrap_ci(x)
    assert m == pytest.approx(6.0)
    se = 100 * np.sqrt(0.06 * 0.94 / 200)
    assert (hi - lo) == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_paired_diff_rejects_length_mismatch():
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2], [1, 2, 3])


def test_paired_diff_of_identical_runs_is_zero():
    x = np.random.default_rng(0).uniform(0, 100, 50)
    assert paired_diff_ci(x, x) == (0.0, 0.0, 0.0)
