import math
import numpy as np
import pytest
from scipy import stats

from stateskol.descriptive import (
    frequency_table, histogram_bins, skewness, kurtosis, covariance, pearson_r,
    bivariate_online_update, paired_audit,
)
from stateskol.errors import (
    EmptyDataError, UnsupportedRuleError, DimensionMismatchError,
    ZeroVarianceError, DegenerateBinError, InsufficientDataError,
)

RNG = np.random.default_rng(42)
DATA = RNG.normal(10, 3, 200).tolist()
X = RNG.normal(0, 1, 100).tolist()
Y = (0.6 * np.array(X) + RNG.normal(0, 1, 100)).tolist()


# ---------- tables (test_tables)
def test_fd_edges_match_numpy():
    ours = histogram_bins(DATA)
    theirs = np.histogram_bin_edges(DATA, bins="fd")
    assert len(ours) == len(theirs)
    assert np.allclose(ours, theirs, rtol=1e-12)

def test_fd_hand_example():
    assert histogram_bins([1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx([1.0, 4.5, 8.0])

def test_iqr_zero_raises():
    with pytest.raises(DegenerateBinError):
        histogram_bins([5, 5, 5, 5, 5, 9, 1])

def test_unsupported_rule():
    with pytest.raises(UnsupportedRuleError):
        histogram_bins(DATA, rule="sturges")

def test_explicit_edges_and_half_open():
    t = frequency_table([1, 2, 2, 3, 4], bins=[1, 2, 3, 4])
    # [1,2) [2,3) [3,4]  -> 1, 2, 2
    assert t.counts == [1, 2, 2]
    assert t.cumulative == [1, 3, 5]
    assert t.relative == pytest.approx([0.2, 0.4, 0.4])
    assert t.cumulative_relative[-1] == pytest.approx(1.0)

def test_counts_match_numpy():
    t = frequency_table(DATA)
    counts, _ = np.histogram(DATA, bins=np.array(t.edges))
    assert t.counts == counts.tolist()
    assert sum(t.counts) == len(DATA)

def test_values_outside_explicit_edges_reported():
    t = frequency_table([0, 1, 2, 3, 99], bins=[1, 2, 3])
    assert t.n_outside == 2 and sum(t.counts) == 3

def test_table_drops_missing():
    t = frequency_table([1, 2, None, float("nan"), 3, 4], bins=[1, 2, 3, 4])
    assert sum(t.counts) == 4

def test_empty_table():
    with pytest.raises(EmptyDataError):
        frequency_table([])


# ---------- shape (test_shape)
@pytest.mark.parametrize("bias", [True, False])
def test_skew_matches_scipy(bias):
    assert skewness(DATA, bias=bias) == pytest.approx(stats.skew(DATA, bias=bias), rel=1e-10)

@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("fisher", [True, False])
def test_kurtosis_matches_scipy(bias, fisher):
    assert kurtosis(DATA, fisher=fisher, bias=bias) == pytest.approx(
        stats.kurtosis(DATA, fisher=fisher, bias=bias), rel=1e-10)

def test_symmetric_skew_zero():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)

def test_hand_worked_small_set():
    # data 2,4,4,4,5,5,7,9: mean 5, m2=4, m3=5.25, m4=44.5
    d = [2, 4, 4, 4, 5, 5, 7, 9]
    assert skewness(d, bias=True) == pytest.approx(0.65625)
    assert kurtosis(d, fisher=True, bias=True) == pytest.approx(-0.21875)

def test_min_sample_sizes():
    with pytest.raises(InsufficientDataError):
        skewness([1, 2])
    with pytest.raises(InsufficientDataError):
        kurtosis([1, 2, 3])

def test_constant_shape_refused():
    with pytest.raises(ZeroVarianceError):
        skewness([3, 3, 3, 3])
    with pytest.raises(ZeroVarianceError):
        kurtosis([3, 3, 3, 3])

def test_empty_shape():
    with pytest.raises(EmptyDataError):
        skewness([])


# ---------- association (test_association)
def test_cov_matches_numpy():
    assert covariance(X, Y) == pytest.approx(np.cov(X, Y)[0, 1], rel=1e-12)
    assert covariance(X, Y, ddof=0) == pytest.approx(np.cov(X, Y, ddof=0)[0, 1], rel=1e-12)

def test_pearson_matches_numpy_and_bounded():
    r = pearson_r(X, Y)
    assert r == pytest.approx(np.corrcoef(X, Y)[0, 1], rel=1e-12)
    assert -1.0 <= r <= 1.0

def test_perfect_correlation_exact_bounds():
    assert pearson_r([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson_r([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)

def test_length_mismatch():
    with pytest.raises(DimensionMismatchError):
        covariance([1, 2, 3], [1, 2])
    with pytest.raises(DimensionMismatchError):
        pearson_r([1, 2, 3], [1, 2])

def test_zero_variance_refused():
    with pytest.raises(ZeroVarianceError):
        pearson_r([1, 1, 1], [1, 2, 3])
    with pytest.raises(ZeroVarianceError):
        pearson_r([1, 2, 3], [4, 4, 4])

def test_complete_case_pairing():
    x = [1, 2, None, 4, 5]
    y = [2, 4, 6, float("nan"), 10]
    assert paired_audit(x, y) == {"n_in": 5, "n_dropped": 2, "n_kept": 3, "dropped_indices": [2, 3]}
    assert covariance(x, y) == pytest.approx(np.cov([1, 2, 5], [2, 4, 10])[0, 1])

def test_empty_pairs():
    with pytest.raises(EmptyDataError):
        covariance([], [])
    with pytest.raises(EmptyDataError):
        covariance([None], [1])

def test_tied_values_ok():
    assert pearson_r([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0, abs=1e-12)

def test_extreme_outlier_still_bounded():
    r = pearson_r([1, 2, 3, 4, 1e12], [2, 1, 4, 3, 1e12])
    assert -1.0 <= r <= 1.0

def test_nonlinear_r_zero():
    xs = [i / 10 for i in range(-30, 31)]
    ys = [v * v for v in xs]
    assert pearson_r(xs, ys) == pytest.approx(0.0, abs=1e-12)

def test_leverage_point():
    xs = [-2, -1, 0, 1, 2, -2, -1, 1, 2, 0]
    ys = [1, -1, 0, 1, -1, -1, 1, -1, 1, 0]
    base = pearson_r(xs, ys)
    assert abs(base) < 0.2
    assert pearson_r(xs + [100], ys + [100]) > 0.9


# ---------- numerics (test_numerics)
SX = [1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4]
SY = [1e9 + 2, 1e9 + 4, 1e9 + 6, 1e9 + 8]

def test_shifted_cancellation():
    n = 4
    naive = (sum(a * b for a, b in zip(SX, SY)) - sum(SX) * sum(SY) / n) / (n - 1)
    mx, my = sum(SX) / n, sum(SY) / n
    two_pass = sum((a - mx) * (b - my) for a, b in zip(SX, SY)) / (n - 1)
    chan = covariance(SX, SY)
    exact = 10 / 3
    assert abs(naive - exact) > 1.0          # naive formula returns garbage (0.0 here)
    assert chan == pytest.approx(exact, rel=1e-12)
    assert two_pass == pytest.approx(exact, rel=1e-12)
    assert pearson_r(SX, SY) == pytest.approx(1.0, rel=1e-12)

def test_streaming_equals_batch():
    st = bivariate_online_update(X[:50], Y[:50])
    st = bivariate_online_update(X[50:], Y[50:], state=st)
    assert st.covariance() == pytest.approx(covariance(X, Y), rel=1e-12)

def test_online_length_mismatch():
    with pytest.raises(DimensionMismatchError):
        bivariate_online_update([1, 2], [1])