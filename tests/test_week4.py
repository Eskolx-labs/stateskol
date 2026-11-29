"""Week 4 tests: standard library only (the package stays stdlib-only).
NumPy and SciPy comparisons live in examples/reference_check_week4.py."""
import pytest

from stateskol.descriptive import (
    frequency_table, histogram_bins, skewness, kurtosis, covariance, pearson_r,
    bivariate_online_update, paired_audit,
)
from stateskol.errors import (
    EmptyDataError, UnsupportedRuleError, DimensionMismatchError,
    ZeroVarianceError, DegenerateBinError, InsufficientDataError,
)

D = [2, 4, 4, 4, 5, 5, 7, 9]
PX = [1, 2, 3, 4, 5]
PY = [2, 4, 5, 4, 5]


# ---------- tables
def test_fd_edges_hand_example():
    assert histogram_bins([1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx([1.0, 4.5, 8.0])

def test_fd_edges_second_example():
    # values from np.histogram_bin_edges(D, bins="fd")
    assert histogram_bins(D) == pytest.approx([2.0, 3.4, 4.8, 6.2, 7.6, 9.0])

def test_iqr_zero_raises():
    with pytest.raises(DegenerateBinError):
        histogram_bins([5, 5, 5, 5, 5, 9, 1])

def test_unsupported_rule():
    with pytest.raises(UnsupportedRuleError):
        histogram_bins(D, rule="sturges")

def test_explicit_edges_and_half_open():
    t = frequency_table([1, 2, 2, 3, 4], bins=[1, 2, 3, 4])
    assert t.counts == [1, 2, 2]          # [1,2) [2,3) [3,4]
    assert t.cumulative == [1, 3, 5]
    assert t.relative == pytest.approx([0.2, 0.4, 0.4])
    assert t.cumulative_relative[-1] == pytest.approx(1.0)

def test_default_table_counts():
    t = frequency_table(D)
    assert t.counts == [1, 3, 2, 1, 1]
    assert sum(t.counts) == len(D)

def test_values_outside_explicit_edges_reported():
    t = frequency_table([0, 1, 2, 3, 99], bins=[1, 2, 3])
    assert t.n_outside == 2 and sum(t.counts) == 3

def test_table_drops_missing():
    t = frequency_table([1, 2, None, float("nan"), 3, 4], bins=[1, 2, 3, 4])
    assert sum(t.counts) == 4

def test_empty_table():
    with pytest.raises(EmptyDataError):
        frequency_table([])


# ---------- shape (expected values computed once with scipy.stats)
def test_skewness_values():
    assert skewness(D, bias=True) == pytest.approx(0.65625, rel=1e-12)
    assert skewness(D, bias=False) == pytest.approx(0.8184875533567996, rel=1e-10)

@pytest.mark.parametrize("bias,fisher,expected", [
    (True, True, -0.21875),
    (True, False, 2.78125),
    (False, True, 0.9406249999999998),
    (False, False, 3.940625),
])
def test_kurtosis_values(bias, fisher, expected):
    assert kurtosis(D, fisher=fisher, bias=bias) == pytest.approx(expected, rel=1e-10)

def test_symmetric_skew_zero():
    assert skewness([1, 2, 3, 4, 5]) == pytest.approx(0.0, abs=1e-12)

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


# ---------- association
def test_cov_and_r_hand_worked():
    assert covariance(PX, PY) == pytest.approx(1.5)
    assert covariance(PX, PY, ddof=0) == pytest.approx(1.2)
    assert pearson_r(PX, PY) == pytest.approx(0.7745966692414834, rel=1e-12)

def test_perfect_correlation_exact_bounds():
    assert pearson_r([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson_r([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert -1.0 <= pearson_r(PX, PY) <= 1.0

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
    # kept pairs (1,2) (2,4) (5,10): cov = 78/9 = 26/3
    assert covariance(x, y) == pytest.approx(26 / 3)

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
    assert abs(pearson_r(xs, ys)) < 0.2
    assert pearson_r(xs + [100], ys + [100]) > 0.9


# ---------- numerics
SX = [1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4]
SY = [1e9 + 2, 1e9 + 4, 1e9 + 6, 1e9 + 8]

def test_shifted_cancellation():
    n = 4
    naive = (sum(a * b for a, b in zip(SX, SY)) - sum(SX) * sum(SY) / n) / (n - 1)
    mx, my = sum(SX) / n, sum(SY) / n
    two_pass = sum((a - mx) * (b - my) for a, b in zip(SX, SY)) / (n - 1)
    exact = 10 / 3
    assert abs(naive - exact) > 1.0          # naive formula returns garbage (0.0 here)
    assert covariance(SX, SY) == pytest.approx(exact, rel=1e-12)
    assert two_pass == pytest.approx(exact, rel=1e-12)
    assert pearson_r(SX, SY) == pytest.approx(1.0, rel=1e-12)

def test_streaming_equals_batch():
    xs = [float(i) + (i % 7) * 0.3 for i in range(60)]
    ys = [2.0 * v + (i % 5) for i, v in enumerate(xs)]
    st = bivariate_online_update(xs[:30], ys[:30])
    st = bivariate_online_update(xs[30:], ys[30:], state=st)
    assert st.covariance() == pytest.approx(covariance(xs, ys), rel=1e-12)

def test_online_length_mismatch():
    with pytest.raises(DimensionMismatchError):
        bivariate_online_update([1, 2], [1])