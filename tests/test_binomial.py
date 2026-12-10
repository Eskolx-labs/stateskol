import math

import pytest

from stateskol.distributions import Binomial
from stateskol.errors import DomainError, ParameterError, SupportError

PAIRS = [(0, 0.5), (1, 0.3), (5, 0.4), (10, 0.5), (50, 0.1),
         (200, 0.5), (500, 0.9), (1000, 0.37)]


def tol(n):
    """Honest tolerance: log-space error grows with n (see measurements)."""
    return max(1e-14, 1e-15 * n)


# ---- hand-worked audit: n = 5, p = 0.4 -------------------------------------
HAND_PMF = [0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024]


def test_hand_worked_n5_p04():
    d = Binomial(5, 0.4)
    for k, expected in enumerate(HAND_PMF):
        assert d.pmf(k) == pytest.approx(expected, abs=1e-14)
    running = 0.0
    for k, expected in enumerate(HAND_PMF):
        running += expected
        assert d.cdf(k) == pytest.approx(running, abs=1e-14)
    assert d.mean() == pytest.approx(2.0, abs=1e-14)
    assert d.var() == pytest.approx(1.2, abs=1e-14)


# ---- sum to one -------------------------------------------------------------
@pytest.mark.parametrize("n,p", PAIRS)
def test_pmf_sums_to_one(n, p):
    d = Binomial(n, p)
    assert abs(math.fsum(d.pmf(k) for k in range(n + 1)) - 1.0) <= tol(n)


# ---- boundary pack ----------------------------------------------------------
def test_p_zero():
    d = Binomial(10, 0.0)
    assert d.pmf(0) == 1.0 and d.pmf(1) == 0.0
    assert d.cdf(0) == 1.0 and d.sf(0) == 0.0
    assert d.mean() == 0.0 and d.var() == 0.0


def test_p_one():
    d = Binomial(10, 1.0)
    assert d.pmf(10) == 1.0 and d.pmf(9) == 0.0
    assert d.cdf(9) == 0.0 and d.sf(9) == 1.0
    assert d.mean() == 10.0 and d.var() == 0.0


def test_n_zero():
    d = Binomial(0, 0.5)
    assert d.pmf(0) == 1.0 and d.cdf(0) == 1.0 and d.sf(0) == 0.0
    assert d.ppf(0.5) == 0 and d.mean() == 0.0


def test_out_of_support_k():
    d = Binomial(10, 0.3)
    assert d.pmf(-1) == 0.0 and d.pmf(11) == 0.0 and d.pmf(2.5) == 0.0
    assert d.cdf(-1) == 0.0 and d.sf(-1) == 1.0
    assert d.cdf(10) == 1.0 and d.cdf(99) == 1.0
    assert d.sf(10) == 0.0 and d.sf(99) == 0.0
    assert d.pmf(3.0) == d.pmf(3)
    assert d.cdf(3.9) == d.cdf(3)


@pytest.mark.parametrize("n", [-1, 2.5, 5.0, "5", None, True])
def test_bad_n(n):
    with pytest.raises(ParameterError):
        Binomial(n, 0.5)


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), "0.5", None, True])
def test_bad_p(p):
    with pytest.raises(ParameterError):
        Binomial(10, p)


@pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
def test_bad_q(q):
    with pytest.raises(DomainError):
        Binomial(10, 0.5).ppf(q)


def test_bad_k():
    with pytest.raises(SupportError):
        Binomial(10, 0.5).pmf("a")
    with pytest.raises(SupportError):
        Binomial(10, 0.5).cdf(float("nan"))


def test_large_n_no_overflow():
    d = Binomial(10000, 0.5)
    v = d.pmf(5000)
    assert math.isfinite(v) and 0.0 < v < 0.01
    assert math.isfinite(d.cdf(5000)) and math.isfinite(d.sf(5000))
    assert abs(d.cdf(5000) + d.sf(5000) - 1.0) <= 1e-10


def test_n200_k100():
    exact = math.comb(200, 100) / 2 ** 200
    assert Binomial(200, 0.5).pmf(100) == pytest.approx(exact, abs=1e-14)


def test_upper_tail_is_not_zero():
    d = Binomial(200, 0.5)
    s = d.sf(180)
    assert 0.0 < s < 1e-30
    assert s == pytest.approx(1.2379214079e-34, rel=1e-6)


# ---- cdf / sf / ppf ---------------------------------------------------------
@pytest.mark.parametrize("n,p", PAIRS)
def test_cdf_monotone_and_complement(n, p):
    d = Binomial(n, p)
    prev = 0.0
    for k in range(0, n + 1, max(1, n // 50)):
        c = d.cdf(k)
        assert prev - 1e-15 <= c <= 1.0
        assert abs(c + d.sf(k) - 1.0) <= tol(n)
        prev = c


@pytest.mark.parametrize("n,p", [(5, 0.4), (10, 0.5), (50, 0.1), (200, 0.5)])
def test_ppf_round_trip(n, p):
    d = Binomial(n, p)
    for k in range(n + 1):
        if d.pmf(k) > 1e-9:
            assert d.ppf(d.cdf(k)) == k
    assert d.ppf(0.0) == 0
    assert d.ppf(1.0) == n


def test_ppf_is_smallest_k():
    d = Binomial(20, 0.3)
    for q in (0.05, 0.3, 0.5, 0.9, 0.999):
        k = d.ppf(q)
        assert d.cdf(k) >= q
        assert k == 0 or d.cdf(k - 1) < q


def test_rvs_seeded_and_in_support():
    d = Binomial(10, 0.3)
    assert d.rvs(size=100, seed=7) == d.rvs(size=100, seed=7)
    assert all(0 <= x <= 10 for x in d.rvs(size=500, seed=8))
    assert 0 <= d.rvs(seed=1) <= 10
    with pytest.raises(ValueError):
        d.rvs(size=0)


def test_docstring_example():
    import doctest
    from stateskol.distributions import binomial
    assert doctest.testmod(binomial).failed == 0


# ---- controlled comparison with SciPy (reference only) ----------------------
scipy_stats = pytest.importorskip("scipy.stats")


@pytest.mark.parametrize("n,p", PAIRS)
def test_matches_scipy(n, p):
    d, ref = Binomial(n, p), scipy_stats.binom(n, p)
    t = tol(n)
    ks = list(range(0, n + 1, max(1, n // 100))) + [n]
    for k in ks:
        assert abs(d.pmf(k) - ref.pmf(k)) <= t
        assert abs(d.cdf(k) - ref.cdf(k)) <= 10 * t
        assert d.sf(k) == pytest.approx(ref.sf(k), rel=1e-9, abs=1e-14)
    for q in (0.001, 0.1, 0.5, 0.9, 0.999):
        assert d.ppf(q) == ref.ppf(q)
    assert d.mean() == pytest.approx(ref.mean(), abs=1e-12)
    assert d.var() == pytest.approx(ref.var(), abs=1e-12)