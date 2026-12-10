import pytest

from stateskol.distributions import Bernoulli
from stateskol.errors import DomainError, ParameterError, SupportError


@pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 1.0])
def test_pmf_sums_to_one(p):
    d = Bernoulli(p)
    assert abs(d.pmf(0) + d.pmf(1) - 1.0) <= 1e-14


def test_hand_worked_half():
    d = Bernoulli(0.5)
    assert d.pmf(0) == 0.5 and d.pmf(1) == 0.5
    assert d.cdf(0) == 0.5 and d.cdf(1) == 1.0
    assert d.sf(0) == 0.5 and d.sf(1) == 0.0
    assert d.mean() == 0.5 and d.var() == 0.25


def test_p_zero_and_one():
    d0, d1 = Bernoulli(0.0), Bernoulli(1.0)
    assert d0.pmf(1) == 0.0 and d0.cdf(0) == 1.0
    assert d1.pmf(0) == 0.0 and d1.cdf(0) == 0.0
    assert d0.var() == 0.0 and d1.var() == 0.0
    assert d0.ppf(0.7) == 0 and d1.ppf(0.7) == 1


@pytest.mark.parametrize("k", [-1, 2, 10, 0.5, -0.3])
def test_pmf_outside_support_is_zero(k):
    assert Bernoulli(0.3).pmf(k) == 0.0


def test_cdf_sf_outside_support():
    d = Bernoulli(0.3)
    assert d.cdf(-1) == 0.0 and d.sf(-1) == 1.0
    assert d.cdf(5) == 1.0 and d.sf(5) == 0.0
    assert d.cdf(0.7) == d.cdf(0)  # step function


def test_cdf_plus_sf_is_one():
    d = Bernoulli(0.3)
    for k in (-1, 0, 0.5, 1, 2):
        assert abs(d.cdf(k) + d.sf(k) - 1.0) <= 1e-14


def test_ppf_round_trip():
    d = Bernoulli(0.3)
    assert d.ppf(0.0) == 0
    assert d.ppf(0.7) == 0   # cdf(0) = 0.7
    assert d.ppf(0.71) == 1
    assert d.ppf(1.0) == 1


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), "0.5", True, None])
def test_bad_p(p):
    with pytest.raises(ParameterError):
        Bernoulli(p)


@pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
def test_bad_q(q):
    with pytest.raises(DomainError):
        Bernoulli(0.5).ppf(q)


def test_bad_k():
    with pytest.raises(SupportError):
        Bernoulli(0.5).pmf("a")
    with pytest.raises(SupportError):
        Bernoulli(0.5).pmf(float("nan"))


def test_rvs_seeded_and_valid():
    d = Bernoulli(0.3)
    assert d.rvs(size=50, seed=1) == d.rvs(size=50, seed=1)
    assert set(d.rvs(size=200, seed=2)) <= {0, 1}
    assert d.rvs(seed=3) in (0, 1)
    with pytest.raises(ValueError):
        d.rvs(size=0)


def test_docstring_example():
    import doctest
    from stateskol.distributions import bernoulli
    assert doctest.testmod(bernoulli).failed == 0