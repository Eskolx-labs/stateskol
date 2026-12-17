"""Tests for Poisson(mu) distribution.

Covers:
  - Hand-worked PMF, CDF, mean, and variance for small mu
  - Sum-to-one with dynamic truncation (tolerance <= 1e-14)
  - Parameter refusals (mu <= 0, non-numeric, NaN, Inf)
  - Out-of-support k (negative, non-integer)
  - Equi-dispersion: Var(X) == E[X] == mu
  - Binomial convergence: Poisson is the limit of Binomial(n, p) as n->inf, p->0, np=mu
  - Controlled comparison against scipy.stats.poisson (tolerance <= 1e-14)
"""

import math
import pytest
from scipy.stats import poisson as sp_poisson

from stateskol.distributions import Poisson
from stateskol.errors import ParameterError, DomainError, SupportError


# ---- Hand-worked values ----

class TestPoissonHandWorked:
    """PMF, CDF, mean, variance calculated by hand, matched digit-for-digit."""

    def test_pmf_mu1(self):
        """P(X=0) = e^{-1} ≈ 0.367879..., P(X=1) = e^{-1} ≈ 0.367879..."""
        X = Poisson(1.0)
        assert abs(X.pmf(0) - math.exp(-1)) < 1e-15
        assert abs(X.pmf(1) - math.exp(-1)) < 1e-15
        # P(X=2) = e^{-1} * 1^2 / 2! = e^{-1}/2
        assert abs(X.pmf(2) - math.exp(-1) / 2) < 1e-15

    def test_pmf_mu5(self):
        """P(X=3) = e^{-5} * 5^3 / 3! = e^{-5} * 125/6."""
        X = Poisson(5.0)
        expected = math.exp(-5) * (5 ** 3) / math.factorial(3)
        assert abs(X.pmf(3) - expected) < 1e-14

    def test_cdf_mu1(self):
        """P(X<=2) = e^{-1}(1 + 1 + 1/2) = e^{-1} * 2.5."""
        X = Poisson(1.0)
        expected = math.exp(-1) * (1 + 1 + 0.5)
        assert abs(X.cdf(2) - expected) < 1e-14

    def test_mean_and_var(self):
        """E[X] = Var(X) = mu for any mu."""
        for mu in [0.1, 1.0, 5.0, 50.0, 100.0]:
            X = Poisson(mu)
            assert X.mean() == mu
            assert X.var() == mu

    def test_std(self):
        X = Poisson(4.0)
        assert abs(X.std() - 2.0) < 1e-15


# ---- Equi-dispersion ----

class TestPoissonEquiDispersion:
    """Poisson forces Var(X) = E[X]. This is its signature property."""

    @pytest.mark.parametrize("mu", [0.5, 1.0, 3.0, 10.0, 100.0])
    def test_var_equals_mean(self, mu):
        X = Poisson(mu)
        assert X.var() == X.mean()


# ---- Sum-to-one (dynamic truncation) ----

class TestPoissonSumToOne:
    """Sum of PMF over support must equal 1.0 within 1e-14."""

    @pytest.mark.parametrize("mu,tol", [
        (0.5, 1e-14), (1.0, 1e-14), (5.0, 1e-14), (20.0, 1e-14),
        (100.0, 1e-13),  # large mu: summing ~200 terms accumulates float error
    ])
    def test_sum_to_one(self, mu, tol):
        X = Poisson(mu)
        # Dynamic truncation: mean + 15*std covers far into the tail
        k_max = max(int(mu + 15 * math.sqrt(mu)), 30)
        total = sum(X.pmf(k) for k in range(0, k_max + 1))
        assert abs(total - 1.0) < tol


# ---- Parameter refusals ----

class TestPoissonParameterRefusals:
    """ParameterError for invalid mu values."""

    @pytest.mark.parametrize("bad_mu", [0, -1, -0.5])
    def test_mu_not_positive(self, bad_mu):
        with pytest.raises(ParameterError):
            Poisson(bad_mu)

    def test_mu_nan(self):
        with pytest.raises(ParameterError):
            Poisson(float("nan"))

    def test_mu_inf(self):
        with pytest.raises(ParameterError):
            Poisson(float("inf"))

    @pytest.mark.parametrize("bad_mu", ["5", True, None, [5]])
    def test_mu_non_numeric(self, bad_mu):
        with pytest.raises(ParameterError):
            Poisson(bad_mu)


# ---- Out-of-support k ----

class TestPoissonOutOfSupport:
    """PMF returns 0.0 for k outside support or non-integer k."""

    def test_negative_k(self):
        X = Poisson(3.0)
        assert X.pmf(-1) == 0.0
        assert X.pmf(-100) == 0.0

    def test_non_integer_k(self):
        X = Poisson(3.0)
        assert X.pmf(2.5) == 0.0
        assert X.pmf(0.1) == 0.0

    def test_cdf_below_support(self):
        X = Poisson(3.0)
        assert X.cdf(-1) == 0.0

    def test_sf_below_support(self):
        X = Poisson(3.0)
        assert X.sf(-1) == 1.0


# ---- PPF domain checks ----

class TestPoissonPPF:
    def test_ppf_zero(self):
        X = Poisson(3.0)
        assert X.ppf(0) == 0

    def test_ppf_one_raises(self):
        X = Poisson(3.0)
        with pytest.raises(DomainError):
            X.ppf(1)

    def test_ppf_out_of_range(self):
        X = Poisson(3.0)
        with pytest.raises(DomainError):
            X.ppf(-0.1)
        with pytest.raises(DomainError):
            X.ppf(1.5)

    def test_ppf_round_trip(self):
        """ppf(cdf(k)) should return k for values in bulk of distribution."""
        X = Poisson(5.0)
        for k in range(0, 15):
            q = X.cdf(k)
            if q < 1.0:
                assert X.ppf(q) == k


# ---- Binomial convergence ----

class TestPoissonBinomialLimit:
    """Poisson(mu) is the limit of Binomial(n, mu/n) as n -> infinity."""

    def test_binomial_convergence(self):
        from stateskol.distributions import Binomial
        mu = 3.0
        poi = Poisson(mu)
        # Large n, small p = mu/n
        n = 10000
        binom = Binomial(n, mu / n)
        for k in range(0, 10):
            assert abs(poi.pmf(k) - binom.pmf(k)) < 1e-3


# ---- Scipy comparison ----

class TestPoissonScipyComparison:
    """Controlled comparison against scipy.stats.poisson to 1e-14."""

    @pytest.mark.parametrize("mu", [1.0, 5.0, 20.0, 100.0])
    def test_pmf_matches_scipy(self, mu):
        X = Poisson(mu)
        for k in range(0, int(mu + 4 * math.sqrt(mu)) + 1):
            assert abs(X.pmf(k) - sp_poisson.pmf(k, mu)) < 1e-14

    @pytest.mark.parametrize("mu", [1.0, 5.0, 20.0])
    def test_cdf_matches_scipy(self, mu):
        X = Poisson(mu)
        for k in range(0, int(mu + 4 * math.sqrt(mu)) + 1):
            assert abs(X.cdf(k) - sp_poisson.cdf(k, mu)) < 1e-14

    @pytest.mark.parametrize("mu", [1.0, 5.0, 20.0])
    def test_sf_matches_scipy(self, mu):
        X = Poisson(mu)
        for k in range(0, int(mu + 4 * math.sqrt(mu)) + 1):
            assert abs(X.sf(k) - sp_poisson.sf(k, mu)) < 1e-13

    @pytest.mark.parametrize("mu", [1.0, 5.0, 20.0])
    def test_moments_match_scipy(self, mu):
        X = Poisson(mu)
        assert abs(X.mean() - sp_poisson.mean(mu)) < 1e-15
        assert abs(X.var() - sp_poisson.var(mu)) < 1e-15


# ---- rvs ----

class TestPoissonRvs:
    def test_reproducible(self):
        X = Poisson(5.0)
        a = X.rvs(size=10, seed=42)
        b = X.rvs(size=10, seed=42)
        assert a == b

    def test_single_draw(self):
        X = Poisson(5.0)
        val = X.rvs(seed=99)
        assert isinstance(val, int)

    def test_invalid_size(self):
        X = Poisson(5.0)
        with pytest.raises(ValueError):
            X.rvs(size=0)
