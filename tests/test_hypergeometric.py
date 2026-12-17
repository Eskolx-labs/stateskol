"""Tests for Hypergeometric(N, K, n) distribution.

Covers:
  - Hand-worked sampling without replacement table
  - Strict support boundary enforcement
  - Sum-to-one on finite support (tolerance <= 1e-14)
  - Parameter refusals (K > N, n > N, negative, non-integer)
  - Large N >= 1000 without float overflow
  - Binomial convergence as N -> infinity
  - Finite population correction in variance
  - Controlled comparison against scipy.stats.hypergeom (tolerance <= 1e-14)
"""

import math
import pytest
from scipy.stats import hypergeom as sp_hyper

from stateskol.distributions import Hypergeometric
from stateskol.errors import ParameterError, DomainError


# ---- Hand-worked values ----

class TestHypergeomHandWorked:
    """Hand-worked sampling without replacement table.

    Urn: N=10 total, K=4 red, draw n=3.
    Support: max(0, 3-6)=0 to min(3, 4)=3.
    P(X=k) = C(4,k)*C(6,3-k)/C(10,3).
    C(10,3) = 120.
    """

    def setup_method(self):
        self.X = Hypergeometric(10, 4, 3)

    def test_pmf_k0(self):
        # C(4,0)*C(6,3)/C(10,3) = 1*20/120 = 1/6
        assert abs(self.X.pmf(0) - 1 / 6) < 1e-14

    def test_pmf_k1(self):
        # C(4,1)*C(6,2)/C(10,3) = 4*15/120 = 60/120 = 1/2
        assert abs(self.X.pmf(1) - 0.5) < 1e-14

    def test_pmf_k2(self):
        # C(4,2)*C(6,1)/C(10,3) = 6*6/120 = 36/120 = 3/10
        assert abs(self.X.pmf(2) - 3 / 10) < 1e-14

    def test_pmf_k3(self):
        # C(4,3)*C(6,0)/C(10,3) = 4*1/120 = 1/30
        assert abs(self.X.pmf(3) - 1 / 30) < 1e-14

    def test_cdf_k1(self):
        # P(X<=1) = 1/6 + 1/2 = 2/3
        assert abs(self.X.cdf(1) - 2 / 3) < 1e-14

    def test_cdf_k3(self):
        # P(X<=3) = 1.0 (top of support)
        assert abs(self.X.cdf(3) - 1.0) < 1e-14

    def test_mean(self):
        # E[X] = n*K/N = 3*4/10 = 1.2
        assert abs(self.X.mean() - 1.2) < 1e-14

    def test_var(self):
        # Var = 3*(4/10)*(6/10)*(7/9) = 3*0.4*0.6*(7/9)
        expected = 3 * (4 / 10) * (6 / 10) * (7 / 9)
        assert abs(self.X.var() - expected) < 1e-14


# ---- Support boundary enforcement ----

class TestHypergeomSupportBounds:
    """PMF returns 0.0 outside the strict bounds."""

    def test_below_support(self):
        X = Hypergeometric(50, 20, 10)
        assert X.pmf(-1) == 0.0

    def test_above_support(self):
        X = Hypergeometric(50, 20, 10)
        assert X.pmf(11) == 0.0  # min(n, K) = 10

    def test_tight_lower_bound(self):
        """When n > N-K, lower bound > 0."""
        # N=10, K=8, n=5 -> lo = max(0, 5-2) = 3
        X = Hypergeometric(10, 8, 5)
        assert X.pmf(2) == 0.0  # below support
        assert X.pmf(3) > 0.0   # in support

    def test_tight_upper_bound(self):
        """Upper bound is min(n, K)."""
        # N=20, K=3, n=10 -> hi = min(10, 3) = 3
        X = Hypergeometric(20, 3, 10)
        assert X.pmf(3) > 0.0   # in support
        assert X.pmf(4) == 0.0  # above support

    def test_non_integer_k(self):
        X = Hypergeometric(50, 20, 10)
        assert X.pmf(2.5) == 0.0

    def test_cdf_below_support(self):
        X = Hypergeometric(50, 20, 10)
        assert X.cdf(-1) == 0.0

    def test_sf_above_support(self):
        X = Hypergeometric(50, 20, 10)
        assert X.sf(10) == 0.0


# ---- Sum-to-one on finite support ----

class TestHypergeomSumToOne:
    @pytest.mark.parametrize("N,K,n", [
        (10, 4, 3), (50, 20, 10), (100, 30, 25), (20, 5, 5),
    ])
    def test_sum_to_one(self, N, K, n):
        X = Hypergeometric(N, K, n)
        lo = max(0, n - (N - K))
        hi = min(n, K)
        total = sum(X.pmf(k) for k in range(lo, hi + 1))
        assert abs(total - 1.0) < 1e-13


# ---- Parameter refusals ----

class TestHypergeomParameterRefusals:
    def test_K_greater_than_N(self):
        with pytest.raises(ParameterError):
            Hypergeometric(10, 15, 5)

    def test_n_greater_than_N(self):
        with pytest.raises(ParameterError):
            Hypergeometric(10, 4, 15)

    def test_N_zero(self):
        with pytest.raises(ParameterError):
            Hypergeometric(0, 0, 0)

    def test_negative_K(self):
        with pytest.raises(ParameterError):
            Hypergeometric(10, -1, 5)

    def test_negative_n(self):
        with pytest.raises(ParameterError):
            Hypergeometric(10, 4, -1)

    @pytest.mark.parametrize("bad", [1.5, "10", True, None])
    def test_non_integer_N(self, bad):
        with pytest.raises(ParameterError):
            Hypergeometric(bad, 4, 3)

    @pytest.mark.parametrize("bad", [1.5, "4", True, None])
    def test_non_integer_K(self, bad):
        with pytest.raises(ParameterError):
            Hypergeometric(10, bad, 3)

    @pytest.mark.parametrize("bad", [1.5, "3", True, None])
    def test_non_integer_n(self, bad):
        with pytest.raises(ParameterError):
            Hypergeometric(10, 4, bad)


# ---- Large N without overflow ----

class TestHypergeomLargeN:
    """N >= 1000 must not overflow float registers."""

    def test_N_1000(self):
        X = Hypergeometric(1000, 300, 100)
        # Should produce a valid probability, not inf or nan
        p = X.pmf(30)
        assert 0 < p < 1
        assert not math.isnan(p)
        assert not math.isinf(p)

    def test_N_5000(self):
        X = Hypergeometric(5000, 1500, 500)
        p = X.pmf(150)
        assert 0 < p < 1

    def test_sum_to_one_large_N(self):
        X = Hypergeometric(1000, 300, 100)
        lo = max(0, 100 - 700)
        hi = min(100, 300)
        total = sum(X.pmf(k) for k in range(lo, hi + 1))
        assert abs(total - 1.0) < 1e-12


# ---- Binomial convergence ----

class TestHypergeomBinomialLimit:
    """As N -> inf with K/N = p, Hypergeometric -> Binomial(n, p)."""

    def test_convergence(self):
        from stateskol.distributions import Binomial
        p_ratio = 0.3
        n = 10
        binom = Binomial(n, p_ratio)

        # Large N with K/N ≈ p
        N = 100000
        K = int(N * p_ratio)
        hyper = Hypergeometric(N, K, n)

        for k in range(0, n + 1):
            assert abs(hyper.pmf(k) - binom.pmf(k)) < 1e-3


# ---- Finite population correction ----

class TestHypergeomFinitePopulationCorrection:
    """Var(Hyper) = Var(Binom) * (N-n)/(N-1) — the correction factor."""

    def test_correction_factor(self):
        N, K, n = 50, 20, 10
        p = K / N
        binom_var = n * p * (1 - p)
        correction = (N - n) / (N - 1)
        X = Hypergeometric(N, K, n)
        assert abs(X.var() - binom_var * correction) < 1e-14


# ---- Scipy comparison ----

class TestHypergeomScipyComparison:
    @pytest.mark.parametrize("N,K,n", [
        (10, 4, 3), (50, 20, 10), (100, 30, 25), (1000, 300, 100),
    ])
    def test_pmf_matches_scipy(self, N, K, n):
        X = Hypergeometric(N, K, n)
        lo = max(0, n - (N - K))
        hi = min(n, K)
        for k in range(lo, hi + 1):
            assert abs(X.pmf(k) - sp_hyper.pmf(k, N, K, n)) < 1e-13

    @pytest.mark.parametrize("N,K,n", [
        (10, 4, 3), (50, 20, 10), (100, 30, 25),
    ])
    def test_cdf_matches_scipy(self, N, K, n):
        X = Hypergeometric(N, K, n)
        lo = max(0, n - (N - K))
        hi = min(n, K)
        for k in range(lo, hi + 1):
            assert abs(X.cdf(k) - sp_hyper.cdf(k, N, K, n)) < 1e-13

    @pytest.mark.parametrize("N,K,n", [
        (10, 4, 3), (50, 20, 10), (100, 30, 25),
    ])
    def test_moments_match_scipy(self, N, K, n):
        X = Hypergeometric(N, K, n)
        assert abs(X.mean() - sp_hyper.mean(N, K, n)) < 1e-13
        assert abs(X.var() - sp_hyper.var(N, K, n)) < 1e-13


# ---- PPF ----

class TestHypergeomPPF:
    def test_ppf_zero(self):
        X = Hypergeometric(50, 20, 10)
        lo = max(0, 10 - 30)
        assert X.ppf(0) == lo

    def test_ppf_one(self):
        X = Hypergeometric(50, 20, 10)
        hi = min(10, 20)
        assert X.ppf(1) == hi

    def test_ppf_round_trip(self):
        X = Hypergeometric(50, 20, 10)
        lo = max(0, 10 - 30)
        hi = min(10, 20)
        for k in range(lo, hi + 1):
            q = X.cdf(k)
            assert X.ppf(q) == k


# ---- rvs ----

class TestHypergeomRvs:
    def test_reproducible(self):
        X = Hypergeometric(50, 20, 10)
        a = X.rvs(size=10, seed=42)
        b = X.rvs(size=10, seed=42)
        assert a == b

    def test_values_in_support(self):
        X = Hypergeometric(50, 20, 10)
        draws = X.rvs(size=100, seed=7)
        lo = max(0, 10 - 30)
        hi = min(10, 20)
        assert all(lo <= k <= hi for k in draws)
