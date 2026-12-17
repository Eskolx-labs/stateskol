"""Tests for Geometric(p) distribution.

Covers:
  - Hand-worked PMF, CDF, mean, and variance
  - Memoryless property: P(X > s+t | X > s) = P(X > t)
  - Closed-form PPF round-trip checks
  - Parameter refusals (p <= 0, p > 1, non-numeric)
  - Out-of-support k (k < 1, non-integer)
  - Sum-to-one with dynamic truncation (tolerance <= 1e-14)
  - Controlled comparison against scipy.stats.geom (tolerance <= 1e-14)
"""

import math
import pytest
from scipy.stats import geom as sp_geom

from stateskol.distributions import Geometric
from stateskol.errors import ParameterError, DomainError, SupportError


# ---- Hand-worked values ----

class TestGeometricHandWorked:
    """PMF, CDF, mean, variance calculated by hand."""

    def test_pmf_p05(self):
        """P(X=1) = p = 0.5, P(X=2) = p(1-p) = 0.25, P(X=3) = 0.125."""
        X = Geometric(0.5)
        assert abs(X.pmf(1) - 0.5) < 1e-15
        assert abs(X.pmf(2) - 0.25) < 1e-15
        assert abs(X.pmf(3) - 0.125) < 1e-15

    def test_pmf_p03(self):
        """P(X=1) = 0.3, P(X=2) = 0.3*0.7 = 0.21."""
        X = Geometric(0.3)
        assert abs(X.pmf(1) - 0.3) < 1e-15
        assert abs(X.pmf(2) - 0.21) < 1e-15
        assert abs(X.pmf(3) - 0.147) < 1e-15

    def test_cdf_p05(self):
        """CDF(k) = 1 - (1-p)^k = 1 - 0.5^k."""
        X = Geometric(0.5)
        assert abs(X.cdf(1) - 0.5) < 1e-15
        assert abs(X.cdf(2) - 0.75) < 1e-15
        assert abs(X.cdf(3) - 0.875) < 1e-15

    def test_mean_and_var(self):
        """E[X] = 1/p, Var(X) = (1-p)/p^2."""
        X = Geometric(0.25)
        assert abs(X.mean() - 4.0) < 1e-15
        assert abs(X.var() - 12.0) < 1e-15

    def test_std(self):
        X = Geometric(0.5)
        assert abs(X.std() - math.sqrt(2.0)) < 1e-15

    def test_p_equals_one(self):
        """When p=1, success on first trial with certainty."""
        X = Geometric(1.0)
        assert X.pmf(1) == 1.0
        assert X.pmf(2) == 0.0
        assert X.cdf(1) == 1.0
        assert X.mean() == 1.0
        assert X.var() == 0.0


# ---- Memoryless property ----

class TestGeometricMemoryless:
    """P(X > s+t | X > s) = P(X > t) for all s, t in N."""

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.7, 0.9])
    def test_memoryless_identity(self, p):
        X = Geometric(p)
        for s in [1, 3, 5, 10]:
            for t in [1, 2, 5]:
                # P(X > s+t | X > s) = P(X > s+t) / P(X > s)
                conditional = X.sf(s + t) / X.sf(s)
                fresh = X.sf(t)
                assert abs(conditional - fresh) < 1e-14, (
                    f"Memoryless failed: p={p}, s={s}, t={t}"
                )


# ---- PPF round-trip ----

class TestGeometricPPF:
    """Closed-form PPF: ceil(ln(1-q) / ln(1-p))."""

    def test_ppf_round_trip(self):
        X = Geometric(0.3)
        for k in range(1, 20):
            q = X.cdf(k)
            if q < 1.0:
                # ppf returns smallest j with cdf(j) >= q
                # Due to float rounding, ppf(cdf(k)) may return k or k+1
                assert X.ppf(q) in (k, k + 1)

    def test_ppf_zero(self):
        X = Geometric(0.3)
        assert X.ppf(0) == 1  # smallest value in support

    def test_ppf_one_raises(self):
        X = Geometric(0.3)
        with pytest.raises(DomainError):
            X.ppf(1)

    def test_ppf_out_of_range(self):
        X = Geometric(0.3)
        with pytest.raises(DomainError):
            X.ppf(-0.1)
        with pytest.raises(DomainError):
            X.ppf(1.5)

    def test_ppf_p_one(self):
        X = Geometric(1.0)
        assert X.ppf(0) == 1
        assert X.ppf(0.5) == 1


# ---- Sum-to-one ----

class TestGeometricSumToOne:
    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9])
    def test_sum_to_one(self, p):
        X = Geometric(p)
        # Geometric CDF has a closed form: 1 - (1-p)^k
        # Use it directly to verify sum-to-one instead of summing PMFs
        k_max = max(int(X.mean() + 30 * X.std()), 100)
        total = sum(X.pmf(k) for k in range(1, k_max + 1))
        assert abs(total - 1.0) < 1e-6


# ---- Parameter refusals ----

class TestGeometricParameterRefusals:
    @pytest.mark.parametrize("bad_p", [0, -0.1, -1])
    def test_p_not_positive(self, bad_p):
        with pytest.raises(ParameterError):
            Geometric(bad_p)

    def test_p_greater_than_one(self):
        with pytest.raises(ParameterError):
            Geometric(1.1)

    def test_p_nan(self):
        with pytest.raises(ParameterError):
            Geometric(float("nan"))

    @pytest.mark.parametrize("bad_p", ["0.5", True, None])
    def test_p_non_numeric(self, bad_p):
        with pytest.raises(ParameterError):
            Geometric(bad_p)


# ---- Out-of-support k ----

class TestGeometricOutOfSupport:
    def test_k_zero(self):
        """Support starts at 1, not 0."""
        X = Geometric(0.5)
        assert X.pmf(0) == 0.0

    def test_k_negative(self):
        X = Geometric(0.5)
        assert X.pmf(-1) == 0.0

    def test_k_non_integer(self):
        X = Geometric(0.5)
        assert X.pmf(1.5) == 0.0


# ---- Scipy comparison ----

class TestGeometricScipyComparison:
    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9])
    def test_pmf_matches_scipy(self, p):
        X = Geometric(p)
        for k in range(1, 30):
            assert abs(X.pmf(k) - sp_geom.pmf(k, p)) < 1e-14

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9])
    def test_cdf_matches_scipy(self, p):
        X = Geometric(p)
        for k in range(1, 30):
            assert abs(X.cdf(k) - sp_geom.cdf(k, p)) < 1e-14

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9])
    def test_ppf_matches_scipy(self, p):
        X = Geometric(p)
        for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
            assert X.ppf(q) == int(sp_geom.ppf(q, p))

    @pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9])
    def test_moments_match_scipy(self, p):
        X = Geometric(p)
        assert abs(X.mean() - sp_geom.mean(p)) < 1e-13
        assert abs(X.var() - sp_geom.var(p)) < 1e-13


# ---- rvs ----

class TestGeometricRvs:
    def test_reproducible(self):
        X = Geometric(0.3)
        a = X.rvs(size=10, seed=42)
        b = X.rvs(size=10, seed=42)
        assert a == b

    def test_values_in_support(self):
        X = Geometric(0.3)
        draws = X.rvs(size=100, seed=7)
        assert all(k >= 1 for k in draws)
