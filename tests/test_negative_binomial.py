"""Tests for NegativeBinomial(r, p) distribution.

Covers:
  - Hand-worked PMF, CDF, mean, and variance
  - Over-dispersion validation: Var(X) > E[X]
  - Compound Poisson equivalence check
  - Sum-to-one with dynamic truncation (tolerance <= 1e-14)
  - Parameter refusals (r <= 0, p not in (0,1], non-numeric)
  - Controlled comparison against scipy.stats.nbinom (tolerance <= 1e-14)
"""

import math
import pytest
from scipy.stats import nbinom as sp_nbinom

from stateskol.distributions import NegativeBinomial
from stateskol.errors import ParameterError, DomainError


# ---- Hand-worked values ----

class TestNegBinomHandWorked:
    """PMF, CDF, mean, variance calculated by hand."""

    def test_pmf_r1_p05(self):
        """NegBin(r=1, p=0.5) is Geometric shifted to k=0.
        P(X=0) = p = 0.5, P(X=1) = p(1-p) = 0.25, P(X=2) = 0.125.
        """
        X = NegativeBinomial(1, 0.5)
        assert abs(X.pmf(0) - 0.5) < 1e-15
        assert abs(X.pmf(1) - 0.25) < 1e-15
        assert abs(X.pmf(2) - 0.125) < 1e-15

    def test_pmf_r3_p05(self):
        """P(X=0) = p^r = 0.5^3 = 0.125.
        P(X=1) = C(3,1) * 0.5^3 * 0.5^1 = 3 * 0.0625 = 0.1875.
        """
        X = NegativeBinomial(3, 0.5)
        assert abs(X.pmf(0) - 0.125) < 1e-15
        assert abs(X.pmf(1) - 0.1875) < 1e-14

    def test_cdf_r1_p05(self):
        """CDF(1) = P(0) + P(1) = 0.5 + 0.25 = 0.75."""
        X = NegativeBinomial(1, 0.5)
        assert abs(X.cdf(1) - 0.75) < 1e-14

    def test_mean_and_var(self):
        """E[X] = r(1-p)/p, Var(X) = r(1-p)/p^2."""
        X = NegativeBinomial(5, 0.4)
        expected_mean = 5 * 0.6 / 0.4  # 7.5
        expected_var = 5 * 0.6 / 0.16  # 18.75
        assert abs(X.mean() - expected_mean) < 1e-14
        assert abs(X.var() - expected_var) < 1e-14

    def test_std(self):
        X = NegativeBinomial(5, 0.4)
        assert abs(X.std() - math.sqrt(18.75)) < 1e-14

    def test_p_equals_one(self):
        """p=1 means success every trial, so 0 failures."""
        X = NegativeBinomial(5, 1.0)
        assert X.pmf(0) == 1.0
        assert X.pmf(1) == 0.0
        assert X.mean() == 0.0
        assert X.var() == 0.0


# ---- Over-dispersion ----

class TestNegBinomOverDispersion:
    """Var(X) > E[X] whenever p < 1 — the defining property."""

    @pytest.mark.parametrize("r,p", [
        (1, 0.5), (3, 0.3), (5, 0.4), (10, 0.2), (1, 0.9),
    ])
    def test_var_exceeds_mean(self, r, p):
        X = NegativeBinomial(r, p)
        assert X.var() > X.mean(), (
            f"Over-dispersion failed: r={r}, p={p}, var={X.var()}, mean={X.mean()}"
        )

    def test_overdispersion_benchmark(self):
        """With r=5, p=0.4: mean=7.5, var=18.75, ratio=2.5."""
        X = NegativeBinomial(5, 0.4)
        ratio = X.var() / X.mean()
        assert abs(ratio - 2.5) < 1e-14


# ---- Compound Poisson equivalence ----

class TestNegBinomCompoundPoisson:
    """Greenwood & Yule (1920): Gamma-mixed Poisson yields NegBin.

    If lambda ~ Gamma(r, p/(1-p)), then X | lambda ~ Poisson(lambda)
    gives X ~ NegBin(r, p).  We verify by sampling.
    """

    def test_compound_poisson_moments(self):
        """The Gamma-Poisson mixture has the same mean and variance."""
        import random as rng
        r, p = 5, 0.4
        X = NegativeBinomial(r, p)

        # Gamma parameters: shape=r, scale=(1-p)/p
        rng.seed(12345)
        n_samples = 100000
        scale = (1 - p) / p
        samples = []
        for _ in range(n_samples):
            lam = rng.gammavariate(r, scale)
            count = 0
            # Poisson draw via inverse transform (simple for moderate lam)
            L = math.exp(-lam)
            k, prob = 0, 1.0
            while prob > L:
                k += 1
                prob *= rng.random()
            samples.append(k - 1)

        sample_mean = sum(samples) / n_samples
        sample_var = sum((x - sample_mean) ** 2 for x in samples) / (n_samples - 1)

        # Should be close to NegBin moments (not exact, it's Monte Carlo)
        assert abs(sample_mean - X.mean()) < 0.1
        assert abs(sample_var - X.var()) < 0.5


# ---- Sum-to-one ----

class TestNegBinomSumToOne:
    @pytest.mark.parametrize("r,p", [(1, 0.5), (3, 0.3), (5, 0.4), (10, 0.8)])
    def test_sum_to_one(self, r, p):
        X = NegativeBinomial(r, p)
        # Dynamic truncation: mean + 20*std to reach deep into the tail
        k_max = max(int(X.mean() + 20 * X.std()), 100)
        total = sum(X.pmf(k) for k in range(0, k_max + 1))
        assert abs(total - 1.0) < 1e-13


# ---- Parameter refusals ----

class TestNegBinomParameterRefusals:
    def test_r_zero(self):
        with pytest.raises(ParameterError):
            NegativeBinomial(0, 0.5)

    def test_r_negative(self):
        with pytest.raises(ParameterError):
            NegativeBinomial(-1, 0.5)

    def test_p_zero(self):
        with pytest.raises(ParameterError):
            NegativeBinomial(5, 0)

    def test_p_greater_than_one(self):
        with pytest.raises(ParameterError):
            NegativeBinomial(5, 1.1)

    def test_p_negative(self):
        with pytest.raises(ParameterError):
            NegativeBinomial(5, -0.1)

    @pytest.mark.parametrize("bad_r", ["5", True, None])
    def test_r_non_numeric(self, bad_r):
        with pytest.raises(ParameterError):
            NegativeBinomial(bad_r, 0.5)

    @pytest.mark.parametrize("bad_p", ["0.5", True, None])
    def test_p_non_numeric(self, bad_p):
        with pytest.raises(ParameterError):
            NegativeBinomial(5, bad_p)


# ---- Out-of-support k ----

class TestNegBinomOutOfSupport:
    def test_negative_k(self):
        X = NegativeBinomial(3, 0.5)
        assert X.pmf(-1) == 0.0

    def test_non_integer_k(self):
        X = NegativeBinomial(3, 0.5)
        assert X.pmf(1.5) == 0.0


# ---- Scipy comparison ----

class TestNegBinomScipyComparison:
    @pytest.mark.parametrize("r,p", [(1, 0.5), (3, 0.3), (5, 0.4), (10, 0.8)])
    def test_pmf_matches_scipy(self, r, p):
        X = NegativeBinomial(r, p)
        for k in range(0, 30):
            assert abs(X.pmf(k) - sp_nbinom.pmf(k, r, p)) < 1e-14

    @pytest.mark.parametrize("r,p", [(1, 0.5), (3, 0.3), (5, 0.4)])
    def test_cdf_matches_scipy(self, r, p):
        X = NegativeBinomial(r, p)
        for k in range(0, 25):
            assert abs(X.cdf(k) - sp_nbinom.cdf(k, r, p)) < 1e-13

    @pytest.mark.parametrize("r,p", [(1, 0.5), (5, 0.4), (10, 0.8)])
    def test_moments_match_scipy(self, r, p):
        X = NegativeBinomial(r, p)
        assert abs(X.mean() - sp_nbinom.mean(r, p)) < 1e-14
        assert abs(X.var() - sp_nbinom.var(r, p)) < 1e-14


# ---- rvs ----

class TestNegBinomRvs:
    def test_reproducible(self):
        X = NegativeBinomial(5, 0.4)
        a = X.rvs(size=10, seed=42)
        b = X.rvs(size=10, seed=42)
        assert a == b

    def test_values_in_support(self):
        X = NegativeBinomial(5, 0.4)
        draws = X.rvs(size=100, seed=7)
        assert all(k >= 0 for k in draws)
