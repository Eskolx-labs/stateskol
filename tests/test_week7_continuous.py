"""Week 7 tests — Continuous distributions and Normal tails."""

import math
import pytest
from stateskol.distributions.uniform import Uniform
from stateskol.distributions.normal import Normal
from stateskol.distributions._special import ndtr, ndtr_sf, ndtri


# ── Uniform tests ──────────────────────────────────────────

class TestUniform:
    def test_pdf_inside(self):
        u = Uniform(0, 1)
        assert u.pdf(0.5) == 1.0

    def test_pdf_outside(self):
        u = Uniform(0, 1)
        assert u.pdf(-1) == 0.0
        assert u.pdf(2) == 0.0

    def test_pdf_exceeds_one(self):
        u = Uniform(0, 0.1)
        assert u.pdf(0.05) == pytest.approx(10.0)

    def test_cdf(self):
        u = Uniform(0, 1)
        assert u.cdf(0.25) == 0.25
        assert u.cdf(-1) == 0.0
        assert u.cdf(2) == 1.0

    def test_sf(self):
        u = Uniform(0, 1)
        assert u.sf(0.75) == 0.25

    def test_ppf(self):
        u = Uniform(0, 1)
        assert u.ppf(0.5) == 0.5

    def test_mean_var(self):
        u = Uniform(2, 8)
        assert u.mean() == 5.0
        assert u.var() == pytest.approx(3.0)

    def test_round_trip(self):
        u = Uniform(0, 1)
        for x in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assert u.ppf(u.cdf(x)) == pytest.approx(x)


# ── Special functions tests ────────────────────────────────

class TestSpecial:
    def test_ndtr_zero(self):
        assert ndtr(0.0) == 0.5

    def test_ndtr_sf_zero(self):
        assert ndtr_sf(0.0) == 0.5

    def test_ndtri_half(self):
        assert ndtri(0.5) == 0.0

    def test_ndtri_round_trip(self):
        for z in [-3.0, -1.0, 0.0, 1.0, 3.0]:
            assert ndtri(ndtr(z)) == pytest.approx(z, abs=1e-10)

    def test_tail_precision(self):
        """erfc-based SF should not be zero at z=37."""
        val = ndtr_sf(37.0)
        assert val > 0.0

    def test_extreme_ppf(self):
        """PPF at q=1e-300 should give a large negative number."""
        z = ndtri(1e-300)
        assert z < -30.0


# ── Normal tests ───────────────────────────────────────────

class TestNormal:
    def test_pdf_peak(self):
        n = Normal(0, 1)
        assert n.pdf(0) == pytest.approx(0.398942, abs=1e-5)

    def test_cdf_zero(self):
        n = Normal(0, 1)
        assert n.cdf(0) == 0.5

    def test_sf_zero(self):
        n = Normal(0, 1)
        assert n.sf(0) == 0.5

    def test_ppf_975(self):
        n = Normal(0, 1)
        assert n.ppf(0.975) == pytest.approx(1.96, abs=0.001)

    def test_mean_var(self):
        n = Normal(5, 3)
        assert n.mean() == 5.0
        assert n.var() == 9.0
        assert n.std() == 3.0

    def test_round_trip_gate(self):
        """Act II gate: ppf(cdf(x)) must round-trip."""
        n = Normal(0, 1)
        for x in [-5, -2, 0, 1.5, 4]:
            assert n.ppf(n.cdf(x)) == pytest.approx(x, abs=1e-10)

    def test_shifted_normal(self):
        n = Normal(100, 15)
        assert n.cdf(100) == 0.5
        assert n.ppf(0.5) == pytest.approx(100.0)

    def test_tail_sf(self):
        n = Normal(0, 1)
        assert n.sf(37) > 0.0