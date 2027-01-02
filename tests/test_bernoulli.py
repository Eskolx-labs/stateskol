"""Week 5 tests for ``Bernoulli(p)``.

Standard-library tests cover the hand-worked cases, boundary pack, quantile
round trips, and seeded sampling. A controlled SciPy comparison is included
when the optional reference extra is installed.
"""

import importlib.util
import math
import random
import subprocess
import sys
import textwrap
import unittest

from stateskol.distributions import Bernoulli, DiscreteDistribution, Distribution
from stateskol.errors import DomainError, ParameterError

SCIPY_AVAILABLE = importlib.util.find_spec("scipy") is not None


class TestBernoulliHandWorked(unittest.TestCase):
    def test_p_zero_is_degenerate_at_zero(self):
        dist = Bernoulli(0.0)
        self.assertEqual(dist.support, (0, 1))
        self.assertEqual((dist.pmf(0), dist.pmf(1)), (1.0, 0.0))
        self.assertEqual(dist.cdf(-1), 0.0)
        self.assertEqual(dist.cdf(0), 1.0)
        self.assertEqual(dist.cdf(1), 1.0)
        self.assertEqual(dist.sf(-1), 1.0)
        self.assertEqual(dist.sf(0), 0.0)
        self.assertEqual(dist.sf(1), 0.0)
        self.assertEqual(dist.mean(), 0.0)
        self.assertEqual(dist.var(), 0.0)
        self.assertEqual(dist.std(), 0.0)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(0.5), 0)
        self.assertEqual(dist.ppf(1.0), 0)

    def test_p_half_is_a_fair_coin(self):
        dist = Bernoulli(0.5)
        self.assertEqual((dist.pmf(0), dist.pmf(1)), (0.5, 0.5))
        self.assertEqual(dist.cdf(0), 0.5)
        self.assertEqual(dist.sf(0), 0.5)
        self.assertEqual(dist.ppf(0.5), 0)
        self.assertEqual(dist.ppf(0.5000000000000001), 1)
        self.assertEqual(dist.mean(), 0.5)
        self.assertEqual(dist.var(), 0.25)
        self.assertEqual(dist.std(), 0.5)

    def test_p_one_is_degenerate_at_one(self):
        dist = Bernoulli(1.0)
        self.assertEqual((dist.pmf(0), dist.pmf(1)), (0.0, 1.0))
        self.assertEqual(dist.cdf(0), 0.0)
        self.assertEqual(dist.cdf(1), 1.0)
        self.assertEqual(dist.sf(0), 1.0)
        self.assertEqual(dist.sf(1), 0.0)
        self.assertEqual(dist.mean(), 1.0)
        self.assertEqual(dist.var(), 0.0)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(0.5), 1)
        self.assertEqual(dist.ppf(1.0), 1)

    def test_p_three_tenths(self):
        dist = Bernoulli(0.3)
        self.assertAlmostEqual(dist.pmf(0), 0.7, delta=1e-15)
        self.assertAlmostEqual(dist.pmf(1), 0.3, delta=1e-15)
        self.assertAlmostEqual(dist.cdf(0), 0.7, delta=1e-15)
        self.assertEqual(dist.cdf(1), 1.0)
        self.assertAlmostEqual(dist.sf(0), 0.3, delta=1e-15)
        self.assertEqual(dist.sf(1), 0.0)
        self.assertAlmostEqual(dist.mean(), 0.3, delta=1e-15)
        self.assertAlmostEqual(dist.var(), 0.21, delta=1e-15)
        self.assertAlmostEqual(dist.std(), math.sqrt(0.21), delta=1e-15)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(0.7), 0)
        self.assertEqual(dist.ppf(0.7000000000000001), 1)
        self.assertEqual(dist.ppf(1.0), 1)


class TestBernoulliBoundaries(unittest.TestCase):
    def test_out_of_support_and_non_integer_pmf_are_zero(self):
        dist = Bernoulli(0.3)
        for bad in (-2, -1, 2, 3, 0.5, 1.5, -0.5, math.inf, -math.inf):
            with self.subTest(k=bad):
                self.assertEqual(dist.pmf(bad), 0.0)
        self.assertEqual(dist.pmf(0.0), dist.pmf(0))
        self.assertEqual(dist.pmf(1.0), dist.pmf(1))

    def test_cdf_and_sf_floor_non_integer_arguments(self):
        dist = Bernoulli(0.3)
        self.assertEqual(dist.cdf(-0.1), 0.0)
        self.assertEqual(dist.cdf(0.9), dist.cdf(0))
        self.assertEqual(dist.cdf(1.9), 1.0)
        self.assertEqual(dist.sf(-0.1), 1.0)
        self.assertEqual(dist.sf(0.9), dist.sf(0))
        self.assertEqual(dist.sf(1.9), 0.0)
        self.assertEqual(dist.cdf(-math.inf), 0.0)
        self.assertEqual(dist.cdf(math.inf), 1.0)
        self.assertEqual(dist.sf(-math.inf), 1.0)
        self.assertEqual(dist.sf(math.inf), 0.0)

    def test_cdf_and_sf_are_complements_and_monotone(self):
        dist = Bernoulli(0.37)
        points = [-math.inf, -1, -0.5, 0, 0.5, 0.99, 1, 1.5, 2, math.inf]
        cdfs = [dist.cdf(k) for k in points]
        sfs = [dist.sf(k) for k in points]
        for left, right in zip(cdfs, cdfs[1:]):
            self.assertLessEqual(left, right)
        for left, right in zip(sfs, sfs[1:]):
            self.assertGreaterEqual(left, right)
        for k in points:
            self.assertAlmostEqual(dist.cdf(k) + dist.sf(k), 1.0, delta=1e-15)
            self.assertGreaterEqual(dist.cdf(k), 0.0)
            self.assertLessEqual(dist.cdf(k), 1.0)
            self.assertGreaterEqual(dist.sf(k), 0.0)
            self.assertLessEqual(dist.sf(k), 1.0)

    def test_quantile_definition(self):
        dist = Bernoulli(0.3)
        for q in (0.0, 0.1, 0.7, 0.7000000000000001, 0.999, 1.0):
            with self.subTest(q=q):
                k = dist.ppf(q)
                self.assertIn(k, (0, 1))
                self.assertGreaterEqual(dist.cdf(k), q)
                if k > 0:
                    self.assertLess(dist.cdf(k - 1), q)

    def test_invalid_parameter_raises_parameter_error(self):
        for bad in (-0.1, 1.1, float("nan"), math.inf, -math.inf, True, False):
            with self.subTest(p=bad):
                with self.assertRaises(ParameterError):
                    Bernoulli(bad)

    def test_invalid_quantile_raises_domain_error(self):
        dist = Bernoulli(0.3)
        for bad in (-0.01, 1.01, float("nan"), math.inf, -math.inf, True):
            with self.subTest(q=bad):
                with self.assertRaises(DomainError):
                    dist.ppf(bad)

    def test_validate_support(self):
        dist = Bernoulli(0.3)
        self.assertEqual(dist.validate_support(0), 0)
        self.assertEqual(dist.validate_support(1), 1)
        for bad in (-1, 2, 0.5, math.inf, -math.inf, float("nan")):
            with self.subTest(k=bad):
                from stateskol.errors import SupportError

                with self.assertRaises(SupportError):
                    dist.validate_support(bad)


class TestBernoulliSampling(unittest.TestCase):
    def test_seeded_draws_are_reproducible(self):
        dist = Bernoulli(0.5)
        self.assertEqual(dist.rvs(size=5, seed=7), [1, 1, 0, 1, 0])
        self.assertEqual(dist.rvs(size=5, seed=7), [1, 1, 0, 1, 0])
        self.assertEqual(dist.rvs(size=3, seed=7), [1, 1, 0])
        self.assertIsInstance(dist.rvs(seed=7), int)

    def test_seed_does_not_touch_global_random_state(self):
        random.seed(12345)
        state = random.getstate()
        Bernoulli(0.5).rvs(size=20, seed=99)
        self.assertEqual(random.getstate(), state)

    def test_support_and_degenerate_sampling(self):
        self.assertEqual(Bernoulli(0.0).rvs(size=20, seed=1), [0] * 20)
        self.assertEqual(Bernoulli(1.0).rvs(size=20, seed=1), [1] * 20)
        draws = Bernoulli(0.3).rvs(size=200, seed=11)
        self.assertTrue(all(draw in (0, 1) for draw in draws))
        self.assertEqual(len(draws), 200)

    def test_invalid_size_raises_value_error(self):
        for bad in (0, -1, 1.5, True, "3"):
            with self.subTest(size=bad):
                with self.assertRaises(ValueError):
                    Bernoulli(0.5).rvs(size=bad, seed=1)

    def test_types_and_inheritance(self):
        self.assertIsInstance(Bernoulli(0.5), DiscreteDistribution)
        self.assertIsInstance(Bernoulli(0.5), Distribution)
        self.assertEqual(repr(Bernoulli(0.25)), "Bernoulli(p=0.25)")
        self.assertEqual(Bernoulli(0.25).p, 0.25)


@unittest.skipUnless(SCIPY_AVAILABLE, "scipy is not installed")
class TestBernoulliAgainstSciPy(unittest.TestCase):
    def test_parity_with_scipy(self):
        # Run the reference import in a child process so this test suite's own
        # process stays free of numpy/scipy imports.
        script = textwrap.dedent("""
            from scipy.stats import bernoulli as scipy_bernoulli
            from stateskol.distributions import Bernoulli

            tolerance = 1e-14
            for p in (0.0, 0.001, 0.3, 0.5, 0.7, 0.999, 1.0):
                dist = Bernoulli(p)
                for k in (0, 1):
                    assert abs(dist.pmf(k) - float(scipy_bernoulli.pmf(k, p))) <= tolerance, (p, k, "pmf")
                    assert abs(dist.cdf(k) - float(scipy_bernoulli.cdf(k, p))) <= tolerance, (p, k, "cdf")
                    assert abs(dist.sf(k) - float(scipy_bernoulli.sf(k, p))) <= tolerance, (p, k, "sf")
                assert abs(dist.mean() - float(scipy_bernoulli.mean(p))) <= tolerance, (p, "mean")
                assert abs(dist.var() - float(scipy_bernoulli.var(p))) <= tolerance, (p, "var")
                for q in (0.01, 0.25, 0.5, 0.75, 0.99):
                    assert dist.ppf(q) == int(scipy_bernoulli.ppf(q, p)), (p, q, "ppf")
        """)
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
