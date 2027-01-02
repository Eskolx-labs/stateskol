"""Week 5 tests for ``Binomial(n, p)``.

The standard-library tests cover the hand-worked table, boundary pack,
sum-to-one evidence, tail stability, quantile inversion, and seeded sampling.
The SciPy comparison is skipped automatically if the optional reference extra
is not installed.
"""

import importlib.util
import math
import random
import subprocess
import sys
import textwrap
import unittest

from stateskol.distributions import Binomial, DiscreteDistribution, Distribution
from stateskol.errors import DomainError, ParameterError

SCIPY_AVAILABLE = importlib.util.find_spec("scipy") is not None


class TestBinomialHandWorked(unittest.TestCase):
    def test_n5_p04_table_digit_for_digit(self):
        dist = Binomial(5, 0.4)
        self.assertEqual(dist.n, 5)
        self.assertEqual(dist.p, 0.4)
        self.assertEqual(dist.support, (0, 5))
        expected_pmf = [0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024]
        for k, expected in enumerate(expected_pmf):
            with self.subTest(k=k):
                self.assertAlmostEqual(dist.pmf(k), expected, delta=1e-15)
                self.assertEqual(round(dist.pmf(k), 5), expected)
        self.assertEqual([round(dist.pmf(k), 5) for k in range(6)], expected_pmf)

    def test_n5_p04_cdf_and_sf(self):
        dist = Binomial(5, 0.4)
        expected_cdf = [
            0.07776,
            0.33696,
            0.68256,
            0.91296,
            0.98976,
            1.0,
        ]
        expected_sf = [
            0.92224,
            0.66304,
            0.31744,
            0.08704,
            0.01024,
            0.0,
        ]
        for k in range(6):
            with self.subTest(k=k):
                self.assertAlmostEqual(dist.cdf(k), expected_cdf[k], delta=1e-15)
                self.assertAlmostEqual(dist.sf(k), expected_sf[k], delta=1e-15)
        self.assertEqual(round(dist.cdf(2), 5), 0.68256)
        self.assertEqual(round(dist.sf(2), 5), 0.31744)

    def test_n5_p04_moments(self):
        dist = Binomial(5, 0.4)
        self.assertAlmostEqual(dist.mean(), 2.0, delta=1e-15)
        self.assertAlmostEqual(dist.var(), 1.2, delta=1e-15)
        self.assertAlmostEqual(dist.std(), math.sqrt(1.2), delta=1e-15)
        self.assertEqual(Binomial(10, 0.3).mean(), 3.0)
        self.assertAlmostEqual(Binomial(10, 0.3).var(), 2.1, delta=1e-15)


class TestBinomialBoundaryPack(unittest.TestCase):
    def test_p_zero_is_degenerate_at_zero(self):
        dist = Binomial(5, 0.0)
        self.assertEqual(dist.pmf(0), 1.0)
        for k in range(1, 6):
            self.assertEqual(dist.pmf(k), 0.0)
        self.assertEqual(dist.cdf(-1), 0.0)
        self.assertEqual(dist.cdf(0), 1.0)
        self.assertEqual(dist.cdf(4), 1.0)
        self.assertEqual(dist.sf(0), 0.0)
        self.assertEqual(dist.sf(4), 0.0)
        self.assertEqual(dist.mean(), 0.0)
        self.assertEqual(dist.var(), 0.0)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(0.5), 0)
        self.assertEqual(dist.ppf(1.0), 0)

    def test_p_one_is_degenerate_at_n(self):
        dist = Binomial(5, 1.0)
        for k in range(5):
            self.assertEqual(dist.pmf(k), 0.0)
        self.assertEqual(dist.pmf(5), 1.0)
        self.assertEqual(dist.cdf(4), 0.0)
        self.assertEqual(dist.cdf(5), 1.0)
        self.assertEqual(dist.sf(4), 1.0)
        self.assertEqual(dist.sf(5), 0.0)
        self.assertEqual(dist.mean(), 5.0)
        self.assertEqual(dist.var(), 0.0)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(0.5), 5)
        self.assertEqual(dist.ppf(1.0), 5)

    def test_n_zero_is_degenerate_at_zero(self):
        dist = Binomial(0, 0.3)
        self.assertEqual(dist.support, (0, 0))
        self.assertEqual(dist.pmf(0), 1.0)
        self.assertEqual(dist.pmf(-1), 0.0)
        self.assertEqual(dist.pmf(1), 0.0)
        self.assertEqual(dist.cdf(-1), 0.0)
        self.assertEqual(dist.cdf(0), 1.0)
        self.assertEqual(dist.cdf(1), 1.0)
        self.assertEqual(dist.sf(-1), 1.0)
        self.assertEqual(dist.sf(0), 0.0)
        self.assertEqual(dist.mean(), 0.0)
        self.assertEqual(dist.var(), 0.0)
        for q in (0.0, 0.5, 1.0):
            self.assertEqual(dist.ppf(q), 0)

    def test_out_of_support_and_non_integer_pmf_are_zero(self):
        dist = Binomial(5, 0.4)
        for bad in (-3, -1, 6, 99, 0.5, 2.5, 5.5, -0.25, math.inf, -math.inf):
            with self.subTest(k=bad):
                self.assertEqual(dist.pmf(bad), 0.0)
        self.assertEqual(dist.pmf(0.0), dist.pmf(0))
        self.assertEqual(dist.pmf(5.0), dist.pmf(5))

    def test_invalid_parameters_raise_parameter_error(self):
        for bad_n in (-1, -5, 2.5, 2.0, True, False, "5", None):
            with self.subTest(n=bad_n):
                with self.assertRaises(ParameterError):
                    Binomial(bad_n, 0.5)
        for bad_p in (-0.01, 1.01, float("nan"), math.inf, -math.inf,
                      True, False, "0.4", None):
            with self.subTest(p=bad_p):
                with self.assertRaises(ParameterError):
                    Binomial(5, bad_p)

    def test_n_ge_1000_has_no_overflow(self):
        dist = Binomial(1000, 0.5)
        self.assertEqual(dist.support, (0, 1000))
        masses = [dist.pmf(k) for k in range(1001)]
        self.assertTrue(all(math.isfinite(mass) for mass in masses))
        self.assertTrue(all(0.0 <= mass <= 1.0 for mass in masses))
        self.assertAlmostEqual(math.fsum(masses), 1.0, delta=1e-14)
        self.assertGreater(dist.pmf(500), 0.0)
        self.assertTrue(math.isfinite(dist.cdf(500)))
        self.assertTrue(math.isfinite(dist.sf(500)))

        huge = Binomial(100_000, 0.5)
        mass = huge.pmf(50_000)
        self.assertTrue(math.isfinite(mass))
        self.assertGreater(mass, 0.0)
        self.assertLess(mass, 1.0)
        self.assertEqual(huge.pmf(-1), 0.0)
        self.assertEqual(huge.cdf(-1), 0.0)
        self.assertEqual(huge.sf(100_000), 0.0)


class TestBinomialNumerics(unittest.TestCase):
    def test_n200_k100_known_value(self):
        dist = Binomial(200, 0.5)
        expected = 0.056348479009256436
        self.assertAlmostEqual(dist.pmf(100), expected, delta=1e-14)
        self.assertEqual(round(dist.pmf(100), 12), 0.056348479009)
        self.assertTrue(math.isfinite(dist.pmf(100)))
        self.assertLessEqual(abs(dist.pmf(100) - expected), 1e-14)

    def test_sum_to_one_across_diverse_pairs(self):
        cases = [
            (0, 0.3),
            (1, 0.5),
            (5, 0.4),
            (10, 0.3),
            (20, 0.15),
            (50, 0.5),
            (100, 0.01),
            (100, 0.99),
            (200, 0.5),
            (500, 0.25),
            (1000, 0.5),
            (1000, 0.3),
            (1000, 0.001),
            (1000, 0.999),
        ]
        for n, p in cases:
            with self.subTest(n=n, p=p):
                dist = Binomial(n, p)
                masses = [dist.pmf(k) for k in range(n + 1)]
                self.assertTrue(all(0.0 <= mass <= 1.0 for mass in masses))
                total = math.fsum(masses)
                self.assertLessEqual(abs(total - 1.0), 1e-14)

    def test_upper_tail_is_summed_directly(self):
        dist = Binomial(200, 0.5)
        self.assertEqual(1.0 - dist.cdf(180), 0.0)
        self.assertGreater(dist.sf(180), 0.0)
        self.assertLess(dist.sf(180), 1e-30)
        self.assertTrue(
            math.isclose(
                dist.sf(180),
                1.2379214079036316e-34,
                rel_tol=1e-12,
            )
        )
        self.assertAlmostEqual(dist.sf(199), 0.5**200, delta=0.0)
        self.assertAlmostEqual(dist.pmf(0), 0.5**200, delta=0.0)
        self.assertAlmostEqual(dist.cdf(0), 0.5**200, delta=0.0)

    def test_cdf_and_sf_floor_arguments(self):
        dist = Binomial(20, 0.3)
        self.assertEqual(dist.cdf(-0.1), 0.0)
        self.assertEqual(dist.cdf(2.9), dist.cdf(2))
        self.assertEqual(dist.sf(2.9), dist.sf(2))
        self.assertEqual(dist.cdf(19.9), dist.cdf(19))
        self.assertEqual(dist.sf(19.9), dist.sf(19))
        self.assertEqual(dist.cdf(-math.inf), 0.0)
        self.assertEqual(dist.cdf(math.inf), 1.0)
        self.assertEqual(dist.sf(-math.inf), 1.0)
        self.assertEqual(dist.sf(math.inf), 0.0)
        self.assertEqual(dist.cdf(20.5), 1.0)
        self.assertEqual(dist.sf(20.5), 0.0)

    def test_monotonicity_and_complement(self):
        dist = Binomial(20, 0.3)
        points = [-math.inf, -1, -0.5, 0, 0.5, 1, 2, 5, 6, 7, 10, 15, 19,
                  19.5, 20, 20.5, math.inf]
        cdfs = [dist.cdf(k) for k in points]
        sfs = [dist.sf(k) for k in points]
        for left, right in zip(cdfs, cdfs[1:]):
            self.assertLessEqual(left, right)
        for left, right in zip(sfs, sfs[1:]):
            self.assertGreaterEqual(left, right)
        for k in points:
            self.assertGreaterEqual(dist.cdf(k), 0.0)
            self.assertLessEqual(dist.cdf(k), 1.0)
            self.assertGreaterEqual(dist.sf(k), 0.0)
            self.assertLessEqual(dist.sf(k), 1.0)
            self.assertAlmostEqual(dist.cdf(k) + dist.sf(k), 1.0, delta=1e-14)

    def test_ppf_domain_and_endpoints(self):
        dist = Binomial(20, 0.3)
        for bad in (-1e-15, 1 + 1e-15, -1.0, 2.0, float("nan"),
                    math.inf, -math.inf, True, "0.5"):
            with self.subTest(q=bad):
                with self.assertRaises(DomainError):
                    dist.ppf(bad)
        self.assertEqual(dist.ppf(0.0), 0)
        self.assertEqual(dist.ppf(1.0), 20)
        self.assertEqual(Binomial(200, 0.5).ppf(1.0), 200)

    def test_ppf_is_smallest_point_with_cdf_at_least_q(self):
        dist = Binomial(20, 0.3)
        quantiles = [0.0, 1e-9, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99,
                     1 - 1e-9, 1.0]
        previous = -1
        for q in quantiles:
            with self.subTest(q=q):
                k = dist.ppf(q)
                self.assertIsInstance(k, int)
                self.assertGreaterEqual(k, 0)
                self.assertLessEqual(k, 20)
                self.assertGreaterEqual(k, previous)
                previous = k
                self.assertGreaterEqual(dist.cdf(k), q)
                if k > 0:
                    self.assertLess(dist.cdf(k - 1), q)

    def test_ppf_round_trip_from_cdf(self):
        dist = Binomial(20, 0.4)
        for k in range(21):
            with self.subTest(k=k):
                self.assertEqual(dist.ppf(dist.cdf(k)), k)

    def test_ppf_round_trip_large_n(self):
        dist = Binomial(1000, 0.3)
        for q in (0.25, 0.5, 0.75, 0.95):
            with self.subTest(q=q):
                k = dist.ppf(q)
                self.assertGreaterEqual(dist.cdf(k), q)
                if k > 0:
                    self.assertLess(dist.cdf(k - 1), q)


class TestBinomialSampling(unittest.TestCase):
    def test_seeded_draws_are_reproducible(self):
        dist = Binomial(10, 0.3)
        self.assertEqual(dist.rvs(size=5, seed=7), [4, 4, 5, 3, 3])
        self.assertEqual(dist.rvs(size=5, seed=7), [4, 4, 5, 3, 3])
        self.assertIsInstance(dist.rvs(seed=7), int)

    def test_seed_does_not_touch_global_random_state(self):
        random.seed(54321)
        state = random.getstate()
        Binomial(10, 0.3).rvs(size=50, seed=17)
        self.assertEqual(random.getstate(), state)

    def test_draws_respect_support_and_degenerate_cases(self):
        dist = Binomial(10, 0.3)
        draws = dist.rvs(size=500, seed=3)
        self.assertEqual(len(draws), 500)
        self.assertTrue(all(isinstance(draw, int) for draw in draws))
        self.assertTrue(all(0 <= draw <= 10 for draw in draws))
        self.assertEqual(Binomial(10, 0.0).rvs(size=20, seed=1), [0] * 20)
        self.assertEqual(Binomial(10, 1.0).rvs(size=20, seed=1), [10] * 20)
        self.assertEqual(Binomial(0, 0.5).rvs(size=5, seed=1), [0] * 5)

    def test_invalid_size_raises_value_error(self):
        for bad in (0, -1, 1.5, True, "3"):
            with self.subTest(size=bad):
                with self.assertRaises(ValueError):
                    Binomial(10, 0.3).rvs(size=bad, seed=1)

    def test_types_and_repr(self):
        dist = Binomial(5, 0.4)
        self.assertIsInstance(dist, DiscreteDistribution)
        self.assertIsInstance(dist, Distribution)
        self.assertEqual(repr(dist), "Binomial(n=5, p=0.4)")


@unittest.skipUnless(SCIPY_AVAILABLE, "scipy is not installed")
class TestBinomialAgainstSciPy(unittest.TestCase):
    CASES = [
        (1, 0.5),
        (5, 0.4),
        (10, 0.3),
        (20, 0.15),
        (50, 0.5),
        (100, 0.01),
        (200, 0.5),
        (1000, 0.5),
        (1000, 0.3),
        (1000, 0.001),
    ]

    def _run_scipy(self, body):
        # Run the reference import in a child process so this test suite's own
        # process stays free of numpy/scipy imports.
        script = (
            "from scipy.stats import binom as scipy_binom\n"
            "from stateskol.distributions import Binomial\n"
            + textwrap.dedent(body)
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_pmf_cdf_sf_parity(self):
        self._run_scipy("""
            cases = [
                (1, 0.5), (5, 0.4), (10, 0.3), (20, 0.15), (50, 0.5),
                (100, 0.01), (200, 0.5), (1000, 0.5), (1000, 0.3),
                (1000, 0.001),
            ]
            tolerance = 1e-14
            # Older SciPy (1.15 and earlier) evaluates binom.cdf/sf through
            # its incomplete beta routine, which can be off by about 1.5e-14
            # (for example cdf(300, 1000, 0.3)). Allow that gap for tails.
            tail_tolerance = 1e-13
            for n, p in cases:
                dist = Binomial(n, p)
                if n <= 200:
                    points = list(range(n + 1))
                else:
                    points = sorted(set([
                        0, 1, 2, n // 4, n // 2, int(n * p), int(n * 0.9),
                        n - 1, n,
                    ]))
                for k in points:
                    assert abs(dist.pmf(k) - float(scipy_binom.pmf(k, n, p))) <= tolerance, (n, p, k, "pmf")
                    assert abs(dist.cdf(k) - float(scipy_binom.cdf(k, n, p))) <= tail_tolerance, (n, p, k, "cdf")
                    assert abs(dist.sf(k) - float(scipy_binom.sf(k, n, p))) <= tail_tolerance, (n, p, k, "sf")
        """)

    def test_ppf_parity(self):
        self._run_scipy("""
            cases = [
                (1, 0.5), (5, 0.4), (10, 0.3), (20, 0.15), (50, 0.5),
                (100, 0.01), (200, 0.5), (1000, 0.5), (1000, 0.3),
                (1000, 0.001),
            ]
            for n, p in cases:
                dist = Binomial(n, p)
                for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
                    assert dist.ppf(q) == int(scipy_binom.ppf(q, n, p)), (n, p, q)
        """)

    def test_moment_parity(self):
        self._run_scipy("""
            cases = [
                (1, 0.5), (5, 0.4), (10, 0.3), (20, 0.15), (50, 0.5),
                (100, 0.01), (200, 0.5), (1000, 0.5), (1000, 0.3),
                (1000, 0.001),
            ]
            tolerance = 1e-14
            for n, p in cases:
                dist = Binomial(n, p)
                assert abs(dist.mean() - float(scipy_binom.mean(n, p))) <= tolerance, (n, p, "mean")
                assert abs(dist.var() - float(scipy_binom.var(n, p))) <= tolerance, (n, p, "var")
        """)

    def test_deep_upper_tail_parity(self):
        self._run_scipy("""
            import math
            dist = Binomial(200, 0.5)
            theirs = float(scipy_binom.sf(180, 200, 0.5))
            assert theirs > 0.0
            assert math.isclose(dist.sf(180), theirs, rel_tol=1e-12)
        """)

    def test_n200_k100_benchmark(self):
        self._run_scipy("""
            ours = Binomial(200, 0.5).pmf(100)
            theirs = float(scipy_binom.pmf(100, 200, 0.5))
            assert abs(ours - theirs) <= 1e-14
            assert abs(ours - 0.056348479009256436) <= 1e-14
        """)


if __name__ == "__main__":
    unittest.main()
