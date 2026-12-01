"""Tests for covariance, pearson_r and the paired audit (Core C, week 4).

Every hand-worked number is worked out in the docstring of its test first.
"""

import math
import statistics
import unittest

from stateskol.descriptive import covariance, paired_audit, pearson_r
from stateskol.errors import (
    ContractError,
    DimensionMismatchError,
    EmptyDataError,
    UnknownPolicyError,
    ZeroVarianceError,
)

NAN = float("nan")
X = [1, 2, 3, 4, 5]
Y = [2, 4, 5, 4, 5]


class HandWorked(unittest.TestCase):
    def test_small_pair(self):
        """x 1..5, mean 3, dx -2 -1 0 1 2. y 2 4 5 4 5, mean 4, dy -2 0 1 0 1.
        Sxy = 4 + 0 + 0 + 0 + 2 = 6, Sxx = 10, Syy = 4 + 0 + 1 + 0 + 1 = 6.
        cov = 6 / 4 = 1.5. r = 6 / sqrt(60) = 0.7745966692414834."""
        self.assertEqual(covariance(X, Y), 1.5)
        self.assertEqual(covariance(X, Y, ddof=0), 6 / 5)
        self.assertEqual(pearson_r(X, Y), 6 / math.sqrt(60))

    def test_perfect_lines(self):
        """y = 2x + 1 gives r = 1, y = -3x gives r = -1. cov(x, 2x+1) = 2 * var(x) = 2 * 2.5 = 5."""
        self.assertEqual(pearson_r(X, [2 * v + 1 for v in X]), 1.0)
        self.assertEqual(pearson_r(X, [-3 * v for v in X]), -1.0)
        self.assertEqual(covariance(X, [2 * v + 1 for v in X]), 5.0)

    def test_covariance_of_x_with_itself_is_its_variance(self):
        self.assertEqual(covariance(X, X), statistics.variance(X))

    def test_order_of_arguments_does_not_matter(self):
        self.assertEqual(covariance(X, Y), covariance(Y, X))
        self.assertEqual(pearson_r(X, Y), pearson_r(Y, X))


class Units(unittest.TestCase):
    def test_covariance_changes_with_units_r_does_not(self):
        """x in metres to centimetres multiplies cov by 100. r stays the same."""
        cm = [100 * v for v in X]
        self.assertEqual(covariance(cm, Y), 100 * covariance(X, Y))
        self.assertAlmostEqual(pearson_r(cm, Y), pearson_r(X, Y), places=15)

    def test_shift_changes_neither(self):
        shifted = [v + 1000 for v in X]
        self.assertEqual(covariance(shifted, Y), covariance(X, Y))
        self.assertEqual(pearson_r(shifted, Y), pearson_r(X, Y))


class WhereRMisleads(unittest.TestCase):
    def test_parabola_has_zero_r(self):
        """y = x**2 on -3..3. dx is symmetric and Sxy = sum(x**3) - mean_y * sum(x) = 0 - 0.
        y is fully decided by x, yet r = 0."""
        xs = [-3, -2, -1, 0, 1, 2, 3]
        self.assertEqual(pearson_r(xs, [v * v for v in xs]), 0.0)

    def test_one_leverage_point_makes_r_high(self):
        """Nine points on a square grid have Sxy = 0. Adding (20, 20) pulls r to 0.98."""
        xs = [1, 1, 1, 2, 2, 2, 3, 3, 3]
        ys = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        self.assertEqual(pearson_r(xs, ys), 0.0)
        self.assertGreater(pearson_r(xs + [20], ys + [20]), 0.9)


class Boundaries(unittest.TestCase):
    def test_length_mismatch(self):
        for f in (covariance, pearson_r, paired_audit):
            with self.subTest(f=f.__name__), self.assertRaises(DimensionMismatchError):
                f([1, 2, 3], [1, 2])

    def test_mismatch_is_checked_before_missing_values_are_dropped(self):
        # [1, None] and [1] would both have one present value, they still do not pair
        with self.assertRaises(DimensionMismatchError):
            covariance([1, None, 2], [1, 2])

    def test_zero_variance_on_either_side(self):
        for xs, ys in (([3, 3, 3], [1, 2, 3]), ([1, 2, 3], [7, 7, 7]), ([5, 5], [5, 5])):
            with self.subTest(x=xs, y=ys), self.assertRaises(ZeroVarianceError):
                pearson_r(xs, ys)

    def test_constant_that_does_not_average_exactly(self):
        # 0.1 * 3 / 3 is not 0.1 in floats, the refusal must not depend on that
        with self.assertRaises(ZeroVarianceError):
            pearson_r([0.1, 0.1, 0.1], [1, 2, 3])

    def test_constant_series_still_has_a_covariance(self):
        self.assertEqual(covariance([3, 3, 3], [1, 2, 3]), 0.0)

    def test_single_pair(self):
        with self.assertRaises(ZeroVarianceError):
            pearson_r([1], [2])
        with self.assertRaises(EmptyDataError):
            covariance([1], [2])
        self.assertEqual(covariance([1], [2], ddof=0), 0.0)

    def test_empty(self):
        for f in (covariance, pearson_r):
            with self.subTest(f=f.__name__), self.assertRaises(EmptyDataError):
                f([], [])

    def test_bad_ddof(self):
        for ddof in (2, -1, True, 0.5):
            with self.subTest(ddof=ddof), self.assertRaises(ValueError):
                covariance(X, Y, ddof=ddof)

    def test_tied_values(self):
        """x 1 1 2 2, y 1 2 1 2: dx -.5 -.5 .5 .5, dy -.5 .5 -.5 .5, Sxy = .25 - .25 - .25 + .25 = 0."""
        self.assertEqual(pearson_r([1, 1, 2, 2], [1, 2, 1, 2]), 0.0)

    def test_r_stays_inside_minus_one_and_one(self):
        data = [0.1 * k for k in range(1, 40)]
        for ys in (data, [3 * v - 7 for v in data], [-v for v in data]):
            r = pearson_r(data, ys)
            self.assertTrue(-1.0 <= r <= 1.0)


class PairedMissingness(unittest.TestCase):
    def test_complete_case_drops_the_whole_pair(self):
        """Pairs 1 and 3 have a gap. Kept: (1, 2), (3, 5), (5, 5). Same as dropping them by hand."""
        x = [1, None, 3, 4, 5]
        y = [2, 4, 5, NAN, 5]
        self.assertEqual(covariance(x, y), covariance([1, 3, 5], [2, 5, 5]))
        self.assertEqual(pearson_r(x, y), pearson_r([1, 3, 5], [2, 5, 5]))

    def test_audit_reports_dropped_pairs(self):
        self.assertEqual(paired_audit([1, None, 3, 4], [2, 5, NAN, 8]), {"pairs": 2, "dropped": [1, 2]})
        self.assertEqual(paired_audit(X, Y), {"pairs": 5, "dropped": []})

    def test_all_pairs_missing(self):
        with self.assertRaises(EmptyDataError):
            pearson_r([None, 1], [2, NAN])

    def test_strict_refuses_an_incomplete_pair(self):
        for f in (covariance, pearson_r, paired_audit):
            with self.subTest(f=f.__name__), self.assertRaises(ContractError) as caught:
                f([1, 2, 3], [1, None, 3], policy="strict")
            self.assertEqual(caught.exception.index, 1)

    def test_refused_values_raise_even_when_the_pair_is_dropped(self):
        # True next to a missing y is still not a measurement
        with self.assertRaises(ContractError):
            covariance([1, True, 3], [1, None, 3])

    def test_refused_values(self):
        for bad in (True, "3", float("inf"), 2**53 + 1):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                pearson_r([1, bad, 3], [1, 2, 3])

    def test_unknown_policy(self):
        with self.assertRaises(UnknownPolicyError):
            covariance(X, Y, policy="impute")

    def test_generators_are_read_once(self):
        self.assertEqual(covariance((v for v in X), (v for v in Y)), 1.5)


class Numerics(unittest.TestCase):
    def test_shifted_by_1e9(self):
        """dx -1.5 -.5 .5 1.5, dy -3 -1 1 3. Sxy = 4.5 + .5 + .5 + 4.5 = 10, cov = 10 / 3. r = 10 / sqrt(5 * 20) = 1."""
        x = [1e9 + v for v in (1, 2, 3, 4)]
        y = [1e9 + v for v in (2, 4, 6, 8)]
        n = len(x)
        naive = (sum(a * b for a, b in zip(x, y)) - sum(x) * sum(y) / n) / (n - 1)
        self.assertEqual(naive, 0.0)
        self.assertEqual(covariance(x, y), 10 / 3)
        self.assertEqual(pearson_r(x, y), 1.0)

    def test_huge_values_do_not_overflow_r(self):
        """Products of 1e200 values are inf. r is unit-free, so it must match the 1 2 3 case: 0.5."""
        self.assertEqual(pearson_r([1e200, 2e200, 3e200], [1e200, 3e200, 2e200]), 0.5)
        self.assertEqual(pearson_r([-1e308, 0.0, 1e308], [1, 2, 3]), 1.0)

    def test_covariance_out_of_range_raises(self):
        with self.assertRaises(OverflowError):
            covariance([-1e200, 1e200], [-1e200, 1e200])


class AgainstReferences(unittest.TestCase):
    CASES = (
        (X, Y),
        ([0.1, 0.2, 0.3, 0.7], [1.5, -2.25, 9.0, 4.0]),
        ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    )

    def test_statistics_module(self):
        for x, y in self.CASES:
            with self.subTest(x=x):
                self.assertTrue(math.isclose(covariance(x, y), statistics.covariance(x, y), rel_tol=1e-12))
                self.assertTrue(math.isclose(pearson_r(x, y), statistics.correlation(x, y), rel_tol=1e-12))

    def test_anscombe_first_set(self):
        """Anscombe (1973) set I: r is 0.816 to three places."""
        x, y = self.CASES[2]
        self.assertEqual(round(pearson_r(x, y), 3), 0.816)

    def test_numpy_if_installed(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed, the package itself does not need it")
        for x, y in self.CASES:
            with self.subTest(x=x):
                # np.cov uses ddof=1 by default, the same as ours
                self.assertTrue(math.isclose(covariance(x, y), float(np.cov(x, y)[0, 1]), rel_tol=1e-12))
                self.assertTrue(math.isclose(pearson_r(x, y), float(np.corrcoef(x, y)[0, 1]), rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
