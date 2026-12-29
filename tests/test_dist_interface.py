"""Week 5 tests for the abstract distribution interface and error contract.

The suite is standard-library only and unittest based, so it also runs under
pytest from the repository root::

    python -m pytest tests/test_dist_interface.py -q
"""

import doctest
import importlib
import math
import unittest

import stateskol
import stateskol.errors as errors
from stateskol.distributions import (
    Bernoulli,
    Binomial,
    DiscreteDistribution,
    Distribution,
)
from stateskol.errors import DomainError, ParameterError, SupportError


class TestErrorContract(unittest.TestCase):
    def test_errors_are_value_error_subclasses(self):
        for error in (ParameterError, DomainError, SupportError):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, ValueError))
                self.assertIsInstance(error("message"), ValueError)

    def test_errors_are_distinct_classes(self):
        self.assertEqual(
            len({ParameterError, DomainError, SupportError}),
            3,
        )

    def test_week_2_to_4_error_taxonomy_is_preserved(self):
        for name in (
            "ContractError",
            "EmptyDataError",
            "UnknownPolicyError",
            "DomainError",
            "UnsupportedRuleError",
            "DimensionMismatchError",
            "ParameterError",
            "SupportError",
        ):
            with self.subTest(name=name):
                self.assertIn(name, errors.__all__)
                self.assertTrue(hasattr(errors, name))
        self.assertTrue(issubclass(errors.ContractError, TypeError))
        self.assertTrue(issubclass(errors.UnknownPolicyError, ValueError))
        self.assertTrue(issubclass(errors.UnsupportedRuleError, ValueError))
        self.assertTrue(issubclass(errors.DimensionMismatchError, ValueError))


class TestPackageSurface(unittest.TestCase):
    def test_package_keeps_week_2_to_4_exports_and_adds_week_5(self):
        expected = {
            "ASSUMPTION",
            "BivariateState",
            "DDOFS",
            "DOCSTRING_SHAPE",
            "METHODS",
            "POLICIES",
            "ContractError",
            "DimensionMismatchError",
            "DomainError",
            "EmptyDataError",
            "UnknownPolicyError",
            "UnsupportedRuleError",
            "as_numeric",
            "bivariate_online_update",
            "coefficient_variation",
            "count",
            "iqr",
            "quantile",
            "stdev",
            "variance",
            "ParameterError",
            "SupportError",
            "Distribution",
            "DiscreteDistribution",
            "Bernoulli",
            "Binomial",
        }
        self.assertTrue(expected.issubset(set(stateskol.__all__)))
        for name in expected:
            with self.subTest(name=name):
                self.assertTrue(hasattr(stateskol, name))

    def test_distribution_and_error_docstrings_run(self):
        for name in (
            "stateskol",
            "stateskol.errors",
            "stateskol.distributions",
            "stateskol.distributions.base",
            "stateskol.distributions.discrete",
            "stateskol.distributions.bernoulli",
            "stateskol.distributions.binomial",
        ):
            module = importlib.import_module(name)
            with self.subTest(module=name):
                results = doctest.testmod(module, report=False)
                self.assertEqual(results.failed, 0)


class TestAbstractBase(unittest.TestCase):
    def test_distribution_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            Distribution()

    def test_discrete_distribution_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            DiscreteDistribution()

    def test_required_contract_methods_are_abstract(self):
        required = {"support", "cdf", "sf", "ppf", "mean", "var", "rvs"}
        self.assertTrue(required.issubset(Distribution.__abstractmethods__))
        self.assertNotIn("std", Distribution.__abstractmethods__)

    def test_discrete_adds_pmf_and_implements_query_methods(self):
        self.assertTrue(
            {"support", "pmf", "mean", "var"}.issubset(
                DiscreteDistribution.__abstractmethods__
            )
        )
        self.assertNotIn("cdf", DiscreteDistribution.__abstractmethods__)
        self.assertNotIn("sf", DiscreteDistribution.__abstractmethods__)
        self.assertNotIn("ppf", DiscreteDistribution.__abstractmethods__)
        self.assertNotIn("rvs", DiscreteDistribution.__abstractmethods__)

    def test_concrete_families_inherit_the_interface(self):
        for cls, sample in ((Bernoulli, Bernoulli(0.3)),
                            (Binomial, Binomial(5, 0.4))):
            with self.subTest(cls=cls.__name__):
                self.assertTrue(issubclass(cls, DiscreteDistribution))
                self.assertTrue(issubclass(cls, Distribution))
                for name in (
                    "pmf",
                    "cdf",
                    "sf",
                    "ppf",
                    "mean",
                    "var",
                    "std",
                    "rvs",
                ):
                    self.assertTrue(callable(getattr(cls, name)))
                self.assertIsInstance(cls.support, property)
                self.assertEqual(sample.support, getattr(sample, "support"))

    def test_std_is_derived_from_var(self):
        cases = [Bernoulli(0.3), Bernoulli(0.5), Binomial(5, 0.4)]
        for dist in cases:
            with self.subTest(dist=repr(dist)):
                self.assertEqual(dist.std(), math.sqrt(dist.var()))
        self.assertAlmostEqual(Bernoulli(0.3).std(), math.sqrt(0.21), delta=1e-15)
        self.assertAlmostEqual(Binomial(5, 0.4).std(), math.sqrt(1.2), delta=1e-15)


class TestParameterGuards(unittest.TestCase):
    def test_bernoulli_rejects_invalid_probability(self):
        for bad in (-0.01, 1.01, -1.0, 2.0, float("nan"), math.inf, -math.inf,
                    True, False, "0.5", None, 1 + 2j):
            with self.subTest(bad=bad):
                with self.assertRaises(ParameterError):
                    Bernoulli(bad)

    def test_binomial_rejects_invalid_n(self):
        for bad in (-1, -10, 2.5, 2.0, float("nan"), math.inf,
                    True, False, "5", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ParameterError):
                    Binomial(bad, 0.5)

    def test_binomial_rejects_invalid_probability(self):
        for bad in (-0.01, 1.01, float("nan"), math.inf, -math.inf,
                    True, False, "0.4", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ParameterError):
                    Binomial(5, bad)


class TestQueryDomain(unittest.TestCase):
    def test_ppf_rejects_invalid_quantile(self):
        for dist in (Bernoulli(0.3), Binomial(5, 0.4)):
            for bad in (-1e-15, 1 + 1e-15, -1.0, 2.0, float("nan"),
                        math.inf, -math.inf, True, False, "0.5", None):
                with self.subTest(dist=repr(dist), bad=bad):
                    with self.assertRaises(DomainError):
                        dist.ppf(bad)

    def test_ppf_accepts_closed_unit_interval(self):
        for dist in (Bernoulli(0.3), Binomial(5, 0.4)):
            with self.subTest(dist=repr(dist)):
                for q in (0.0, 0.5, 1.0):
                    result = dist.ppf(q)
                    self.assertIsInstance(result, int)

    def test_cdf_and_sf_reject_nan_with_domain_error(self):
        for dist in (Bernoulli(0.3), Binomial(5, 0.4)):
            with self.subTest(dist=repr(dist)):
                with self.assertRaises(DomainError):
                    dist.cdf(float("nan"))
                with self.assertRaises(DomainError):
                    dist.sf(float("nan"))

    def test_cdf_and_sf_reject_nonreal_arguments(self):
        for dist in (Bernoulli(0.3), Binomial(5, 0.4)):
            for bad in ("1", None, True, False, 1 + 2j):
                with self.subTest(dist=repr(dist), bad=bad):
                    with self.assertRaises(TypeError):
                        dist.cdf(bad)
                    with self.assertRaises(TypeError):
                        dist.sf(bad)

    def test_rvs_rejects_invalid_size(self):
        for dist in (Bernoulli(0.3), Binomial(5, 0.4)):
            for bad in (0, -1, 1.5, True, False, "3", float("nan")):
                with self.subTest(dist=repr(dist), bad=bad):
                    with self.assertRaises(ValueError):
                        dist.rvs(size=bad, seed=1)


class TestSupportValidation(unittest.TestCase):
    def test_validate_support_accepts_integers_in_support(self):
        dist = Binomial(5, 0.4)
        for k in range(6):
            with self.subTest(k=k):
                self.assertEqual(dist.validate_support(k), k)

    def test_validate_support_rejects_out_of_support_and_non_integers(self):
        dist = Bernoulli(0.5)
        for bad in (-1, 2, 0.5, 1.5, math.inf, -math.inf, float("nan")):
            with self.subTest(bad=bad):
                with self.assertRaises(SupportError):
                    dist.validate_support(bad)

    def test_validate_support_does_not_change_pmf_contract(self):
        dist = Bernoulli(0.5)
        self.assertEqual(dist.pmf(2), 0.0)
        self.assertEqual(dist.pmf(0.5), 0.0)
        with self.assertRaises(SupportError):
            dist.validate_support(2)


if __name__ == "__main__":
    unittest.main()
