"""Tests for the abstract distribution interface contract."""

import math

import pytest

from stateskol.distributions import Distribution, DiscreteDistribution, Bernoulli, Binomial
from stateskol.errors import ParameterError, SupportError


def test_distribution_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Distribution()


def test_discrete_distribution_cannot_be_instantiated():
    with pytest.raises(TypeError):
        DiscreteDistribution()


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_is_distribution(cls, args):
    d = cls(*args)
    assert isinstance(d, Distribution)
    assert isinstance(d, DiscreteDistribution)


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_contract_methods_exist(cls, args):
    d = cls(*args)
    for name in ("pmf", "cdf", "sf", "ppf", "mean", "var", "std", "rvs"):
        assert callable(getattr(d, name))


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_std_is_sqrt_var(cls, args):
    d = cls(*args)
    assert d.std() == pytest.approx(math.sqrt(d.var()), abs=1e-15)


@pytest.mark.parametrize("cls,args,lo,hi", [
    (Bernoulli, (0.5,), 0, 1),
    (Binomial, (10, 0.3), 0, 10),
])
def test_cdf_boundaries(cls, args, lo, hi):
    d = cls(*args)
    assert d.cdf(lo - 1) == 0.0
    assert d.cdf(hi) == 1.0


@pytest.mark.parametrize("cls,args,lo,hi", [
    (Bernoulli, (0.5,), 0, 1),
    (Binomial, (10, 0.3), 0, 10),
])
def test_sf_boundaries(cls, args, lo, hi):
    d = cls(*args)
    assert d.sf(lo - 1) == 1.0
    assert d.sf(hi) == 0.0


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_ppf_zero_and_one(cls, args):
    d = cls(*args)
    lo, hi = d._support_bounds()
    assert d.ppf(0.0) == lo
    assert d.ppf(1.0) == hi


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_rvs_reproducible(cls, args):
    d = cls(*args)
    a = d.rvs(size=20, seed=42)
    b = d.rvs(size=20, seed=42)
    assert a == b


@pytest.mark.parametrize("cls,args", [
    (Bernoulli, (0.5,)),
    (Binomial, (10, 0.3)),
])
def test_rvs_bad_size(cls, args):
    d = cls(*args)
    with pytest.raises(ValueError):
        d.rvs(size=0)
    with pytest.raises(ValueError):
        d.rvs(size=-1)