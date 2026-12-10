"""The abstract distribution interface (Kolmogorov's axioms as a contract)."""

import math
import random
from abc import ABC, abstractmethod

from ..errors import ParameterError


class Distribution(ABC):
    """Base class for every distribution in Stateskol.

    Contract: cdf, sf, ppf, mean, var, std, rvs.
    Instantiating Distribution directly raises TypeError.
    """

    @abstractmethod
    def cdf(self, k):
        """Return P(X <= k), in [0.0, 1.0], non-decreasing in k."""

    @abstractmethod
    def sf(self, k):
        """Return P(X > k), computed directly in the tail (not 1 - cdf)."""

    @abstractmethod
    def ppf(self, q):
        """Return the smallest k with cdf(k) >= q. DomainError if q not in [0, 1]."""

    @abstractmethod
    def mean(self):
        """Return E[X]."""

    @abstractmethod
    def var(self):
        """Return Var(X)."""

    def std(self):
        """Return the standard deviation, sqrt(var)."""
        return math.sqrt(self.var())

    def rvs(self, size=None, seed=None):
        """Draw reproducible random values by inverse transform sampling.

        size=None gives one value, size>=1 gives a list. ValueError if size < 1.
        The same seed always gives the same draws.
        """
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("size must be None or an integer >= 1")
        rng = random.Random(seed)
        if size is None:
            return self.ppf(rng.random())
        return [self.ppf(rng.random()) for _ in range(size)]

    @staticmethod
    def _check_probability(p):
        """Validate p is a real number in [0, 1]; return it as a float."""
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ParameterError("p must be a real number in [0, 1]")
        if math.isnan(p) or p < 0 or p > 1:
            raise ParameterError("p must be in [0, 1]")
        return float(p)