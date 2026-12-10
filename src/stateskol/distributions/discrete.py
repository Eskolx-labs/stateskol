"""Base class for discrete distributions: support checks and quantile inversion."""

import math
from abc import abstractmethod

from ..errors import DomainError, SupportError
from .base import Distribution


class DiscreteDistribution(Distribution):
    """A distribution on the integers.

    Subclasses supply _support_bounds, _pmf, _cdf, _sf, mean and var.
    This class handles every out-of-support and non-integer query once.
    """

    @abstractmethod
    def _support_bounds(self):
        """Return (lo, hi) for the integer support. hi is None if unbounded."""

    @abstractmethod
    def _pmf(self, k):
        """P(X = k) for an integer k known to be inside the support."""

    @abstractmethod
    def _cdf(self, k):
        """P(X <= k) for an integer k with lo <= k < hi."""

    @abstractmethod
    def _sf(self, k):
        """P(X > k) for an integer k with lo <= k < hi, computed in the tail."""

    @staticmethod
    def _coerce(k):
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            raise SupportError("k must be an int or float")
        if isinstance(k, float) and math.isnan(k):
            raise SupportError("k must not be NaN")
        return k

    def pmf(self, k):
        """P(X = k). Returns 0.0 for k outside the support or non-integer k."""
        k = self._coerce(k)
        lo, hi = self._support_bounds()
        if isinstance(k, float):
            if not k.is_integer():
                return 0.0
            k = int(k)
        if k < lo or (hi is not None and k > hi):
            return 0.0
        return self._pmf(k)

    def cdf(self, k):
        """P(X <= k). 0.0 below the support, 1.0 at or above the top."""
        k = self._coerce(k)
        lo, hi = self._support_bounds()
        if k < lo:
            return 0.0
        if hi is not None and k >= hi:
            return 1.0
        if isinstance(k, float):
            if math.isinf(k):
                return 1.0
            k = math.floor(k)
        return self._cdf(k)

    def sf(self, k):
        """P(X > k). 1.0 below the support, 0.0 at or above the top."""
        k = self._coerce(k)
        lo, hi = self._support_bounds()
        if k < lo:
            return 1.0
        if hi is not None and k >= hi:
            return 0.0
        if isinstance(k, float):
            if math.isinf(k):
                return 0.0
            k = math.floor(k)
        return self._sf(k)

    def ppf(self, q):
        """Smallest integer k with cdf(k) , found by binary search."""
        if isinstance(q, bool) or not isinstance(q, (int, float)):
            raise DomainError("q must be a number in [0, 1]")
        if math.isnan(q) or q < 0 or q > 1:
            raise DomainError("q must be in [0, 1]")
        lo, hi = self._support_bounds()
        if q == 0:
            return lo
        if q == 1 and hi is not None:
            return hi
        if hi is None:
            if q == 1:
                raise DomainError("ppf(1) is infinite on an unbounded support")
            hi = lo + 1
            while self.cdf(hi) < q:
                hi = lo + 2 * (hi - lo)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cdf(mid) >= q:
                hi = mid
            else:
                lo = mid + 1
        return lo
