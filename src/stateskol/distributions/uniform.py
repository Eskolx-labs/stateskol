"""
Uniform(a, b) — continuous uniform distribution.

All probability spread evenly across [a, b].
Closed-form PDF, CDF, SF, PPF — no numerical tricks needed.
"""

from ..errors import ParameterError, DomainError
from .continuous import ContinuousDistribution


class Uniform(ContinuousDistribution):
    """Uniform distribution on [a, b].

    Parameters
    ----------
    a : float
        Lower bound.
    b : float
        Upper bound (must be strictly greater than a).
    """

    def __init__(self, a, b):
        if b <= a:
            raise ParameterError(f"Uniform requires a < b, got a={a}, b={b}")
        self._a = float(a)
        self._b = float(b)
        self._width = self._b - self._a

    def pdf(self, x):
        """Density: 1/(b-a) inside [a,b], 0 outside."""
        if x < self._a or x > self._b:
            return 0.0
        return 1.0 / self._width

    def cdf(self, x):
        """P(X <= x)."""
        if x < self._a:
            return 0.0
        if x > self._b:
            return 1.0
        return (x - self._a) / self._width

    def sf(self, x):
        """P(X > x) — computed directly, NOT as 1 - cdf."""
        if x < self._a:
            return 1.0
        if x > self._b:
            return 0.0
        return (self._b - x) / self._width

    def ppf(self, q):
        """Inverse CDF: returns x such that P(X <= x) = q."""
        self._validate_q(q)
        return self._a + q * self._width

    def mean(self):
        return (self._a + self._b) / 2.0

    def var(self):
        return self._width * self._width / 12.0

    def rvs(self, size=1):
        """Random variates via inverse transform."""
        import random
        if size == 1:
            return self.ppf(random.random())
        return [self.ppf(random.random()) for _ in range(size)]