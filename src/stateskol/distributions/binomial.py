"""Binomial distribution: successes in n independent Bernoulli(p) trials."""

import math

from ..errors import ParameterError
from .discrete import DiscreteDistribution


class Binomial(DiscreteDistribution):
    """Binomial(n, p): number of successes in n independent trials.

    Parameters:
        n: number of trials, an integer >= 0.
        p: success probability, a real number in [0, 1].

    Support: {0, 1, ..., n}.

    Formulas:
        pmf: P(X=k) = C(n, k) * p**k * (1-p)**(n-k)
        cdf: P(X<=k) = sum of pmf(j) for j = 0..k
        mean: n * p
        var: n * p * (1 - p)

    Method: the pmf is evaluated in log space with math.lgamma, so n! is
    never formed. cdf and sf each sum the smaller tail directly (from
    the nearest end of the support), so a tiny tail probability is never
    computed as 1 - (something close to 1). ppf is a binary search on cdf.

    Errors:
        ParameterError: n is not an integer >= 0, or p is not in [0, 1].
        DomainError: ppf(q) with q outside [0, 1].

    Example:
        >>> d = Binomial(5, 0.4)
        >>> round(d.pmf(2), 4), round(d.cdf(2), 4)
        (0.3456, 0.6826)
        >>> d.mean(), d.var()
        (2.0, 1.2)
        >>> d.ppf(0.5)
        2
    """

    def __init__(self, n, p):
        if isinstance(n, bool) or not isinstance(n, int):
            raise ParameterError("n must be an integer >= 0")
        if n < 0:
            raise ParameterError("n must be an integer >= 0")
        self.n = n
        self.p = self._check_probability(p)

    def _support_bounds(self):
        return (0, self.n)

    def _log_pmf(self, k):
        """ln P(X=k), for 0 <= k <= n and 0 < p < 1."""
        n, p = self.n, self.p
        return (
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(p)
            + (n - k) * math.log1p(-p)
        )

    def _pmf(self, k):
        if self.p == 0.0:
            return 1.0 if k == 0 else 0.0
        if self.p == 1.0:
            return 1.0 if k == self.n else 0.0
        return math.exp(self._log_pmf(k))

    def _sum_pmf(self, first, last):
        """Sum pmf(first..last); fsum keeps the rounding error tiny."""
        return math.fsum(self._pmf(j) for j in range(first, last + 1))

    def _cdf(self, k):
        if k <= self.n * self.p:
            return min(1.0, self._sum_pmf(0, k))
        return max(0.0, 1.0 - self._sum_pmf(k + 1, self.n))

    def _sf(self, k):
        if k >= self.n * self.p:
            return min(1.0, self._sum_pmf(k + 1, self.n))
        return max(0.0, 1.0 - self._sum_pmf(0, k))

    def mean(self):
        return self.n * self.p

    def var(self):
        return self.n * self.p * (1.0 - self.p)

    def __repr__(self):
        return f"Binomial(n={self.n}, p={self.p})"