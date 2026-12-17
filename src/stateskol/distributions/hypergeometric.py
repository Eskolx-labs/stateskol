"""Hypergeometric distribution — sampling without replacement from a finite population.

PMF:  P(X = k) = C(K, k) · C(N − K, n − k) / C(N, n)
      for k ∈ {max(0, n − N + K), …, min(n, K)}

Mean: E[X] = n · K / N
Var:  Var(X) = n · (K/N) · ((N−K)/N) · ((N−n)/(N−1))

The Hypergeometric models the number of successes when drawing n items
without replacement from a finite population of N items containing K
successes.  The factor (N−n)/(N−1) in the variance is the finite
population correction: it shrinks the variance below the Binomial's
because sampling without replacement reduces uncertainty.

As N → ∞ (with K/N → p held constant), the Hypergeometric converges
to the Binomial(n, p).

Parameters
----------
N : int
    Population size, N ≥ 1.
K : int
    Number of success items in the population, 0 ≤ K ≤ N.
n : int
    Number of draws (sample size), 0 ≤ n ≤ N.

Raises
------
ParameterError
    If N, K, n are not non-negative integers satisfying K ≤ N and n ≤ N.

Examples
--------
>>> from stateskol.distributions import Hypergeometric
>>> X = Hypergeometric(50, 20, 10)
>>> round(X.pmf(4), 6)
0.262364
>>> round(X.mean(), 1)
4.0
>>> round(X.var(), 6)
1.959184
"""

import math

from ..errors import ParameterError
from .discrete import DiscreteDistribution


class Hypergeometric(DiscreteDistribution):
    """Hypergeometric(N, K, n) on finite support.

    Models drawing n items without replacement from a population of
    N items containing K successes.

    Parameters
    ----------
    N : int
        Population size, must satisfy N ≥ 1.
    K : int
        Number of success items, must satisfy 0 ≤ K ≤ N.
    n : int
        Number of draws, must satisfy 0 ≤ n ≤ N.

    Raises
    ------
    ParameterError
        If parameters are not valid integers or violate constraints.

    Examples
    --------
    >>> X = Hypergeometric(20, 7, 5)
    >>> round(X.pmf(2), 6)
    0.350325
    >>> round(X.mean(), 2)
    1.75
    """

    def __init__(self, N, K, n):
        # Validate all three are non-negative integers
        for name, val in [("N", N), ("K", K), ("n", n)]:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ParameterError(f"{name} must be a non-negative integer")
            if val < 0:
                raise ParameterError(f"{name} must be a non-negative integer")
        if N < 1:
            raise ParameterError("N must be >= 1")
        if K > N:
            raise ParameterError(f"K must be <= N (got K={K}, N={N})")
        if n > N:
            raise ParameterError(f"n must be <= N (got n={n}, N={N})")

        self._N = N
        self._K = K
        self._n = n

        # Precompute support bounds
        self._lo = max(0, n - (N - K))
        self._hi = min(n, K)

    def __repr__(self):
        return f"Hypergeometric(N={self._N}, K={self._K}, n={self._n})"

    # ---- support ----

    def _support_bounds(self):
        """Finite support: [max(0, n − N + K), min(n, K)]."""
        return (self._lo, self._hi)

    # ---- core probability functions (log-space for stability) ----

    @staticmethod
    def _log_comb(a, b):
        """Compute ln C(a, b) = ln Γ(a+1) − ln Γ(b+1) − ln Γ(a−b+1).

        Uses math.lgamma to avoid computing factorials directly,
        which would overflow for even modest a (e.g. 1000!).
        """
        if b < 0 or b > a:
            return float("-inf")
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    def _log_pmf(self, k):
        """ln P(X = k) = ln C(K,k) + ln C(N−K, n−k) − ln C(N, n)."""
        return (
            self._log_comb(self._K, k)
            + self._log_comb(self._N - self._K, self._n - k)
            - self._log_comb(self._N, self._n)
        )

    def _pmf(self, k):
        """P(X = k) for integer k in the support, computed in log-space.

        The three-term log-gamma computation avoids the factorial
        overflow that naive C(K,k)·C(N−K,n−k)/C(N,n) would cause
        for populations as small as N = 1000.
        """
        log_val = self._log_pmf(k)
        if log_val == float("-inf"):
            return 0.0
        return math.exp(log_val)

    def _cdf(self, k):
        """P(X ≤ k) by summing PMF from lo to k."""
        total = 0.0
        for i in range(self._lo, k + 1):
            total += math.exp(self._log_pmf(i))
        return min(total, 1.0)

    def _sf(self, k):
        """P(X > k) by summing PMF from k+1 to hi."""
        total = 0.0
        for i in range(k + 1, self._hi + 1):
            total += math.exp(self._log_pmf(i))
        return max(total, 0.0)

    # ---- moments ----

    def mean(self):
        """E[X] = n · K / N."""
        return self._n * self._K / self._N

    def var(self):
        """Var(X) = n · (K/N) · ((N−K)/N) · ((N−n)/(N−1)).

        The last factor (N−n)/(N−1) is the finite population correction.
        Without it, this would be the Binomial variance n·p·(1−p).
        """
        N, K, n = self._N, self._K, self._n
        if N == 1:
            return 0.0
        return n * (K / N) * ((N - K) / N) * ((N - n) / (N - 1))
