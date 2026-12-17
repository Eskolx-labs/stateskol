"""Geometric distribution — number of trials until the first success.

PMF:  P(X = k) = p · (1 − p)^{k−1}    for k ∈ {1, 2, 3, …}
CDF:  P(X ≤ k) = 1 − (1 − p)^k         (closed form, no summation)
PPF:  Q(q)     = ⌈ln(1 − q) / ln(1 − p)⌉  (closed form, no search)
Mean: E[X] = 1 / p
Var:  Var(X) = (1 − p) / p²

The Geometric distribution is the only discrete distribution with the
memoryless property:

    P(X > s + t | X > s) = P(X > t)  for all s, t ∈ ℕ

This means "given that you have already waited s trials without success,
the probability of waiting t more trials is the same as starting fresh."

Stateskol convention: k counts trials (starting at 1), not failures.

Parameters
----------
p : float
    Probability of success on each trial, p ∈ (0, 1].

Raises
------
ParameterError
    If p ≤ 0 or p > 1 or p is not a finite real number.

Examples
--------
>>> from stateskol.distributions import Geometric
>>> X = Geometric(0.3)
>>> round(X.pmf(1), 6)
0.3
>>> round(X.pmf(3), 6)
0.147
>>> round(X.mean(), 6)
3.333333
>>> round(X.cdf(5), 6)
0.83193
"""

import math

from ..errors import ParameterError
from .discrete import DiscreteDistribution


class Geometric(DiscreteDistribution):
    """Geometric(p) distribution on support k ∈ {1, 2, 3, …}.

    Counts the number of trials until the first success in a sequence
    of independent Bernoulli(p) trials.

    Parameters
    ----------
    p : int or float
        Success probability, must satisfy 0 < p ≤ 1.

    Raises
    ------
    ParameterError
        If p ≤ 0 or p > 1 or p is not a finite real number.

    Examples
    --------
    >>> X = Geometric(0.5)
    >>> X.pmf(1)
    0.5
    >>> X.mean()
    2.0
    """

    def __init__(self, p):
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ParameterError("p must be a real number in (0, 1]")
        if math.isnan(p) or math.isinf(p) or p <= 0 or p > 1:
            raise ParameterError("p must be in (0, 1]")
        self._p = float(p)

    def __repr__(self):
        return f"Geometric(p={self._p})"

    # ---- support ----

    def _support_bounds(self):
        """Support is {1, 2, 3, …} — starts at 1, unbounded above."""
        return (1, None)

    # ---- core probability functions ----

    def _pmf(self, k):
        """P(X = k) = p · (1 − p)^{k−1} for integer k ≥ 1.

        Computed in log-space for numerical stability at large k.
        """
        if self._p == 1.0:
            return 1.0 if k == 1 else 0.0
        log_val = math.log(self._p) + (k - 1) * math.log(1.0 - self._p)
        return math.exp(log_val)

    def _cdf(self, k):
        """P(X ≤ k) = 1 − (1 − p)^k.  Exact closed form, no summation."""
        if self._p == 1.0:
            return 1.0
        return 1.0 - (1.0 - self._p) ** k

    def _sf(self, k):
        """P(X > k) = (1 − p)^k.  Exact closed form, computed directly."""
        if self._p == 1.0:
            return 0.0
        return (1.0 - self._p) ** k

    def ppf(self, q):
        """Smallest k with cdf(k) ≥ q.  Exact: ⌈ln(1−q) / ln(1−p)⌉.

        No binary search needed — the Geometric is the only discrete
        distribution where ppf has a closed form.

        Raises
        ------
        DomainError
            If q is not in [0, 1].
        """
        from ..errors import DomainError

        if isinstance(q, bool) or not isinstance(q, (int, float)):
            raise DomainError("q must be a number in [0, 1]")
        if math.isnan(q) or q < 0 or q > 1:
            raise DomainError("q must be in [0, 1]")

        if q == 0:
            return 1  # smallest value in support
        if q == 1:
            raise DomainError("ppf(1) is infinite on an unbounded support")

        if self._p == 1.0:
            return 1

        # ppf(q) = ceil(ln(1 - q) / ln(1 - p))
        return math.ceil(math.log(1.0 - q) / math.log(1.0 - self._p))

    # ---- moments ----

    def mean(self):
        """E[X] = 1 / p."""
        return 1.0 / self._p

    def var(self):
        """Var(X) = (1 − p) / p²."""
        return (1.0 - self._p) / (self._p ** 2)
