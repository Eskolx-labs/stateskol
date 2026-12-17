"""Negative Binomial distribution — number of failures before r successes.

PMF:  P(X = k) = C(k + r − 1, k) · p^r · (1 − p)^k    for k ∈ {0, 1, 2, …}
Mean: E[X] = r(1 − p) / p
Var:  Var(X) = r(1 − p) / p²

The Negative Binomial models the count of failures before achieving r
successes in independent Bernoulli(p) trials.  Its variance always exceeds
its mean (over-dispersion), making it the natural replacement for Poisson
when real-world count data violates equi-dispersion.

Greenwood & Yule (1920) proved that when individual Poisson rates vary
across a population according to a Gamma distribution, the resulting
compound distribution is Negative Binomial.  This is why empirical count
data (accidents, insurance claims, disease incidence) so often fits
NegBin better than Poisson.

Parameters
----------
r : int or float
    Number of successes (target), r > 0.  Non-integer r is permitted
    (the distribution generalises via the Gamma function).
p : float
    Probability of success on each trial, p ∈ (0, 1].

Raises
------
ParameterError
    If r ≤ 0 or p ∉ (0, 1] or either is not a finite real number.

Examples
--------
>>> from stateskol.distributions import NegativeBinomial
>>> X = NegativeBinomial(5, 0.4)
>>> round(X.pmf(3), 6)
0.078643
>>> round(X.mean(), 6)
7.5
>>> round(X.var(), 6)
18.75
>>> X.var() > X.mean()
True
"""

import math

from ..errors import ParameterError
from .discrete import DiscreteDistribution


class NegativeBinomial(DiscreteDistribution):
    """NegativeBinomial(r, p) on support k ∈ {0, 1, 2, …}.

    Counts failures before r successes.  Over-dispersed: Var(X) > E[X]
    whenever p < 1.

    Parameters
    ----------
    r : int or float
        Number of successes required, must satisfy r > 0.
    p : int or float
        Success probability, must satisfy 0 < p ≤ 1.

    Raises
    ------
    ParameterError
        If r ≤ 0 or p ∉ (0, 1].

    Examples
    --------
    >>> X = NegativeBinomial(3, 0.5)
    >>> round(X.pmf(0), 6)
    0.125
    >>> round(X.mean(), 1)
    3.0
    """

    def __init__(self, r, p):
        if isinstance(r, bool) or not isinstance(r, (int, float)):
            raise ParameterError("r must be a positive real number")
        if math.isnan(r) or math.isinf(r) or r <= 0:
            raise ParameterError("r must be a positive real number (r > 0)")
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ParameterError("p must be a real number in (0, 1]")
        if math.isnan(p) or math.isinf(p) or p <= 0 or p > 1:
            raise ParameterError("p must be in (0, 1]")
        self._r = float(r)
        self._p = float(p)

    def __repr__(self):
        return f"NegativeBinomial(r={self._r}, p={self._p})"

    # ---- support ----

    def _support_bounds(self):
        """Support is {0, 1, 2, …} — unbounded above."""
        return (0, None)

    # ---- core probability functions (log-space for stability) ----

    def _log_pmf(self, k):
        """Compute ln P(X = k) using log-gamma to avoid factorial overflow.

        ln P(X = k) = ln Γ(k + r) − ln Γ(k + 1) − ln Γ(r)
                       + r · ln(p) + k · ln(1 − p)

        The binomial coefficient C(k + r − 1, k) generalises to real r
        via the Gamma function: C(k+r−1, k) = Γ(k+r) / (Γ(k+1) · Γ(r)).
        """
        log_coeff = (
            math.lgamma(k + self._r)
            - math.lgamma(k + 1)
            - math.lgamma(self._r)
        )
        log_prob = self._r * math.log(self._p) + k * math.log(1.0 - self._p)
        return log_coeff + log_prob

    def _pmf(self, k):
        """P(X = k) for integer k ≥ 0, computed in log-space."""
        if self._p == 1.0:
            return 1.0 if k == 0 else 0.0
        return math.exp(self._log_pmf(k))

    def _cdf(self, k):
        """P(X ≤ k) by summing PMF from 0 to k."""
        if self._p == 1.0:
            return 1.0
        total = 0.0
        for i in range(k + 1):
            total += math.exp(self._log_pmf(i))
        return min(total, 1.0)

    def _sf(self, k):
        """P(X > k) = 1 − P(X ≤ k), computed directly."""
        return max(1.0 - self._cdf(k), 0.0)

    # ---- moments ----

    def mean(self):
        """E[X] = r(1 − p) / p."""
        return self._r * (1.0 - self._p) / self._p

    def var(self):
        """Var(X) = r(1 − p) / p².  Always ≥ E[X] (over-dispersion)."""
        return self._r * (1.0 - self._p) / (self._p ** 2)
