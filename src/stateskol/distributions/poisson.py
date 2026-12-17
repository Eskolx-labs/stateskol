"""Poisson distribution — count of events at a constant rate.

PMF:  P(X = k) = e^{-μ} · μ^k / k!    for k ∈ {0, 1, 2, …}
Mean: E[X] = μ
Var:  Var(X) = μ   (equi-dispersion: variance equals the mean)

The Poisson distribution models the number of events occurring in a fixed
interval when events happen independently at a constant average rate μ.
This equi-dispersion property (Var = Mean) is both its signature and its
weakness: real-world count data frequently violates it (Greenwood & Yule 1920).

Parameters
----------
mu : float
    Average rate of events, μ > 0.

Raises
------
ParameterError
    If μ ≤ 0 or μ is not a finite real number.

Examples
--------
>>> from stateskol.distributions import Poisson
>>> X = Poisson(3.0)
>>> round(X.pmf(2), 6)
0.224042
>>> round(X.mean(), 1)
3.0
>>> round(X.var(), 1)
3.0
"""

import math

from ..errors import ParameterError
from .discrete import DiscreteDistribution


class Poisson(DiscreteDistribution):
    """Poisson(μ) distribution on support k ∈ {0, 1, 2, …}.

    Parameters
    ----------
    mu : int or float
        Rate parameter, must satisfy μ > 0.

    Raises
    ------
    ParameterError
        If mu ≤ 0, is not a real number, or is not finite.

    Examples
    --------
    >>> X = Poisson(5.0)
    >>> round(X.pmf(3), 6)
    0.140374
    >>> round(X.cdf(5), 6)
    0.615961
    """

    def __init__(self, mu):
        if isinstance(mu, bool) or not isinstance(mu, (int, float)):
            raise ParameterError("mu must be a positive real number")
        if math.isnan(mu) or math.isinf(mu) or mu <= 0:
            raise ParameterError("mu must be a positive real number (mu > 0)")
        self._mu = float(mu)

    def __repr__(self):
        return f"Poisson(mu={self._mu})"

    # ---- support ----

    def _support_bounds(self):
        """Support is {0, 1, 2, …} — unbounded above."""
        return (0, None)

    # ---- core probability functions (log-space for stability) ----

    def _log_pmf(self, k):
        """Compute ln P(X = k) = k·ln(μ) − μ − ln(k!) using lgamma."""
        # ln(k!) = lgamma(k + 1)
        return k * math.log(self._mu) - self._mu - math.lgamma(k + 1)

    def _pmf(self, k):
        """P(X = k) for integer k ≥ 0, computed in log-space.

        Uses the identity: ln P(X=k) = k·ln(μ) − μ − ln(Γ(k+1))
        to avoid factorial overflow for large k.
        """
        return math.exp(self._log_pmf(k))

    def _cdf(self, k):
        """P(X ≤ k) by summing PMF from 0 to k.

        For large μ, the PMF is negligible for small k, so we
        accumulate starting from 0 without precision loss.
        """
        total = 0.0
        for i in range(k + 1):
            total += math.exp(self._log_pmf(i))
        return min(total, 1.0)  # clamp floating-point overshoot

    def _sf(self, k):
        """P(X > k) = 1 − P(X ≤ k), computed directly."""
        return max(1.0 - self._cdf(k), 0.0)

    # ---- moments ----

    def mean(self):
        """E[X] = μ."""
        return self._mu

    def var(self):
        """Var(X) = μ  (equi-dispersion: variance equals the mean)."""
        return self._mu
