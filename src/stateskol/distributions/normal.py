"""
Normal(loc, scale) — Gaussian distribution.

PDF, CDF, SF, PPF all built on our _special.py functions.
No scipy allowed — only our own erf, erfc, ndtr, ndtr_sf, ndtri.
"""

import math
from ..errors import ParameterError
from .continuous import ContinuousDistribution
from . import _special


class Normal(ContinuousDistribution):
    """Normal (Gaussian) distribution.

    Parameters
    ----------
    loc : float
        Mean (mu). Any real number.
    scale : float
        Standard deviation (sigma). Must be > 0.
    """

    def __init__(self, loc=0.0, scale=1.0):
        if scale <= 0:
            raise ParameterError(f"Normal requires scale > 0, got {scale}")
        self._loc = float(loc)
        self._scale = float(scale)

    def pdf(self, x):
        """Probability density (computed in log-space to avoid overflow)."""
        z = (x - self._loc) / self._scale
        log_pdf = -0.5 * z * z - _special._LOG2PI_HALF - math.log(self._scale)
        return math.exp(log_pdf)

    def cdf(self, x):
        """P(X <= x) via standard normal CDF."""
        z = (x - self._loc) / self._scale
        return _special.ndtr(z)

    def sf(self, x):
        """P(X > x) — tail-safe via erfc, NEVER 1 - cdf."""
        z = (x - self._loc) / self._scale
        return _special.ndtr_sf(z)

    def ppf(self, q):
        """Inverse CDF: returns x such that P(X <= x) = q."""
        self._validate_q(q)
        z = _special.ndtri(q)
        return self._loc + z * self._scale

    def mean(self):
        return self._loc

    def var(self):
        return self._scale * self._scale

    def rvs(self, size=1):
        """Random variates via inverse transform."""
        import random
        if size == 1:
            return self.ppf(random.random())
        return [self.ppf(random.random()) for _ in range(size)]