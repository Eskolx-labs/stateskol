"""
Base class for continuous distributions.

Key differences from discrete:
  - pdf(x) replaces pmf(k): density, not mass
  - f(x) CAN exceed 1.0 (it's density, not probability)
  - P(X = x) = 0 for any exact point
  - sf(x) must use its own formula, NEVER 1 - cdf(x)
"""

from .base import Distribution


class ContinuousDistribution(Distribution):
    """Abstract base for continuous probability distributions.

    Subclasses must implement:
        pdf(x)   — probability density function
        cdf(x)   — cumulative distribution function
        sf(x)    — survival function (NEVER compute as 1 - cdf)
        ppf(q)   — percent point function (inverse CDF)
        mean()   — expected value
        var()    — variance
    """

    def pdf(self, x):
        """Probability density at x.

        NOTE: Return value CAN exceed 1.0.
        This is density (probability per unit width), not probability.
        """
        raise NotImplementedError

    def std(self):
        """Standard deviation: sqrt(variance)."""
        import math
        return math.sqrt(self.var())