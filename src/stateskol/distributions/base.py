"""
Abstract base class for all probability distributions.
"""


class Distribution:
    """Abstract base for all distributions (discrete and continuous)."""

    def cdf(self, x):
        """Cumulative distribution function."""
        raise NotImplementedError

    def sf(self, x):
        """Survival function: P(X > x). Must NOT be computed as 1 - cdf."""
        raise NotImplementedError

    def ppf(self, q):
        """Percent point function (inverse CDF)."""
        raise NotImplementedError

    def mean(self):
        raise NotImplementedError

    def var(self):
        raise NotImplementedError

    def std(self):
        import math
        return math.sqrt(self.var())

    def _validate_q(self, q):
        """Validate that q is in [0, 1]."""
        if q < 0.0 or q > 1.0:
            from ..errors import DomainError
            raise DomainError(f"q must be in [0, 1], got {q}")