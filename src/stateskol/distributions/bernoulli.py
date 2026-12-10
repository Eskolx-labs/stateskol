"""Bernoulli distribution: one independent yes/no trial."""

from .discrete import DiscreteDistribution


class Bernoulli(DiscreteDistribution):
    """Bernoulli(p): a single trial with success probability p.

    Parameters:
        p: probability of success, a real number in [0, 1].

    Support: {0, 1}.

    Formulas:
        pmf: P(X=1) = p and P(X=0) = 1 - p
        cdf: F(k) = 0 for k < 0, 1 - p for 0 <= k < 1, 1 for k >= 1
        mean: p
        var: p * (1 - p)

    Method: closed forms; ppf uses the shared binary search over {0, 1}.
    sf is stored directly (P(X>0) = p), never computed as 1 - cdf.

    Errors:
        ParameterError: p is not a real number in [0, 1].
        DomainError: ppf(q) with q outside [0, 1].

    Example:
        >>> d = Bernoulli(0.5)
        >>> d.pmf(1), d.cdf(0), d.ppf(0.4)
        (0.5, 0.5, 0)
        >>> d.mean(), d.var()
        (0.5, 0.25)
    """

    def __init__(self, p):
        self.p = self._check_probability(p)

    def _support_bounds(self):
        return (0, 1)

    def _pmf(self, k):
        return self.p if k == 1 else 1.0 - self.p

    def _cdf(self, k):
        # only reached for 0 <= k < 1, so k == 0
        return 1.0 - self.p

    def _sf(self, k):
        # only reached for 0 <= k < 1, so k == 0
        return self.p

    def mean(self):
        return self.p

    def var(self):
        return self.p * (1.0 - self.p)

    def __repr__(self):
        return f"Bernoulli(p={self.p})"