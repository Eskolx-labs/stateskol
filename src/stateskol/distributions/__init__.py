"""Probability distributions for Stateskol (Act II: Uncertainty).

Week 5 exports the frozen interface and its first two discrete families:

``Distribution``
    Abstract base class for every probability distribution.
``DiscreteDistribution``
    Abstract base class for finite integer-supported distributions.
``Bernoulli(p)``
    One binary trial.
``Binomial(n, p)``
    Number of successes in ``n`` independent Bernoulli trials.

Examples
--------
>>> from stateskol.distributions import Bernoulli, Binomial
>>> Bernoulli(0.3).mean()
0.3
>>> dist = Binomial(5, 0.4)
>>> round(dist.pmf(2), 6)
0.3456
>>> round(dist.sf(2), 6)
0.31744
"""

from __future__ import annotations

from .base import Distribution
from .bernoulli import Bernoulli
from .binomial import Binomial
from .discrete import DiscreteDistribution

__all__ = [
    "Distribution",
    "DiscreteDistribution",
    "Bernoulli",
    "Binomial",
]
