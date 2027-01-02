"""The Bernoulli distribution, ``Bernoulli(p)``.

A Bernoulli trial is one binary experiment: success with probability ``p``
and failure with probability ``1 - p``. It is the atom from which the
Binomial distribution is built.

Mathematics
-----------
Support:
    ``{0, 1}``.
PMF:
    ``P(X = 1) = p`` and ``P(X = 0) = 1 - p``.
CDF:
    ``F(0) = 1 - p`` and ``F(1) = 1``.
Mean:
    ``E[X] = p``.
Variance:
    ``Var(X) = p(1 - p)``.

Parameters
----------
p:
    A real number in ``[0, 1]``. ``bool``, ``NaN``, and values outside the
    interval raise :class:`~stateskol.errors.ParameterError`.

Examples
--------
>>> from stateskol.distributions import Bernoulli
>>> coin = Bernoulli(0.5)
>>> coin.pmf(0), coin.pmf(1)
(0.5, 0.5)
>>> coin.mean(), coin.var()
(0.5, 0.25)

A degenerate trial has no uncertainty:

>>> certain = Bernoulli(1.0)
>>> certain.pmf(1), certain.mean(), certain.var()
(1.0, 1.0, 0.0)
"""

from __future__ import annotations

import random
from typing import Any

from .base import _validate_probability
from .discrete import DiscreteDistribution

__all__ = ["Bernoulli"]


class Bernoulli(DiscreteDistribution):
    """A single binary trial with success probability ``p``.

    Parameters
    ----------
    p:
        Success probability in ``[0, 1]``.

    Raises
    ------
    ParameterError
        If ``p`` is a boolean, is not a real number, is ``NaN``, or lies
        outside ``[0, 1]``.

    Notes
    -----
    Support ``{0, 1}``; ``P(X = 1) = p`` and ``P(X = 0) = 1 - p``;
    ``E[X] = p`` and ``Var(X) = p (1 - p)``. ``sf`` is computed directly as
    the upper-tail mass, and ``ppf`` returns the smallest support point whose
    ``cdf`` is at least ``q``.

    Examples
    --------
    >>> from stateskol.distributions import Bernoulli
    >>> dist = Bernoulli(0.3)
    >>> dist.support
    (0, 1)
    >>> dist.pmf(1)
    0.3
    >>> dist.cdf(0)
    0.7
    >>> dist.sf(0)
    0.3
    >>> dist.ppf(0.5)
    0
    >>> dist.mean(), dist.var()
    (0.3, 0.21)
    """

    def __init__(self, p: float) -> None:
        self._p = _validate_probability(p)

    @property
    def p(self) -> float:
        """Return the success probability.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.25).p
        0.25
        """
        return self._p

    @property
    def support(self) -> tuple[int, int]:
        """Return ``(0, 1)``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5).support
        (0, 1)
        """
        return (0, 1)

    def pmf(self, k: float) -> float:
        """Return ``P(X = k)``.

        Parameters
        ----------
        k:
            A real number. Only ``0`` and ``1`` carry mass; every other value,
            including a non-integer, returns ``0.0``.

        Returns
        -------
        float
            ``1 - p`` at ``0``, ``p`` at ``1``, and ``0.0`` elsewhere.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> dist = Bernoulli(0.3)
        >>> dist.pmf(0), dist.pmf(1), dist.pmf(2), dist.pmf(0.5)
        (0.7, 0.3, 0.0, 0.0)
        """
        value = self._as_k(k)
        if value == 0.0:
            return 1.0 - self._p
        if value == 1.0:
            return self._p
        return 0.0

    def mean(self) -> float:
        """Return ``E[X] = p``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).mean()
        0.3
        """
        return self._p

    def var(self) -> float:
        """Return ``Var(X) = p(1 - p)``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).var()
        0.21
        """
        return self._p * (1.0 - self._p)

    def rvs(self, size: int | None = None, seed: int | None = None) -> Any:
        """Draw Bernoulli trials.

        Parameters
        ----------
        size:
            ``None`` returns one ``int``; an integer ``>= 1`` returns a list.
        seed:
            Seed for a private ``random.Random`` instance. Equal seeds give
            equal sequences and the global random state is untouched.

        Returns
        -------
        int | list[int]
            ``0`` or ``1``, or a list of them.

        Raises
        ------
        ValueError
            If ``size`` is not ``None`` and is not an integer ``>= 1``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5).rvs(size=5, seed=7)
        [1, 1, 0, 1, 0]
        >>> Bernoulli(0.5).rvs(size=3, seed=7)
        [1, 1, 0]
        """
        count = self._validate_size(size)
        rng = random.Random(seed)
        if count is None:
            return 1 if rng.random() < self._p else 0
        return [1 if rng.random() < self._p else 0 for _ in range(count)]

    def __repr__(self) -> str:
        return "Bernoulli(p=%r)" % (self._p,)
