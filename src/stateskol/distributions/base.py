"""The abstract distribution interface.

This module is Kolmogorov's three axioms written as a Python contract.

1. **Non-negativity.** Every probability is non-negative. ``pmf`` returns a
   value in ``[0, 1]``; ``cdf`` and ``sf`` return values in ``[0, 1]``.
2. **Unit measure.** The total mass is one. For a discrete distribution,
   ``sum(pmf(k) for k in support) == 1.0`` and ``cdf(hi) == 1.0``.
3. **Countable additivity.** The probability of a union of disjoint events is
   the sum of their probabilities. ``cdf`` is a sum over points and ``sf`` is
   a sum over the complementary tail.

The base class does not know whether the support is discrete or continuous.
It fixes the names, the argument validation, and the derived method ``std``.
:class:`~stateskol.distributions.discrete.DiscreteDistribution` adds ``pmf``
and the discrete implementations of the cumulative, survival, and quantile
functions.

Design rule: every distribution in the package speaks this one vocabulary.
A method is never called ``prob`` here and ``pmf`` there, and an out-of-support
query never returns a sentinel such as ``-1``.

Examples
--------
The base class cannot be instantiated directly::

    >>> from stateskol.distributions import Distribution
    >>> try:
    ...     Distribution()
    ... except TypeError as exc:
    ...     print(type(exc).__name__)
    TypeError

A concrete subclass supplies the mathematics and inherits ``std``::

    >>> from stateskol.distributions import Bernoulli
    >>> dist = Bernoulli(0.3)
    >>> isinstance(dist, Distribution)
    True
    >>> round(dist.std(), 12)
    0.458257569496
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from typing import Any

from ..errors import DomainError, ParameterError

__all__ = ["Distribution"]


class Distribution(ABC):
    """Abstract probability distribution.

    Parameters
    ----------
    None
        The base class has no parameters. Each concrete family validates its
        own parameters in ``__init__`` and raises
        :class:`~stateskol.errors.ParameterError` when they are invalid.

    Attributes
    ----------
    support:
        A read-only property returning ``(lo, hi)``. For discrete families both
        ends are integers. Continuous families will use ``-math.inf`` and
        ``math.inf`` in Week 6.

    Methods
    -------
    cdf(k)
        Cumulative distribution ``P(X <= k)``.
    sf(k)
        Survival function ``P(X > k)``, computed in the tail rather than as
        ``1 - cdf(k)``.
    ppf(q)
        Quantile: the smallest support point whose ``cdf`` is at least ``q``.
    mean(), var(), std()
        First moment, second central moment, and square root of the variance.
    rvs(size=None, seed=None)
        Reproducible pseudo-random draws.

    Notes
    -----
    ``std`` is the only concrete method in this class. It is derived from
    ``var`` and therefore cannot disagree with it.

    Examples
    --------
    >>> from stateskol.distributions import Bernoulli
    >>> dist = Bernoulli(0.5)
    >>> dist.mean(), dist.var(), dist.std()
    (0.5, 0.25, 0.5)
    """

    @property
    @abstractmethod
    def support(self) -> tuple[float, float]:
        """Return the closed support interval ``(lo, hi)``.

        Returns
        -------
        tuple[float, float]
            The inclusive lower and upper bounds of the support. Discrete
            families use integers; continuous families may use infinities.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).support
        (0, 1)
        """

    @abstractmethod
    def cdf(self, k: float) -> float:
        """Return the cumulative probability ``P(X <= k)``.

        Parameters
        ----------
        k:
            A real evaluation point. Non-integers are floored by discrete
            families.

        Returns
        -------
        float
            A probability in ``[0, 1]``, non-decreasing in ``k``.

        Raises
        ------
        TypeError
            If ``k`` is not a real number or is a boolean.
        DomainError
            If ``k`` is ``NaN``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).cdf(0)
        0.7
        """

    @abstractmethod
    def sf(self, k: float) -> float:
        """Return the survival probability ``P(X > k)``.

        The tail is evaluated directly rather than as ``1 - cdf(k)`` so small
        upper-tail probabilities do not cancel to zero.

        Parameters
        ----------
        k:
            A real evaluation point. Non-integers are floored by discrete
            families.

        Returns
        -------
        float
            A probability in ``[0, 1]``, non-increasing in ``k``.

        Raises
        ------
        TypeError
            If ``k`` is not a real number or is a boolean.
        DomainError
            If ``k`` is ``NaN``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).sf(0)
        0.3
        """

    @abstractmethod
    def ppf(self, q: float) -> float:
        """Return the smallest support point whose ``cdf`` is at least ``q``.

        Parameters
        ----------
        q:
            A quantile in the closed interval ``[0, 1]``.

        Returns
        -------
        int or float
            A support point. For discrete families this is an ``int``;
            ``q = 0`` returns the lower bound and ``q = 1`` the upper bound
            (or the lower bound for a distribution degenerate there).

        Raises
        ------
        DomainError
            If ``q`` is not a real number or lies outside ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).ppf(0.5)
        0
        """

    @abstractmethod
    def mean(self) -> float:
        """Return the expected value ``E[X]``.

        Returns
        -------
        float
            The first moment of the distribution.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).mean()
        0.3
        """

    @abstractmethod
    def var(self) -> float:
        """Return the variance ``Var(X) = E[(X - E[X])**2]``.

        Returns
        -------
        float
            The second central moment, non-negative.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).var()
        0.21
        """

    @abstractmethod
    def rvs(self, size: int | None = None, seed: int | None = None) -> Any:
        """Return one draw (``size is None``) or a list of ``size`` draws.

        Parameters
        ----------
        size:
            ``None`` for one draw, or an integer ``>= 1`` for a list.
        seed:
            Seed for a private pseudo-random generator. Equal seeds produce
            equal sequences and the global random state is untouched.

        Returns
        -------
        int, float, or list
            One draw or a list of draws from the distribution.

        Raises
        ------
        ValueError
            If ``size`` is not ``None`` and is not an integer ``>= 1``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5).rvs(size=5, seed=7)
        [1, 1, 0, 1, 0]
        """

    def std(self) -> float:
        """Return the standard deviation, ``sqrt(var())``.

        Returns
        -------
        float
            The non-negative square root of :meth:`var`.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).std()
        0.458257569495584
        """
        return math.sqrt(self.var())

    @staticmethod
    def _validate_quantile(q: float) -> float:
        """Validate a quantile argument and return it as a float.

        Raises
        ------
        DomainError
            If ``q`` is not a real number, is ``NaN``, or is outside
            ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Distribution
        >>> Distribution._validate_quantile(0.5)
        0.5
        """
        if isinstance(q, bool) or not isinstance(q, numbers.Real):
            raise DomainError(
                "q must be a real number in [0, 1], got %r (%s)"
                % (q, type(q).__name__)
            )
        value = float(q)
        if math.isnan(value) or not 0.0 <= value <= 1.0:
            raise DomainError(
                "q must lie in [0, 1], got %r" % (q,)
            )
        return value

    @staticmethod
    def _validate_size(size: int | None) -> int | None:
        """Validate the ``size`` argument of :meth:`rvs`.

        ``None`` means one draw. Otherwise ``size`` must be an integer of at
        least one.

        Raises
        ------
        ValueError
            If ``size`` is not ``None`` and is not an integer ``>= 1``.

        Examples
        --------
        >>> from stateskol.distributions import Distribution
        >>> Distribution._validate_size(None) is None
        True
        >>> Distribution._validate_size(3)
        3
        """
        if size is None:
            return None
        if isinstance(size, bool) or not isinstance(size, numbers.Integral):
            raise ValueError(
                "size must be None or an integer >= 1, got %r (%s)"
                % (size, type(size).__name__)
            )
        count = int(size)
        if count < 1:
            raise ValueError("size must be >= 1, got %r" % (size,))
        return count

    def __repr__(self) -> str:  # pragma: no cover - overridden by families
        return "%s()" % (type(self).__name__,)


def _validate_probability(p: float, name: str = "p") -> float:
    """Validate a probability parameter and return it as a float.

    ``bool`` is rejected even though it is an ``int`` subclass. ``NaN`` and
    infinities are rejected. The accepted domain is ``[0, 1]``.

    Raises
    ------
    ParameterError
        For a non-real value, a boolean, ``NaN``, or a value outside
        ``[0, 1]``.

    Examples
    --------
    >>> from stateskol.distributions.base import _validate_probability
    >>> _validate_probability(0.4)
    0.4
    """
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        raise ParameterError(
            "%s must be a real number in [0, 1], got %r (%s)"
            % (name, p, type(p).__name__)
        )
    value = float(p)
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise ParameterError(
            "%s must lie in [0, 1], got %r" % (name, p)
        )
    return value


def _validate_count(n: int, name: str = "n") -> int:
    """Validate a non-negative integer parameter and return it as an ``int``.

    ``bool`` is rejected even though it is an ``int`` subclass. Floats such as
    ``2.0`` are rejected because the contract says the parameter is an
    integer, not merely integer-valued.

    Raises
    ------
    ParameterError
        For a non-integral type or a negative value.

    Examples
    --------
    >>> from stateskol.distributions.base import _validate_count
    >>> _validate_count(5)
    5
    """
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise ParameterError(
            "%s must be a non-negative integer, got %r (%s)"
            % (name, n, type(n).__name__)
        )
    value = int(n)
    if value < 0:
        raise ParameterError("%s must be >= 0, got %r" % (name, n))
    return value
