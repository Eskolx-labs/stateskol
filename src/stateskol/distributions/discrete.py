"""Discrete distributions: integer support, ``pmf``, and quantile inversion.

A discrete distribution is a :class:`~stateskol.distributions.base.Distribution`
whose support is a finite set of consecutive integers ``{lo, ..., hi}``.
This class adds ``pmf`` and implements the three query functions that depend
on the mass function:

``cdf(k)``
    ``sum(pmf(j) for j in range(lo, floor(k) + 1))``.
``sf(k)``
    ``sum(pmf(j) for j in range(floor(k) + 1, hi + 1))``. The tail is summed
    directly instead of using ``1 - cdf(k)``, which loses precision when the
    tail is tiny.
``ppf(q)``
    Binary search for the smallest integer ``k`` with ``cdf(k) >= q``.

Out-of-support queries follow one rule everywhere:

* ``pmf(k)`` returns ``0.0`` for any ``k`` outside the support, including a
  non-integer ``k``.
* ``cdf(k)`` and ``sf(k)`` floor a non-integer ``k``, because
  ``P(X <= 2.7)`` is ``P(X <= 2)`` for integer-valued ``X``.
* ``ppf(q)`` raises :class:`~stateskol.errors.DomainError` when ``q`` is
  outside ``[0, 1]``.

Examples
--------
>>> from stateskol.distributions import Bernoulli
>>> dist = Bernoulli(0.3)
>>> dist.pmf(1)
0.3
>>> dist.cdf(0.9)
0.7
>>> dist.sf(0)
0.3
>>> dist.ppf(0.5)
0
"""

from __future__ import annotations

import math
import numbers
import random
from abc import abstractmethod
from typing import Any

from .base import Distribution
from ..errors import DomainError, SupportError

__all__ = ["DiscreteDistribution"]


def _clamp_probability(value: float) -> float:
    """Clamp a computed probability to ``[0.0, 1.0]``.

    Rounding can produce ``1.0000000000000002`` or ``-2.2e-16`` at the ends
    of a tail. The public contract says a probability is always in ``[0, 1]``,
    so the value is clipped at the boundary rather than returned raw.

    Examples
    --------
    >>> from stateskol.distributions.discrete import _clamp_probability
    >>> _clamp_probability(1.0000000000000002)
    1.0
    """
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


class DiscreteDistribution(Distribution):
    """Abstract base class for finite discrete distributions.

    Subclasses must provide three things:

    ``support``
        A property returning ``(lo, hi)`` with integer bounds and ``lo <= hi``.
    ``pmf(k)``
        The probability mass at the integer ``k``.
    ``mean()``, ``var()``, ``rvs(...)``
        The moments and the sampler. ``rvs`` has a correct generic inverse
        transform in this class, but a family may override it with a direct
        sampler.

    Notes
    -----
    The support is closed and finite in Week 5. Week 6's Poisson and Geometric
    families have an infinite upper tail; they will override ``cdf``, ``sf``,
    and ``ppf`` with tail-specific algorithms rather than inheriting the
    finite-range loops here.

    Examples
    --------
    >>> from stateskol.distributions import DiscreteDistribution
    >>> try:
    ...     DiscreteDistribution()
    ... except TypeError as exc:
    ...     print(type(exc).__name__)
    TypeError
    """

    @property
    @abstractmethod
    def support(self) -> tuple[int, int]:
        """Return ``(lo, hi)``, the inclusive integer support bounds.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5).support
        (0, 1)
        """

    @abstractmethod
    def pmf(self, k: float) -> float:
        """Return ``P(X = k)``, or ``0.0`` when ``k`` is outside the support.

        Parameters
        ----------
        k:
            A real evaluation point. Non-integers are outside the support
            and return ``0.0``.

        Returns
        -------
        float
            A probability in ``[0, 1]``.

        Raises
        ------
        TypeError
            If ``k`` is not a real number or is a boolean.
        DomainError
            If ``k`` is ``NaN``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).pmf(1)
        0.3
        >>> Bernoulli(0.3).pmf(0.5)
        0.0
        """

    def _as_k(self, k: float) -> float:
        """Validate an evaluation point and return it as a float.

        ``bool`` is rejected. ``NaN`` raises :class:`DomainError`. Infinite
        values are allowed and are handled by ``cdf`` and ``sf`` as the ends
        of the real line.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5)._as_k(2)
        2.0
        """
        if isinstance(k, bool) or not isinstance(k, numbers.Real):
            raise TypeError(
                "k must be a real number, got %r (%s)"
                % (k, type(k).__name__)
            )
        value = float(k)
        if math.isnan(value):
            raise DomainError("k must not be NaN")
        return value

    def _floor(self, k: float) -> float:
        """Return ``floor(k)``, preserving ``-inf`` and ``+inf``."""
        value = self._as_k(k)
        if math.isinf(value):
            return value
        return math.floor(value)

    def cdf(self, k: float) -> float:
        """Return the cumulative probability ``P(X <= k)``.

        Parameters
        ----------
        k:
            A real number. Non-integers are floored, so ``cdf(2.7)`` is
            ``cdf(2)``. ``-inf`` returns ``0.0`` and ``+inf`` returns ``1.0``.

        Returns
        -------
        float
            A value in ``[0, 1]``.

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
        >>> Bernoulli(0.3).cdf(2.7)
        1.0
        """
        kk = self._floor(k)
        lo, hi = self.support
        if kk < lo:
            return 0.0
        if kk >= hi:
            return 1.0
        total = math.fsum(self.pmf(j) for j in range(lo, int(kk) + 1))
        return _clamp_probability(total)

    def sf(self, k: float) -> float:
        """Return the survival probability ``P(X > k)``.

        The upper tail is summed directly. Computing ``1.0 - cdf(k)`` would
        cancel to ``0.0`` when the tail is far smaller than machine epsilon.

        Parameters
        ----------
        k:
            A real number. Non-integers are floored. ``-inf`` returns ``1.0``
            and ``+inf`` returns ``0.0``.

        Returns
        -------
        float
            A value in ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).sf(0)
        0.3
        >>> Bernoulli(0.3).sf(1)
        0.0
        """
        kk = self._floor(k)
        lo, hi = self.support
        if kk < lo:
            return 1.0
        if kk >= hi:
            return 0.0
        total = math.fsum(self.pmf(j) for j in range(int(kk) + 1, hi + 1))
        return _clamp_probability(total)

    def ppf(self, q: float) -> int:
        """Return the smallest support point ``k`` with ``cdf(k) >= q``.

        Parameters
        ----------
        q:
            A probability in ``[0, 1]``.

        Returns
        -------
        int
            A point in the closed support. ``q = 0`` returns the lower bound.

        Raises
        ------
        DomainError
            If ``q`` is not a real number or lies outside ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.3).ppf(0.0)
        0
        >>> Bernoulli(0.3).ppf(0.7)
        0
        >>> Bernoulli(0.3).ppf(0.7000000000000001)
        1
        """
        quantile = self._validate_quantile(q)
        lo, hi = self.support
        if quantile <= 0.0:
            return lo
        if quantile >= 1.0:
            # The endpoint is normally the upper bound, but a floating-point
            # CDF can round to 1.0 before the last support point even though
            # the true tail is still positive. A distribution degenerate at
            # the lower bound (cdf(lo) == 1.0) has quantile 0 at that bound.
            if lo == hi or self.cdf(lo) >= 1.0:
                return lo
            return hi
        # Invariant: cdf(lo - 1) < q <= cdf(hi).
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cdf(mid) >= quantile:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def validate_support(self, k: float) -> int:
        """Return ``k`` as an integer, or raise :class:`SupportError`.

        This is the explicit strict check for callers that need to reject an
        out-of-support point. The public ``pmf`` method does not call it: by
        contract, ``pmf`` returns ``0.0`` outside the support.

        Parameters
        ----------
        k:
            A real number that must be an integer inside the support.

        Returns
        -------
        int
            The validated support point.

        Raises
        ------
        SupportError
            If ``k`` is non-finite, non-integer, or outside ``[lo, hi]``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5).validate_support(1)
        1
        >>> Bernoulli(0.5).validate_support(2)
        Traceback (most recent call last):
            ...
        stateskol.errors.SupportError: 2 is outside the support [0, 1]
        """
        lo, hi = self.support
        try:
            value = self._as_k(k)
        except DomainError:
            raise SupportError(
                "%r is outside the support [%s, %s]" % (k, lo, hi)
            ) from None
        if (
            not math.isfinite(value)
            or value != math.floor(value)
            or not lo <= value <= hi
        ):
            raise SupportError(
                "%r is outside the support [%s, %s]" % (k, lo, hi)
            )
        return int(value)

    def rvs(self, size: int | None = None, seed: int | None = None) -> Any:
        """Draw pseudo-random values by inverse transform.

        The generic implementation calls ``ppf`` on a uniform draw. Families
        with a cheaper direct sampler override it; Bernoulli and Binomial do.

        Parameters
        ----------
        size:
            ``None`` returns one integer. An integer ``>= 1`` returns a list
            of that many integers.
        seed:
            Seed for a private ``random.Random`` instance. The same seed and
            the same distribution produce the same sequence; the global
            random state is never touched.

        Returns
        -------
        int | list[int]
            One draw or a list of draws.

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
        count = self._validate_size(size)
        rng = random.Random(seed)
        if count is None:
            return self.ppf(rng.random())
        return [self.ppf(rng.random()) for _ in range(count)]

    def _log_pmf(self, k: int) -> float:
        """Return ``log(pmf(k))``, or ``-inf`` when the mass is zero.

        Subclasses that need numerical stability override this with a
        log-space formula. The default is a safe logarithm of ``pmf``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5)._log_pmf(0)
        -0.6931471805599453
        """
        mass = self.pmf(k)
        if mass <= 0.0:
            return -math.inf
        return math.log(mass)

    def _log_tail_sum(self, lo: int, hi: int) -> float:
        """Return the log of ``sum(pmf(j) for j in range(lo, hi + 1))``.

        The sum is evaluated with the log-sum-exp trick: shift every log mass
        by the largest one, sum the exponentials, then add the shift back.
        This avoids underflow when every individual mass is below the smallest
        representable float.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> round(Bernoulli(0.5)._log_tail_sum(0, 1), 12)
        0.0
        """
        if lo > hi:
            return -math.inf
        logs = [
            self._log_pmf(j)
            for j in range(lo, hi + 1)
        ]
        finite = [value for value in logs if value != -math.inf]
        if not finite:
            return -math.inf
        peak = max(finite)
        return peak + math.log(math.fsum(math.exp(value - peak) for value in finite))

    def _tail_probability(self, lo: int, hi: int) -> float:
        """Return a tail sum as a probability in ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Bernoulli
        >>> Bernoulli(0.5)._tail_probability(0, 0)
        0.5
        """
        log_mass = self._log_tail_sum(lo, hi)
        if log_mass == -math.inf:
            return 0.0
        return _clamp_probability(math.exp(log_mass))
