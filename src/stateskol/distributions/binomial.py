"""The Binomial distribution, ``Binomial(n, p)``.

A Binomial random variable counts successes in ``n`` independent Bernoulli
trials that each succeed with probability ``p``.

Mathematics
-----------
Support:
    ``{0, 1, ..., n}``.
PMF:
    ``P(X = k) = C(n, k) * p**k * (1 - p)**(n - k)``.
CDF:
    ``F(k) = sum_{j=0}^{k} P(X = j)``.
Survival:
    ``S(k) = P(X > k) = sum_{j=k+1}^{n} P(X = j)``.
Mean:
    ``E[X] = n p``.
Variance:
    ``Var(X) = n p (1 - p)``.

Numerics
--------
The factorial form ``n! / (k! (n - k)!)`` overflows a 64-bit float around
``n = 171`` and underflows its power factors long before that. Every PMF here
is evaluated in log space::

    ln P(X = k) = ln C(n, k) + k ln(p) + (n - k) ln(1 - p)

and only the final sum is exponentiated. No quantity is ever formed as a raw
factorial or a raw power.

The log binomial coefficient has two paths:

* For ``n <= 20_000`` the row ``ln C(n, k)`` is built by the recurrence
  ``ln C(n, k + 1) = ln C(n, k) + ln(n - k) - ln(k + 1)`` using cached
  double-double integer logarithms from :class:`decimal.Decimal` and
  double-double addition. The pair ``(hi, lo)`` carries roughly 30 decimal
  digits, so the row has no rounding drift even at ``n = 20_000``.
* For larger ``n`` the log-gamma identity is used directly::

      ln C(n, k) = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

  so arbitrarily large ``n`` never overflows. Subtracting large
  :func:`math.lgamma` values loses precision to cancellation (about ``1e-12``
  at ``n = 1000``), which is exactly why the accurate recurrence covers that
  range.

The powers are also evaluated in double-double: ``ln(p)`` and ``ln(1 - p)``
are computed from the exact decimal images of the input floats (with ``1 - p``
taken as an exact decimal difference, not rounded to a float first), and
multiplied by ``k`` and ``n - k`` with compensated products. Combining all
terms with :func:`math.fsum` before exponentiating yields SciPy-level
accuracy and a PMF sum within ``1e-14`` of one.

``cdf`` and ``sf`` are separate tail sums of the individual masses, so
``sf(k)`` keeps precision when the upper tail is tiny and ``1 - cdf(k)`` would
cancel to zero. If every individual mass in a far tail underflows, the tail
falls back to a log-sum-exp sum of :meth:`_log_pmf`.

Algorithmic methods
-------------------
* PMF: double-double log coefficients and log powers, exponentiated once.
* CDF and SF: direct tail summation (log-sum-exp fallback under underflow).
* PPF: binary search over the integer support with the CDF as predicate.
* Sampling: sum of ``n`` independent Bernoulli draws from a private seeded
  ``random.Random`` instance.

Parameters
----------
n:
    A non-negative integer. Booleans, floats, strings, and negative values
    raise :class:`~stateskol.errors.ParameterError`.
p:
    A real probability in ``[0, 1]``. Booleans, ``NaN``, and values outside
    the interval raise :class:`~stateskol.errors.ParameterError`.

Examples
--------
A hand-worked case, ``n = 5`` and ``p = 0.4``:

>>> from stateskol.distributions import Binomial
>>> dist = Binomial(5, 0.4)
>>> [round(dist.pmf(k), 5) for k in range(6)]
[0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024]
>>> round(dist.cdf(2), 5)
0.68256
>>> round(dist.sf(2), 5)
0.31744
>>> dist.ppf(0.5)
2
>>> dist.mean(), dist.var()
(2.0, 1.2)

Large ``n`` stays finite:

>>> big = Binomial(200, 0.5)
>>> round(big.pmf(100), 12)
0.056348479009
>>> big.sf(180) > 0.0
True
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Any

from .base import _validate_count, _validate_probability
from .discrete import DiscreteDistribution, _clamp_probability

__all__ = ["Binomial"]

# Rows up to this size are built from double-double logarithms of integers.
# The Decimal work is cached per integer, so rebuilding a row of this size
# costs about 0.02 s; the one-time integer log table for 20_000 entries takes
# roughly 1.5 s. Larger n falls back to the log-gamma identity.
_EXACT_ROW_LIMIT = 20_000
_DD_PRECISION = 50
_SPLITTER = 134217729.0  # 2**27 + 1, Dekker's splitting constant


def _two_prod(a: float, b: float) -> tuple[float, float]:
    """Return the rounded product ``a * b`` and its exact rounding error.

    This is Dekker's error-free product: ``hi + lo == a * b`` in exact
    arithmetic, with ``lo`` capturing the part lost when rounding to one
    float.

    Examples
    --------
    >>> from stateskol.distributions.binomial import _two_prod
    >>> hi, lo = _two_prod(1.0 + 2.0**-52, 1.0 + 2.0**-52)
    >>> abs((hi + lo) - (1.0 + 2.0**-52) ** 2) < 1e-30
    True
    """
    product = a * b
    ca = _SPLITTER * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = _SPLITTER * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    error = ((a_hi * b_hi - product) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return product, error


def _dd_add(
    a_hi: float, a_lo: float, b_hi: float, b_lo: float
) -> tuple[float, float]:
    """Add two double-double numbers and return the renormalized pair.

    Examples
    --------
    >>> from stateskol.distributions.binomial import _dd_add
    >>> hi, lo = _dd_add(1.0, 2.0**-60, 2.0**-60, 0.0)
    >>> hi
    1.0
    >>> abs(lo - 2.0**-59) < 1e-30
    True
    """
    total = a_hi + b_hi
    virtual = total - a_hi
    error = (a_hi - (total - virtual)) + (b_hi - virtual)
    tail = error + a_lo + b_lo
    hi = total + tail
    lo = tail - (hi - total)
    return hi, lo


def _dd_log_decimal(value: Decimal) -> tuple[float, float]:
    """Return ``(hi, lo)`` with ``hi + lo == ln(value)`` to ~30 digits.

    ``value`` must be positive.

    Examples
    --------
    >>> from decimal import Decimal
    >>> from stateskol.distributions.binomial import _dd_log_decimal
    >>> hi, lo = _dd_log_decimal(Decimal(2))
    >>> round(hi, 12)
    0.69314718056
    """
    with localcontext() as ctx:
        ctx.prec = _DD_PRECISION
        log_value = value.ln()
        hi = float(log_value)
        lo = float(log_value - Decimal(hi))
    return hi, lo


@lru_cache(maxsize=None)
def _dd_log_integer(value: int) -> tuple[float, float]:
    """Cache the double-double natural logarithm of a small positive integer.

    Examples
    --------
    >>> from stateskol.distributions.binomial import _dd_log_integer
    >>> round(_dd_log_integer(10)[0], 12)
    2.302585092994
    """
    return _dd_log_decimal(Decimal(value))


def _exp_dd(hi: float, lo: float) -> float:
    """Exponentiate a double-double logarithm and clamp to ``[0, 1]``.

    Examples
    --------
    >>> from stateskol.distributions.binomial import _exp_dd
    >>> _exp_dd(0.0, 0.0)
    1.0
    >>> _exp_dd(-1000.0, 0.0)
    0.0
    """
    if hi == -math.inf:
        return 0.0
    base = math.exp(hi)
    if base == 0.0:
        return 0.0
    return _clamp_probability(base * (1.0 + lo))


class Binomial(DiscreteDistribution):
    """Number of successes in ``n`` independent Bernoulli(``p``) trials.

    Parameters
    ----------
    n:
        Number of trials, a non-negative integer.
    p:
        Success probability of each trial, a real number in ``[0, 1]``.

    Raises
    ------
    ParameterError
        If ``n`` is not an integer ``>= 0`` or ``p`` is not a real number in
        ``[0, 1]``.

    Notes
    -----
    Support ``{0, 1, ..., n}``. For ``0 <= k <= n``::

        P(X = k) = C(n, k) p**k (1 - p)**(n - k)
        F(k) = sum_{j=0}^{k} P(X = j)
        S(k) = P(X > k) = sum_{j=k+1}^{n} P(X = j)
        E[X] = n p
        Var(X) = n p (1 - p)

    PMFs are evaluated in log space with double-double log coefficients and
    log powers (``math.lgamma`` fallback above ``n = 20_000``), never with
    raw factorials. ``sf`` sums the upper tail directly and never uses
    ``1 - cdf``. ``ppf`` uses binary search over the integer support.

    Examples
    --------
    >>> from stateskol.distributions import Binomial
    >>> dist = Binomial(5, 0.4)
    >>> dist.support
    (0, 5)
    >>> round(dist.pmf(0), 5), round(dist.pmf(5), 5)
    (0.07776, 0.01024)
    >>> round(dist.cdf(1), 12)
    0.33696
    >>> dist.ppf(0.0), dist.ppf(0.5), dist.ppf(1.0)
    (0, 2, 5)
    >>> dist.std()
    1.0954451150103321
    """

    def __init__(self, n: int, p: float) -> None:
        self._n = _validate_count(n, "n")
        self._p = _validate_probability(p)
        self._log_comb_hi: list[float] | None = None
        self._log_comb_lo: list[float] | None = None
        self._log_p_hi = self._log_p_lo = 0.0
        self._log_q_hi = self._log_q_lo = 0.0
        if 0.0 < self._p < 1.0:
            with localcontext() as ctx:
                ctx.prec = _DD_PRECISION
                p_decimal = Decimal(self._p)
                q_decimal = Decimal(1) - p_decimal
            self._log_p_hi, self._log_p_lo = _dd_log_decimal(p_decimal)
            self._log_q_hi, self._log_q_lo = _dd_log_decimal(q_decimal)

    @property
    def n(self) -> int:
        """Return the number of trials.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(5, 0.4).n
        5
        """
        return self._n

    @property
    def p(self) -> float:
        """Return the success probability of each trial.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(5, 0.4).p
        0.4
        """
        return self._p

    @property
    def support(self) -> tuple[int, int]:
        """Return ``(0, n)``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(5, 0.4).support
        (0, 5)
        """
        return (0, self._n)

    def _ensure_log_comb_row(self) -> tuple[list[float], list[float]]:
        """Build and cache the double-double ``ln C(n, k)`` row.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> hi, lo = Binomial(3, 0.5)._ensure_log_comb_row()
        >>> [round(value, 12) for value in hi]
        [0.0, 1.098612288668, 1.098612288668, 0.0]
        """
        if self._log_comb_hi is None or self._log_comb_lo is None:
            n = self._n
            hi = [0.0] * (n + 1)
            lo = [0.0] * (n + 1)
            current_hi = 0.0
            current_lo = 0.0
            for k in range(n):
                add_hi, add_lo = _dd_log_integer(n - k)
                sub_hi, sub_lo = _dd_log_integer(k + 1)
                current_hi, current_lo = _dd_add(
                    current_hi, current_lo, add_hi, add_lo
                )
                current_hi, current_lo = _dd_add(
                    current_hi, current_lo, -sub_hi, -sub_lo
                )
                hi[k + 1] = current_hi
                lo[k + 1] = current_lo
            hi[n] = 0.0
            lo[n] = 0.0
            self._log_comb_hi = hi
            self._log_comb_lo = lo
        return self._log_comb_hi, self._log_comb_lo

    def _log_comb_parts(self, k: int) -> tuple[float, float]:
        """Return double-double ``(hi, lo)`` for ``ln C(n, k)``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> hi, lo = Binomial(5, 0.4)._log_comb_parts(2)
        >>> round(hi + lo, 12)
        2.302585092994
        """
        if self._n <= _EXACT_ROW_LIMIT:
            hi, lo = self._ensure_log_comb_row()
            return hi[k], lo[k]
        n = self._n
        value = math.fsum((
            math.lgamma(n + 1),
            -math.lgamma(k + 1),
            -math.lgamma(n - k + 1),
        ))
        return value, 0.0

    def _log_comb(self, k: int) -> float:
        """Return ``ln C(n, k)`` for a valid integer ``0 <= k <= n``.

        Uses the cached double-double row for ``n <= _EXACT_ROW_LIMIT`` and
        the :func:`math.lgamma` identity above that limit.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4)._log_comb(2), 12)
        2.302585092994
        """
        hi, lo = self._log_comb_parts(k)
        return math.fsum((hi, lo))

    def _log_pmf_parts(self, k: int) -> tuple[float, float]:
        """Return double-double ``(hi, lo)`` for ``ln P(X = k)``.

        ``hi`` is ``-inf`` for zero-probability points.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> hi, lo = Binomial(5, 0.4)._log_pmf_parts(2)
        >>> round(hi + lo, 12)
        -1.062473242052
        """
        n = self._n
        p = self._p
        if k < 0 or k > n:
            return -math.inf, 0.0
        if p == 0.0:
            return (0.0, 0.0) if k == 0 else (-math.inf, 0.0)
        if p == 1.0:
            return (0.0, 0.0) if k == n else (-math.inf, 0.0)
        comb_hi, comb_lo = self._log_comb_parts(k)
        p_hi, p_error = _two_prod(k, self._log_p_hi)
        q_hi, q_error = _two_prod(n - k, self._log_q_hi)
        terms = (
            comb_hi,
            comb_lo,
            p_hi,
            p_error,
            k * self._log_p_lo,
            q_hi,
            q_error,
            (n - k) * self._log_q_lo,
        )
        hi = math.fsum(terms)
        lo = math.fsum(terms + (-hi,))
        return hi, lo

    def _log_pmf(self, k: int) -> float:
        """Return ``ln P(X = k)`` for integer ``k``, or ``-inf`` outside.

        ``-inf`` represents zero probability and is the additive identity for
        summation in the tail routines.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4)._log_pmf(2), 12)
        -1.062473242052
        >>> Binomial(5, 0.4)._log_pmf(-1)
        -inf
        """
        hi, lo = self._log_pmf_parts(k)
        if hi == -math.inf:
            return -math.inf
        return math.fsum((hi, lo))

    def _mass_at(self, index: int) -> float:
        """Return ``P(X = index)`` for an in-support integer index.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4)._mass_at(2), 6)
        0.3456
        """
        hi, lo = self._log_pmf_parts(index)
        return _exp_dd(hi, lo)

    def _tail_probability(self, lo: int, hi: int) -> float:
        """Return ``sum(P(X = k) for k in range(lo, hi + 1))``.

        The individual double-double masses are summed with
        :func:`math.fsum`. If the whole tail lies below the smallest normal
        float and every term underflows, it falls back to a log-sum-exp sum
        so even subnormal tail probabilities remain available.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4)._tail_probability(0, 2), 5)
        0.68256
        """
        if lo > hi:
            return 0.0
        total = math.fsum(self._mass_at(k) for k in range(lo, hi + 1))
        if total > 0.0:
            return _clamp_probability(total)
        return super()._tail_probability(lo, hi)

    def pmf(self, k: float) -> float:
        """Return ``P(X = k)`` evaluated in log space.

        Parameters
        ----------
        k:
            A real number. Non-integers, infinities, and integers outside
            ``[0, n]`` return ``0.0``.

        Returns
        -------
        float
            A probability in ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> dist = Binomial(5, 0.4)
        >>> round(dist.pmf(2), 6)
        0.3456
        >>> dist.pmf(2.5), dist.pmf(-1), dist.pmf(99)
        (0.0, 0.0, 0.0)
        """
        value = self._as_k(k)
        if not math.isfinite(value) or value != math.floor(value):
            return 0.0
        index = int(value)
        if index < 0 or index > self._n:
            return 0.0
        return self._mass_at(index)

    def cdf(self, k: float) -> float:
        """Return ``P(X <= k)`` as a log-sum-exp lower tail.

        Parameters
        ----------
        k:
            A real number. Non-integers are floored.

        Returns
        -------
        float
            A probability in ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4).cdf(2), 6)
        0.68256
        """
        value = self._floor(k)
        if value < 0:
            return 0.0
        if value >= self._n:
            return 1.0
        return self._tail_probability(0, int(value))

    def sf(self, k: float) -> float:
        """Return ``P(X > k)`` as a log-sum-exp upper tail.

        The upper tail is summed directly from ``floor(k) + 1`` to ``n``.
        It is never computed as ``1 - cdf(k)``, which would cancel to zero
        for far-tail values.

        Parameters
        ----------
        k:
            A real number. Non-integers are floored.

        Returns
        -------
        float
            A probability in ``[0, 1]``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> round(Binomial(5, 0.4).sf(2), 6)
        0.31744
        >>> Binomial(200, 0.5).sf(180) > 0.0
        True
        """
        value = self._floor(k)
        if value < 0:
            return 1.0
        if value >= self._n:
            return 0.0
        return self._tail_probability(int(value) + 1, self._n)

    def mean(self) -> float:
        """Return ``E[X] = n p``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(5, 0.4).mean()
        2.0
        """
        return self._n * self._p

    def var(self) -> float:
        """Return ``Var(X) = n p (1 - p)``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(5, 0.4).var()
        1.2
        """
        return self._n * self._p * (1.0 - self._p)

    def rvs(self, size: int | None = None, seed: int | None = None) -> Any:
        """Draw Binomial counts by summing ``n`` Bernoulli trials.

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
            A count in ``[0, n]``, or a list of them.

        Raises
        ------
        ValueError
            If ``size`` is not ``None`` and is not an integer ``>= 1``.

        Examples
        --------
        >>> from stateskol.distributions import Binomial
        >>> Binomial(10, 0.3).rvs(size=5, seed=7)
        [4, 4, 5, 3, 3]
        """
        count = self._validate_size(size)
        rng = random.Random(seed)
        p = self._p
        n = self._n

        def draw() -> int:
            return sum(1 for _ in range(n) if rng.random() < p)

        if count is None:
            return draw()
        return [draw() for _ in range(count)]

    def __repr__(self) -> str:
        return "Binomial(n=%r, p=%r)" % (self._n, self._p)
