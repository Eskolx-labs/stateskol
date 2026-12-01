"""The data contract, in code.

Week 2, Act I, Descriptive v0.1.

A function that cannot refuse bad input cannot run unattended. This module is
the first gate in the pipeline: it decides what counts as data, what counts as
missing, and which error each refusal raises. Anything else in the package
that does arithmetic works on the output of ``as_numeric()``.

v0.1 contract
-------------
=====================  ==========================  ==================================
Input                  Behaviour                   Reason
=====================  ==========================  ==================================
``int``, ``float``     accepted                    the only numeric types v0.1 knows
``bool``               ContractError               True is an int, but not a measurement
``str``                ContractError               no coercion; "3" is not a number
``bytes``              ContractError               same reason as ``str``
``Decimal``            ContractError               v0.1 states the boundary
``Fraction``           ContractError               v0.1 states the boundary
``complex``            ContractError               no ordering, so no minimum
``inf``, ``-inf``      ContractError               a data error, not a large number
``abs(n) > 2**53``     ContractError               float(n) would round it silently
``None``, ``nan``      missing, handled by policy  never handled by arithmetic
empty iterable         ``count`` returns 0         an empty file is a finding, not a value
all values missing     summaries raise             the policy ran and left nothing
generator              consumed once               the function never iterates twice
=====================  ==========================  ==================================

Missing-value policy
--------------------
``"drop"`` (default) drops the missing values, continues, and lets the audit
record what was dropped. ``"strict"`` refuses on the first missing value. The
package never fills, imputes, or coerces.

Dropping is not a neutral act. It is unbiased under MCAR, can bias a summary
under MAR, and usually does under MNAR (Rubin 1976). Nothing in this module
can observe the mechanism, so each docstring states the assumption instead of
hiding it.

Lanes
-----
The Contract lane owns this file's rules, ``errors.py``, ``as_numeric`` and
``count``. ``minimum`` is Core A. ``maximum``, ``data_range``,
``missing_report`` and ``audit`` are Core B. They belong in their own pull
requests, not here.
"""

import math

from stateskol.errors import (
    ContractError,
    DimensionMismatchError,
    EmptyDataError,
    UnknownPolicyError,
    ZeroVarianceError,
)

DOCSTRING_SHAPE = """Inputs:      what the function takes, including the types it rejects
Outputs:     one value, its type, and what it means
Assumptions: the statistical assumption, or "Unknown. The caller must state the mechanism."
Missing:     how None and nan are treated, per policy
Errors:      every exception, named, with the condition that raises it
Example:     at least one call and its exact result
"""

# Above this, float(n) is not n any more, so an int cannot survive the
# conversion exactly. The bound is about the conversion, not about size:
# a large finite float is accepted because no conversion happens.
_MAX_SAFE_INT = 2**53

POLICIES = ("drop", "strict")

ASSUMPTION = "Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR)."


def _type_refusal(x):
    """Return why x is not a measurement, or None if the contract accepts it.

    bool is tested before int because bool is a subclass of int, and the
    order decides whether ``True`` reaches arithmetic as ``1``.
    """
    if isinstance(x, bool):
        return "bool is not a measurement"
    if isinstance(x, str):
        return "str is not accepted and is never coerced"
    if isinstance(x, (bytes, bytearray)):
        return "bytes is not accepted and is never coerced"
    if isinstance(x, complex):
        return "complex has no ordering, so it cannot enter a summary"
    if not isinstance(x, (int, float)):
        return "unsupported type {}".format(type(x).__name__)
    if isinstance(x, float) and math.isinf(x):
        return "infinite observation"
    if isinstance(x, int) and abs(x) > _MAX_SAFE_INT:
        return "abs(n) > 2**53 would round silently as a float"
    return None


def _validate(x, index=None):
    """Raise ContractError unless x satisfies the v0.1 contract.

    Inputs:  x     one value taken from the input
             index its position in the input, or None
    Outputs: None. The function exists to raise, not to return.
    Assumptions: none. This is a type and range test, not a statistical claim.
    Missing: None and nan are not refused here. They are missing, and the
        policy decides their fate before this function is reached.
    Errors:  ContractError whose message names the rule and the index of the
        offending value.
    Example:
        >>> _validate(3, 0) is None
        True
        >>> _validate(True, 4)
        Traceback (most recent call last):
            ...
        stateskol.errors.ContractError: index 4: bool is not a measurement: True
    """
    reason = _type_refusal(x)
    if reason is not None:
        raise ContractError(
            "index {}: {}: {!r}".format(index, reason, x), index=index, value=x
        )


def _is_missing(x):
    """True if x is None or a float nan.

    Only float nan counts as missing. Decimal("NaN") is not a float, so the
    contract rejects it as an unsupported type rather than quietly dropping a
    value the caller never agreed to treat as missing.

    Inputs:  x any object
    Outputs: bool
    Assumptions: none.
    Missing: this is the v0.1 definition of missing.
    Errors:  never raises.
    Example:
        >>> _is_missing(float("nan"))
        True
        >>> _is_missing(0)
        False
    """
    if x is None:
        return True
    return isinstance(x, float) and math.isnan(x)


def _check_policy(policy):
    """Validate the policy before any input is consumed.

    The order matters for a generator. A caller who passes an unknown policy
    must not have the values swallowed on the way to the error.

    Inputs:  policy one of POLICIES
    Outputs: None
    Assumptions: none.
    Missing: not reached by values at all.
    Errors:  UnknownPolicyError if policy is not documented.
    Example:
        >>> _check_policy("drop") is None
        True
    """
    if policy not in POLICIES:
        raise UnknownPolicyError(
            "unknown policy: {!r}. Expected one of {!r}.".format(policy, POLICIES)
        )


def as_numeric(data, policy="drop"):
    """Turn an arbitrary iterable into the list of floats the package sums over.

    Inputs:  data   any iterable of int or float, which may contain None and
                 nan. bool, str, bytes, Decimal, Fraction, complex, inf and
                 -inf are refused, never coerced.
             policy "drop" (default) discards missing values, "strict"
                 refuses the first one.
    Outputs: list[float] holding the present values in input order. Empty
             input gives [].
    Assumptions: Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR).
             Dropping is unbiased only under MCAR; read the module docstring
             before trusting a summary built from a dropped list.
    Missing: under "drop", None and nan are removed and take no part in the
             result. Under "strict", the first one raises ContractError.
    Errors:  ContractError for a value that breaks the v0.1 contract, or for
             a missing value under "strict". UnknownPolicyError if policy is
             not "drop" or "strict", raised before data is iterated.
    Example:
        >>> as_numeric([3, None, 7, float("nan"), 1])
        [3.0, 7.0, 1.0]
        >>> as_numeric([])
        []
    """
    _check_policy(policy)
    values = []
    for index, item in enumerate(data):
        if _is_missing(item):
            if policy == "strict":
                raise ContractError(
                    "index {}: missing value under policy='strict': {!r}".format(
                        index, item
                    ),
                    index=index,
                    value=item,
                )
            continue
        _validate(item, index)
        values.append(float(item))
    return values


def count(data, policy="drop"):
    """How many present values the input holds.

    Inputs:  data   any iterable. A generator is consumed once.
             policy "drop" (default) or "strict".
    Outputs: int. 0 when nothing is present, which covers both empty input and
             input whose every value is missing.
    Assumptions: Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR).
             A count is only a sample size if the reader knows why the gaps
             are there.
    Missing: missing values are not counted under "drop". Under "strict", the
             first one raises ContractError.
    Errors:  ContractError for a value that breaks the v0.1 contract, or for a
             missing value under "strict". UnknownPolicyError for an unknown
             policy, raised before data is iterated.
    Example:
        >>> count([3, None, 7, float("nan"), 1])
        3
        >>> count([])
        0
    """
    return len(as_numeric(data, policy))


# Paired data (week 4, Core C)


def _complete_pairs(x, y, policy):
    """Read x and y together and keep only the pairs where both are present.

    Returns (xs, ys, dropped) where dropped lists the indexes of pairs that
    were removed because x, y or both were missing.
    """
    _check_policy(policy)
    x = list(x)
    y = list(y)
    if len(x) != len(y):
        raise DimensionMismatchError(
            "x has {} values but y has {}: pairs cannot be matched".format(len(x), len(y))
        )
    xs, ys, dropped = [], [], []
    for index, (a, b) in enumerate(zip(x, y)):
        gap = _is_missing(a) or _is_missing(b)
        if gap and policy == "strict":
            raise ContractError(
                "index {}: missing value in a pair under policy='strict': ({!r}, {!r})".format(index, a, b),
                index=index,
                value=(a, b),
            )
        # validate the present side even when the pair is dropped
        if not _is_missing(a):
            _validate(a, index)
        if not _is_missing(b):
            _validate(b, index)
        if gap:
            dropped.append(index)
            continue
        xs.append(float(a))
        ys.append(float(b))
    return xs, ys, dropped


def paired_audit(x, y, policy="drop"):
    """Report how many pairs survive complete-case pairing, and which were dropped.

    Inputs:  x, y   iterables of the same length. Position i of x goes with
                 position i of y.
             policy "drop" (default) or "strict".
    Outputs: dict with "pairs" (int, complete pairs kept) and "dropped"
             (list of the indexes removed because one side was missing).
    Assumptions: Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR).
             A pair is dropped if either side is missing, so missingness in x
             also removes the y value, and the reverse.
    Missing: complete-case. Under "strict", the first incomplete pair raises.
    Errors:  DimensionMismatchError if the lengths differ. ContractError for a
             refused value or a missing value under "strict".
             UnknownPolicyError for an unknown policy.
    Example:
        >>> paired_audit([1, None, 3, 4], [2, 5, float("nan"), 8])
        {'pairs': 2, 'dropped': [1, 2]}
    """
    xs, _, dropped = _complete_pairs(x, y, policy)
    return {"pairs": len(xs), "dropped": dropped}


def _mean_of(values):
    n = len(values)
    try:
        return math.fsum(values) / n
    except OverflowError:
        # the sum itself left the float range, so divide first
        return math.fsum(v / n for v in values)


def _co_moment(xs, ys):
    """Sum of (x - mean_x) * (y - mean_y), centered first so large offsets cancel exactly."""
    mx = _mean_of(xs)
    my = _mean_of(ys)
    return math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys))


def covariance(x, y, ddof=1, policy="drop"):
    """Sample covariance of paired data.

    Inputs:  x, y   iterables of the same length, read as pairs (x[i], y[i]).
             ddof   0 for the population form (divide by n), 1 (default) for
                 the sample form (divide by n - 1).
             policy "drop" (default) or "strict".
    Outputs: float, sum((x - mean_x) * (y - mean_y)) / (n - ddof). Its units
             are units of x times units of y, so it changes when either is
             rescaled. Use pearson_r for a unit-free number.
    Algorithm: two passes. Means first with math.fsum, then the centered
             products summed with math.fsum. The naive sum(x*y) - sum(x)*sum(y)/n
             loses every digit on data like 1e9 + small, centering first does not.
    Assumptions: Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR).
    Missing: complete-case. A pair is dropped if either side is missing.
             paired_audit reports which pairs were dropped.
    Errors:  DimensionMismatchError if the lengths differ. EmptyDataError if
             no more than ddof complete pairs remain. ValueError for a ddof
             that is not 0 or 1. OverflowError if the result leaves the float
             range. ContractError and UnknownPolicyError from the contract.
    Example:
        >>> covariance([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        1.5
    """
    if ddof not in (0, 1) or isinstance(ddof, bool):
        raise ValueError("ddof must be 0 or 1, got {!r}".format(ddof))
    xs, ys, _ = _complete_pairs(x, y, policy)
    n = len(xs)
    if n <= ddof:
        raise EmptyDataError(
            "covariance needs more than {} complete pairs, got {}".format(ddof, n)
        )
    result = _co_moment(xs, ys) / (n - ddof)
    if math.isinf(result) or math.isnan(result):
        raise OverflowError("covariance left the float range")
    return result


def _scaled(values):
    exponent = math.frexp(max(abs(v) for v in values))[1]
    return [math.ldexp(v, -exponent) for v in values]


def pearson_r(x, y, policy="drop"):
    """Pearson correlation coefficient of paired data.

    Inputs:  x, y   iterables of the same length, read as pairs (x[i], y[i]).
             policy "drop" (default) or "strict".
    Outputs: float in [-1.0, 1.0]. r = Sxy / (sqrt(Sxx) * sqrt(Syy)) where
             S are centered sums of products. ddof cancels, so there is none.
             r measures how well a straight line fits. r near 0 does not mean
             no relationship: y = x**2 on a symmetric x gives exactly 0.
    Algorithm: each series is first divided by a power of two so its
             largest value is below 1. That division is exact and r does not
             change with units, so values near 1e308 cannot overflow. Then the
             same centered two-pass fsum as covariance, and one square root of
             Sxx * Syy. The result is clamped to [-1, 1] against the last bit of rounding.
    Assumptions: Unknown. The caller must state the missingness mechanism (MCAR, MAR, MNAR).
             A plot should be read before r is trusted (Anscombe 1973).
    Missing: complete-case. A pair is dropped if either side is missing.
    Errors:  DimensionMismatchError if the lengths differ. EmptyDataError if
             no complete pair remains. ZeroVarianceError if x or y is
             constant after pairing, including a single pair. ContractError
             and UnknownPolicyError from the contract.
    Example:
        >>> round(pearson_r([1, 2, 3, 4, 5], [2, 4, 5, 4, 5]), 6)
        0.774597
    """
    xs, ys, _ = _complete_pairs(x, y, policy)
    if not xs:
        raise EmptyDataError("pearson_r of empty data: no complete pairs")
    # a constant series is refused by value, not by a tiny rounded spread
    if min(xs) == max(xs):
        raise ZeroVarianceError("x is constant, so r is undefined")
    if min(ys) == max(ys):
        raise ZeroVarianceError("y is constant, so r is undefined")
    # r has no units, so rescale by a power of two: exact, and products stay small
    xs = _scaled(xs)
    ys = _scaled(ys)
    mx = _mean_of(xs)
    my = _mean_of(ys)
    dx = [a - mx for a in xs]
    dy = [b - my for b in ys]
    sxx = math.fsum(d * d for d in dx)
    syy = math.fsum(d * d for d in dy)
    sxy = math.fsum(a * b for a, b in zip(dx, dy))
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))
