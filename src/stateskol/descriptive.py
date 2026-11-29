import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .errors import (
    DegenerateBinError,
    DimensionMismatchError,
    DomainError,
    EmptyDataError,
    InsufficientDataError,
    InvalidTypeError,
    InvalidValueError,
    MissingDataError,
    UnsupportedRuleError,
    ZeroVarianceError,
)


# ======================================================================
# WEEK 1: descriptive foundations (uses the simple _validate below)
# ======================================================================
def _validate(data):
    values = list(data)
    if not values:
        raise ValueError("data is empty")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError("invalid value: " + repr(v))
        if math.isnan(v) or math.isinf(v):
            raise ValueError("invalid value: " + repr(v))
    return values


def drop_missing(data):
    """Remove None and nan, and report how many were removed.

    Input: an iterable that may contain None or nan.
    Output: (kept_list, dropped_count). Nothing is filled in silently.
    Example:
        >>> drop_missing([1, None, 3, float("nan")])
        ([1, 3], 2)
    """
    values = list(data)
    kept = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return kept, len(values) - len(kept)


def variance_welford(data):
    """Sample variance by Welford's one-pass method (numerically stable).

    Input: an iterable of numbers, at least 2 values.
    Output: a float; equals variance() but streams one value at a time.
    Errors: as variance.
    Example:
        >>> variance_welford([2, 4, 6])
        4.0
    """
    values = _validate(data)
    if len(values) < 2:
        raise ValueError("sample variance needs at least 2 values")
    n = 0
    mean_ = 0.0
    m2 = 0.0
    for x in values:
        n += 1
        delta = x - mean_
        mean_ += delta / n
        m2 += delta * (x - mean_)
    return m2 / (n - 1)


def std(data):
    """Sample standard deviation: square root of the sample variance.

    Input: an iterable of numbers, at least 2 values.
    Output: a float >= 0, in the same units as the data.
    Errors: as variance.
    Example:
        >>> std([2, 4, 6])
        2.0
    """
    return math.sqrt(variance(data))


def value_counts(data):
    """Each distinct value with its count and relative frequency (Week 1).

    This is the old Week 1 frequency_table. The name frequency_table now
    belongs to the Week 4 grouped table further down.

    Input: an iterable of numbers.
    Output: a list of (value, count, relative) sorted by value.
    Errors: as _validate.
    Example:
        >>> value_counts([1, 2, 2, 2])
        [(1, 1, 0.25), (2, 3, 0.75)]
    """
    values = _validate(data)
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    n = len(values)
    return [(v, counts[v], counts[v] / n) for v in sorted(counts)]


# Default bins: Freedman-Diaconis width = 2 * IQR * n(-1/3), origin at the minimum.
def _default_edges(values):
    lo = min(values)
    hi = max(values)
    if lo == hi:
        return [lo, lo + 1]
    width = 2 * iqr(values) * len(values) ** (-1 / 3)
    if width == 0:
        return [lo, hi]
    k = math.ceil((hi - lo) / width)
    edges = [lo + i * width for i in range(k + 1)]
    edges[-1] = max(edges[-1], hi)
    return edges


# Bins are [a, b) except the last, which is [a, b]. Returns (edges, counts).
def histogram_counts(data, edges=None):
    """Count values per bin.

    Bin rule: bins are [a, b) except the last, which is [a, b], so the
    maximum is never lost. Default edges use Freedman-Diaconis width,
    origin at the minimum; pass edges to use any other rule.
    Input: data (numbers), optional strictly increasing edges.
    Output: (edges, counts).
    Errors: as _validate; ValueError for fewer than 2 edges, edges not
            strictly increasing, or a value outside the edges.
    Example:
        >>> histogram_counts([1, 2, 2, 3, 4, 5], [0, 2, 4, 6])
        ([0, 2, 4, 6], [1, 3, 2])
    """
    values = _validate(data)
    if edges is None:
        edges = _default_edges(values)
    edges = list(edges)
    if len(edges) < 2:
        raise ValueError("need at least 2 edges")
    for i in range(len(edges) - 1):
        if edges[i] >= edges[i + 1]:
            raise ValueError("edges must be strictly increasing")
    nbins = len(edges) - 1
    counts = [0] * nbins
    for v in values:
        if v < edges[0] or v > edges[-1]:
            raise ValueError("value outside edges: " + repr(v))
        for i in range(nbins):
            last = (i == nbins - 1)
            if edges[i] <= v < edges[i + 1] or (last and v == edges[i + 1]):
                counts[i] += 1
                break
    return edges, counts


# ======================================================================
# WEEK 2: the data contract (count/minimum/maximum/data_range replace Week 1)
# ======================================================================
# ==== WEEK 2 BLOCK: the data contract (start) ====
_MAX_EXACT = 2**53
_POLICIES = ("drop", "strict")
_MCAR_ASSUMPTION = (
    "Dropped values are assumed missing completely at random (MCAR). "
    "Unknown. The caller must state the mechanism."
)


@dataclass(frozen=True)
class MissingReport:
    """Where values are missing. Positions are 0-based."""

    n_total: int
    n_present: int
    n_missing: int
    positions: tuple


@dataclass(frozen=True)
class DataAudit:
    """What the contract accepted, dropped and assumed."""

    n_total: int
    n_present: int
    n_missing: int
    dropped_positions: tuple
    policy: str
    assumption: str
    minimum: Optional[float]
    maximum: Optional[float]
    data_range: Optional[float]
    types_seen: tuple
    summary: str


def _is_missing(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _scan(data: Iterable, policy: str):
    """Read `data` exactly once. Return (values, missing_positions, types_seen)."""
    if policy not in _POLICIES:
        raise ValueError(f'policy must be "drop" or "strict", got {policy!r}')
    if isinstance(data, (str, bytes)):
        raise InvalidTypeError(f"data must be an iterable of numbers, not {type(data).__name__}")
    try:
        iterator = iter(data)
    except TypeError:
        raise InvalidTypeError(f"data must be iterable, got {type(data).__name__}") from None

    values, missing, types = [], [], set()
    for i, x in enumerate(iterator):
        types.add(type(x).__name__)
        if _is_missing(x):
            if policy == "strict":
                raise MissingDataError(f"missing value at position {i} (policy='strict')")
            missing.append(i)
            continue
        if isinstance(x, bool):
            raise InvalidTypeError(f"bool at position {i}: True is an int in Python, not a measurement")
        if not isinstance(x, (int, float)):
            raise InvalidTypeError(f"{type(x).__name__} at position {i}: only int and float are accepted")
        if isinstance(x, float) and math.isinf(x):
            raise InvalidValueError(f"infinite value at position {i}: a data error, not a large number")
        if abs(x) > _MAX_EXACT:
            raise InvalidValueError(f"abs value at position {i} exceeds 2**53; float conversion would round it silently")
        values.append(float(x))
    return values, missing, types


def as_numeric(data: Iterable, policy: str = "drop") -> list:
    """Return the present values of `data` as a list of floats.

    Accepted: int, float. Missing: None and float NaN (dropped and recorded under
    policy="drop"; raises MissingDataError under policy="strict"). Rejected:
    bool, str, Decimal, Fraction (InvalidTypeError); inf, -inf and abs(n) > 2**53
    (InvalidValueError). Empty input returns []. A generator is read once.

    Assumption: dropping is valid under MCAR. Unknown. The caller must state the
    mechanism.

    >>> as_numeric([1, None, 3.5])
    [1.0, 3.5]
    """
    return _scan(data, policy)[0]


def count(data: Iterable, policy: str = "drop") -> int:
    """Number of present values. Empty input gives 0."""
    return len(_scan(data, policy)[0])


def _require_values(values: list, what: str) -> list:
    if not values:
        raise EmptyDataError(f"{what} is undefined: no present values")
    return values


def minimum(data: Iterable, policy: str = "drop") -> float:
    """Smallest present value. Raises EmptyDataError if none remain."""
    return min(_require_values(_scan(data, policy)[0], "minimum"))


def maximum(data: Iterable, policy: str = "drop") -> float:
    """Largest present value. Raises EmptyDataError if none remain."""
    return max(_require_values(_scan(data, policy)[0], "maximum"))


def data_range(data: Iterable, policy: str = "drop") -> float:
    """maximum - minimum of the present values. Raises EmptyDataError if none remain."""
    v = _require_values(_scan(data, policy)[0], "range")
    return max(v) - min(v)


def missing_report(data: Iterable) -> MissingReport:
    """Count and locate missing values (invalid input still raises)."""
    values, missing, _ = _scan(data, "drop")
    return MissingReport(len(values) + len(missing), len(values), len(missing), tuple(missing))


def audit(data: Iterable, policy: str = "drop") -> DataAudit:
    """Record what the contract did to `data`, in one pass."""
    values, missing, types = _scan(data, policy)
    lo = min(values) if values else None
    hi = max(values) if values else None
    rng = (hi - lo) if values else None
    assumption = (
        _MCAR_ASSUMPTION if policy == "drop"
        else "No missing values allowed: any missing value raises MissingDataError."
    )
    n_total = len(values) + len(missing)
    stats = f"min={lo} max={hi} range={rng}" if values else "min/max/range undefined (no present values)"
    summary = (
        f"audit[{policy}]: {n_total} total, {len(values)} present, {len(missing)} missing"
        f" at {list(missing)}; {stats}; {assumption}"
    )
    return DataAudit(n_total, len(values), len(missing), tuple(missing), policy,
                     assumption, lo, hi, rng, tuple(sorted(types)), summary)
# ==== WEEK 2 BLOCK: the data contract (end) ====


# ==== WEEK 3 BLOCK: center and spread (start) ====
def mean(data, policy="drop"):
    """Arithmetic mean of the present values.

    Input: an iterable of int or float. Output: a float.
    Formula: the sum of the values divided by how many there are.
    Algorithm: math.fsum for the sum (one rounding), then one division.
    Missing: None and NaN are dropped under policy="drop" (audit() records
    them); policy="strict" raises MissingDataError.
    Assumption: dropping is valid under MCAR. Unknown. The caller must state
    the mechanism.
    Errors: EmptyDataError if no present values remain; InvalidTypeError and
    InvalidValueError as as_numeric.

    >>> mean([1, 2, 3, 10])
    4.0
    """
    values = _require_values(as_numeric(data, policy), "mean")
    return math.fsum(values) / len(values)


def median(data, policy="drop"):
    """Middle value of the sorted present values.

    Input: an iterable of int or float. Output: a float.
    Formula: odd n gives the middle value; even n gives the average of the
    two middle values.
    Algorithm: sort, then index.
    Missing: as mean. Assumption: as mean.
    Errors: as mean.

    >>> median([4, 1, 3, 2])
    2.5
    """
    values = sorted(_require_values(as_numeric(data, policy), "median"))
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def mode(data, policy="drop"):
    """Every most-frequent value, sorted. A tie returns all tied values.

    Input: an iterable of int or float. Output: a sorted list of floats.
    Formula: count each distinct value, keep those with the highest count.
    Algorithm: one pass with a dict, then sort the winners.
    Note: if every value is distinct, every value is returned.
    Missing: as mean. Assumption: as mean.
    Errors: as mean.

    >>> mode([1, 1, 2, 2, 3])
    [1.0, 2.0]
    """
    values = _require_values(as_numeric(data, policy), "mode")
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    top = max(counts.values())
    return sorted(v for v, c in counts.items() if c == top)


def quantile(data, p, method="type7", policy="drop"):
    """The p-th quantile, by Hyndman & Fan (1996) type 7.

    Input: an iterable of int or float, p from 0 to 1, method="type7".
    Output: a float.
    Rule: type 7, position h = (n - 1) * p + 1 in the sorted sample, with
    linear interpolation between the two neighbours. This is the default in
    numpy, R and Excel PERCENTILE.INC, so any number can be checked.
    Algorithm: sort, find the position, interpolate.
    Missing: as mean. Assumption: as mean.
    Errors: DomainError if p is outside 0 to 1; UnsupportedRuleError for any
    method other than "type7"; EmptyDataError as mean.

    >>> quantile([1, 2, 3, 4], 0.25)
    1.75
    """
    if method != "type7":
        raise UnsupportedRuleError(
            f"quantile method {method!r} refused: only 'type7' "
            "(Hyndman & Fan 1996) is shipped"
        )
    if not 0 <= p <= 1:
        raise DomainError(f"p must be between 0 and 1, got {p!r}")
    values = sorted(_require_values(as_numeric(data, policy), "quantile"))
    pos = p * (len(values) - 1)
    lo = int(pos)
    frac = pos - lo
    if frac == 0:
        return values[lo]
    return values[lo] + frac * (values[lo + 1] - values[lo])


def iqr(data, method="type7", policy="drop"):
    """Interquartile range: quantile 0.75 minus quantile 0.25.

    Input: an iterable of int or float. Output: a float, 0 or more.
    Rule: Hyndman & Fan (1996) type 7, via quantile().
    Missing: as mean. Assumption: as mean.
    Errors: as quantile.

    >>> iqr([1, 2, 3, 4])
    1.5
    """
    values = as_numeric(data, policy)
    return quantile(values, 0.75, method) - quantile(values, 0.25, method)


def variance(data, ddof=1, policy="drop"):
    """Variance by Welford's one-pass method.

    Input: an iterable of int or float, ddof 1 (default) or 0. Output: a float.
    Formula: the sum of squared deviations from the mean, divided by n - ddof.
    ddof=1 is the sample variance (the default); ddof=0 is the population
    variance.
    Algorithm: Welford (1962). It keeps a running mean and a running sum of
    squared deviations, so large nearly-equal numbers are never subtracted
    (the naive formula returns 0.0 for 1e9 + 1 to 1e9 + 4).
    Missing: as mean. Assumption: as mean.
    Errors: DomainError if ddof is not 0 or 1, or too few values remain
    (ddof=1 needs 2); EmptyDataError as mean.

    >>> variance([2, 4, 6])
    4.0
    """
    if ddof not in (0, 1):
        raise DomainError(f"ddof must be 0 or 1, got {ddof!r}")
    values = _require_values(as_numeric(data, policy), "variance")
    if len(values) - ddof <= 0:
        raise DomainError(
            f"variance with ddof={ddof} needs at least {ddof + 1} value(s), got {len(values)}"
        )
    n = 0
    running_mean = 0.0
    m2 = 0.0
    for x in values:
        n += 1
        delta = x - running_mean
        running_mean += delta / n
        m2 += delta * (x - running_mean)
    return m2 / (n - ddof)


def stdev(data, ddof=1, policy="drop"):
    """Standard deviation: the square root of variance.

    Input and ddof default (1): as variance. Output: a float, 0 or more,
    in the same units as the data.
    Algorithm: math.sqrt of the Welford variance.
    Missing: as mean. Assumption: as mean.
    Errors: as variance.

    >>> stdev([2, 4, 6])
    2.0
    """
    return math.sqrt(variance(data, ddof, policy))


def coefficient_variation(data, policy="drop"):
    """Standard deviation divided by the absolute mean.

    Input: an iterable of int or float. Output: a float.
    Formula: stdev (ddof=1) / abs(mean).
    Algorithm: mean() and stdev() of the same present values.
    Missing: as mean. Assumption: as mean.
    Errors: DomainError if the mean is zero; others as variance.

    >>> coefficient_variation([2, 4, 6])
    0.5
    """
    values = as_numeric(data, policy)
    m = mean(values)
    if m == 0:
        raise DomainError("coefficient of variation is undefined when the mean is zero")
    return stdev(values) / abs(m)
# ==== WEEK 3 BLOCK: center and spread (end) ====


# ==== WEEK 4 BLOCK: tables, shape, association (start) ====
# Week 4 reuses the contract above: as_numeric / _scan / _require_values for
# one variable, and _scan on each variable of a pair, so type checks, strict
# policy and MissingDataError behave exactly as in Weeks 2 and 3.

def _clean_pairs(x, y, policy="drop"):
    """Paired audit. Length check first, then complete-case dropping.

    Both series go through the contract (_scan), so bool/str/inf are refused
    and policy="strict" raises MissingDataError. A pair is dropped if EITHER
    value is missing. Returns (xs, ys, dropped_positions).
    """
    x_all = list(x)
    y_all = list(y)
    if len(x_all) != len(y_all):
        raise DimensionMismatchError(f"len(x)={len(x_all)} != len(y)={len(y_all)}")
    xv, x_missing, _ = _scan(x_all, policy)
    yv, y_missing, _ = _scan(y_all, policy)
    dropped = sorted(set(x_missing) | set(y_missing))
    skip = set(dropped)
    xs = [float(v) for i, v in enumerate(x_all) if i not in skip]
    ys = [float(v) for i, v in enumerate(y_all) if i not in skip]
    return xs, ys, dropped


def paired_audit(x, y, policy="drop"):
    """Bivariate audit: pairs in, pairs dropped (complete-case), and where.

    Raises DimensionMismatchError if the lengths differ.

    >>> paired_audit([1, None, 3], [4, 5, float("nan")])["dropped_indices"]
    [1, 2]
    """
    xs, _, dropped = _clean_pairs(x, y, policy)
    n_in = len(xs) + len(dropped)
    return {"n_in": n_in, "n_dropped": len(dropped), "n_kept": len(xs),
            "dropped_indices": dropped}


# ------------------------------------------------------------------ tables

@dataclass(frozen=True)
class FrequencyTable:
    """Grouped frequencies. Intervals are [a, b) except the last, [a, b]."""

    edges: list
    counts: list
    relative: list
    cumulative: list
    cumulative_relative: list
    n_outside: int = 0


def histogram_bins(data, rule="freedman-diaconis", policy="drop"):
    """Histogram bin edges.

    rule="freedman-diaconis" (default): width h = 2 * IQR * n**(-1/3)
    (Freedman & Diaconis, 1981); k = ceil((max - min) / h) equal-width bins
    from the minimum to the maximum. IQR uses the type 7 quantile of Week 3.
    rule=[e0, e1, ..., ek]: explicit strictly increasing edges, returned as given.
    Any other rule string raises UnsupportedRuleError.
    Interval convention: [a, b) except the last bin, which is closed [a, b].
    Errors: DegenerateBinError if IQR == 0 (supply explicit edges instead);
    EmptyDataError if no present values.

    >>> histogram_bins([1, 2, 3, 4, 5, 6, 7, 8])
    [1.0, 4.5, 8.0]
    """
    if isinstance(rule, (list, tuple)):
        edges = [float(e) for e in rule]
        if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise DomainError("explicit edges need at least 2 values, strictly increasing")
        return edges
    if rule != "freedman-diaconis":
        raise UnsupportedRuleError(f"binning rule {rule!r} refused: only 'freedman-diaconis' or explicit edges")
    values = _require_values(as_numeric(data, policy), "histogram bins")
    spread = iqr(values)
    if spread == 0:
        raise DegenerateBinError("IQR == 0: Freedman-Diaconis width is 0; supply explicit bin edges")
    h = 2.0 * spread * len(values) ** (-1.0 / 3.0)
    lo, hi = min(values), max(values)
    k = max(1, math.ceil((hi - lo) / h))
    return [lo + (hi - lo) * i / k for i in range(k + 1)]


def frequency_table(data, bins=None, policy="drop"):
    """Grouped frequency table with relative and cumulative frequencies.

    bins=None: Freedman-Diaconis edges. bins=int: that many equal-width bins.
    bins=list: explicit edges. Intervals are [a, b) with the last one [a, b].
    Values outside explicit edges are excluded and counted in n_outside.
    Missing: dropped under policy="drop", MissingDataError under "strict".
    Errors: EmptyDataError; DegenerateBinError (IQR == 0, or all values equal
    with an integer bins).
    The old Week 1 per-value table is now value_counts().
    """
    values = _require_values(as_numeric(data, policy), "frequency table")
    if bins is None:
        edges = histogram_bins(values)
    elif isinstance(bins, int) and not isinstance(bins, bool):
        if bins < 1:
            raise DomainError("bins must be at least 1")
        lo, hi = min(values), max(values)
        if lo == hi:
            raise DegenerateBinError("all values equal; supply explicit bin edges")
        edges = [lo + (hi - lo) * i / bins for i in range(bins + 1)]
    else:
        edges = histogram_bins(values, rule=list(bins))
    k = len(edges) - 1
    counts = [0] * k
    outside = 0
    for v in values:
        if v < edges[0] or v > edges[-1]:
            outside += 1
            continue
        if v == edges[-1]:
            counts[-1] += 1
            continue
        lo_i, hi_i = 0, k - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i + 1) // 2
            if edges[mid] <= v:
                lo_i = mid
            else:
                hi_i = mid - 1
        counts[lo_i] += 1
    total = sum(counts)
    relative = [c / total for c in counts] if total else [0.0] * k
    cumulative, run = [], 0
    for c in counts:
        run += c
        cumulative.append(run)
    cum_rel = [c / total for c in cumulative] if total else [0.0] * k
    return FrequencyTable(edges, counts, relative, cumulative, cum_rel, outside)


# ------------------------------------------------------------------ shape

def _central_moments(values):
    n = len(values)
    m = math.fsum(values) / n
    d = [v - m for v in values]
    return n, sum(e * e for e in d) / n, sum(e ** 3 for e in d) / n, sum(e ** 4 for e in d) / n


def skewness(data, bias=False, policy="drop"):
    """Sample skewness (third standardized moment).

    Biased: g1 = m3 / m2**1.5, with m_k the k-th central moment (divide by n).
    bias=False (default): Fisher-Pearson adjusted G1 = sqrt(n(n-1)) / (n-2) * g1,
    which needs n >= 3. Symmetric data gives 0.
    Errors: EmptyDataError; InsufficientDataError (n < 3 when bias=False);
    ZeroVarianceError for constant data.
    Missing: as mean. Assumption: as mean.

    >>> round(skewness([2, 4, 4, 4, 5, 5, 7, 9], bias=True), 5)
    0.65625
    """
    values = _require_values(as_numeric(data, policy), "skewness")
    n, m2, m3, _ = _central_moments(values)
    if not bias and n < 3:
        raise InsufficientDataError("skewness (bias=False) needs n >= 3")
    if m2 == 0:
        raise ZeroVarianceError("skewness is undefined for constant data")
    g1 = m3 / m2 ** 1.5
    return g1 if bias else math.sqrt(n * (n - 1)) / (n - 2) * g1


def kurtosis(data, fisher=True, bias=False, policy="drop"):
    """Sample kurtosis (fourth standardized moment).

    fisher=True (default): EXCESS kurtosis, gamma2 = 0 for a normal.
    fisher=False: Pearson raw kurtosis, beta2 = 3 for a normal.
    Biased: g2 = m4 / m2**2 - 3. bias=False (default): adjusted
    G2 = (n-1) / ((n-2)(n-3)) * ((n+1) * g2 + 6), which needs n >= 4.
    Errors: EmptyDataError; InsufficientDataError (n < 4 when bias=False);
    ZeroVarianceError for constant data.
    Missing: as mean. Assumption: as mean.

    >>> round(kurtosis([2, 4, 4, 4, 5, 5, 7, 9], bias=True), 5)
    -0.21875
    """
    values = _require_values(as_numeric(data, policy), "kurtosis")
    n, m2, _, m4 = _central_moments(values)
    if not bias and n < 4:
        raise InsufficientDataError("kurtosis (bias=False) needs n >= 4")
    if m2 == 0:
        raise ZeroVarianceError("kurtosis is undefined for constant data")
    g2 = m4 / m2 ** 2 - 3.0
    excess = g2 if bias else (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6.0)
    return excess if fisher else excess + 3.0


# ------------------------------------------------------------------ association

@dataclass
class BivariateState:
    """Running means and co-moments for a stream of (x, y) pairs."""

    n: int = 0
    mean_x: float = 0.0
    mean_y: float = 0.0
    m2_x: float = 0.0   # sum of (x - mean_x)^2
    m2_y: float = 0.0   # sum of (y - mean_y)^2
    c: float = 0.0      # sum of (x - mean_x)(y - mean_y)

    def update(self, xk, yk):
        """One Chan-Golub-LeVeque step: C_k = C_{k-1} + ((k-1)/k) * dx * dy."""
        self.n += 1
        dx = xk - self.mean_x
        dy = yk - self.mean_y
        self.mean_x += dx / self.n
        self.mean_y += dy / self.n
        self.m2_x += dx * (xk - self.mean_x)
        self.m2_y += dy * (yk - self.mean_y)
        self.c += dx * (yk - self.mean_y)   # equals ((k-1)/k) * dx * dy
        return self

    def covariance(self, ddof=1):
        if self.n - ddof <= 0:
            raise InsufficientDataError("not enough pairs for this ddof")
        return self.c / (self.n - ddof)


def bivariate_online_update(x, y, state=None):
    """Single-pass Chan, Golub & LeVeque (1983) update of means and co-moments.

    Pass `state` to continue a stream. Values go through the contract:
    only int and float, no bool/str/inf; missing values raise here (use
    covariance() or pearson_r() for complete-case dropping).
    Errors: DimensionMismatchError if lengths differ.
    """
    x_all, y_all = list(x), list(y)
    if len(x_all) != len(y_all):
        raise DimensionMismatchError(f"len(x)={len(x_all)} != len(y)={len(y_all)}")
    xs = as_numeric(x_all, "strict")
    ys = as_numeric(y_all, "strict")
    st = state if state is not None else BivariateState()
    for a, b in zip(xs, ys):
        st.update(a, b)
    return st


def covariance(x, y, ddof=1, policy="drop"):
    """Sample covariance, ddof=1 by default (divide by n - 1).

    Algorithm: single-pass Chan-Golub-LeVeque update (stable for 1e9-shifted data).
    Paired missing policy: complete-case dropping (see paired_audit); a pair is
    dropped if either value is missing. policy="strict" raises MissingDataError.
    Errors: DimensionMismatchError (lengths differ); EmptyDataError (no complete
    pairs); InsufficientDataError (n - ddof <= 0).

    >>> covariance([1, 2, 3], [2, 4, 6])
    2.0
    """
    xs, ys, _ = _clean_pairs(x, y, policy)
    if not xs:
        raise EmptyDataError("covariance is undefined: no complete pairs")
    return bivariate_online_update(xs, ys).covariance(ddof)


def pearson_r(x, y, policy="drop"):
    """Pearson correlation coefficient, always within [-1, 1].

    Formula: C / sqrt(Mx * My) from the Chan-Golub-LeVeque co-moments.
    Missing: complete-case dropping, as covariance.
    Errors: DimensionMismatchError; EmptyDataError; InsufficientDataError
    (fewer than 2 pairs); ZeroVarianceError if either variable is constant.

    >>> pearson_r([1, 2, 3], [2, 4, 6])
    1.0
    """
    xs, ys, _ = _clean_pairs(x, y, policy)
    if not xs:
        raise EmptyDataError("correlation is undefined: no complete pairs")
    if len(xs) < 2:
        raise InsufficientDataError("pearson_r needs at least 2 complete pairs")
    st = bivariate_online_update(xs, ys)
    if st.m2_x == 0 or st.m2_y == 0:
        raise ZeroVarianceError("correlation is undefined: a variable has zero variance")
    return max(-1.0, min(1.0, st.c / math.sqrt(st.m2_x * st.m2_y)))
# ==== WEEK 4 BLOCK: tables, shape, association (end) ====
