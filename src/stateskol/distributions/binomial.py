"""binomial.py: Week 5, Core C reference (Binomial cdf, sf, ppf).

WHAT IS HERE
  Part 0  STUB errors     ParameterError, DomainError  (errors.py will own them)
  Part 1  CORE C BLOCK 1  module-level helpers (paste ABOVE the Binomial class)
  Part 2  STUB Binomial   __init__, mean, var, pmf  (Core B owns these; replace)
  Part 3  CORE C BLOCK 2  the methods cdf, sf, ppf (paste INSIDE the Binomial class)

Only the two marked Core C blocks are mine. The stub exists so the tests can
run. Core C uses from Core B only: self.n, self.p and self.pmf(k).
"""

import math


# ============================================================================
# PART 0. STUB errors (delete when errors.py has them)
# ============================================================================
class ParameterError(ValueError):
    """A distribution parameter is outside its valid domain."""


class DomainError(ValueError):
    """An argument (such as a quantile q) is outside the range allowed."""


# ============================================================================
# PART 1. CORE C BLOCK 1: helpers
# ============================================================================
# --- BEGIN CORE C BLOCK 1: tail helpers (owner: ADD-NAME) ---
_TERM_FLOOR = 1e-18   # stop summing when a term is this small next to the sum


def _tail_sum(first_term, ratio_of, steps):
    """Add up a run of terms that shrink: t, t * r1, t * r1 * r2, ...

    first_term : the largest term of the run (the one next to the mode)
    ratio_of(i): the ratio of term i+1 to term i, for i = 0, 1, 2, ...
    steps      : the most terms there can be
    Each new term comes from the one before by ONE multiplication, so the
    binomial coefficient is never built and nothing can overflow. The sum
    stops when a term is below _TERM_FLOOR times the running total (the rest
    of the run cannot change a float), or when there are no terms left.
    """
    total = first_term
    term = first_term
    for i in range(steps - 1):
        term = term * ratio_of(i)
        total = total + term
        if term <= _TERM_FLOOR * total:
            break
    return total


def _ppf_binary_search(cdf, low, high, q):
    """Smallest integer k in [low, high] with cdf(k) >= q.

    cdf must be non-decreasing and cdf(high) >= q (true for q <= 1 when high
    is the top of the support). Halves the range each time: about log2(n)
    calls to cdf.
    """
    while low < high:
        middle = (low + high) // 2
        if cdf(middle) >= q:
            high = middle
        else:
            low = middle + 1
    return low
# --- END CORE C BLOCK 1 ---


# ============================================================================
# PART 2. STUB Binomial (Core B owns this part; replace with the real class)
# ============================================================================
class Binomial:
    """STUB. Core B: n, p guards, mean, var and the log-space pmf."""

    def __init__(self, n, p):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ParameterError("n must be a non-negative integer")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            raise ParameterError("p must be a number in [0, 1]")
        self.n = n
        self.p = float(p)

    def mean(self):
        return self.n * self.p

    def var(self):
        return self.n * self.p * (1.0 - self.p)

    def pmf(self, k):
        if isinstance(k, bool) or not isinstance(k, (int, float)) or k != k or k != int(k):
            return 0.0
        k = int(k)
        n, p = self.n, self.p
        if k < 0 or k > n:
            return 0.0
        if p == 0.0:
            return 1.0 if k == 0 else 0.0
        if p == 1.0:
            return 1.0 if k == n else 0.0
        log_pmf = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                   + k * math.log(p) + (n - k) * math.log1p(-p))
        return math.exp(log_pmf)

# --- BEGIN CORE C BLOCK 2: cdf, sf, ppf (owner: yeabsira) ---
    def _floor_k(self, k):
        """k as the integer j with F(k) = F(j): the floor of k.
        Real k is allowed because F(x) = P(X <= x) is defined for every real x.
        NaN and bool are refused (DomainError). +/-inf are accepted."""
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            raise DomainError("k must be a number, not " + repr(k))
        if k != k:
            raise DomainError("k must not be NaN")
        if k == math.inf:
            return self.n + 1
        if k == -math.inf:
            return -1
        return math.floor(k)

    def _tail(self, j):
        """Return (lower, tail): lower is True when tail = P(X <= j) was summed
        directly, False when tail = P(X > j) was. 0 <= j < n.

        The side that does NOT contain the mode is summed. Its terms shrink from
        the first one, so the sum is short and every digit of it is kept; the
        other side is 1 minus it. The mode is floor((n + 1) * p). (Using the mean
        instead is wrong: for n = 2, p = 0.001, k = 0 the lower side is 0.998
        and 1 - 0.998 loses 14 of 16 digits.)"""
        n, p = self.n, self.p
        mode = min(n, math.floor((n + 1) * p))
        if j < mode:
            # lower tail: terms j, j-1, ..., 0 shrink as i grows (p > 0 here)
            odds = (1.0 - p) / p
            return True, _tail_sum(
                self.pmf(j), lambda i: (j - i) / (n - j + i + 1) * odds, j + 1)
        # upper tail: terms j+1, j+2, ..., n shrink as i grows
        odds = p / (1.0 - p)                # 1 - p > 0 here: p = 1 has mode n, so j < mode
        return False, _tail_sum(
            self.pmf(j + 1), lambda i: (n - j - 1 - i) / (j + 2 + i) * odds, n - j)

    def cdf(self, k):
        """P(X <= k): the cumulative distribution function.

        Inputs : k, any real number (floor(k) is used). +/-inf allowed.
        Output : float in [0.0, 1.0], non-decreasing in k.
        Method : sums the SMALLER tail with the pmf ratio recurrence
                 pmf(j+1)/pmf(j) = (n-j)/(j+1) * p/(1-p) and takes 1 minus it
                 when the upper side is the large one.
        Errors : DomainError if k is NaN or not a number.

        >>> b = Binomial(5, 0.4)
        >>> round(b.cdf(2), 5)
        0.68256
        >>> b.cdf(-1), b.cdf(5), b.cdf(2.9) == b.cdf(2)
        (0.0, 1.0, True)
        """
        j = self._floor_k(k)
        if j < 0:
            return 0.0
        if j >= self.n:
            return 1.0
        lower, tail = self._tail(j)
        return min(1.0, tail if lower else 1.0 - tail)

    def sf(self, k):
        """P(X > k): the survival function, computed in the tail.

        Never 1 - cdf(k) when k is in the upper tail: that subtraction loses
        every digit once cdf(k) rounds to 1.0. For n = 200, p = 0.5, k = 180
        the true value is 1.2e-34 and 1 - cdf(180) gives 0.0.
        Inputs/Errors as cdf. Output: float in [0.0, 1.0], non-increasing.

        >>> round(Binomial(5, 0.4).sf(2), 5)
        0.31744
        >>> print("%.4e" % Binomial(200, 0.5).sf(180))
        1.2379e-34
        >>> 1.0 - Binomial(200, 0.5).cdf(180)
        0.0
        """
        j = self._floor_k(k)
        if j < 0:
            return 1.0
        if j >= self.n:
            return 0.0
        lower, tail = self._tail(j)
        return min(1.0, 1.0 - tail if lower else tail)

    def ppf(self, q):
        """The quantile function: the smallest integer k in 0..n with cdf(k) >= q.

        Inputs : q in [0, 1]. ppf(0) is 0 (the smallest value in the support)
                 and ppf(1) is n (0 if p = 0). A q outside [0, 1], or NaN, raises DomainError.
        Output : int.
        Method : binary search on cdf over 0..n (about log2(n) cdf calls).
        Round trip: ppf(cdf(k)) == k whenever cdf(k) < 1.0 and cdf(k - 1) < cdf(k)
        (a jump the floats can see). The float cdf rounds to exactly 1.0 well
        before k = n for large n; ppf(1.0) is n by definition, not that early k.

        >>> b = Binomial(5, 0.4)
        >>> b.ppf(0.5), b.ppf(0.9), b.ppf(1.0), b.ppf(0.0)
        (2, 3, 5, 0)
        >>> b.ppf(b.cdf(3))
        3
        """
        if isinstance(q, bool) or not isinstance(q, (int, float)) or q != q or q < 0.0 or q > 1.0:
            raise DomainError("q must be a number in [0, 1], not " + repr(q))
        if q == 0.0:
            return 0
        if q == 1.0:
            # The float cdf rounds to exactly 1.0 well before k = n, so the
            # search would stop too early. The true cdf reaches 1 only at n
            # (or at 0 when p = 0, where all the mass sits at 0).
            return 0 if self.p == 0.0 else self.n
        return _ppf_binary_search(self.cdf, 0, self.n, q)
# --- END CORE C BLOCK 2 ---