"""Normal(loc, scale): the bell curve.  Week 7, Core B (density and moments).

Parameters
    loc    the centre (the mean), any finite real number
    scale  the spread (the standard deviation), a finite number > 0

Support: every real number x.

Formulas (Ross section 5.5)
    z       = (x - loc) / scale                    the standard score
    pdf(x)  = exp(-z * z / 2) / (scale * sqrt(2 * pi))
    mean    = loc
    var     = scale ** 2
    std     = scale

Important: pdf(x) is a density, not a probability.  It can be bigger than 1
(Normal(0, 0.1).pdf(0) is about 3.99), and P(X = x) is 0 for every single x.
Probabilities come from areas under the curve, that is from cdf.

Errors raised
    ParameterError  loc or scale is not a finite real number, or scale <= 0.
    DomainError     x (or q, or size) has a bad type or is NaN.

Example
    >>> n = Normal()
    >>> round(n.pdf(0.0), 6)
    0.398942
    >>> n.mean(), n.var(), n.std()
    (0.0, 1.0, 1.0)
"""
import math
import random

# --- STUBS: delete these two classes and write
#     "from stateskol.errors import ParameterError, DomainError" -----------
class ParameterError(ValueError):
    pass


class DomainError(ValueError):
    pass
# --------------------------------------------------------------------------

# --- BEGIN NORMAL BLOCK (paste into src/stateskol/distributions/normal.py) ---
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def _is_real(value):
    """True for int or float (not bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Normal:
    """Normal distribution with centre `loc` and spread `scale`."""

    def __init__(self, loc=0.0, scale=1.0):
        if not _is_real(loc) or not math.isfinite(loc):
            raise ParameterError("loc must be a finite real number, got %r" % (loc,))
        if not _is_real(scale) or not math.isfinite(scale) or scale <= 0:
            raise ParameterError("scale must be a finite number > 0, got %r" % (scale,))
        self.loc = float(loc)
        self.scale = float(scale)

    # ---------------- moments (Core B) ----------------
    def mean(self):
        """E[X] = loc."""
        return self.loc

    def var(self):
        """Var(X) = scale squared.  (Becomes inf if scale > about 1e154,
        and 0.0 if scale < about 1e-162, because the square leaves the float range.)"""
        return self.scale * self.scale

    def std(self):
        """Standard deviation = scale."""
        return self.scale

    # ---------------- density (Core B) ----------------
    def pdf(self, x):
        """Density f(x) = exp(-z*z/2) / (scale*sqrt(2*pi)), z = (x - loc)/scale.

        Not a probability: it can be larger than 1.  Returns 0.0 for x = +inf
        or -inf and when exp underflows (|z| > about 38.6).  For a scale below
        about 1e-307 the peak value is larger than any float and pdf returns inf.
        Raises DomainError if x is not a number or is NaN.

        >>> Normal(2.0, 3.0).pdf(2.0) > 0.13
        True
        >>> Normal(0.0, 0.1).pdf(0.0) > 1
        True
        """
        if not _is_real(x) or math.isnan(x):
            raise DomainError("x must be a real number (not NaN), got %r" % (x,))
        z = (x - self.loc) / self.scale
        return math.exp(-0.5 * z * z) / (self.scale * _SQRT_2PI)

    # ---------------- STAND-INS: replaced by Numerics A and B ----------------
    # These use the standard library so the class works today.  When
    # _special.py (Cody erfc, Wichura AS 241) arrives, replace the bodies
    # with calls to it.  Core B does not claim their accuracy.
    def cdf(self, x):
        """P(X <= x).  STAND-IN (math.erfc) until Numerics A lands."""
        z = self._z(x)
        return 0.5 * math.erfc(-z / _SQRT_2)

    def sf(self, x):
        """P(X > x), computed from erfc directly, never as 1 - cdf."""
        z = self._z(x)
        return 0.5 * math.erfc(z / _SQRT_2)

    def ppf(self, q):
        """Smallest x with cdf(x) >= q.  STAND-IN (bisection) until Numerics B lands."""
        if not _is_real(q) or math.isnan(q) or q < 0 or q > 1:
            raise DomainError("q must be a number in [0, 1], got %r" % (q,))
        if q == 0:
            return -math.inf
        if q == 1:
            return math.inf
        # work on the small side so the tail keeps its digits
        lower = q <= 0.5
        target = q if lower else 1.0 - q
        low, high = -40.0, 0.0        # z-range of the small side (cdf <= 0.5)
        for _ in range(200):
            mid = 0.5 * (low + high)
            if 0.5 * math.erfc(-mid / _SQRT_2) < target:
                low = mid
            else:
                high = mid
        z = high if lower else -high
        return self.loc + self.scale * z

    def rvs(self, size=1, seed=None):
        """`size` random draws (list of floats); the same seed gives the same list."""
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise DomainError("size must be a whole number >= 0, got %r" % (size,))
        rng = random.Random(seed)
        return [rng.gauss(self.loc, self.scale) for _ in range(size)]

    def _z(self, x):
        if not _is_real(x) or math.isnan(x):
            raise DomainError("x must be a real number (not NaN), got %r" % (x,))
        return (x - self.loc) / self.scale
# --- END NORMAL BLOCK ---