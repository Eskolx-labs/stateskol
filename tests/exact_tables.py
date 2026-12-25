"""Exact binomial tables with integers (no rounding), for tests and benchmarks.
p is the float's exact value as a fraction pn/pd, so the 'truth' belongs to the
same p the code receives."""
import math
from fractions import Fraction
from functools import lru_cache


@lru_cache(maxsize=None)
def exact_tables(n, p):
    """Return (pmf, cdf, sf) as lists of Fractions, k = 0..n."""
    f = Fraction(p)
    pn, pd = f.numerator, f.denominator
    qn = pd - pn
    weights = [math.comb(n, k) * pn ** k * qn ** (n - k) for k in range(n + 1)]
    total = pd ** n
    pmf = [Fraction(w, total) for w in weights]
    cdf, running = [], 0
    for w in weights:
        running += w
        cdf.append(Fraction(running, total))
    sf = [1 - c for c in cdf]
    return pmf, cdf, sf


def rel_err(value, exact):
    """Relative error of a float against an exact Fraction (0 if both are 0)."""
    if exact == 0:
        return 0.0 if value == 0 else float("inf")
    return float(abs(Fraction(value) - exact) / exact)