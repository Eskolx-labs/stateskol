"""Exact (60-digit) Normal density, used only by the tests.
Uses Python's built-in Decimal, so nothing needs to be installed."""
from decimal import Decimal, getcontext

getcontext().prec = 60
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")


def exact_pdf(x, loc, scale):
    """Density at the float x, computed from the exact values of x, loc, scale."""
    x, loc, scale = Decimal(x), Decimal(loc), Decimal(scale)
    z = (x - loc) / scale
    return (-(z * z) / 2).exp() / (scale * (2 * PI).sqrt())


def rel_err(value, exact):
    if exact == 0:
        return 0.0 if value == 0 else float("inf")
    return float(abs(Decimal(value) - exact) / abs(exact))