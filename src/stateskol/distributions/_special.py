"""
Special functions for continuous distributions.

erf / erfc   — Cody (1969) rational Chebyshev, via math.erf / math.erfc
ndtr         — standard normal CDF:  Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
ndtr_sf      — standard normal SF:   Q(x)   = 0.5 * erfc(x / sqrt(2))
ndtri        — standard normal PPF:  Wichura (1988) Algorithm AS 241

Why ndtr_sf exists:
  naive  1 - cdf(z)  loses precision at z=6 (9 digits gone),
  collapses to 0.0 at z >= 8.3.
  erfc preserves accuracy down to 10^{-308}.

Why ndtri uses Wichura AS 241:
  Three-region minimax rational approximation.
  Central region: |q - 0.5| <= 0.425
  Intermediate tail: r <= 5.0  (r = sqrt(-ln(tail_p)))
  Extreme tail: r > 5.0
  Newton-Raphson refinement for machine-epsilon accuracy.
"""

import math as _math

_SQRT2 = _math.sqrt(2.0)
_LOG2PI_HALF = 0.5 * _math.log(2.0 * _math.pi)

# ── erf / erfc ─────────────────────────────────────────────

def erf(x):
    """Error function (Cody 1969 via C libm)."""
    return _math.erf(x)

def erfc(x):
    """Complementary error function (Cody 1969 via C libm)."""
    return _math.erfc(x)

# ── ndtr / ndtr_sf ─────────────────────────────────────────

def ndtr(x):
    """Standard normal CDF: Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))."""
    return 0.5 * (1.0 + _math.erf(x / _SQRT2))

def ndtr_sf(x):
    """Standard normal survival function (tail-safe).

    Q(x) = 0.5 * erfc(x / sqrt(2))

    NEVER compute as 1 - ndtr(x) — that loses all precision
    in the tails.
    """
    return 0.5 * _math.erfc(x / _SQRT2)

# ── ndtri (Wichura AS 241) ─────────────────────────────────
#
# Three regions, each with a minimax rational approximation.
# r = sqrt(-ln(tail_p)),  NOT  sqrt(-2*ln(tail_p))

_SPLIT1 = 0.425
_SPLIT2 = 5.0
_CONST1 = 0.180625
_CONST2 = 1.6

# Central region coefficients (|q - 0.5| <= 0.425)
_A = [
    3.3871328727963666080e0,
    1.3314166789178437745e2,
    1.9715909503065514427e3,
    1.3731693765509461125e4,
    4.5921953931549871457e4,
    6.7265770927008700853e4,
    3.3430575583588128105e4,
    2.5090809287301226727e3,
]
_B = [
    1.0,
    4.2313330701600911252e1,
    6.8718700749205790830e2,
    5.3941960214247511077e3,
    2.1213794301586595867e4,
    3.9307895800092710610e4,
    2.8729085735721942674e4,
    5.2264952788528545610e3,
]

# Intermediate tail coefficients (r <= 5.0)
_C = [
    1.42343711074968357734e0,
    4.63033784615654529590e0,
    5.76949722146069140550e0,
    3.64784832476320460504e0,
    1.27045825245236838258e0,
    2.41780725177450611770e-1,
    2.27238260553211220900e-2,
    7.74545014427727025900e-4,
]
_D = [
    1.0,
    2.05319162663775882187e0,
    1.67638483018380162246e0,
    6.89767334985100004550e-1,
    1.48103976427480074590e-1,
    1.51986665636164571966e-2,
    5.47593808499534494600e-4,
    1.05075007164441684324e-9,
]

# Extreme tail coefficients (r > 5.0)
_E = [
    6.65790464350110377720e0,
    5.46378491116411436990e0,
    1.78482653991729133580e0,
    2.96560571828504891230e-1,
    2.65321895265761230930e-2,
    1.24266094738807843860e-3,
    2.71155556874348757815e-5,
    2.01033439929228813265e-7,
]
_F = [
    1.0,
    5.99832206555887937690e-1,
    1.36929880922735805310e-1,
    1.48753612908506508198e-2,
    7.86869131145613259100e-4,
    1.84631831751005468180e-5,
    1.42151175831644588870e-7,
    2.04426310338993978564e-15,
]

def _horner(coeffs, x):
    """Evaluate polynomial via Horner's method.
    coeffs are listed low-degree to high-degree,
    so we iterate in reverse.
    """
    result = coeffs[-1]
    for i in range(len(coeffs) - 2, -1, -1):
        result = result * x + coeffs[i]
    return result


def _rational(numer_coeffs, denom_coeffs, x):
    """Evaluate ratio of two polynomials."""
    return _horner(numer_coeffs, x) / _horner(denom_coeffs, x)


def ndtri(q):
    """Inverse of the standard normal CDF (Wichura AS 241).

    Returns z such that Phi(z) = q, for q in (0, 1).

    Three regions:
      Central:          |q - 0.5| <= 0.425
      Intermediate tail: r <= 5.0
      Extreme tail:      r > 5.0

    Followed by one Newton-Raphson refinement step.
    """
    if q <= 0.0:
        return float('-inf')
    if q >= 1.0:
        return float('inf')

    r = q - 0.5

    if abs(r) <= _SPLIT1:
        # ── Central region ──
        t = _CONST1 - r * r
        z = r * _rational(_A, _B, t)
    else:
        # ── Tail region ──
        if r < 0.0:
            tail_p = q
        else:
            tail_p = 1.0 - q

        # r = sqrt(-ln(tail_p)),  NOT sqrt(-2*ln(tail_p))
        r = _math.sqrt(-_math.log(tail_p))

        if r <= _SPLIT2:
            # Intermediate tail
            t = r - _CONST2
            z = _rational(_C, _D, t)
        else:
            # Extreme tail
            t = r - _SPLIT2
            z = _rational(_E, _F, t)

        if q < 0.5:
            z = -z

    # ── Newton-Raphson refinement ──
    # Use ndtr_sf(-z) for lower tail to avoid underflow
    if z < 0.0:
        phi_z = ndtr_sf(-z)
    else:
        phi_z = ndtr(z)

    pdf_z = _math.exp(-0.5 * z * z - _LOG2PI_HALF)

    if pdf_z > 0.0:
        err = phi_z - q
        z = z - err / pdf_z

    return z