"""Tests for Normal, Week 7 Core B (density and moments).

Plain idea of each group:
  1  hand-worked values (done on paper, see the comments)
  2  shape facts: peak, symmetry, density can be > 1
  3  the area under the curve is 1, and the moments come out of it
  4  exact truth: compare with 60-digit arithmetic
  5  boundary pack: bad inputs, huge and tiny numbers
  6  the stand-ins (cdf, sf, ppf, rvs): only light checks, Numerics lanes test them hard
"""
import math

import pytest

from stateskol.normal import Normal, ParameterError, DomainError
from exact_normal import exact_pdf, rel_err

EPS = 2.0 ** -52


def pdf_tol(z):
    """Allowed relative error of pdf at standard score z (measured: worst case
    was 0.9 * (4*EPS + EPS*z*z), so this has a margin of 2)."""
    return 4 * EPS + 2 * EPS * z * z


def close(value, expected, z=0.0):
    return abs(value - expected) <= pdf_tol(z) * abs(expected)


# ------------------------------------------------------------------
# 1. Hand-worked values.
#    1/sqrt(2*pi) = 0.3989422804014327
#    Standard normal:   f(1) = e^(-1/2) * 0.39894... = 0.60653066 * 0.39894228 = 0.2419707...
#                       f(2) = e^(-2)   * 0.39894... = 0.13533528 * 0.39894228 = 0.0539909...
#                       f(3) = e^(-4.5) * 0.39894... = 0.01110900 * 0.39894228 = 0.0044318...
#    Shifted N(2, 3):   f(2) = 1/(3*sqrt(2*pi)) = 0.3989422804014327 / 3 = 0.13298...
#                       f(5): z = (5-2)/3 = 1, so f(5) = f_std(1) / 3 = 0.0806569...
#                       f(-1): z = -1, same value as f(5)
#    Narrow N(0, 0.1):  f(0) = 0.3989422804014327 / 0.1 = 3.989...  (bigger than 1!)
#    Digits below come from 60-digit arithmetic, rounded to a float.
# ------------------------------------------------------------------
HAND = [
    (0.0, 1.0, 0.0, 0.3989422804014327),
    (0.0, 1.0, 1.0, 0.24197072451914334),
    (0.0, 1.0, -1.0, 0.24197072451914334),
    (0.0, 1.0, 2.0, 0.05399096651318805),
    (0.0, 1.0, 3.0, 0.0044318484119380075),
    (2.0, 3.0, 2.0, 0.13298076013381088),
    (2.0, 3.0, 5.0, 0.08065690817304778),
    (2.0, 3.0, -1.0, 0.08065690817304778),
    (0.0, 0.1, 0.0, 3.989422804014327),
]


@pytest.mark.parametrize("loc,scale,x,expected", HAND)
def test_hand_worked_pdf(loc, scale, x, expected):
    z = (x - loc) / scale
    assert close(Normal(loc, scale).pdf(x), expected, z)


def test_default_is_standard_normal():
    n = Normal()
    assert (n.loc, n.scale) == (0.0, 1.0)
    assert close(n.pdf(0.0), 1 / math.sqrt(2 * math.pi))


# ------------------------------------------------------------------
# 2. Shape facts
# ------------------------------------------------------------------
def test_density_can_exceed_one_but_is_never_negative():
    n = Normal(0.0, 0.1)
    assert n.pdf(0.0) > 3.9
    assert all(Normal(1.0, 2.0).pdf(x) >= 0 for x in (-1e3, -5.0, 0.0, 1.0, 7.0, 1e3))


@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (2.0, 3.0), (-5.0, 0.5), (100.0, 25.0)])
def test_peak_is_at_loc_and_equals_one_over_scale_root_2pi(loc, scale):
    n = Normal(loc, scale)
    peak = n.pdf(loc)
    assert close(peak, 1 / (scale * math.sqrt(2 * math.pi)))
    for d in (0.01 * scale, 0.5 * scale, 2 * scale):
        assert peak > n.pdf(loc + d)
        assert peak > n.pdf(loc - d)


def test_symmetry_exact_when_steps_are_exact():
    """f(loc - d) == f(loc + d).  With loc = 2 and whole-number d the sums
    2 + d and 2 - d are exact in floating point, so equality is exact."""
    n = Normal(2.0, 3.0)
    for d in (0.5, 1.0, 1.25, 4.0, 9.0, 40.0):
        assert n.pdf(2.0 - d) == n.pdf(2.0 + d)
    s = Normal()
    for x in (0.1, 0.7, 1.9, 3.3, 8.8):
        assert s.pdf(-x) == s.pdf(x)


def test_symmetry_close_for_awkward_numbers():
    n = Normal(0.3, 1.7)
    for d in (0.1, 0.77, 2.9, 5.5):
        a, b = n.pdf(0.3 - d), n.pdf(0.3 + d)
        assert abs(a - b) <= 8 * EPS * max(a, b) * (1 + (d / 1.7) ** 2)


def test_scale_and_shift_rule():
    """f_{loc,scale}(x) = f_{0,1}(z) / scale."""
    std = Normal()
    for loc, scale in ((2.0, 3.0), (-4.0, 0.25), (10.0, 7.0)):
        n = Normal(loc, scale)
        for z in (-3.0, -0.5, 0.0, 1.5, 4.0):
            x = loc + z * scale
            assert abs(n.pdf(x) - std.pdf((x - loc) / scale) / scale) <= pdf_tol(z) * n.pdf(x)


def test_density_falls_as_you_move_away_from_the_centre():
    n = Normal(0.0, 1.0)
    values = [n.pdf(x / 10) for x in range(0, 120)]
    assert all(a > b for a, b in zip(values, values[1:]))


# ------------------------------------------------------------------
# 3. Area and moments, by adding up thin strips (Simpson's rule)
# ------------------------------------------------------------------
def simpson(f, a, b, n=4000):
    """Area under f from a to b with n (even) strips."""
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += f(a + i * h) * (4 if i % 2 else 2)
    return total * h / 3


CASES = [(0.0, 1.0), (2.0, 3.0), (-5.0, 0.5), (0.0, 0.1), (1000.0, 40.0)]


@pytest.mark.parametrize("loc,scale", CASES)
def test_total_area_is_one(loc, scale):
    n = Normal(loc, scale)
    area = simpson(n.pdf, loc - 12 * scale, loc + 12 * scale)
    assert abs(area - 1.0) < 1e-12


@pytest.mark.parametrize("loc,scale", CASES)
def test_mean_and_variance_from_the_density(loc, scale):
    n = Normal(loc, scale)
    a, b = loc - 12 * scale, loc + 12 * scale
    mean = simpson(lambda x: x * n.pdf(x), a, b)
    var = simpson(lambda x: (x - loc) ** 2 * n.pdf(x), a, b)
    assert abs(mean - n.mean()) <= 1e-10 * max(1.0, abs(loc))
    assert abs(var - n.var()) <= 1e-10 * n.var()


def test_the_68_95_997_rule_from_the_density():
    n = Normal(3.0, 2.0)
    for k, expected in ((1, 0.6826894921370859), (2, 0.9544997361036416), (3, 0.9973002039367398)):
        area = simpson(n.pdf, 3.0 - k * 2.0, 3.0 + k * 2.0)
        assert abs(area - expected) < 1e-12


@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (2.0, 3.0), (-7.5, 0.25), (1e6, 1e-3)])
def test_moments(loc, scale):
    n = Normal(loc, scale)
    assert n.mean() == loc
    assert n.var() == scale * scale
    assert n.std() == scale
    assert math.sqrt(n.var()) == pytest.approx(n.std(), abs=0, rel=2 * EPS)


def test_integers_are_accepted_and_stored_as_floats():
    n = Normal(2, 3)
    assert isinstance(n.loc, float) and isinstance(n.scale, float)
    assert isinstance(n.mean(), float) and isinstance(n.var(), float)
    assert n.var() == 9.0


# ------------------------------------------------------------------
# 4. Exact truth
# ------------------------------------------------------------------
@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (2.0, 3.0), (-50.0, 0.01), (1e5, 1e3), (0.0, 1e-5)])
def test_against_exact_arithmetic(loc, scale):
    n = Normal(loc, scale)
    for i in range(-380, 381, 7):
        z = i / 10
        x = loc + z * scale
        zz = (x - loc) / scale
        exact = exact_pdf(x, loc, scale)
        if exact < 1e-300:        # below this a float has fewer digits (subnormal): no fair comparison
            continue
        assert rel_err(n.pdf(x), exact) <= pdf_tol(zz), (loc, scale, x)


def test_far_tail_and_underflow():
    n = Normal()
    exact = exact_pdf(37.0, 0.0, 1.0)
    assert rel_err(n.pdf(37.0), exact) <= pdf_tol(37.0)       # about 1e-298, still a normal float
    assert n.pdf(40.0) == 0.0                                  # smaller than any float
    assert n.pdf(-40.0) == 0.0
    assert n.pdf(38.5) < 1e-300


# ------------------------------------------------------------------
# 5. Boundary pack
# ------------------------------------------------------------------
BAD_LOC = [math.nan, math.inf, -math.inf, "0", None, True, 1j, [1.0]]
BAD_SCALE = [0, 0.0, -1.0, -1e-300, math.nan, math.inf, -math.inf, "1", None, True, False, 1j]


@pytest.mark.parametrize("loc", BAD_LOC)
def test_bad_loc_refused(loc):
    with pytest.raises(ParameterError) as info:
        Normal(loc, 1.0)
    assert type(info.value).__name__ == "ParameterError"


@pytest.mark.parametrize("scale", BAD_SCALE)
def test_bad_scale_refused(scale):
    with pytest.raises(ParameterError):
        Normal(0.0, scale)


def test_parameter_error_is_a_value_error():
    with pytest.raises(ValueError):
        Normal(0.0, 0.0)


@pytest.mark.parametrize("x", [math.nan, "1", None, True, 1j, [1.0]])
def test_bad_x_refused(x):
    with pytest.raises(DomainError):
        Normal().pdf(x)


def test_infinite_x_has_zero_density():
    n = Normal(3.0, 2.0)
    assert n.pdf(math.inf) == 0.0
    assert n.pdf(-math.inf) == 0.0


def test_huge_x_and_overflow_in_the_difference():
    assert Normal().pdf(1e308) == 0.0
    assert Normal(-1e308, 1.0).pdf(1e308) == 0.0     # x - loc overflows to inf
    assert Normal(1e308, 1e307).pdf(1e308) > 0       # still fine at the centre


def test_integer_x_is_fine():
    assert Normal().pdf(0) == Normal().pdf(0.0)


def test_extreme_scales():
    wide = Normal(0.0, 1e300)
    assert wide.pdf(0.0) == pytest.approx(0.3989422804014327e-300, abs=0, rel=1e-15)
    assert wide.var() == math.inf                    # 1e600 is outside the float range
    narrow = Normal(0.0, 1e-200)
    assert narrow.var() == 0.0                       # 1e-400 underflows
    assert narrow.pdf(0.0) == pytest.approx(0.3989422804014327e200, abs=0, rel=1e-15)
    assert Normal(0.0, 1e-320).pdf(0.0) == math.inf  # peak bigger than any float
    assert Normal(0.0, 1e-300).pdf(0.0) == pytest.approx(0.3989422804014327e300, abs=0, rel=1e-15)


def test_pdf_does_not_change_the_object():
    n = Normal(1.0, 2.0)
    n.pdf(3.0)
    assert (n.loc, n.scale) == (1.0, 2.0)


# ------------------------------------------------------------------
# 6. Stand-ins: light checks only
# ------------------------------------------------------------------
def test_cdf_sf_basic():
    n = Normal(2.0, 3.0)
    assert n.cdf(2.0) == 0.5 and n.sf(2.0) == 0.5
    for x in (-10.0, -1.0, 2.0, 5.0, 20.0):
        assert abs(n.cdf(x) + n.sf(x) - 1.0) <= 2.3e-16
    assert n.cdf(-1e9) == 0.0 and n.sf(1e9) == 0.0


def test_sf_is_not_one_minus_cdf():
    """At z = 10 the true tail is 7.6198530241605255e-24; 1 - cdf gives 0.0."""
    n = Normal()
    assert 1.0 - n.cdf(10.0) == 0.0
    assert n.sf(10.0) == pytest.approx(7.6198530241605255e-24, abs=0, rel=1e-13)


def test_cdf_hand_values():
    n = Normal()
    assert n.cdf(1.0) == pytest.approx(0.8413447460685429, abs=0, rel=1e-14)
    assert n.cdf(-1.0) == pytest.approx(0.15865525393145707, abs=0, rel=1e-14)
    assert n.cdf(1.96) == pytest.approx(0.9750021048517795, abs=0, rel=1e-14)


def test_ppf_basic_and_round_trip_in_the_middle():
    n = Normal(2.0, 3.0)
    assert n.ppf(0.5) == pytest.approx(2.0, abs=1e-12)
    assert Normal().ppf(0.975) == pytest.approx(1.959963984540054, abs=0, rel=1e-12)
    assert Normal().ppf(0.0) == -math.inf and Normal().ppf(1.0) == math.inf
    for z in (-3.0, -1.0, 0.0, 0.5, 2.0, 3.0):
        x = 2.0 + 3.0 * z
        assert n.ppf(n.cdf(x)) == pytest.approx(x, abs=1e-9)


@pytest.mark.parametrize("q", [-0.1, 1.1, math.nan, "0.5", None, True, math.inf])
def test_ppf_bad_q(q):
    with pytest.raises(DomainError):
        Normal().ppf(q)


def test_rvs():
    n = Normal(5.0, 2.0)
    assert n.rvs(5, seed=1) == n.rvs(5, seed=1)
    assert n.rvs(5, seed=1) != n.rvs(5, seed=2)
    assert n.rvs(0) == [] and len(n.rvs()) == 1 and len(n.rvs(7, seed=0)) == 7
    for bad in (-1, 2.5, "3", None, True):
        with pytest.raises(DomainError):
            n.rvs(bad)
    xs = n.rvs(20000, seed=42)
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    assert abs(mean - 5.0) < 5 * 2.0 / math.sqrt(20000)
    assert abs(var - 4.0) < 0.2


def test_scipy_parity():
    stats = pytest.importorskip("scipy.stats")
    for loc, scale in ((0.0, 1.0), (2.0, 3.0), (-5.0, 0.5)):
        n, ref = Normal(loc, scale), stats.norm(loc, scale)
        for z in (-6, -3, -1, 0, 0.5, 2, 5):
            x = loc + z * scale
            assert n.pdf(x) == pytest.approx(ref.pdf(x), abs=0, rel=1e-14)
        assert n.mean() == ref.mean() and n.var() == pytest.approx(ref.var(), abs=0, rel=1e-15)