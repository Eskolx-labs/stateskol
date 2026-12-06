"""Core C tests: Binomial cdf, sf and ppf.

Two kinds of check, kept apart on purpose:
  * ORACLE tests feed the code the correctly rounded exact pmf as the starting
    term, so any error left over belongs to Core C (the summation and search).
  * REAL tests use Core B's pmf; their tolerance has to allow for the log-gamma
    error of the starting term, which grows with n (see anchor_tol).
Truth comes from exact integer arithmetic (tests/exact_tables.py), never from
scipy; scipy is only the reference check at the end.
"""
import math
import random
from fractions import Fraction

import pytest

from exact_tables import exact_tables, rel_err
from stateskol.distributions.binomial import (
    Binomial, DomainError, _ppf_binary_search, _tail_sum)

EPS = 2.0 ** -52


def anchor_tol(n):
    """Allowed relative error with the real pmf: the log-gamma terms are about
    n * ln(n) in size, each carrying a rounding error of EPS / 2 of their size.
    Floor 2e-14 for small n. Measured worst case is about 40 percent of this."""
    return 2e-14 + 5 * EPS * n * math.log(n + 1)


class Oracle(Binomial):
    """Binomial whose pmf is the exact pmf rounded once to a float."""
    def pmf(self, k):
        if isinstance(k, bool) or k < 0 or k > self.n or k != int(k):
            return 0.0
        return float(exact_tables(self.n, self.p)[0][int(k)])


GRID_SMALL = [(n, p) for n in (1, 2, 5, 10, 50, 200)
              for p in (0.001, 0.1, 0.4, 0.5, 0.9, 0.999)]
GRID_ALL = [(n, p) for n in (0, 1, 2, 5, 10, 50, 200, 1000)
            for p in (0.0, 0.001, 0.1, 0.4, 0.5, 0.9, 0.999, 1.0)]
TINY = Fraction(1, 10 ** 300)   # below this the float answer is 0.0 (underflow), not an error


# ---------------------------------------------------------------- hand-worked
HAND_PMF = [0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024]
HAND_CDF = [0.07776, 0.33696, 0.68256, 0.91296, 0.98976, 1.0]
HAND_SF = [0.92224, 0.66304, 0.31744, 0.08704, 0.01024, 0.0]


def test_hand_worked_table_n5_p04():
    # By hand: P(X=k) = C(5,k) * 0.4^k * 0.6^(5-k); cdf is the running total.
    b = Binomial(5, 0.4)
    for k in range(6):
        assert b.cdf(k) == pytest.approx(HAND_CDF[k], abs=1e-15)
        assert b.sf(k) == pytest.approx(HAND_SF[k], abs=1e-15)
    assert sum(HAND_PMF) == pytest.approx(1.0, abs=1e-15)


def test_hand_worked_quantiles_n5_p04():
    b = Binomial(5, 0.4)
    # smallest k with cdf(k) >= q, from the table above. A q typed exactly on a
    # jump (0.68256) is within one rounding step of it, because the float 0.4 is
    # not exactly 2/5, so each jump is tested with a margin on both sides.
    cases = [(0.0, 0), (0.05, 0), (0.0777, 0), (0.07777, 1), (0.33, 1), (0.34, 2),
             (0.5, 2), (0.68255, 2), (0.68257, 3), (0.9, 3), (0.9129, 3), (0.9130, 4),
             (0.92, 4), (0.98975, 4), (0.98977, 5), (0.99, 5), (1.0, 5)]
    for q, expected in cases:
        assert b.ppf(q) == expected, q


# ------------------------------------------------------------- boundary pack
def test_n_zero():
    b = Binomial(0, 0.3)
    assert b.cdf(0) == 1.0 and b.sf(0) == 0.0 and b.cdf(-1) == 0.0 and b.sf(-1) == 1.0
    assert b.ppf(0.0) == 0 and b.ppf(0.5) == 0 and b.ppf(1.0) == 0


def test_p_zero_all_mass_at_zero():
    b = Binomial(7, 0.0)
    assert b.cdf(0) == 1.0 and b.sf(0) == 0.0 and b.cdf(-1) == 0.0
    assert b.ppf(0.3) == 0 and b.ppf(1.0) == 0


def test_p_one_all_mass_at_n():
    b = Binomial(7, 1.0)
    assert b.cdf(6) == 0.0 and b.sf(6) == 1.0 and b.cdf(7) == 1.0 and b.sf(7) == 0.0
    assert b.ppf(0.3) == 7 and b.ppf(1.0) == 7 and b.ppf(0.0) == 0


def test_k_outside_support():
    b = Binomial(10, 0.3)
    assert b.cdf(-1) == 0.0 and b.sf(-1) == 1.0
    assert b.cdf(10) == 1.0 and b.sf(10) == 0.0
    assert b.cdf(11) == 1.0 and b.sf(11) == 0.0
    assert b.cdf(-math.inf) == 0.0 and b.cdf(math.inf) == 1.0
    assert b.sf(-math.inf) == 1.0 and b.sf(math.inf) == 0.0


def test_non_integer_k_uses_the_floor():
    b = Binomial(10, 0.3)
    assert b.cdf(2.5) == b.cdf(2) and b.sf(2.5) == b.sf(2)
    assert b.cdf(2.999999) == b.cdf(2) and b.cdf(-0.5) == 0.0
    assert b.cdf(2.0) == b.cdf(2)


@pytest.mark.parametrize("bad", [math.nan, True, "3", None, [1]])
def test_bad_k_raises_domain_error(bad):
    b = Binomial(10, 0.3)
    for call in (b.cdf, b.sf):
        with pytest.raises(DomainError):
            call(bad)


@pytest.mark.parametrize("bad", [-0.1, 1.0000001, 2, -1, math.nan, math.inf, True, "0.5", None])
def test_q_outside_unit_interval_raises_domain_error(bad):
    with pytest.raises(DomainError):
        Binomial(10, 0.3).ppf(bad)


def test_ppf_ends():
    b = Binomial(10, 0.3)
    assert b.ppf(0) == 0 and b.ppf(1) == 10 and b.ppf(1.0) == 10
    assert isinstance(b.ppf(0.5), int)


@pytest.mark.parametrize("n,p", [(50, 0.001), (200, 0.5), (1000, 0.4), (10000, 0.5), (10000, 0.999)])
def test_ppf_of_one_is_n_even_when_cdf_rounds_to_one_early(n, p):
    b = Binomial(n, p)
    assert b.cdf(n - 1) == 1.0 or b.cdf(n - 1) > 0.999   # the float cdf has saturated
    assert b.ppf(1.0) == n and b.ppf(1) == n


def test_ppf_of_one_when_p_is_zero():
    assert Binomial(50, 0.0).ppf(1.0) == 0


def test_error_names_match_the_contract():
    # the temporary class names must match errors.py, so the tests survive the swap
    with pytest.raises(ValueError) as info:
        Binomial(3, 0.5).ppf(2.0)
    assert type(info.value).__name__ == "DomainError"


# --------------------------------------------------- order and complement laws
@pytest.mark.parametrize("n,p", GRID_ALL)
def test_cdf_non_decreasing_sf_non_increasing(n, p):
    b = Binomial(n, p)
    c = [b.cdf(k) for k in range(-1, n + 2)]
    s = [b.sf(k) for k in range(-1, n + 2)]
    assert all(0.0 <= x <= 1.0 for x in c + s)
    assert all(c[i] <= c[i + 1] for i in range(len(c) - 1)), "cdf went down"
    assert all(s[i] >= s[i + 1] for i in range(len(s) - 1)), "sf went up"
    assert c[0] == 0.0 and c[-1] == 1.0 and s[0] == 1.0 and s[-1] == 0.0


@pytest.mark.parametrize("n,p", GRID_ALL)
def test_cdf_plus_sf_is_one(n, p):
    b = Binomial(n, p)
    for k in range(0, n + 1):
        assert abs(b.cdf(k) + b.sf(k) - 1.0) <= 2.3e-16


def test_monotone_on_a_large_n():
    b = Binomial(10000, 0.5)
    c = [b.cdf(k) for k in range(0, 10001, 7)]
    assert all(c[i] <= c[i + 1] for i in range(len(c) - 1))


# --------------------------------------------------------- the survival trap
def test_sf_in_the_far_tail_is_not_one_minus_cdf():
    b = Binomial(200, 0.5)
    exact = float(sum(math.comb(200, j) for j in range(181, 201)) / Fraction(2 ** 200))
    assert 1.0 - b.cdf(180) == 0.0               # what the subtraction gives: nothing
    assert b.sf(180) > 0.0                        # the tail sum keeps it
    assert b.sf(180) == pytest.approx(exact, rel=anchor_tol(200))


def test_sf_far_tail_n1000():
    b = Binomial(1000, 0.5)
    exact = float(sum(math.comb(1000, j) for j in range(901, 1001)) / Fraction(2 ** 1000))
    assert exact > 0.0 and b.sf(900) == pytest.approx(exact, rel=anchor_tol(1000))


def test_underflow_gives_zero_not_an_error():
    b = Binomial(10000, 0.5)
    assert b.cdf(0) == 0.0 and b.sf(0) == 1.0     # 0.5 ** 10000 is below float range
    assert b.sf(9999) == 0.0 and b.cdf(9999) == 1.0


def test_very_large_n_runs_and_is_sane():
    b = Binomial(10 ** 6, 0.5)
    assert 0.5 < b.cdf(500000) < 0.501
    assert b.cdf(500000) + b.sf(500000) == pytest.approx(1.0, abs=2.3e-16)


# --------------------------------------------- Core C alone, against exact truth
@pytest.mark.parametrize("n,p", GRID_SMALL)
def test_oracle_cdf_sf_match_exact_to_1e14(n, p):
    """With an exact starting term, cdf and sf are within 1e-14 relative."""
    b = Oracle(n, p)
    pmf, cdf, sf = exact_tables(n, p)
    for k in range(0, n + 1):
        for got, exact in ((b.cdf(k), cdf[k]), (b.sf(k), sf[k])):
            if exact < TINY:
                assert 0.0 <= got <= 1e-290        # zero or a denormal: no digits to compare
            else:
                assert rel_err(got, exact) <= 1e-14, (n, p, k)


@pytest.mark.parametrize("n,p", GRID_SMALL + [(1000, 0.5), (1000, 0.1), (1000, 0.999)])
def test_real_cdf_sf_match_exact_within_anchor_tolerance(n, p):
    """With Core B's pmf the error is the pmf error. See anchor_tol."""
    b = Binomial(n, p)
    pmf, cdf, sf = exact_tables(n, p)
    step = max(1, n // 100)
    for k in list(range(0, n + 1, step)) + [n]:
        for got, exact in ((b.cdf(k), cdf[k]), (b.sf(k), sf[k])):
            if exact < TINY:
                continue
            assert rel_err(got, exact) <= anchor_tol(n), (n, p, k)


# ------------------------------------------------------------------ ppf laws
@pytest.mark.parametrize("n,p", [g for g in GRID_ALL if 0.0 < g[1] < 1.0 and g[0] >= 1])
def test_round_trip_ppf_of_cdf(n, p):
    b = Binomial(n, p)
    for k in range(0, n + 1):
        c = b.cdf(k)
        r = b.ppf(c)
        if c == 1.0:                                  # saturated: ppf(1) is n by definition
            assert r == n
            continue
        assert r <= k and b.cdf(r) == c               # never overshoots, lands on the same step
        if k == 0 or b.cdf(k - 1) < c:                # a real jump at k: exact round trip
            assert r == k


@pytest.mark.parametrize("n,p", [g for g in GRID_ALL if g[0] >= 1])
def test_ppf_definition_on_random_q(n, p):
    """k = ppf(q) is the smallest k with cdf(k) >= q."""
    b = Binomial(n, p)
    rnd = random.Random(n * 1000 + int(p * 1000))
    for _ in range(60):
        q = rnd.random()
        k = b.ppf(q)
        assert 0 <= k <= n and b.cdf(k) >= q
        assert k == 0 or b.cdf(k - 1) < q


def test_ppf_equals_a_linear_search_on_small_n():
    for n, p in GRID_SMALL:
        b = Binomial(n, p)
        for i in range(0, 101):
            q = i / 100
            expected = next((k for k in range(n + 1) if b.cdf(k) >= q), n)
            if q == 1.0:
                expected = n                          # the float cdf saturates early; see ppf
            assert b.ppf(q) == expected, (n, p, q)


def test_ppf_is_non_decreasing_in_q():
    b = Binomial(200, 0.3)
    r = [b.ppf(i / 500) for i in range(501)]
    assert all(r[i] <= r[i + 1] for i in range(500))


def test_binary_search_calls_cdf_about_log2_n_times():
    calls = []
    b = Binomial(1000, 0.5)
    def counting(k):
        calls.append(k)
        return b.cdf(k)
    assert _ppf_binary_search(counting, 0, 1000, 0.5) in (499, 500)
    assert len(calls) <= 11            # ceil(log2(1001)) = 10, one spare


# ------------------------------------------------------- the small helper
def test_tail_sum_geometric():
    total = _tail_sum(1.0, lambda i: 0.5, 2000)
    assert total == pytest.approx(2.0, rel=1e-15)


def test_tail_sum_one_step_and_short_run():
    assert _tail_sum(0.25, lambda i: 0.5, 1) == 0.25
    assert _tail_sum(0.25, lambda i: 0.5, 2) == 0.375


# ---------------------------------------------------------- scipy reference
def test_scipy_parity():
    st = pytest.importorskip("scipy.stats")
    worst = {"cdf": 0.0, "sf": 0.0}
    for n, p in GRID_SMALL + [(1000, 0.5), (1000, 0.1)]:
        b, ref = Binomial(n, p), st.binom(n, p)
        for k in range(0, n + 1, max(1, n // 50)):
            for name, got, want in (("cdf", b.cdf(k), ref.cdf(k)), ("sf", b.sf(k), ref.sf(k))):
                if want < 1e-300:
                    continue
                worst[name] = max(worst[name], abs(got - want) / want)
        for q in (0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999):
            assert b.ppf(q) == int(ref.ppf(q)), (n, p, q)
    assert worst["cdf"] <= anchor_tol(1000) and worst["sf"] <= anchor_tol(1000)