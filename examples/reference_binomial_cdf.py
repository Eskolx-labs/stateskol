"""Core C: compare Binomial cdf, sf and ppf with scipy.stats.binom.

scipy is used ONLY here, as the trusted answer to compare with; the package
never uses it. If scipy is not installed the script prints SKIPPED and exits 0. Run from the repository root:  python examples/reference_binomial_cdf.py

Parameter mapping:  Binomial(n, p).cdf(k) <-> scipy.stats.binom(n, p).cdf(k)
                    .sf(k) <-> .sf(k)       .ppf(q) <-> .ppf(q)
Known difference:   scipy returns -1 for ppf(0); the package returns 0 (the
                    smallest value in the support). q = 0 is left out below.

Tolerance: relative error, per column of the table, with the allowance
    2e-14 + 5 * EPS * n * ln(n + 1)
for the log-gamma error of the starting pmf term (Core B). Core C's own
summation error is checked against exact integers in the tests, where it is
below 1.1e-15 for every n up to 1000.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    from scipy import stats
except ModuleNotFoundError:
    # CI and a clean install have no scipy. This script is an optional extra,
    # so it says so and passes. Run it where scipy is installed to compare.
    print("SKIPPED: scipy is not installed, so there is nothing to compare with.")
    sys.exit(0)

from stateskol.distributions.binomial import Binomial

EPS = 2.0 ** -52
ok_all = True
print("%6s %6s | %-10s %-10s | %-9s | %s" % ("n", "p", "worst cdf", "worst sf", "ppf same", "allowed"))
for n in (5, 50, 200, 1000, 10000):
    allowed = 2e-14 + 5 * EPS * n * math.log(n + 1)
    for p in (0.001, 0.1, 0.4, 0.5, 0.9, 0.999):
        mine, ref = Binomial(n, p), stats.binom(n, p)
        wc = ws = 0.0
        step = max(1, n // 80)
        for k in range(0, n + 1, step):
            for which, got, want in (("c", mine.cdf(k), ref.cdf(k)), ("s", mine.sf(k), ref.sf(k))):
                if want < 1e-300:
                    continue
                err = abs(got - want) / want
                if which == "c":
                    wc = max(wc, err)
                else:
                    ws = max(ws, err)
        qs = [i / 200 for i in range(1, 200)] + [0.999999, 1.0]
        same = sum(mine.ppf(q) == int(ref.ppf(q)) for q in qs)
        ok = wc <= allowed and ws <= allowed and same == len(qs)
        ok_all = ok_all and ok
        print("%6d %6.3f | %-10.1e %-10.1e | %3d of %-3d | %.1e %s" % (
            n, p, wc, ws, same, len(qs), allowed, "OK" if ok else "FAIL"))
print()
print("ALL COMPARISONS MATCH" if ok_all else "SOME COMPARISONS FAILED")
sys.exit(0 if ok_all else 1)