"""Compare Normal (pdf and moments) with scipy.stats.norm.

scipy is only a referee here, never the method.  If scipy is not installed
(for example on GitHub CI) the script says so and exits normally.

Run:  python examples/reference_normal.py
"""
import math
import sys

try:
    from scipy import stats
except ImportError:
    print("SKIPPED: scipy is not installed, so there is nothing to compare with.")
    sys.exit(0)

from stateskol.normal import Normal

EPS = 2.0 ** -52
worst = 0.0
print("loc    scale    z      pdf (ours)             pdf (scipy)            rel diff")
for loc, scale in ((0.0, 1.0), (2.0, 3.0), (-5.0, 0.5), (0.0, 0.1), (1e4, 250.0)):
    ours, ref = Normal(loc, scale), stats.norm(loc, scale)
    for z in (-8, -3, -1, 0, 0.5, 2, 5, 10):
        x = loc + z * scale
        a, b = ours.pdf(x), ref.pdf(x)
        diff = abs(a - b) / b if b else 0.0
        worst = max(worst, diff / (4 * EPS + 2 * EPS * z * z))
        print("%-6g %-8g %-6g %-22.16g %-22.16g %.1e" % (loc, scale, z, a, b, diff))
    assert ours.mean() == ref.mean()
    assert abs(ours.var() - ref.var()) <= 1e-15 * ref.var()
    assert abs(ours.std() - ref.std()) <= 1e-15 * ref.std()

print("\nworst difference, as a fraction of the allowed error: %.2f" % worst)
if worst > 1.0:
    print("MISMATCH")
    sys.exit(1)
print("ALL COMPARISONS MATCH")