"""Reference check for Week 4: stateskol vs NumPy and SciPy.

NumPy and SciPy are used ONLY here, as a check, never as the method.
Run: python examples/reference_check_week4.py   (needs numpy and scipy)
Exit code 0 = every comparison within tolerance; 1 = at least one failed.

Parameter mapping:
  skewness(bias=...)          <-> scipy.stats.skew(bias=...)
  kurtosis(fisher=, bias=)    <-> scipy.stats.kurtosis(fisher=, bias=)
  histogram_bins(FD)          <-> numpy.histogram_bin_edges(bins="fd")
  covariance(ddof=)           <-> numpy.cov(ddof=)
  pearson_r                   <-> numpy.corrcoef
Tolerances: rel 1e-12 for bin edges, covariance, correlation (a few operations);
rel 1e-10 for skewness and kurtosis (sums of cubes and fourth powers accumulate
slightly more rounding error).
"""
import sys

import numpy as np
from scipy import stats

from stateskol.descriptive import (
    frequency_table, histogram_bins, skewness, kurtosis, covariance, pearson_r,
)

rng = np.random.default_rng(42)
DATA = rng.normal(10, 3, 200).tolist()
X = rng.normal(0, 1, 100).tolist()
Y = (0.6 * np.array(X) + rng.normal(0, 1, 100)).tolist()

failures = 0


def check(label, ours, theirs, rel):
    global failures
    ok = abs(ours - theirs) <= rel * max(1.0, abs(theirs))
    print(f"{'ok  ' if ok else 'FAIL'} {label}: ours={ours!r} reference={theirs!r}")
    if not ok:
        failures += 1


# bin edges and counts
edges = histogram_bins(DATA)
ref_edges = np.histogram_bin_edges(DATA, bins="fd")
check("FD bin count", len(edges), len(ref_edges), 0)
for i, (a, b) in enumerate(zip(edges, ref_edges)):
    check(f"FD edge {i}", a, float(b), 1e-12)
table = frequency_table(DATA)
ref_counts, _ = np.histogram(DATA, bins=np.array(table.edges))
check("table counts equal", float(table.counts == ref_counts.tolist()), 1.0, 0)

# shape
for bias in (True, False):
    check(f"skew bias={bias}", skewness(DATA, bias=bias), float(stats.skew(DATA, bias=bias)), 1e-10)
    for fisher in (True, False):
        check(f"kurtosis bias={bias} fisher={fisher}",
              kurtosis(DATA, fisher=fisher, bias=bias),
              float(stats.kurtosis(DATA, fisher=fisher, bias=bias)), 1e-10)

# association
for ddof in (0, 1):
    check(f"cov ddof={ddof}", covariance(X, Y, ddof=ddof), float(np.cov(X, Y, ddof=ddof)[0, 1]), 1e-12)
check("pearson r", pearson_r(X, Y), float(np.corrcoef(X, Y)[0, 1]), 1e-12)

# shifted magnitude: exact covariance is 10/3
SX = [1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4]
SY = [1e9 + 2, 1e9 + 4, 1e9 + 6, 1e9 + 8]
check("shifted cov (exact 10/3)", covariance(SX, SY), 10 / 3, 1e-12)

print("ALL OK" if failures == 0 else f"{failures} comparison(s) FAILED")
sys.exit(1 if failures else 0)