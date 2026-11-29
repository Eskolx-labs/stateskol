"""Reference check for Weeks 1-3: stateskol vs NumPy.

NumPy is used ONLY here, as a check, never as the method.
Run: python examples/reference_check.py   (needs numpy)
Any mismatch raises AssertionError, so a non-zero exit code means a failure.
"""
import numpy as np

from stateskol.descriptive import (
    mean, variance, median, quantile, iqr, variance_welford, std,
    count, minimum, maximum, data_range, value_counts, histogram_counts, mode,
)

TOL = 1e-12
DATA = [70, 85, 85, 90, 100]
MEDIAN_CASES = ([7, 1, 5], [4, 1, 3, 2], DATA)

# mean and variance (sample, ddof=1)
print("mean", mean(DATA), np.mean(DATA))
print("variance", variance(DATA), np.var(DATA, ddof=1))
assert abs(mean(DATA) - np.mean(DATA)) < TOL
assert abs(variance(DATA) - np.var(DATA, ddof=1)) < TOL
print("matches numpy within", TOL)

# median
for d in MEDIAN_CASES:
    print("median", median(d), np.median(d))
    assert abs(median(d) - np.median(d)) < TOL
print("median matches numpy within", TOL)

# quantile and IQR (linear interpolation, NumPy's default)
for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1):
    assert abs(quantile(DATA, q) - np.quantile(DATA, q)) < TOL
q_data = [1, 2, 3, 4]
assert abs(iqr(q_data) - (np.quantile(q_data, 0.75) - np.quantile(q_data, 0.25))) < TOL
print("quantile and iqr match numpy (linear method) within", TOL)

# Welford on large-mean data
big = [1e9 + 1, 1e9 + 2, 1e9 + 3]
assert abs(variance_welford(big) - np.var(big, ddof=1)) < TOL
print("welford matches numpy on large-mean data within", TOL)

# standard deviation (sample)
assert abs(std(DATA) - np.std(DATA, ddof=1)) < TOL
print("std matches numpy within", TOL)

# count, min, max, range
for d in MEDIAN_CASES:
    assert count(d) == len(d)
    assert minimum(d) == np.min(d)
    assert maximum(d) == np.max(d)
    assert data_range(d) == np.ptp(d)
print("count, min, max, range match numpy")

# value_counts (renamed from the Week 1 frequency_table)
vc_data = [1, 2, 2, 3, 3, 3]
vals, cnts = np.unique(vc_data, return_counts=True)
assert [(v, c) for v, c, r in value_counts(vc_data)] == list(zip(vals.tolist(), cnts.tolist()))
print("value_counts matches numpy")

# histogram_counts, with explicit edges and with default edges
h_data = [0, 1, 2, 2, 3, 4, 5, 6]
e, c = histogram_counts(h_data, [0, 2, 4, 6])
assert c == np.histogram(h_data, bins=e)[0].tolist()
e, c = histogram_counts(h_data)
assert c == np.histogram(h_data, bins=e)[0].tolist()
print("histogram_counts matches numpy, edges:", e, "counts:", c)

# mode, including ties
mode_cases = [
    ([1, 2, 2, 3], {2}),
    ([4, 4, 4], {4}),
    ([5, 1, 1, 5, 9], {1, 5}),
]
for m_data, expected in mode_cases:
    assert set(mode(m_data)) == expected
print("mode matches expected results, including tied modes")