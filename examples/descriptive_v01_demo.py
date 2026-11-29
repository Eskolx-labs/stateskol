"""Clean-environment demo of the Descriptive v0.1 RC. Run: python examples/descriptive_v01_demo.py"""
from stateskol.descriptive import (frequency_table, histogram_bins, skewness, kurtosis,
                                   covariance, pearson_r, bivariate_online_update, paired_audit)
from stateskol.errors import DegenerateBinError, ZeroVarianceError, DimensionMismatchError

data = [2, 4, 4, 4, 5, 5, 7, 9]
print("FD bins:", histogram_bins(data))
t = frequency_table(data)
print("counts:", t.counts, "cumulative:", t.cumulative)
print("skewness (G1):", round(skewness(data), 6), " excess kurtosis (G2):", round(kurtosis(data), 6))

x = [1, 2, None, 4, 5]
y = [2.1, 3.9, 6.2, None, 9.8]
print("paired audit:", paired_audit(x, y))
print("cov:", round(covariance(x, y), 6), " r:", round(pearson_r(x, y), 6))

big_x = [1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4]
big_y = [1e9 + 2, 1e9 + 4, 1e9 + 6, 1e9 + 8]
print("shifted 1e9 cov:", covariance(big_x, big_y), " (exact 3.3333333333333335)")
print("online state n:", bivariate_online_update(big_x, big_y).n)

for label, call in [("IQR=0", lambda: histogram_bins([5, 5, 5, 5, 5, 9, 1])),
                    ("zero variance", lambda: pearson_r([1, 1, 1], [1, 2, 3])),
                    ("length mismatch", lambda: covariance([1, 2, 3], [1, 2]))]:
    try:
        call()
    except (DegenerateBinError, ZeroVarianceError, DimensionMismatchError) as e:
        print(f"refused ({label}): {type(e).__name__}")