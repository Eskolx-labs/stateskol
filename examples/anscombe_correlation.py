"""Sunday demonstration: where Pearson r misleads. Run: python examples/anscombe_correlation.py"""
from stateskol.descriptive import pearson_r

# 1) Deterministic non-linear relationship, r ~ 0:  y = x^2 on [-3, 3]
xs = [i / 10 for i in range(-30, 31)]
ys = [v * v for v in xs]
print(f"y = x^2 on [-3, 3]:  r = {pearson_r(xs, ys):+.6f}   (y is fully determined by x!)")

# 2) Leverage point: ten points with r ~ 0, then ONE extra point
bx = [-2, -1, 0, 1, 2, -2, -1, 1, 2, 0]
by = [1, -1, 0, 1, -1, -1, 1, -1, 1, 0]
print(f"10 points:            r = {pearson_r(bx, by):+.4f}")
print(f"+ one point (100,100): r = {pearson_r(bx + [100], by + [100]):+.4f}")

# 3) Anscombe's quartet: four different shapes, same r
Q = {
 "I":   ([10,8,13,9,11,14,6,4,12,7,5], [8.04,6.95,7.58,8.81,8.33,9.96,7.24,4.26,10.84,4.82,5.68]),
 "II":  ([10,8,13,9,11,14,6,4,12,7,5], [9.14,8.14,8.74,8.77,9.26,8.10,6.13,3.10,9.13,7.26,4.74]),
 "III": ([10,8,13,9,11,14,6,4,12,7,5], [7.46,6.77,12.74,7.11,7.81,8.84,6.08,5.39,8.15,6.42,5.73]),
 "IV":  ([8,8,8,8,8,8,8,19,8,8,8],     [6.58,5.76,7.71,8.84,8.47,7.04,5.25,12.50,5.56,7.91,6.89]),
}
for name, (x, y) in Q.items():
    print(f"Anscombe {name:>3}: r = {pearson_r(x, y):.3f}")
print("Same r, four different pictures. Always plot the pairs.")