"""Where Pearson r lies, shown with nothing installed but the package.

Run from the repository root:

    pip install -e . --no-deps
    python examples/association_demo.py

Two cases from the week 4 brief. A curve that r calls unrelated, and a cloud
that one point turns into a strong line. Then the refusals r must make.
"""

from stateskol import (
    DimensionMismatchError,
    ZeroVarianceError,
    covariance,
    paired_audit,
    pearson_r,
)


def dots(xs, ys, width=21, height=9):
    """A rough text scatter plot, so the shape is seen next to the number."""
    lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
    grid = [[" "] * width for _ in range(height)]
    for a, b in zip(xs, ys):
        col = round((a - lo_x) / (hi_x - lo_x) * (width - 1))
        row = round((b - lo_y) / (hi_y - lo_y) * (height - 1))
        grid[height - 1 - row][col] = "o"
    return "\n".join("  |" + "".join(line) for line in grid) + "\n  +" + "-" * width


print("1. y = x**2: y is fully decided by x")
xs = [-3, -2, -1, 0, 1, 2, 3]
ys = [v * v for v in xs]
print(dots(xs, ys))
print("  pearson_r = {}\n".format(pearson_r(xs, ys)))

print("2. a square grid with no trend, then one far point")
xs = [1, 1, 1, 2, 2, 2, 3, 3, 3]
ys = [1, 2, 3, 1, 2, 3, 1, 2, 3]
print("  nine points        pearson_r = {}".format(pearson_r(xs, ys)))
xs, ys = xs + [20], ys + [20]
print(dots(xs, ys))
print("  plus (20, 20)      pearson_r = {:.3f}\n".format(pearson_r(xs, ys)))

print("3. shifted by 1e9, where the textbook formula loses every digit")
x = [1e9 + v for v in (1, 2, 3, 4)]
y = [1e9 + v for v in (2, 4, 6, 8)]
n = len(x)
naive = (sum(a * b for a, b in zip(x, y)) - sum(x) * sum(y) / n) / (n - 1)
print("  naive covariance   {}".format(naive))
print("  covariance         {}".format(covariance(x, y)))
print("  pearson_r          {}\n".format(pearson_r(x, y)))

print("4. refusals")
print("  paired_audit       {}".format(paired_audit([1, None, 3, 4], [2, 5, float("nan"), 8])))
for label, args, error in (
    ("lengths 3 and 2", ([1, 2, 3], [1, 2]), DimensionMismatchError),
    ("constant y", ([1, 2, 3], [7, 7, 7]), ZeroVarianceError),
):
    try:
        pearson_r(*args)
    except error as err:
        print("  {:<18} {}: {}".format(label, type(err).__name__, err))
    else:
        raise SystemExit("{} was not refused".format(label))
