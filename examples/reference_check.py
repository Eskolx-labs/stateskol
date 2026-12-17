
from math import isclose

import numpy as np
import pandas as pd

from stateskol.descriptive import mean, median


datasets = {
    "ordinary": [1.25, 2.5, 3.75, 4.0],
    "negative_positive": [-10.0, 0.0, 10.0],
    "floating_point": [0.1, 0.2, 0.3, 0.4],
}

REL_TOL = 1e-12
ABS_TOL = 1e-12


for name, data in datasets.items():
    stateskol_mean = mean(data)
    numpy_mean = float(np.mean(data))
    pandas_mean = float(pd.Series(data).mean())

    stateskol_median = median(data)
    numpy_median = float(np.median(data))
    pandas_median = float(pd.Series(data).median())

    assert isclose(
        stateskol_mean, numpy_mean,
        rel_tol=REL_TOL, abs_tol=ABS_TOL
    )
    assert isclose(
        stateskol_mean, pandas_mean,
        rel_tol=REL_TOL, abs_tol=ABS_TOL
    )
    assert isclose(
        stateskol_median, numpy_median,
        rel_tol=REL_TOL, abs_tol=ABS_TOL
    )
    assert isclose(
        stateskol_median, pandas_median,
        rel_tol=REL_TOL, abs_tol=ABS_TOL
    )

    print(f"{name}: PASS")

print("All reference comparisons passed.")
