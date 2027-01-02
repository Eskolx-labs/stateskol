# Distribution interface, Bernoulli, and Binomial (Week 5)

This document is the in-repository contract note for Week 5. It records the
interface frozen in `src/stateskol/distributions/`, how it encodes
Kolmogorov's axioms, the numerical method, and the hand-worked audit required
by the brief. The public vault notes and tldraw diagrams live in
[Eskolx-labs/Eskolx-Open-Knowledge](https://github.com/Eskolx-labs/Eskolx-Open-Knowledge);
this file is the copy that stays with the code.

## Scope

Week 5 adds:

- `src/stateskol/errors.py`: adds `ParameterError` and `SupportError` to the
  existing Week 2-4 error taxonomy alongside `DomainError` (all subclasses of
  `ValueError`); no existing error class is removed or renamed.
- `src/stateskol/distributions/base.py`: abstract `Distribution`.
- `src/stateskol/distributions/discrete.py`: abstract `DiscreteDistribution`.
- `src/stateskol/distributions/bernoulli.py`: `Bernoulli(p)`.
- `src/stateskol/distributions/binomial.py`: `Binomial(n, p)`.

Act I (`src/stateskol/descriptive.py` and its tests) is untouched and remains
frozen. Week 5 deliberately does **not** add combinatorial puzzle solvers,
Bayes networks, continuous distributions, Poisson/Negative Binomial families,
or hypothesis tests.

## Inheritance and the unified vocabulary

```text
Distribution (abstract)
├── support, cdf, sf, ppf, mean, var, rvs (abstract)
│   └── std() = sqrt(var()) (concrete, derived once)
└── DiscreteDistribution (abstract, finite integer support)
    ├── support -> (lo, hi), pmf(k), mean(), var(), rvs(...) (abstract)
    ├── cdf(k), sf(k), ppf(q), validate_support(k) (concrete)
    ├── Bernoulli(p)
    └── Binomial(n, p)
```

Every family speaks the same vocabulary. `pmf` never gets another name such
as `prob`, and an out-of-support query never returns a sentinel such as `-1`.

| Method / property | Returns | Contract |
|---|---|---|
| `support` | `(lo, hi)` | Closed integer support bounds. |
| `pmf(k)` | `float` | `P(X = k)` in `[0, 1]`; `0.0` outside the support, including non-integers. |
| `cdf(k)` | `float` | `P(X <= k)` in `[0, 1]`; non-integers are floored. |
| `sf(k)` | `float` | `P(X > k)` in `[0, 1]`, summed directly from the upper tail; non-integers are floored. |
| `ppf(q)` | `int` | Smallest support point `k` with `cdf(k) >= q`; `q` outside `[0, 1]` raises `DomainError`. |
| `mean()` | `float` | `E[X]`. |
| `var()` | `float` | `E[(X - E[X])**2]`. |
| `std()` | `float` | `sqrt(var())`, implemented once on the base class. |
| `rvs(size=None, seed=None)` | `int` or `list[int]` | Reproducible draws from a private seeded `random.Random`; `size < 1` raises `ValueError`. |
| `validate_support(k)` | `int` | Strict assertion that `k` is an integer in the support; otherwise raises `SupportError`. |

Error contract:

- `ParameterError`: `p` outside `[0, 1]` or not a real number; `n < 0`,
  non-integral `n`, or wrong type (`bool`, `float`, string, `None`).
- `DomainError`: `q` outside `[0, 1]` in `ppf`; `NaN` passed as an evaluation
  point.
- `SupportError`: `validate_support` on a point outside the support.
- `TypeError`: a non-real evaluation point such as a string or boolean.
- `ValueError`: invalid `rvs(size=...)` (for example `0`, negative, or
  non-integral).

All three named errors inherit from `ValueError`, so a caller can catch either
the specific error or the broad class.

## Kolmogorov's three axioms in code

1. **Non-negativity.** `pmf` returns a probability clamped to `[0, 1]`;
   `cdf` and `sf` clamp their sums with `_clamp_probability` so rounding at the
   ends of a tail cannot produce `-2e-16` or `1.0000000000000002`.
2. **Unit measure.** `sum(pmf(k) for k in support) == 1.0` to floating-point
   accuracy. Tests assert `abs(total - 1.0) <= 1e-14` across diverse `(n, p)`
   pairs, including `n = 1000`. `cdf(hi) == 1.0` and `sf(lo - 1) == 1.0` hold at
   the support boundaries.
3. **Countable additivity.** `cdf(k)` is the sum of the disjoint point masses
   `pmf(j)` for `j <= k`; `sf(k)` is the sum for `j > k`. Their union is the
   whole support, so `cdf(k) + sf(k) == 1.0` within tolerance, and each is
   computed directly rather than by subtracting the other.

`sf` is a separate method because `sf(k) = 1 - cdf(k)` fails in floating point
when the upper tail is below machine epsilon. For example, for
`Binomial(200, 0.5)` at `k = 180`, `1 - cdf(180)` is exactly `0.0`, while the
direct tail sum is `1.2379214079036316e-34`. The direct sum matches SciPy to
relative error `1.7e-16`.

## Hand-worked audit: `n = 5`, `p = 0.4`

For `X ~ Binomial(n=5, p=0.4)`, `q = 1 - p = 0.6`, and

```text
P(X = k) = C(5, k) * 0.4**k * 0.6**(5 - k)
```

| k | `C(5,k)` | `0.4**k` | `0.6**(5-k)` | `pmf(k)` by hand | `cdf(k)` | `sf(k)` (upper tail) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0.07776 | 0.07776 | 0.07776 | 0.92224 |
| 1 | 5 | 0.4 | 0.1296 | 0.2592 | 0.33696 | 0.66304 |
| 2 | 10 | 0.16 | 0.216 | 0.3456 | 0.68256 | 0.31744 |
| 3 | 10 | 0.064 | 0.36 | 0.2304 | 0.91296 | 0.08704 |
| 4 | 5 | 0.0256 | 0.6 | 0.0768 | 0.98976 | 0.01024 |
| 5 | 1 | 0.01024 | 1 | 0.01024 | 1.0 | 0.0 |

Checks:

- `sum(pmf) = 0.07776 + 0.2592 + 0.3456 + 0.2304 + 0.0768 + 0.01024 = 1.0`.
- `cdf(2) = 0.07776 + 0.2592 + 0.3456 = 0.68256`.
- `sf(2) = 0.2304 + 0.0768 + 0.01024 = 0.31744`, and `cdf(2) + sf(2) = 1`.
- `mean = n p = 5 * 0.4 = 2.0`.
- `var = n p (1 - p) = 5 * 0.4 * 0.6 = 1.2`.

The package reproduces these values digit for digit:

```python
>>> from stateskol.distributions import Binomial
>>> dist = Binomial(5, 0.4)
>>> [round(dist.pmf(k), 5) for k in range(6)]
[0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024]
>>> round(dist.cdf(2), 5), round(dist.sf(2), 5)
(0.68256, 0.31744)
>>> dist.mean(), dist.var()
(2.0, 1.2)
```

For `Bernoulli(p)`, the same table collapses to two rows: `P(X=1)=p`,
`P(X=0)=1-p`, `E[X]=p`, `Var(X)=p(1-p)`. The boundary cases `p=0`, `p=0.5`,
and `p=1` are audited in `tests/test_bernoulli.py`.

## Why factorials fail and how the code evaluates in log space

The textbook formula multiplies three dangerous objects:
`n! / (k!(n-k)!) * p**k * (1-p)**(n-k)`. At `n = 200`, `200!` is about
`7.88e374`, beyond the largest finite 64-bit float (`~1.797e308`), so converting
it to float overflows; in skewed or far-tail cases the power factors can
underflow as well. Multiplying an overflowed coefficient by an underflowed
power yields `NaN`.

Every mass is therefore evaluated through its logarithm:

```text
ln P(X = k) = ln C(n, k) + k ln(p) + (n - k) ln(1 - p)
P(X = k)   = exp(ln P(X = k))
```

with `0^0` edges handled explicitly:

- `p = 0`: mass `1` at `k = 0`, `0` elsewhere.
- `p = 1`: mass `1` at `k = n`, `0` elsewhere.
- `k` outside `[0, n]`: mass `0`.

### The log-gamma identity and cancellation

The brief mandates the log-gamma form of the coefficient:

```text
ln C(n, k) = lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
```

For `n = 1000, k = 500`, each `lgamma` term is about `5912`, and subtracting
three rounded doubles loses roughly `1e-12` to cancellation. That is larger
than the `1e-14` parity target and makes the PMF row drift slightly away from
summing to one. `Binomial` therefore uses two paths:

- For `n <= 20_000`, `ln C(n, k)` is built in **double-double** arithmetic by
  the recurrence `ln C(n, k+1) = ln C(n, k) + ln(n-k) - ln(k+1)`. Integer
  logarithms are computed once with `decimal.Decimal` (50 digits) and cached;
  each value is stored as `(hi, lo)` with about 30 decimal digits of accuracy.
- For larger `n`, the `math.lgamma` identity above is used as the fallback so
  arbitrarily large `n` never overflows or allocates an enormous row.

`ln(p)` and `ln(1-p)` are also computed as double-double pairs from the exact
`Decimal` images of the input floats. In particular, `1 - p` is formed as
`Decimal(1) - Decimal(p)` before taking the logarithm, avoiding the
`math.log1p(-p)` versus rounded `1 - p` discrepancy that produced a `5e-14`
mass error for `p = 0.3`. Products `k * ln(p)` and `(n-k) * ln(1-p)` use
Dekker's error-free product, and all terms are combined with `math.fsum`
before one final `exp`.

For `cdf` and `sf`, the masses in the tail are summed directly with
`math.fsum`. If every mass in a far tail underflows, `_tail_probability`
falls back to a log-sum-exp sum of `_log_pmf` values, so a representable
subnormal tail probability is still returned.

### Reference values

`Binomial(200, 0.5).pmf(100)`:

- Brief's illustrative constant: `0.05634847899757656` (inaccurate in the
  10th decimal).
- True value / SciPy / this package: `0.056348479009256436`
  (package differs from SciPy by `~1.4e-17`).
- Rounded 12 digits, as used in doctests: `0.056348479009`.

`Binomial(1000, 0.5)`:

- `pmf(500) = 0.0252250181783608...`
- `cdf(500) = 0.5126125090891804...`
- `sf(500) = 0.4873874909108196...`
- PMF sum over `0..1000` equals `1.0` to `0.0` error in IEEE 754 summation.

The automated suite checks PMF, CDF, SF, PPF, and moments against
`scipy.stats.bernoulli` and `scipy.stats.binom` with tolerance `1e-14` on
cases including `(5, 0.4)`, `(10, 0.3)`, `(100, 0.01)`, `(200, 0.5)`,
`(1000, 0.3)`, `(1000, 0.5)`, and `(1000, 0.001)`. The deep tail
`Binomial(200, 0.5).sf(180)` matches to relative error `~1.7e-16`
(assertion tolerance `1e-12` relative). SciPy's `ppf(0)` returns `-1`, while
the Stateskol contract returns the lower support bound `0`; PPF parity is
checked on interior quantiles.

## Running the evidence

```bash
python -m compileall -q src
python examples/distributions_demo.py          # stdlib + package only
python examples/binomial_sampling_demo.py      # stdlib + package only
python -m pytest -q                            # all Week 1-5 tests
python -m pytest --doctest-modules src/stateskol/distributions src/stateskol/errors.py -q
python examples/distributions_reference_check.py  # needs [reference] extra
```

The sampling demo uses `Binomial(10, 0.3).rvs` with `seed=1713` and a local
`frequency_table` helper built on `collections.Counter` (the Week 2-4 base
does not publish a frequency table). Its maximum absolute error between
empirical relative frequency and theoretical PMF drops as the sample grows:

| `N` | max absolute error |
|---:|---:|
| 10 | 0.163243 |
| 100 | 0.053243 |
| 10000 | 0.005226 |

This is the empirical illustration of Bernoulli's Law of Large Numbers:
structural uncertainty is described by the binomial law, while sampling
variability shrinks as `N` increases.

## Week 5 done-bar checklist

| # | Requirement | In-repository evidence |
|---:|---|---|
| 1 | Docstrings state parameters, support, formulas, errors, and runnable examples | Every class/method docstring has Parameters/Returns/Raises and doctests; `pytest --doctest-modules` passes. |
| 2 | Vault note and tldraw diagram link Ross, Kolmogorov, Bernoulli and document the hierarchy/quantile map | In-repo contract, hierarchy diagram, and audit are in this file. Vault note, tldraw diagrams, and links live in the separate vault repository/GitHub and must be added there. |
| 3 | Hand-worked audit on small `n` (`n=5, p=0.4`) reproduced digit for digit | Table above; `tests/test_binomial.py::TestBinomialHandWorked`. |
| 4 | Automated sum-to-one assertion `<= 1e-14` across diverse `(n, p)` | `tests/test_binomial.py::TestBinomialNumerics.test_sum_to_one_across_diverse_pairs`. |
| 5 | Boundary pack: `p=0`, `p=1`, `n=0`, `k<0`, `k>n`, non-integer `k`, invalid `p`/`n`, `n>=1000` without overflow | `tests/test_binomial.py::TestBinomialBoundaryPack`, `tests/test_dist_interface.py`, `tests/test_bernoulli.py`. |
| 6 | Controlled SciPy comparison at `<= 1e-14` for PMF/CDF/SF/PPF/moments | `tests/test_binomial.py::TestBinomialAgainstSciPy`, `tests/test_bernoulli.py::TestBernoulliAgainstSciPy`, `examples/distributions_reference_check.py`. |
| 7 | Clean-environment demo runs with package + stdlib only | `examples/distributions_demo.py` and `examples/binomial_sampling_demo.py`; CI runs all `*demo*.py` before installing `[reference]`. |
| 8 | Two peer reviews verify tests, log-gamma handling, and convergence demo | External PR review process; this file supplies the code-side evidence for reviewers. |
