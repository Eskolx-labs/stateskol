"""Clean-environment demonstration of the Week 5 distributions.

Standard library only. Run from the repository root after
``pip install -e . --no-deps``:

    python examples/distributions_demo.py

The demo walks through the shared interface (``pmf``, ``cdf``, ``sf``,
``ppf``, moments, seeded ``rvs``), the hand-worked ``Binomial(5, 0.4)`` table,
the boundary cases, and tail-stable survival probabilities.
"""

from stateskol.distributions import Bernoulli, Binomial
from stateskol.errors import DomainError, ParameterError


def show_bernoulli() -> None:
    print("== Bernoulli(p) ==")
    coin = Bernoulli(0.5)
    print("support:", coin.support)
    print("pmf(0), pmf(1):", coin.pmf(0), coin.pmf(1))
    print("cdf(0), sf(0):", coin.cdf(0), coin.sf(0))
    print("ppf(0.5), ppf(1.0):", coin.ppf(0.5), coin.ppf(1.0))
    print("mean, var, std:", coin.mean(), coin.var(), coin.std())
    print("rvs(size=5, seed=7):", coin.rvs(size=5, seed=7))
    print()

    print("Bernoulli(0.3) interface line:")
    trial = Bernoulli(0.3)
    print("  pmf:", (trial.pmf(0), trial.pmf(1)))
    print("  cdf:", (trial.cdf(0), trial.cdf(1)))
    print("  sf :", (trial.sf(0), trial.sf(1)))
    print("  ppf:", trial.ppf(0.0), trial.ppf(0.7), trial.ppf(1.0))
    print()


def show_hand_worked_binomial() -> None:
    print("== Hand-worked Binomial(n=5, p=0.4) ==")
    dist = Binomial(5, 0.4)
    print("support:", dist.support)
    print(" k  pmf(k)     cdf(k)     sf(k)")
    for k in range(6):
        print(
            "%2d  %-10.6g %-10.6g %-10.6g"
            % (k, dist.pmf(k), dist.cdf(k), dist.sf(k))
        )
    print("mean:", dist.mean())
    print("var :", dist.var())
    print("std :", dist.std())
    print("ppf(0.0), ppf(0.5), ppf(1.0):",
          dist.ppf(0.0), dist.ppf(0.5), dist.ppf(1.0))
    print()


def show_large_n_and_tails() -> None:
    print("== Log-space numerics and tail stability ==")
    big = Binomial(200, 0.5)
    print("Binomial(200, 0.5).pmf(100):", big.pmf(100))
    print("Binomial(200, 0.5).sf(180):", big.sf(180))
    print("1 - cdf(180):", 1.0 - big.cdf(180))
    huge = Binomial(1000, 0.5)
    print("Binomial(1000, 0.5).pmf(500):", huge.pmf(500))
    print("Binomial(1000, 0.5).cdf(500):", huge.cdf(500))
    print()


def show_boundaries_and_errors() -> None:
    print("== Boundary pack and error contract ==")
    print("Binomial(5, 0.0) pmf(0..5):",
          [Binomial(5, 0.0).pmf(k) for k in range(6)])
    print("Binomial(5, 1.0) pmf(0..5):",
          [Binomial(5, 1.0).pmf(k) for k in range(6)])
    print("Binomial(0, 0.3) pmf(0), cdf(0), sf(0):",
          Binomial(0, 0.3).pmf(0),
          Binomial(0, 0.3).cdf(0),
          Binomial(0, 0.3).sf(0))
    print("Binomial(5, 0.4).pmf(-1), pmf(6), pmf(2.5):",
          Binomial(5, 0.4).pmf(-1),
          Binomial(5, 0.4).pmf(6),
          Binomial(5, 0.4).pmf(2.5))

    try:
        Bernoulli(1.2)
    except ParameterError as exc:
        print("Bernoulli(1.2) -> ParameterError:", exc)
    try:
        Binomial(5, 0.4).ppf(1.5)
    except DomainError as exc:
        print("Binomial(5, 0.4).ppf(1.5) -> DomainError:", exc)
    try:
        Binomial(-1, 0.5)
    except ParameterError as exc:
        print("Binomial(-1, 0.5) -> ParameterError:", exc)
    print()


def main() -> None:
    show_bernoulli()
    show_hand_worked_binomial()
    show_large_n_and_tails()
    show_boundaries_and_errors()


if __name__ == "__main__":
    main()
