"""Sunday demonstration: empirical frequencies converge to the Binomial PMF.

Standard library only. Uses ``Binomial(10, 0.3).rvs`` for samples and a
local ``frequency_table`` helper built on ``collections.Counter`` (the
Week 2-4 package does not publish a frequency table), then compares the
empirical relative frequencies with the theoretical ``pmf`` at
``N = 10, 100, 10000``.

Run from the repository root after ``pip install -e . --no-deps``:

    python examples/binomial_sampling_demo.py
"""

from collections import Counter

from stateskol.distributions import Binomial


def frequency_table(samples: list[int]) -> dict[float, int]:
    """Count integer samples, keyed by float like a numeric table."""
    return {float(value): count for value, count in Counter(samples).items()}


def empirical_frequencies(samples: list[int], n: int) -> dict[int, float]:
    """Return relative frequencies for every point in ``0..n``."""
    table = frequency_table(samples)
    total = len(samples)
    return {
        k: table.get(float(k), 0) / total
        for k in range(n + 1)
    }


def main() -> None:
    n = 10
    p = 0.3
    seed = 1713  # Bernoulli's Ars Conjectandi
    sample_sizes = (10, 100, 10000)
    dist = Binomial(n, p)
    theoretical = [dist.pmf(k) for k in range(n + 1)]

    # Reusing one seed makes each larger sample a superset of the smaller
    # ones, so the convergence shown is the convergence of one growing sample.
    empirical = {}
    for size in sample_sizes:
        draws = dist.rvs(size=size, seed=seed)
        empirical[size] = empirical_frequencies(draws, n)

    header = "%2s  %10s" % ("k", "pmf")
    for size in sample_sizes:
        header += "  %12s" % ("freq N=%d" % size)
    print("Binomial(n=%d, p=%g), seed=%d" % (n, p, seed))
    print(header)
    print("-" * len(header))
    for k in range(n + 1):
        row = "%2d  %10.6f" % (k, theoretical[k])
        for size in sample_sizes:
            row += "  %12.6f" % empirical[size][k]
        print(row)

    print()
    print("Maximum absolute error |empirical - pmf|:")
    for size in sample_sizes:
        error = max(
            abs(empirical[size][k] - theoretical[k])
            for k in range(n + 1)
        )
        print("  N = %5d : %.6f" % (size, error))

    print()
    print("Law of Large Numbers: the empirical relative frequencies approach")
    print("the theoretical pmf as N grows from 10 to 100 to 10,000.")


if __name__ == "__main__":
    main()
