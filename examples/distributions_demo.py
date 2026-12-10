"""Clean-environment demonstration of Bernoulli and Binomial.

Run from a fresh Python environment with nothing installed except stateskol:
    python examples/distributions_demo.py
"""

from stateskol.distributions import Bernoulli, Binomial


def section(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def main():
    section("Bernoulli(p=0.5): a fair coin flip")
    coin = Bernoulli(0.5)
    print(f"  P(X=0) = {coin.pmf(0)}")
    print(f"  P(X=1) = {coin.pmf(1)}")
    print(f"  CDF(0) = {coin.cdf(0)},  CDF(1) = {coin.cdf(1)}")
    print(f"  SF(0)  = {coin.sf(0)},   SF(1)  = {coin.sf(1)}")
    print(f"  Mean   = {coin.mean()},   Var    = {coin.var()}")
    print(f"  PPF(0.3) = {coin.ppf(0.3)},  PPF(0.7) = {coin.ppf(0.7)}")
    print(f"  5 seeded draws: {coin.rvs(size=5, seed=42)}")

    section("Binomial(n=5, p=0.4): hand-worked audit case")
    d = Binomial(5, 0.4)
    print("  k   pmf(k)       cdf(k)")
    print("  -   ------       ------")
    for k in range(6):
        print(f"  {k}   {d.pmf(k):.10f}   {d.cdf(k):.10f}")
    print(f"\n  Mean = {d.mean()},  Var = {d.var()},  Std = {d.std():.10f}")
    print(f"  PPF(0.5) = {d.ppf(0.5)},  PPF(0.9) = {d.ppf(0.9)}")

    section("Binomial(n=1000, p=0.37): large n, no overflow")
    big = Binomial(1000, 0.37)
    print(f"  P(X=370) = {big.pmf(370):.15e}")
    print(f"  CDF(370) = {big.cdf(370):.15f}")
    print(f"  SF(370)  = {big.sf(370):.15f}")
    print(f"  CDF + SF = {big.cdf(370) + big.sf(370)}")
    print(f"  Mean = {big.mean()},  Var = {big.var()}")

    section("Tail precision: Binomial(200, 0.5).sf(180)")
    d200 = Binomial(200, 0.5)
    sf_val = d200.sf(180)
    print(f"  sf(180)      = {sf_val:.10e}")
    print(f"  1 - cdf(180) = {1.0 - d200.cdf(180):.10e}")
    print(f"  (naive 1-cdf loses precision or gives 0.0)")

    section("Error handling")
    for label, fn in [
        ("Bernoulli(1.5)",       lambda: Bernoulli(1.5)),
        ("Binomial(-1, 0.5)",    lambda: Binomial(-1, 0.5)),
        ("Binomial(10, 2.0)",    lambda: Binomial(10, 2.0)),
        ("ppf(-0.1)",            lambda: Binomial(10, 0.5).ppf(-0.1)),
    ]:
        try:
            fn()
        except Exception as e:
            print(f"  {label:25s} -> {type(e).__name__}: {e}")

    print("\nAll demonstrations completed successfully.")


if __name__ == "__main__":
    main()