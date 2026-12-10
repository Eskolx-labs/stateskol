from stateskol.distributions import Binomial

def empirical_pmf(samples, support):
    n = len(samples)
    counts = {}
    for x in samples:
        counts[x] = counts.get(x, 0) + 1
    return {k: counts.get(k, 0) / n for k in support}

def main():
    d = Binomial(10, 0.3)
    support = list(range(11))
    true_pmf = {k: d.pmf(k) for k in support}
    for N in [10, 100, 1000, 10000]:
        samples = d.rvs(size=N, seed=N)
        emp = empirical_pmf(samples, support)
        max_err = max(abs(true_pmf[k] - emp[k]) for k in support)
        print(f"N={N:,}  max_error={max_err:.6f}")

if __name__ == "__main__":
    print("Law of Large Numbers: Binomial(10, 0.3)")
    main()
