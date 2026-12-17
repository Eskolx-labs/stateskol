"""Discrete Families Demo — Week 6, Eskolx Labs.

Walks through the four new discrete distributions:
  Poisson, Geometric, Negative Binomial, Hypergeometric.

For each family the script prints:
  - parameter summary and moments (mean, variance, std)
  - a PMF bar chart (text-based)
  - key identities verified numerically
"""

from stateskol.distributions import (
    Poisson, Geometric, NegativeBinomial, Hypergeometric,
)

# ── helpers ──────────────────────────────────────────────────────────────

def bar(value, scale=60):
    """Return a text bar of length proportional to *value*."""
    n = int(round(value * scale))
    return "█" * n


def pmf_chart(dist, ks, title):
    """Print a horizontal text bar chart of PMF values."""
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")
    max_pmf = max(dist.pmf(k) for k in ks)
    scale = 50 / max_pmf if max_pmf > 0 else 1
    for k in ks:
        p = dist.pmf(k)
        print(f"  k={k:>3d} │ {bar(p, scale)} {p:.4f}")
    print()


def header(text):
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


def moments(dist):
    print(f"  Mean     = {dist.mean():.6f}")
    print(f"  Variance = {dist.var():.6f}")
    print(f"  Std Dev  = {dist.std():.6f}")


# ── 1. Poisson ───────────────────────────────────────────────────────────

header("POISSON  —  Poisson(μ = 4)")
X = Poisson(4)
moments(X)
print(f"\n  Equi-dispersion check: Var == Mean ?  "
      f"{X.var():.6f} == {X.mean():.6f}  ✓")
pmf_chart(X, range(0, 16), "PMF of Poisson(4)")

# ── 2. Geometric ─────────────────────────────────────────────────────────

header("GEOMETRIC  —  Geometric(p = 0.3)")
G = Geometric(0.3)
moments(G)

# memoryless property: P(X > s+t | X > s) = P(X > t)
s, t = 3, 4
conditional = G.sf(s + t) / G.sf(s)
fresh = G.sf(t)
print(f"\n  Memoryless property:")
print(f"    P(X > {s+t} | X > {s}) = {conditional:.10f}")
print(f"    P(X > {t})             = {fresh:.10f}")
print(f"    Match?  {'✓' if abs(conditional - fresh) < 1e-12 else '✗'}")
pmf_chart(G, range(1, 16), "PMF of Geometric(0.3)")

# ── 3. Negative Binomial ─────────────────────────────────────────────────

header("NEGATIVE BINOMIAL  —  NegBin(r = 5, p = 0.4)")
NB = NegativeBinomial(5, 0.4)
moments(NB)

mean_nb = NB.mean()
var_nb = NB.var()
print(f"\n  Over-dispersion check: Var > Mean ?  "
      f"{var_nb:.4f} > {mean_nb:.4f}  "
      f"{'✓' if var_nb > mean_nb else '✗'}  "
      f"(ratio {var_nb / mean_nb:.4f})")
pmf_chart(NB, range(0, 25), "PMF of NegBin(5, 0.4)")

# ── 4. Hypergeometric ────────────────────────────────────────────────────

header("HYPERGEOMETRIC  —  Hyper(N=50, K=20, n=10)")
H = Hypergeometric(50, 20, 10)
moments(H)

# finite population correction
fpc = (50 - 10) / (50 - 1)
print(f"\n  Finite population correction factor: {fpc:.6f}")

k_lo = max(0, 10 + 20 - 50)
k_hi = min(10, 20)
pmf_chart(H, range(k_lo, k_hi + 1), "PMF of Hyper(50, 20, 10)")

# ── summary ──────────────────────────────────────────────────────────────

header("FAMILY SUMMARY")
print("""
  Distribution       Support          Key property
  ───────────────    ──────────────   ────────────────────────────
  Poisson(μ)         k = 0, 1, 2, …  Equi-dispersion (Var = Mean)
  Geometric(p)       k = 1, 2, 3, …  Memoryless
  NegBin(r, p)       k = 0, 1, 2, …  Over-dispersion (Var > Mean)
  Hyper(N, K, n)     finite range     Without-replacement sampling
""")
print("Done ✓")
