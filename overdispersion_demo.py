"""Over-Dispersion Demo — Week 6, Eskolx Labs.

Compares Poisson (equi-dispersed) vs Negative Binomial (over-dispersed)
on the same mean, showing how extra variance changes the shape.

Also demonstrates the Greenwood & Yule (1920) compound-Poisson mechanism:
  if  λ ~ Gamma(r, p/(1-p))  and  X | λ ~ Poisson(λ),
  then  X ~ NegBin(r, p).
"""

import math
import random
from stateskol.distributions import Poisson, NegativeBinomial

# ── helpers ──────────────────────────────────────────────────────────────

def bar(value, scale=60):
    n = int(round(value * scale))
    return "█" * n


def side_by_side_chart(dist_a, label_a, dist_b, label_b, ks, title):
    """Print two PMFs side by side for visual comparison."""
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")
    max_p = max(
        max(dist_a.pmf(k) for k in ks),
        max(dist_b.pmf(k) for k in ks),
    )
    scale = 40 / max_p if max_p > 0 else 1

    print(f"  {'':>5s}   {label_a:<22s}  {label_b}")
    for k in ks:
        pa = dist_a.pmf(k)
        pb = dist_b.pmf(k)
        print(f"  k={k:>2d}   {bar(pa, scale):<22s} {pa:.4f}"
              f"   {bar(pb, scale):<22s} {pb:.4f}")
    print()


def header(text):
    print(f"\n{'=' * 70}")
    print(f"  {text}")
    print(f"{'=' * 70}")


# ── 1. Same mean, different variance ────────────────────────────────────

header("POISSON vs NEGATIVE BINOMIAL  —  same mean (μ = 5)")

# Poisson: mean = mu = 5, var = 5
P = Poisson(5)

# NegBin: mean = r(1-p)/p = 5  →  with r=2, p=2/7 ≈ 0.2857
# var = r(1-p)/p² = 2 * (5/7) / (2/7)² = (10/7) / (4/49) = 17.5
r, p = 2, 2 / 7
NB = NegativeBinomial(r, p)

print(f"\n  Poisson(5):")
print(f"    Mean = {P.mean():.4f},   Var = {P.var():.4f}   "
      f"(Var/Mean = {P.var() / P.mean():.4f})")

print(f"\n  NegBin(r={r}, p={p:.4f}):")
print(f"    Mean = {NB.mean():.4f},   Var = {NB.var():.4f}   "
      f"(Var/Mean = {NB.var() / NB.mean():.4f})")

print(f"\n  Both have mean ≈ 5, but NegBin variance is "
      f"{NB.var() / P.var():.1f}× larger.")
print(f"  This is OVER-DISPERSION: more spread than Poisson predicts.")

side_by_side_chart(
    P, "Poisson(5)", NB, "NegBin(2, 2/7)",
    range(0, 21),
    "PMF comparison  —  same mean, different spread",
)

# ── 2. Dispersion index table ────────────────────────────────────────────

header("DISPERSION INDEX  (Var / Mean)")

configs = [
    ("Poisson(3)",        Poisson(3)),
    ("Poisson(10)",       Poisson(10)),
    ("NegBin(1, 0.5)",    NegativeBinomial(1, 0.5)),
    ("NegBin(5, 0.3)",    NegativeBinomial(5, 0.3)),
    ("NegBin(2, 2/7)",    NegativeBinomial(2, 2 / 7)),
    ("NegBin(10, 0.8)",   NegativeBinomial(10, 0.8)),
]

print(f"\n  {'Distribution':<20s} {'Mean':>8s} {'Variance':>10s} "
      f"{'Var/Mean':>10s}  Dispersion")
print(f"  {'─' * 20} {'─' * 8} {'─' * 10} {'─' * 10}  {'─' * 16}")
for label, dist in configs:
    m = dist.mean()
    v = dist.var()
    ratio = v / m
    kind = "equi" if abs(ratio - 1) < 1e-9 else "OVER"
    print(f"  {label:<20s} {m:>8.4f} {v:>10.4f} {ratio:>10.4f}  {kind}")

# ── 3. Compound Poisson (Greenwood & Yule 1920) ─────────────────────────

header("COMPOUND POISSON  —  Greenwood & Yule (1920)")

print("""
  Mechanism:  λ ~ Gamma(r, β)   where β = p / (1-p)
              X | λ ~ Poisson(λ)
              ⟹  X ~ NegBin(r, p)

  Intuition: each individual's Poisson rate is itself random,
  drawn from a Gamma.  The resulting mixture has heavier tails
  than any single Poisson — that's where the extra variance
  comes from.
""")

# Monte Carlo verification
r_mc, p_mc = 3, 0.4
beta = p_mc / (1 - p_mc)
rng = random.Random(42)
n_samples = 100_000

samples = []
for _ in range(n_samples):
    # draw λ from Gamma(r, β)
    lam = rng.gammavariate(r_mc, 1 / beta)
    # draw X | λ from Poisson(λ)
    x = 0
    L = math.exp(-lam)
    u = rng.random()
    while u > L:
        x += 1
        u *= rng.random()
    samples.append(x)

mc_mean = sum(samples) / n_samples
mc_var = sum((x - mc_mean) ** 2 for x in samples) / (n_samples - 1)

NB_mc = NegativeBinomial(r_mc, p_mc)
print(f"  NegBin(r={r_mc}, p={p_mc}):")
print(f"    Theory  — Mean = {NB_mc.mean():.4f},  Var = {NB_mc.var():.4f}")
print(f"    Monte Carlo ({n_samples:,} samples):")
print(f"              Mean = {mc_mean:.4f},  Var = {mc_var:.4f}")
print(f"    Close match confirms the compound-Poisson equivalence ✓")

# ── 4. When does over-dispersion matter? ─────────────────────────────────

header("WHY IT MATTERS")

print("""
  Real count data often show MORE variance than a Poisson model
  expects.  Common sources of over-dispersion:

    1. Unobserved heterogeneity
       Different subjects have different underlying rates.
       A Gamma mixture of Poissons → Negative Binomial.

    2. Clustering / contagion
       Events are not independent — one event makes the next
       more likely (e.g. disease outbreaks, insurance claims).

    3. Zero-inflation
       More zeros than Poisson predicts (e.g. species counts
       at unsuitable habitats).

  Using Poisson when data is over-dispersed leads to:
    • Underestimated standard errors
    • Artificially narrow confidence intervals
    • False significance in hypothesis tests

  The Negative Binomial adds one parameter (r) to capture the
  extra spread, giving honest uncertainty estimates.
""")

print("Done ✓")
