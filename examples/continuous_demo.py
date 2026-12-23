"""Week 7 demo — Continuous distributions and tail precision."""

from stateskol.distributions import Uniform, Normal
from stateskol.distributions._special import ndtr, ndtr_sf, ndtri

print("=" * 60)
print("WEEK 7: Continuous Distributions Demo")
print("=" * 60)

# ── Uniform ──
print("\n--- Uniform(0, 1) ---")
u = Uniform(0, 1)
print(f"  pdf(0.5)  = {u.pdf(0.5)}")
print(f"  cdf(0.25) = {u.cdf(0.25)}")
print(f"  sf(0.75)  = {u.sf(0.75)}")
print(f"  ppf(0.5)  = {u.ppf(0.5)}")
print(f"  mean      = {u.mean()}")
print(f"  var       = {u.var():.4f}")

print("\n--- Uniform(0, 0.1) — density > 1 ---")
u2 = Uniform(0, 0.1)
print(f"  pdf(0.05) = {u2.pdf(0.05)}  (density CAN exceed 1)")

# ── Normal ──
print("\n--- Normal(0, 1) ---")
n = Normal(0, 1)
print(f"  pdf(0)    = {n.pdf(0):.6f}")
print(f"  cdf(0)    = {n.cdf(0)}")
print(f"  cdf(1.96) = {n.cdf(1.96):.6f}")
print(f"  ppf(0.975)= {n.ppf(0.975):.6f}")

# ── Round-trip gate ──
print("\n--- Act II Gate: ppf(cdf(x)) ≈ x ---")
for x in [-5, -2, 0, 1.5, 4]:
    roundtrip = n.ppf(n.cdf(x))
    err = abs(roundtrip - x)
    status = "PASS" if err < 1e-10 else "FAIL"
    print(f"  x={x:5.1f}  roundtrip={roundtrip:.12f}  err={err:.2e}  {status}")

# ── Tail precision ──
print("\n--- Tail Precision: naive vs erfc ---")
for z in [6, 8, 10, 20, 37]:
    naive = 1.0 - ndtr(z)
    safe = ndtr_sf(z)
    print(f"  z={z:2d}  naive={naive:.6e}  erfc={safe:.6e}")

print("\n--- Extreme PPF ---")
for q in [1e-10, 1e-50, 1e-100, 1e-300]:
    z = ndtri(q)
    print(f"  ndtri({q:.0e}) = {z:.6f}")

print("\n" + "=" * 60)
print("Week 7 complete. Distribution interface frozen.")
print("=" * 60)