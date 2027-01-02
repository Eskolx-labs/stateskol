"""Controlled comparison of Stateskol distributions against SciPy.

Reference libraries may appear only in reference scripts and tests. This
script compares Bernoulli and Binomial PMF, CDF, SF, PPF, and moments with
``scipy.stats.bernoulli`` and ``scipy.stats.binom``, printing one evidence
line per check with an explicit tolerance.

Run from the repository root after ``pip install -e ".[reference]"``:

    python examples/distributions_reference_check.py
"""

import math

try:
    from scipy.stats import bernoulli as scipy_bernoulli
    from scipy.stats import binom as scipy_binom
except ImportError:  # pragma: no cover - exercised only without the extra
    scipy_bernoulli = None
    scipy_binom = None

from stateskol.distributions import Bernoulli, Binomial

TOL = 1e-14


def check(name, ours, theirs, tol=TOL, relative=False):
    """Compare one result and print a single evidence line."""
    if isinstance(ours, int) and isinstance(theirs, int):
        ok = ours == theirs
        diff = 0 if ok else abs(ours - theirs)
        diff_str = "exact" if ok else str(diff)
    else:
        diff = abs(ours - theirs)
        if relative:
            scale = abs(theirs) if theirs != 0.0 else 1.0
            diff = diff / scale
            diff_str = "%.2e rel" % diff
        else:
            diff_str = "%.2e" % diff
        ok = diff <= tol
    print(
        "%-36s ours=%-16.12g theirs=%-16.12g diff=%-10s tol=%-6g %s"
        % (name, ours, theirs, diff_str, tol, "ok" if ok else "FAIL")
    )
    return ok


def main() -> None:
    if scipy_bernoulli is None or scipy_binom is None:
        print("scipy not installed; install the reference extra to run this check.")
        raise SystemExit(1)

    ok = True

    print("== Bernoulli(p) ==")
    for p in (0.0, 0.3, 0.5, 1.0):
        dist = Bernoulli(p)
        for k in (0, 1):
            ok &= check(
                "Bernoulli(%g).pmf(%d)" % (p, k),
                dist.pmf(k),
                float(scipy_bernoulli.pmf(k, p)),
            )
            ok &= check(
                "Bernoulli(%g).cdf(%d)" % (p, k),
                dist.cdf(k),
                float(scipy_bernoulli.cdf(k, p)),
            )
            ok &= check(
                "Bernoulli(%g).sf(%d)" % (p, k),
                dist.sf(k),
                float(scipy_bernoulli.sf(k, p)),
            )
        ok &= check(
            "Bernoulli(%g).mean" % p,
            dist.mean(),
            float(scipy_bernoulli.mean(p)),
        )
        ok &= check(
            "Bernoulli(%g).var" % p,
            dist.var(),
            float(scipy_bernoulli.var(p)),
        )
        for q in (0.01, 0.5, 0.99):
            ok &= check(
                "Bernoulli(%g).ppf(%g)" % (p, q),
                dist.ppf(q),
                int(scipy_bernoulli.ppf(q, p)),
            )

    print()
    print("== Hand-worked Binomial(n=5, p=0.4) ==")
    hand = Binomial(5, 0.4)
    for k in range(6):
        ok &= check(
            "Binomial(5, 0.4).pmf(%d)" % k,
            hand.pmf(k),
            float(scipy_binom.pmf(k, 5, 0.4)),
        )
        ok &= check(
            "Binomial(5, 0.4).cdf(%d)" % k,
            hand.cdf(k),
            float(scipy_binom.cdf(k, 5, 0.4)),
        )
        ok &= check(
            "Binomial(5, 0.4).sf(%d)" % k,
            hand.sf(k),
            float(scipy_binom.sf(k, 5, 0.4)),
        )
    ok &= check("Binomial(5, 0.4).mean", hand.mean(), float(scipy_binom.mean(5, 0.4)))
    ok &= check("Binomial(5, 0.4).var", hand.var(), float(scipy_binom.var(5, 0.4)))

    print()
    print("== Large n and tails ==")
    mid = Binomial(200, 0.5)
    ok &= check(
        "Binomial(200, 0.5).pmf(100)",
        mid.pmf(100),
        float(scipy_binom.pmf(100, 200, 0.5)),
    )
    ok &= check(
        "Binomial(200, 0.5).cdf(100)",
        mid.cdf(100),
        float(scipy_binom.cdf(100, 200, 0.5)),
    )
    ok &= check(
        "Binomial(200, 0.5).sf(180)",
        mid.sf(180),
        float(scipy_binom.sf(180, 200, 0.5)),
        tol=1e-12,
        relative=True,
    )

    large = Binomial(1000, 0.5)
    for k in (0, 250, 500, 750, 999):
        ok &= check(
            "Binomial(1000, 0.5).pmf(%d)" % k,
            large.pmf(k),
            float(scipy_binom.pmf(k, 1000, 0.5)),
        )
        ok &= check(
            "Binomial(1000, 0.5).cdf(%d)" % k,
            large.cdf(k),
            float(scipy_binom.cdf(k, 1000, 0.5)),
        )
        ok &= check(
            "Binomial(1000, 0.5).sf(%d)" % k,
            large.sf(k),
            float(scipy_binom.sf(k, 1000, 0.5)),
        )
    ok &= check(
        "Binomial(1000, 0.5).mean",
        large.mean(),
        float(scipy_binom.mean(1000, 0.5)),
    )
    ok &= check(
        "Binomial(1000, 0.5).var",
        large.var(),
        float(scipy_binom.var(1000, 0.5)),
    )
    # q = 0 is excluded because SciPy returns -1 there while the Stateskol
    # contract returns the lower support bound 0.
    for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        ok &= check(
            "Binomial(1000, 0.5).ppf(%g)" % q,
            large.ppf(q),
            int(scipy_binom.ppf(q, 1000, 0.5)),
        )

    print()
    if ok:
        print("ALL OK (tolerance %g, relative tolerance 1e-12 for deep tail)" % TOL)
        raise SystemExit(0)
    print("FAILURES PRESENT")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
