# Stateskol

Statistical and Machine Learning packages in pure Python, rebuilt from scratch.

Stateskol is the code side of the Eskolx Labs program: we read the sources,
turn the method into small tested functions, and prove each one by hand and
against a trusted library. The package runs on the standard library alone;
tests and reference examples may use reference libraries. Notes and diagrams
live in the public vault,
[Eskolx-labs/Eskolx-Open-Knowledge](https://github.com/Eskolx-labs/Eskolx-Open-Knowledge).
Every code PR links its vault note.

## Quick start

```bash
git clone https://github.com/Eskolx-labs/stateskol.git
cd stateskol
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,reference]"
python -m pytest
python examples/distributions_demo.py
python examples/binomial_sampling_demo.py
```

## Layout

```text
src/stateskol/                 the package
  descriptive.py               frozen Week 1-4 descriptive engine
  errors.py                    contract errors, including ParameterError and SupportError
  distributions/               Week 5 distribution interface and families
    base.py                    abstract Distribution
    discrete.py                abstract DiscreteDistribution
    bernoulli.py               Bernoulli(p)
    binomial.py                Binomial(n, p)
tests/                         the test suite
  test_contract.py             Week 2 data contract
  test_spread.py               Week 3 spread summaries
  test_descriptive.py          frozen descriptive regressions
  test_numerics.py             Week 4 bivariate numerics
  test_dist_interface.py       Week 5 abstract contract and guards
  test_bernoulli.py            Bernoulli evidence
  test_binomial.py             Binomial evidence and SciPy parity
examples/                      runnable demos and reference checks
  clean_env_demo.py            Week 2 contract demo
  spread_demo.py               Week 3 spread demo
  descriptive_v01_demo.py      Week 4 descriptive release-candidate demo
  numerics_demo.py             Week 4 bivariate numerics benchmark
  distributions_demo.py        Week 5 stdlib demo
  binomial_sampling_demo.py    empirical convergence demo
  distributions_reference_check.py  Week 5 SciPy reference check
docs/
  DISTRIBUTION_INTERFACE.md    Week 5 contract, axioms, hand audit, numerics
```

See [docs/DISTRIBUTION_INTERFACE.md](docs/DISTRIBUTION_INTERFACE.md) for the
Week 5 interface contract, Kolmogorov axiom mapping, hand-worked
`Binomial(5, 0.4)` audit, and numerical evidence.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Links

- Notes vault: [Eskolx-labs/Eskolx-Open-Knowledge](https://github.com/Eskolx-labs/Eskolx-Open-Knowledge)
- Program: [eskolxlabs.org/program](https://eskolxlabs.org/program)

## License

MIT. See [LICENSE](LICENSE).
