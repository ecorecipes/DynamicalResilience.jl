# Cross-language validation for DynamicalResilience.jl

This directory generates deterministic cross-language reference fixtures comparing
`DynamicalResilience.jl` against:

- **R `EWSmethods 1.3.4`** (`uniEWS`, `multiEWS`) and R **`stats::cor(..., method = "kendall")`**;
- **Python `numpy 2.0.2` / `scipy 1.13.1`** (`scipy.integrate.quad`, `scipy.optimize.brentq`,
  `scipy.optimize.minimize`, `scipy.stats.skew`, `scipy.stats.kendalltau`, `numpy.fft.fft2`).

## Regenerating fixtures

```bash
julia --project=. validation/make_inputs.jl
Rscript validation/r_ews_reference.R
python3 validation/scipy_reference.py
```

The resulting JSON files live in `test/fixtures/validation/` and are verified in pure Julia
by `test/test_validation.jl` during `Pkg.test()`.
