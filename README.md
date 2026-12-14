# DynamicalResilience.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/DynamicalResilience.jl/dev/)

Resilience of dynamical systems written as SciML problems, built on
[ResilienceCore.jl](https://github.com/ecorecipes/ResilienceCore.jl). ResilienceCore says what a
linearised operator means and which metrics apply to it; this package finds the states to
linearise at and follows them as conditions change.

- `steady_state(prob, u0)`: an equilibrium of an `ODEProblem` (by damped Newton, stable or not,
  or by integrating with a given algorithm and refining), or a fixed point of a `DiscreteProblem`.
- `reproduction_number(prob, dfe; infected, new_infections)`: R₀ by the next-generation method
  (van den Driessche & Watmough 2002), with F, V and K = FV⁻¹.
- `period_map_jacobian(prob, u0, T; alg)` and `periodic_orbit(prob, u0, T; alg)`: the monodromy
  matrix of a forced or seasonal system and its periodic orbit by shooting, as a
  `DiscreteJacobian` whose eigenvalues are the Floquet multipliers.
- `map_jacobian(F, u)` and `fixed_point(F, u0)`: the same for any map `u ↦ F(u)`, such as a year
  of a daily-step simulation.
- `resilience_along(prob, set_parameter, values)`: resilience metrics along a parameter, with
  warm-started continuation, and whether stability is lost at a fold or a Hopf bifurcation.
- `fold_curve_2d`, `cusp_point`, and `hopf_curve_2d`: 2D codimension-2 continuation of
  saddle-node (fold), cusp, and Hopf bifurcation curves using exact `ForwardDiff` Jacobians.
- `potential_1d`, `kramers_escape_time`, `minimum_action_path`, `multistart_minimum_action_path`, `action_sensitivity`, and `quasipotential_2d`:
  1D potential landscapes with Kramers escape-time scaling, Heymann–Vanden-Eijnden (2008)
  $D^{-1}$-weighted multi-start geometric minimum action paths (gMAM) with domain projection
  and Freidlin–Wentzell action-sensitivity envelope integrals for general non-gradient systems,
  and 2D ordered-upwind quasipotentials with gradient–circulatory vector-field decomposition (Nolting & Abbott 2016).
- `rate_tipping_scan`, `critical_tipping_rate`, and `noise_tipping_probability`: rate-induced
  (R-) tipping critical-rate bisection (supporting both final-state collapse and full-trajectory
  transient quasi-extinction predicates) and noise-induced (N-) tipping escape probabilities,
  mean first-passage times, and Kramers-slope verification (Ashwin et al. 2012).
- Nonlinear global resilience certificates, contracts, and diagnostics (v0.5.0):
  - `solve_lyapunov`, `regional_storage_certificate`, `moving_tube_certificate`: verified
    regional quadratic storage sublevels $\Omega_\gamma$ delivering simultaneous lower bounds
    for deterministic shocks ($\delta_{\mathrm{cert}}$), Hamilton–Jacobi stochastic escape
    barriers ($V_{\mathrm{lower}} = 2\gamma/k$), and non-autonomous tracking speed
    ($r_{\mathrm{cert}}$);
  - `verify_order_interval`, `verify_barrier_certificate`, `pool_port_contract`: monotone
    order-interval checks, continuous-time Nagumo and discrete-time global-on-$\mathcal{C}$
    barriers, and shared-pool assume–guarantee contracts;
  - `schur_pool_fold`, `boundary_permanence_check`, `fold_inversion_diagnostic`,
    `certified_design_select`: exact static Schur pool-fold verification, Hofbauer–Schreiber
    average-Lyapunov permanence checks, fold inversion-cone diagnostics ($-b < a < b/3$),
    and certified intervention corridor selection.
- `metrics_over(build, draws)`: the distribution of resilience metrics over parameter draws
  (bootstrap replicates, posterior samples), counting draws without a stable equilibrium.
- Simulation-based resilience and early-warning signals on SciML's integrator interface, for
  any `(prob, alg)` that `solve` accepts:
  - `recovery`: return time and return rate after a pulse, from paired runs with common random
    numbers;
  - `basin_stability`, `clopper_pearson_ci`, `directional_shock_threshold`, and
    `trace_separatrix_2d`: Menck basin stability with exact 95% Clopper–Pearson confidence
    intervals, directional pulse-shock bisection witnesses, and 2D saddle separatrix tracing;
  - `early_warning`, `multivariate_ews`, `spatial_ews`, `kendall_tau`, and `ramped_series`:
    rolling univariate, multivariate (dominant covariance and VAR(1) eigenvalues), and spatial
    (Moran's *I*, variance, skewness, 2D DFT reddening) early-warning signals with Kendall's τ
    trends.

  Model packages plug in by implementing `init`, `step!(integ, dt, true)`, `reinit!`,
  `set_u!` or `derivative_discontinuity!`, `integ.u` and `integ.t`.

```julia
using DynamicalResilience, SciMLBase

f(u, μ, t) = [μ - u[1]^2]                       # a fold at μ = 0
prob = ODEProblem(f, [1.0], (0.0, 1.0), 1.0)
path = resilience_along(prob, (p, μ) -> μ, 1.0:-0.07:-0.2; u0 = [1.0])
path.metrics.resilience                         # 2√μ, falling to zero: critical slowing down
path.transition                                 # (kind = :fold, …)
```

No ODE solver is a dependency: functions that integrate take the algorithm (`alg`), for example
`Tsit5()` from OrdinaryDiffEqTsit5. Case-study packages supply only model glue, such as named
equilibria and which terms are new infections.

## Vignettes

- [`00_core_resilience_workflow`](vignettes/00_core_resilience_workflow/00_core_resilience_workflow.md) — core resilience workflow around a grazed vegetation threshold (`steady_state`, `resilience_along`, `recovery`, `basin_stability`, `ramped_series`, and univariate `early_warning`).
- [`01_tipping_quasipotentials_ews`](vignettes/01_tipping_quasipotentials_ews/01_tipping_quasipotentials_ews.md) — 2D fold/cusp/Hopf continuation, 1D/2D Freidlin–Wentzell quasipotentials, R-/N-tipping, and spatial/multivariate early-warning signals.

## Status

Not registered; ResilienceCore and EcologicalInterfaces are fetched by URL through
`[sources]` (Julia ≥ 1.13). Tests: `julia --project -e 'using Pkg; Pkg.test()'`.
