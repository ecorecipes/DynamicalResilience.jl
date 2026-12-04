# DynamicalResilience.jl

Resilience of dynamical systems written as SciML problems. Where
[ResilienceCore.jl](https://ecorecipes.github.io/ResilienceCore.jl/dev/) defines what a
linearised operator means and which metrics apply to it, this package finds the points to
linearise at, follows them across 1D and 2D bifurcation boundaries, quantifies global
potential and quasipotential barriers, analyses rate- and noise-induced tipping, and
computes univariate, multivariate, and spatial early-warning signals:

| question | function | returns |
|---|---|---|
| where is the equilibrium? | [`steady_state`](@ref) (Newton, or integrate then refine; fixed points of `DiscreteProblem`s) | the state and whether it converged |
| will a pathogen invade? | [`reproduction_number`](@ref) (next-generation method) | R₀, F, V and K = FV⁻¹ |
| is a seasonal cycle stable? | [`period_map_jacobian`](@ref), [`periodic_orbit`](@ref) | a `DiscreteJacobian`: the Floquet multipliers |
| is a fixed point of any map stable? | [`map_jacobian`](@ref), [`fixed_point`](@ref) | a `DiscreteJacobian` and the fixed point |
| how far is the threshold? | [`resilience_along`](@ref), [`fold_curve_2d`](@ref), [`cusp_point`](@ref), [`hopf_curve_2d`](@ref) | 1D continuation and 2D codimension-2 fold, cusp, and Hopf curves |
| how deep is the basin barrier? | [`potential_1d`](@ref), [`kramers_escape_time`](@ref), [`minimum_action_path`](@ref), [`quasipotential_2d`](@ref) | 1D potentials, Kramers escape times, gMAM transition paths, and 2D quasipotential decomposition |
| will fast forcing or noise tip the system? | [`rate_tipping_scan`](@ref), [`critical_tipping_rate`](@ref), [`noise_tipping_probability`](@ref) | R-tipping critical rate and N-tipping escape probability / MFPT / Kramers slope |
| are early warnings rising? | [`early_warning`](@ref), [`multivariate_ews`](@ref), [`spatial_ews`](@ref), [`irregular_ews`](@ref), [`debiased_ews`](@ref), [`kendall_tau`](@ref) | rolling univariate, multivariate, spatial, irregular-sampling, and noise-debiased EWS with Kendall's τ trends |
| how informative is an EWS? | [`ews_blackwell_channel`](@ref) | calibrated `DecisionAnalysis.Experiment` channel and Blackwell deficiency across safe vs near-tipping regimes |
| how uncertain is resilience? | [`metrics_over`](@ref) | metrics and quantiles over parameter draws, with counts of draws without a stable equilibrium |

No ODE solver is a dependency. Functions that integrate take the algorithm as `alg`, for
example `Tsit5()` from OrdinaryDiffEqTsit5 or `EM()` from StochasticDiffEq.

[`steady_state`](@ref), [`resilience_along`](@ref), [`basin_stability`](@ref),
[`potential_1d`](@ref), [`fold_curve_2d`](@ref), and [`cusp_point`](@ref) also accept plain
Julia RHS closures directly without manually constructing an `ODEProblem` (and
`potential_1d(f, xrange)` additionally accepts a scalar 1-argument `f(x)` or 3-argument
`f(u, p, t)`).

## Example: approaching a fold and tracing a 2D cusp

As a parameter brings a stable equilibrium towards a fold (saddle-node) bifurcation, its
resilience, the return rate after a small perturbation, falls to zero like a square root. This
is critical slowing down, the basis of early-warning indicators.

```julia
using DynamicalResilience, SciMLBase

f(u, μ, t) = [μ - u[1]^2]                     # stable branch √μ, resilience 2√μ
prob = ODEProblem(f, [1.0], (0.0, 1.0), 1.0)
path = resilience_along(prob, (p, μ) -> μ, 1.0:-0.05:0.01; u0 = [1.0])
path.metrics.resilience                       # 2√μ: 2.0, 1.95, …, 0.45 at μ = 0.05
```

For two-parameter models such as May's (1977) grazing model, [`fold_curve_2d`](@ref) traces
the saddle-node curve and [`cusp_point`](@ref) pinpoints the codimension-2 cusp directly:

```julia
f_may(u, p, t) = [p.r * u[1] * (1 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)]
prob_may = ODEProblem(f_may, [3.0], (0.0, 1.0), (r = 1.0, h = 1.0, c = 2.0, K = 10.0))
cp = cusp_point(prob_may, :c, :K, [1.8]; p1_init = 1.5, p2_init = 5.5)  # K = 3√3, c = 8/(3√3)
```

Case-study packages (for example Chytridiomycosis.jl) supply only model glue: which named
equilibria a model has and which terms are new infections.
