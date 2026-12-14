# Core resilience workflow: how close is my ecosystem to a threshold?
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [The model: grazed vegetation (May
  1977)](#the-model-grazed-vegetation-may-1977)
- [1. Equilibria and local resilience
  (`steady_state`)](#1-equilibria-and-local-resilience-steady_state)
- [2. Tracking resilience to the tipping point
  (`resilience_along`)](#2-tracking-resilience-to-the-tipping-point-resilience_along)
- [3. Pulse recovery: safe vs. stressed regime
  (`recovery`)](#3-pulse-recovery-safe-vs-stressed-regime-recovery)
- [4. Global resilience: shrinking basin of attraction
  (`basin_stability`)](#4-global-resilience-shrinking-basin-of-attraction-basin_stability)
- [5. Univariate early-warning signals (`ramped_series` +
  `early_warning`)](#5-univariate-early-warning-signals-ramped_series--early_warning)
- [References](#references)

## Overview

A central question in ecological management is: **how close is my
dynamical system to a regime-shift threshold?** `DynamicalResilience.jl`
answers this from five complementary angles on any SciML problem:

1.  **Equilibria and local stability (`steady_state`, `linearise`,
    `resilience`)** — find the vegetated equilibrium and measure its
    asymptotic return rate;
2.  **Parameter continuation (`resilience_along`)** — track equilibrium
    biomass and resilience along a stressor gradient and detect whether
    stability is lost at a fold or Hopf bifurcation;
3.  **Pulse recovery (`recovery`)** — measure empirical return time and
    return rate from paired simulations after a disturbance;
4.  **Global resilience (`basin_stability`)** — estimate the fraction of
    random perturbations from which the ecosystem returns to the desired
    attractor;
5.  **Univariate early-warning signals (`ramped_series`,
    `early_warning`)** — detect rising variance and lag-1
    autocorrelation (Kendall’s $\tau$) in a noisy time series
    approaching the tipping point.

## Setup

``` julia
using DynamicalResilience
using OrdinaryDiffEqTsit5
using StochasticDiffEq
using SciMLBase
using Plots
using Printf
```

## The model: grazed vegetation (May 1977)

Consider May’s (1977) classic model of logistic vegetation biomass $V$
under Holling type-III grazing pressure $c$:

$$
\frac{dV}{dt} = r V \left(1 - \frac{V}{K}\right) - \frac{c V^2}{h^2 + V^2},
$$

with $r = 1.0$, $K = 10.0$, $h = 1.0$. As grazing $c$ increases, the
high-biomass vegetated state loses stability at a saddle-node (fold)
bifurcation around $c^* \approx 2.60$ and collapses to a degraded
low-biomass state.

``` julia
function grazed_veg(u, p, t)
    V = u[1]
    return [p.r * V * (1.0 - V / p.K) - p.c * V^2 / (p.h^2 + V^2)]
end

p_base = (r = 1.0, K = 10.0, h = 1.0, c = 1.5)
prob_base = ODEProblem(grazed_veg, [8.0], (0.0, 80.0), p_base)
```

    ODEProblem with uType Vector{Float64} and tType Float64. In-place: false
    Non-trivial mass matrix: false
    timespan: (0.0, 80.0)
    u0: 1-element Vector{Float64}:
     8.0

## 1. Equilibria and local resilience (`steady_state`)

At baseline grazing ($c = 1.5$), `steady_state` locates the vegetated
equilibrium by damped Newton iteration, and `linearise` returns a
`ContinuousJacobian` ready for `resilience` (minus the leading real
eigenvalue):

``` julia
ss = steady_state(prob_base, [8.0])
J  = linearise(prob_base, ss.u)

@printf "Baseline grazing c = %.2f:\n" p_base.c
@printf "  Equilibrium biomass V* = %.4f (converged = %s, residual = %.2e)\n" ss.u[1] ss.converged ss.residual
@printf "  Stable                 = %s\n" isstable(J)
@printf "  Local resilience       = %.4f\n" resilience(J)
```

    Baseline grazing c = 1.50:
      Equilibrium biomass V* = 8.1969 (converged = true, residual = 3.75e-12)
      Stable                 = true
      Local resilience       = 0.6447

## 2. Tracking resilience to the tipping point (`resilience_along`)

To see how far $c = 1.5$ lies from collapse, we continue the vegetated
branch across $c \in [1.0, 2.8]$ with `resilience_along`:

``` julia
c_grid = collect(1.0:0.05:2.8)
path = resilience_along(
    prob_base,
    (p, c_val) -> merge(p, (c = c_val,)),
    c_grid;
    u0 = ss.u,
)

tr = path.transition
@printf "Detected transition: kind = :%s, estimated threshold c* ≈ %.3f (last stable index = %d)\n" tr.kind tr.estimate tr.index

stable_mask = path.stable
p1 = plot(c_grid[stable_mask], [u[1] for u in path.equilibrium[stable_mask]];
          lw = 2.5, color = :forestgreen, label = "Vegetated equilibrium V*",
          xlabel = "Grazing pressure c", ylabel = "Biomass V*",
          title = "Equilibrium branch")
vline!(p1, [tr.estimate]; color = :crimson, ls = :dash, lw = 1.5,
       label = "Fold c* ≈ $(round(tr.estimate; digits = 2))")

p2 = plot(c_grid[stable_mask], path.metrics.resilience[stable_mask];
          lw = 2.5, color = :steelblue, label = "Local resilience (-Re λ₁)",
          xlabel = "Grazing pressure c", ylabel = "Resilience",
          title = "Critical slowing down")
vline!(p2, [tr.estimate]; color = :crimson, ls = :dash, lw = 1.5, label = false)

plot(p1, p2; layout = (1, 2), size = (860, 340))
```

    Detected transition: kind = :fold, estimated threshold c* ≈ 2.625 (last stable index = 33)

![](00_core_resilience_workflow_files/figure-commonmark/cell-5-output-2.svg)

Local resilience drops steadily toward zero as $c \to c^* \approx 2.60$
— the hallmark of critical slowing down ahead of a fold bifurcation.

## 3. Pulse recovery: safe vs. stressed regime (`recovery`)

Next we compare empirical recovery after a small biomass pulse at
$c = 1.5$ (far from the threshold) versus $c = 2.45$ (close to the
threshold). Note that `recovery` returns both `return_time` and an
asymptotic `return_rate` that matches linearised `resilience`:

``` julia
prob_near = remake(prob_base; p = merge(p_base, (c = 2.45,)))
ss_near   = steady_state(prob_near, [6.0])
prob_safe = remake(prob_base; u0 = ss.u)
prob_st   = remake(prob_near; u0 = ss_near.u)

rec_safe = recovery(
    prob_safe, Tsit5();
    perturb = (u, rng) -> [u[1] - 0.15],
    horizon = 40.0, interval = 0.25, tol = 0.05,
)
rec_near = recovery(
    prob_st, Tsit5();
    perturb = (u, rng) -> [u[1] - 0.15],
    horizon = 40.0, interval = 0.25, tol = 0.05,
)

@printf "c = 1.50: return_time = %5.2f, empirical return_rate = %.4f (linearised = %.4f)\n" rec_safe.return_time rec_safe.return_rate resilience(linearise(prob_safe, ss.u))
@printf "c = 2.45: return_time = %5.2f, empirical return_rate = %.4f (linearised = %.4f)\n" rec_near.return_time rec_near.return_rate resilience(linearise(prob_st, ss_near.u))
```

    c = 1.50: return_time =  4.75, empirical return_rate = 0.6445 (linearised = 0.6447)
    c = 2.45: return_time = 13.25, empirical return_rate = 0.2348 (linearised = 0.2350)

``` julia
plot(rec_safe.t, rec_safe.distance; lw = 2.5, color = :steelblue,
     label = "c = 1.50 (safe)", xlabel = "Time since pulse",
     ylabel = "|V(t) - V*|", title = "Pulse recovery slows dramatically near the fold")
plot!(rec_near.t, rec_near.distance; lw = 2.5, color = :darkorange,
      label = "c = 2.45 (near threshold)")
```

![](00_core_resilience_workflow_files/figure-commonmark/cell-7-output-1.svg)

## 4. Global resilience: shrinking basin of attraction (`basin_stability`)

Local resilience measures response to tiny shocks; `basin_stability`
(Menck et al. 2013) measures the fraction of large random perturbations
across $V \in [0, 10]$ from which the ecosystem recovers to the
vegetated state ($V > 3.0$).

``` julia
c_bs = [1.5, 1.9, 2.2, 2.45, 2.55]
bs_frac = Float64[]
bs_se   = Float64[]

for cv in c_bs
    pr = remake(prob_base; p = merge(p_base, (c = cv,)), tspan = (0.0, 60.0))
    res = basin_stability(
        pr, Tsit5();
        sample_perturbation = (u, rng) -> [10.0 * rand(rng)],
        returned = u -> u[1] > 3.0,
        trajectories = 200,
        ensemble = SciMLBase.EnsembleSerial(),
        seed = 42,
        save_everystep = false,
    )
    push!(bs_frac, res.fraction)
    push!(bs_se, res.se)
    @printf "  c = %.2f -> basin stability = %.3f ± %.3f\n" cv res.fraction res.se
end
```

      c = 1.50 -> basin stability = 1.000 ± 0.000
      c = 1.90 -> basin stability = 0.890 ± 0.022
      c = 2.20 -> basin stability = 0.825 ± 0.027
      c = 2.45 -> basin stability = 0.705 ± 0.032
      c = 2.55 -> basin stability = 0.660 ± 0.033

Even before the fold is reached, the vegetated basin shrinks sharply —
meaning modest environmental disturbances can push the system into the
degraded state well before $c = c^*$.

## 5. Univariate early-warning signals (`ramped_series` + `early_warning`)

Finally, suppose we cannot observe the equations directly and only have
a noisy biomass time series as grazing ramps slowly from $c = 1.4$ to
$c = 2.45$. We simulate an `SDEProblem` with `ramped_series` and apply
`early_warning`:

``` julia
sde_drift(u, p, t) = grazed_veg(u, p, t)
sde_noise(u, p, t) = [0.06]
sde_prob = SDEProblem(sde_drift, sde_noise, ss.u, (0.0, 400.0), merge(p_base, (c = 1.4,)))

ts = ramped_series(
    sde_prob, EM();
    saveat = 0.0:0.5:400.0,
    ramp = (p0, t) -> merge(p0, (c = 1.4 + (2.45 - 1.4) * (t / 400.0),)),
    observe = u -> u[1],
    seed = 2026,
    dt = 0.05,
)

ews = early_warning(Float64.(ts.x); t = ts.t, window = 0.4, detrend = :gaussian, bandwidth = 0.12)
@printf "Univariate early-warning Kendall's τ:\n"
@printf "  Variance τ = %+.3f\n" ews.tau_variance
@printf "  Lag-1 AC τ = %+.3f\n" ews.tau_ac1
```

    Univariate early-warning Kendall's τ:
      Variance τ = +0.790
      Lag-1 AC τ = +0.614

``` julia
p_ts = plot(ts.t, Float64.(ts.x); color = :forestgreen, lw = 1.2, label = "V(t)",
            ylabel = "Biomass", title = "Ramped noisy trajectory (c: 1.4 → 2.45)")
p_var = plot(ews.t, ews.variance; color = :steelblue, lw = 2.0,
             label = @sprintf("Variance (τ = %+.2f)", ews.tau_variance),
             ylabel = "Variance")
p_ac = plot(ews.t, ews.ac1; color = :darkorange, lw = 2.0,
            label = @sprintf("Lag-1 AC (τ = %+.2f)", ews.tau_ac1),
            xlabel = "Time", ylabel = "AR(1)")
plot(p_ts, p_var, p_ac; layout = (3, 1), size = (780, 620))
```

![](00_core_resilience_workflow_files/figure-commonmark/cell-10-output-1.svg)

Both rolling variance and lag-1 autocorrelation trend upward
($\tau > 0$) as the ramped ecosystem approaches the fold threshold. For
2D fold/cusp/Hopf continuation, Freidlin–Wentzell quasipotentials,
R-/N-tipping, and spatial or multivariate early-warning indicators,
continue to tutorial 01 (`01_tipping_quasipotentials_ews`).

## References

- Dakos, V., et al. (2012). Methods for detecting early warnings of
  critical transitions in time series illustrated using simulated
  ecological data. *PLoS ONE*, 7(7), e41010.
- May, R. M. (1977). Thresholds and breakpoints in ecosystems with a
  multiplicity of stable states. *Nature*, 269, 471–477.
- Menck, P. J., Heitzig, J., Marwan, N., & Kurths, J. (2013). How basin
  stability complements the linear-stability paradigm. *Nature Physics*,
  9, 89–92.
- Scheffer, M., et al. (2009). Early-warning signals for critical
  transitions. *Nature*, 461, 53–59.
