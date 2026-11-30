# Tipping points, Freidlin–Wentzell quasipotentials, and early-warning signals
Simon Frost

- [Overview](#overview)
- [1. May (1977) grazing model: 2D fold–cusp continuation & 1D
  potential](#1-may-1977-grazing-model-2d-foldcusp-continuation--1d-potential)
- [2. Nolting & Abbott (2016): 2D non-gradient quasipotentials &
  gMAM](#2-nolting--abbott-2016-2d-non-gradient-quasipotentials--gmam)
- [3. Rate-induced (R-) and noise-induced (N-) tipping (Ashwin et
  al. 2012)](#3-rate-induced-r--and-noise-induced-n--tipping-ashwin-et-al-2012)
- [4. Spatial & multivariate early-warning signals (Dakos et al. 2010;
  Kéfi et
  al. 2014)](#4-spatial--multivariate-early-warning-signals-dakos-et-al-2010-kéfi-et-al-2014)
- [References](#references)

## Overview

Ecological regime shifts arise through three distinct mechanisms (Ashwin
et al. 2012): **bifurcation-induced tipping (B-tipping)** when a slow
parameter crosses a fold or Hopf boundary, **noise-induced tipping
(N-tipping)** when stochastic fluctuations drive the state across a
potential or quasipotential barrier, and **rate-induced tipping
(R-tipping)** when environmental forcing outpaces the system’s ability
to track a moving equilibrium.

This tutorial replicates four landmark studies using
`DynamicalResilience.jl`:

1.  **May (1977) & Scheffer et al. (2001):** 2D fold–cusp bifurcation
    continuation and 1D potential landscapes with Kramers escape-time
    scaling in a grazed vegetation model, plus the 2D Hopf curve of the
    Rosenzweig–MacArthur predator–prey model.
2.  **Nolting & Abbott (2016, *Ecology* 97:850–864):** 2D
    Freidlin–Wentzell quasipotential landscapes, gradient
    vs. circulatory vector-field decomposition, and geometric minimum
    action paths (gMAM; Heymann & Vanden-Eijnden 2008) in non-gradient
    ecosystems.
3.  **Ashwin et al. (2012) & Wieczorek et al. (2011):** critical rate
    bisection for R-tipping and Monte Carlo Kramers-slope verification
    for N-tipping.
4.  **Dakos et al. (2010, 2011) & Kéfi et al. (2014):** spatial
    early-warning signals (Moran’s $I$, spatial variance, skewness, 2D
    DFT spectral reddening) and multivariate community early-warning
    indicators (dominant covariance and VAR(1) eigenvalues).

``` julia
using DynamicalResilience
using OrdinaryDiffEqTsit5: Tsit5
using StochasticDiffEq: EM
using SciMLBase: ODEProblem, SDEProblem
using LinearAlgebra, Printf, Random, Statistics
using Plots
gr()
```

    Plots.GRBackend()

## 1. May (1977) grazing model: 2D fold–cusp continuation & 1D potential

In May’s (1977) classic vegetation–herbivore model (revisited by
Scheffer et al. 2001), biomass $x$ grows logistically at rate $r$
towards carrying capacity $K$ while experiencing Type III saturating
grazing at rate $c$:

$$\frac{dx}{dt} = r x \left(1 - \frac{x}{K}\right) - c \frac{x^2}{x^2 + h^2}.$$

Analytically (with $r = 1, h = 1$), the two saddle-node (fold) branches
meet at a codimension-2 **cusp bifurcation** at
$K_c = 3\sqrt{3} \approx 5.1962$, $c_c = 8/(3\sqrt{3}) \approx 1.5396$,
and $x_c = \sqrt{3} \approx 1.7321$. Below $K_c$ grazing transitions are
smooth; above $K_c$, the system exhibits hysteresis and abrupt collapse
across the fold wedge.

``` julia
f_may(u, p, t) = [p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)]
prob_may = ODEProblem(f_may, [5.0], (0.0, 1.0), (r = 1.0, h = 1.0, c = 2.1, K = 10.0))

# Exact codimension-2 cusp via augmented Newton
cp = cusp_point(prob_may, :c, :K, [1.8]; p1_init = 1.5, p2_init = 5.5)
@printf("Cusp point:  K = %.6f (exact %.6f), c = %.6f (exact %.6f), x = %.6f (exact %.6f)\n",
        cp.p2, 3 * sqrt(3), cp.p1, 8 / (3 * sqrt(3)), cp.u[1], sqrt(3))

# Trace both fold branches from K = 12 down to K = 5.3
K_grid = collect(range(12.0, 5.3; length = 60))
fc_upper = fold_curve_2d(prob_may, :c, :K, [5.5], K_grid; p1_init = 3.1)
fc_lower = fold_curve_2d(prob_may, :c, :K, [1.05], K_grid; p1_init = 1.8)

# 1D potential landscape inside the bistable wedge (K = 10, c = 2.1)
pot = potential_1d(prob_may, (0.02, 10.0); n = 500, sigma = 0.25)
for b in pot.barriers
    @printf("Attractor x* = %.3f -> saddle %.3f (%s): ΔU = %.4f, V = 2ΔU = %.4f, τ_K(σ=0.25) = %.3e\n",
            b.attractor, b.saddle, b.direction, b.barrier, b.quasipotential, b.kramers_time)
end

p1 = plot(fc_upper.p2, fc_upper.p1; lw = 2.2, label = "Upper fold (collapse)",
          xlabel = "Carrying capacity K", ylabel = "Grazing rate c",
          title = "May (1977) 2D fold–cusp diagram")
plot!(p1, fc_lower.p2, fc_lower.p1; lw = 2.2, ls = :dash, label = "Lower fold (recovery)")
scatter!(p1, [cp.p2], [cp.p1]; ms = 7, color = :red, label = "Cusp (3√3, 8/3√3)")
scatter!(p1, [10.0], [2.1]; ms = 6, color = :black, label = "Bistable point (10, 2.1)")

p2 = plot(pot.x, pot.U; lw = 2.2, label = "U(x)", xlabel = "Vegetation biomass x",
          ylabel = "Potential U(x)", title = "1D potential landscape (K=10, c=2.1)")
scatter!(p2, [a.x for a in pot.attractors], [a.U for a in pot.attractors];
         ms = 6, color = :forestgreen, label = "Attractors")
scatter!(p2, [s.x for s in pot.saddles], [s.U for s in pot.saddles];
         ms = 6, markershape = :diamond, color = :crimson, label = "Saddle")

plot(p1, p2; layout = (1, 2), size = (920, 380))
```

    Cusp point:  K = 5.196152 (exact 5.196152), c = 1.539601 (exact 1.539601), x = 1.732051 (exact 1.732051)
    Attractor x* = 0.617 -> saddle 2.284 (right): ΔU = 0.2010, V = 2ΔU = 0.4019, τ_K(σ=0.25) = 1.033e+04
    Attractor x* = 7.100 -> saddle 2.284 (left): ΔU = 1.5227, V = 2ΔU = 3.0453, τ_K(σ=0.25) = 2.553e+22

![](01_tipping_quasipotentials_ews_files/figure-commonmark/cell-3-output-2.svg)

In 2D predator–prey systems, `hopf_curve_2d` traces the codimension-1
Hopf boundary where equilibria lose stability to limit cycles (the
Rosenzweig–MacArthur *paradox of enrichment*):

``` julia
function f_rm(u, p, t)
    N, P = u[1], u[2]
    fr = p.a * N / (1.0 + p.a * p.h * N)
    return [p.r * N * (1.0 - N / p.K) - fr * P, p.e * fr * P - p.m * P]
end
p_rm = (r = 1.0, K = 3.0, a = 1.0, h = 0.5, e = 0.6, m = 0.25)
N0 = p_rm.m / (p_rm.a * (p_rm.e - p_rm.m * p_rm.h))
K0 = 1.0 / (p_rm.a * p_rm.h) + 2.0 * N0
P0 = p_rm.r * (1.0 - N0 / K0) * (1.0 + p_rm.a * p_rm.h * N0) / p_rm.a
prob_rm = ODEProblem(f_rm, [N0, P0], (0.0, 1.0), p_rm)
ms = collect(range(0.20, 0.55; length = 15))
hc = hopf_curve_2d(prob_rm, :K, :m, [N0, P0], ms; p1_init = K0)
max_err = maximum(abs(hc.p1[k] - (1 / (p_rm.a * p_rm.h) + 2 * ms[k] / (p_rm.a * (p_rm.e - ms[k] * p_rm.h))))
                  for k in eachindex(ms))
@printf("Rosenzweig–MacArthur Hopf curve: %d/%d converged, max error vs exact K_Hopf(m) = %.2e\n",
        count(hc.is_hopf), length(ms), max_err)
```

    Rosenzweig–MacArthur Hopf curve: 15/15 converged, max error vs exact K_Hopf(m) = 2.27e-10

## 2. Nolting & Abbott (2016): 2D non-gradient quasipotentials & gMAM

Most multi-species ecological models are **non-gradient**: their vector
field cannot be written as $f = -\nabla U$, so no classical potential
exists. Freidlin–Wentzell theory generalises the potential to the
**quasipotential** $V(x)$, decomposing any smooth vector field into an
orthogonal gradient part and a circulatory (rotational) part (Nolting &
Abbott 2016, *Ecology* 97:850–864):

$$f(x, y) = f_{\text{grad}}(x, y) + f_{\text{circ}}(x, y), \qquad
f_{\text{grad}} = -\tfrac{1}{2}\nabla V, \qquad
\langle f_{\text{grad}}, f_{\text{circ}} \rangle = 0.$$

We examine two non-gradient systems:

1.  A **spiraling rotational double well**
    $f(x, y) = (x - x^3 + \omega y,\; -y + \omega(x - x^3))$
    ($\omega = 0.8$), where circulation bends the minimum action
    transition path dramatically off the $x$-axis even though the exact
    Freidlin–Wentzell barrier remains $V = 2\Delta U = 0.5$.
2.  An **asymmetric bistable competitive community** with small
    immigration, where forward and reverse quasipotential barriers
    differ ($V_{1\to 2} \neq V_{2\to 1}$), causing asymmetric basin
    depths that local eigenvalues alone cannot predict.

``` julia
# 1. Rotational non-gradient double well (exact V = 0.5, nonzero curl)
ω = 0.8
f_rot(u, p, t) = [(u[1] - u[1]^3) + ω * u[2], -u[2] + ω * (u[1] - u[1]^3)]
prob_rot = ODEProblem(f_rot, [-1.0, 0.0], (0.0, 1.0))

xs_q = collect(range(-1.5, 1.5; length = 61))
ys_q = collect(range(-1.2, 1.2; length = 49))
qp = quasipotential_2d(prob_rot, [-1.0, 0.0], xs_q, ys_q; radius = 3)
map_rot = minimum_action_path(prob_rot, [-1.0, 0.0], [1.0, 0.0]; n_points = 55, max_iter = 600)

# 2. Asymmetric non-gradient bistable 2-species competition
f_comp(u, p, t) = [u[1] * (1.0 - u[1] - 1.8 * u[2]) + 0.02,
                   u[2] * (1.0 - u[2] - 1.6 * u[1]) + 0.03]
prob_comp = ODEProblem(f_comp, [1.0, 0.02], (0.0, 1.0))
eq1 = steady_state(prob_comp, [1.0, 0.02]).u
eq2 = steady_state(prob_comp, [0.02, 1.0]).u
m12 = minimum_action_path(prob_comp, eq1, eq2; n_points = 50, max_iter = 500)
m21 = minimum_action_path(prob_comp, eq2, eq1; n_points = 50, max_iter = 500)

@printf("Rotational double well (ω=%.1f): gMAM V = %.4f (exact 0.5000), max |y| along instanton = %.3f\n",
        ω, map_rot.quasipotential, maximum(abs, map_rot.path[2, :]))
@printf("Asymmetric competition: V(eq1 -> eq2) = %.5f, V(eq2 -> eq1) = %.5f (ratio %.2fx)\n",
        m12.quasipotential, m21.quasipotential, m21.quasipotential / m12.quasipotential)

p_qp = contourf(qp.xs, qp.ys, clamp.(qp.V', 0.0, 1.2); levels = 20, color = :viridis,
                xlabel = "x", ylabel = "y", title = "2D quasipotential V(x,y) & gMAM instanton")
plot!(p_qp, map_rot.path[1, :], map_rot.path[2, :]; lw = 2.8, color = :white,
      label = "gMAM path (-1→+1)")
scatter!(p_qp, [-1.0, 1.0], [0.0, 0.0]; ms = 6, color = :cyan, label = "Attractors")
scatter!(p_qp, [map_rot.saddle[1]], [map_rot.saddle[2]]; ms = 7, markershape = :diamond,
         color = :red, label = "Saddle")

# Show asymmetric competition instantons in phase space
p_as = plot(m12.path[1, :], m12.path[2, :]; lw = 2.5, label = @sprintf("eq1→eq2 (V=%.4f)", m12.quasipotential),
            xlabel = "Species 1", ylabel = "Species 2", title = "Asymmetric non-gradient transition paths")
plot!(p_as, m21.path[1, :], m21.path[2, :]; lw = 2.5, ls = :dash,
      label = @sprintf("eq2→eq1 (V=%.4f)", m21.quasipotential))
scatter!(p_as, [eq1[1], eq2[1]], [eq1[2], eq2[2]]; ms = 6, color = :forestgreen, label = "Attractors")
scatter!(p_as, [m12.saddle[1]], [m12.saddle[2]]; ms = 7, markershape = :diamond,
         color = :crimson, label = "Saddle")

plot(p_qp, p_as; layout = (1, 2), size = (940, 390))
```

    Rotational double well (ω=0.8): gMAM V = 0.5024 (exact 0.5000), max |y| along instanton = 0.217
    Asymmetric competition: V(eq1 -> eq2) = 0.01184, V(eq2 -> eq1) = 0.06802 (ratio 5.74x)

![](01_tipping_quasipotentials_ews_files/figure-commonmark/cell-5-output-2.svg)

## 3. Rate-induced (R-) and noise-induced (N-) tipping (Ashwin et al. 2012)

Even when every frozen-parameter equilibrium is linearly stable, forcing
a parameter too rapidly can knock a trajectory out of the moving basin
of attraction (**R-tipping**). Consider Ashwin et al.’s (2012) moving
saddle-node model $\dot{x} = (x + \lambda(t))^2 - 1$ with bounded shift
$\lambda(t) = L \tanh(r t / L)$ ($L = 4$): every frozen equilibrium
$x^*(\lambda) = -\lambda - 1$ has eigenvalue $-2 < 0$, yet above a sharp
critical rate $r_c$ the state escapes.

Meanwhile, for stochastic double-well dynamics
$dx = (x - x^3)\,dt + \sigma\,dW$, `noise_tipping_probability` estimates
escape probabilities and censoring-adjusted mean first-passage times
across noise levels $\sigma$, recovering the Freidlin–Wentzell Kramers
slope $V = 2\Delta U = 0.5$ from $\log(\text{MFPT})$ vs. $1/\sigma^2$.

``` julia
L_shift = 4.0
prob_rtip(r) = ODEProblem((u, p, t) -> [(u[1] + L_shift * tanh(p * t / L_shift))^2 - 1.0],
                          [-1.0], (0.0, 40.0), r)
tipped_r(u) = !isfinite(u[1]) || u[1] > -1.0

rates = collect(range(0.4, 3.0; length = 18))
rscan = rate_tipping_scan(prob_rtip, rates; alg = Tsit5(), tipped_pred = tipped_r)
lo, hi = rscan.critical_rate_bracket
rc = critical_tipping_rate(prob_rtip, lo, hi; alg = Tsit5(), tipped_pred = tipped_r, tol = 1e-4)
@printf("R-tipping critical rate (L = %.1f tanh shift): r_c = %.5f (bracket [%.4f, %.4f])\n",
        L_shift, rc.rate, rc.bracket[1], rc.bracket[2])

# N-tipping Kramers slope verification on double well (exact V = 2ΔU = 0.5)
sde_dw = SDEProblem((u, p, t) -> [u[1] - u[1]^3], (u, p, t) -> [1.0], [1.0], (0.0, 40.0))
sigmas = [0.42, 0.48, 0.56, 0.68, 0.82]
ntip = noise_tipping_probability(sde_dw, sigmas; n_trials = 200, alg = EM(),
                                 tipped_pred = u -> u[1] < -0.5,
                                 check_dt = 0.2, dt = 0.02, adaptive = false,
                                 rng = Xoshiro(2026))
@printf("N-tipping Kramers slope: %.3f (exact V = 0.500, R² = %.3f)\n",
        ntip.kramers_slope, ntip.kramers_r2)

p_r = scatter(rscan.rates, Float64.(rscan.tipped); ms = 6, color = :navy,
              xlabel = "Forcing rate r", ylabel = "Tipped (0 = tracked, 1 = escaped)",
              title = "Ashwin et al. (2012) R-tipping scan", label = "Rate scan")
vline!(p_r, [rc.rate]; lw = 2, ls = :dash, color = :crimson,
       label = @sprintf("r_c = %.3f", rc.rate))

inv_s2 = 1.0 ./ (ntip.sigmas .^ 2)
p_n = scatter(inv_s2, log.(ntip.mfpt_mle); ms = 6, color = :darkorange,
              xlabel = "1 / σ²", ylabel = "log(MFPT_MLE)",
              title = "Kramers N-tipping scaling (double well)", label = "Monte Carlo")
plot!(p_n, inv_s2, ntip.kramers_intercept .+ ntip.kramers_slope .* inv_s2;
      lw = 2, color = :black, label = @sprintf("slope = %.2f (exact 0.50)", ntip.kramers_slope))

plot(p_r, p_n; layout = (1, 2), size = (920, 380))
```

    R-tipping critical rate (L = 4.0 tanh shift): r_c = 2.25882 (bracket [2.2587, 2.2589])
    N-tipping Kramers slope: 0.537 (exact V = 0.500, R² = 0.990)

![](01_tipping_quasipotentials_ews_files/figure-commonmark/cell-6-output-2.svg)

## 4. Spatial & multivariate early-warning signals (Dakos et al. 2010; Kéfi et al. 2014)

In spatially extended ecosystems (such as dryland vegetation), critical
slowing down manifests as rising **spatial variance**, **lag-1 Moran’s
$I$ spatial autocorrelation**, and **2D DFT low-frequency reddening**
across lattice snapshots (`spatial_ews`). In multi-species communities
without spatial maps, `multivariate_ews` tracks the dominant eigenvalue
of the rolling sample covariance matrix (`max_cov_eig`) and the spectral
radius of the local VAR(1) matrix (`max_ar1_eig`).

``` julia
rng = Xoshiro(42)

# Simulate 8 snapshots of a 24×24 coupled spatial vegetation lattice approaching a fold
nr, nc = 24, 24
c_vals = collect(range(1.6, 2.55; length = 8))
snaps = Matrix{Float64}[]
for c_cur in c_vals
    # Start near high-vegetation state and integrate noisy diffusive May grazing PDE
    Z = fill(5.0, nr, nc) .+ 0.2 .* randn(rng, nr, nc)
    dt_p = 0.05
    D_diff = 0.35
    for _ in 1:180
        Zn = similar(Z)
        for j in 1:nc, i in 1:nr
            ip, im = (i == nr ? 1 : i + 1), (i == 1 ? nr : i - 1)
            jp, jm = (j == nc ? 1 : j + 1), (j == 1 ? nc : j - 1)
            lap = Z[ip, j] + Z[im, j] + Z[i, jp] + Z[i, jm] - 4.0 * Z[i, j]
            x = max(Z[i, j], 0.01)
            drift = x * (1.0 - x / 10.0) - c_cur * x^2 / (x^2 + 1.0)
            Zn[i, j] = max(0.01, x + dt_p * (drift + D_diff * lap) + 0.12 * sqrt(dt_p) * randn(rng))
        end
        Z = Zn
    end
    push!(snaps, Z)
end

sews = spatial_ews(snaps; t = c_vals, periodic = true)
@printf("Spatial EWS Kendall τ: variance = %+.2f, Moran's I = %+.2f, DFT reddening = %+.2f\n",
        sews.tau_variance, sews.tau_moran_i, sews.tau_dft_ratio)

# Multivariate community EWS on a 3-species VAR(1) approaching a transition
T_m = 160
X_comm = zeros(Float64, T_m, 3)
A_comm = [0.48 0.12 0.04; 0.09 0.44 0.10; 0.04 0.08 0.38]
for t in 2:T_m
    sc = 0.55 + 0.80 * (t - 1) / (T_m - 1)
    X_comm[t, :] = (sc .* A_comm) * X_comm[t - 1, :] .+ (0.06 + 0.12 * (t - 1) / (T_m - 1)) .* randn(rng, 3)
end
mews = multivariate_ews(X_comm; window = 50, detrend = :none)
@printf("Multivariate EWS Kendall τ: max_cov_eig = %+.2f, max_ar1_eig = %+.2f, mean_ar1 = %+.2f\n",
        mews.tau_max_cov_eig, mews.tau_max_ar1_eig, mews.tau_mean_ar1)

p_sp = plot(c_vals, sews.moran_i; lw = 2.2, marker = :circle, label = "Moran's I",
            xlabel = "Grazing pressure c", ylabel = "Spatial indicator",
            title = "Spatial EWS approaching fold")
plot!(p_sp, c_vals, sews.dft_low_freq_ratio; lw = 2.2, marker = :square,
      label = "DFT low-freq ratio")

p_mv = plot(mews.t, mews.max_cov_eig; lw = 2.2, label = @sprintf("max_cov_eig (τ=%.2f)", mews.tau_max_cov_eig),
            xlabel = "Time", ylabel = "Indicator", title = "Multivariate EWS (3-species community)")
plot!(p_mv, mews.t, mews.max_ar1_eig; lw = 2.2, ls = :dash,
      label = @sprintf("max_ar1_eig (τ=%.2f)", mews.tau_max_ar1_eig))

plot(p_sp, p_mv; layout = (1, 2), size = (920, 380))
```

    Spatial EWS Kendall τ: variance = +0.71, Moran's I = +0.64, DFT reddening = +0.64
    Multivariate EWS Kendall τ: max_cov_eig = +0.92, max_ar1_eig = +0.56, mean_ar1 = +0.88

![](01_tipping_quasipotentials_ews_files/figure-commonmark/cell-7-output-2.svg)

## References

- Ashwin, P., Wieczorek, S., Vitolo, R., & Cox, P. (2012). Tipping
  points in open systems: bifurcation, noise-induced and rate-dependent
  examples in the climate system. *Phil. Trans. R. Soc. A*, 370,
  1166–1184.
- Dakos, V., Kéfi, S., Rietkerk, M., van Nes, E. H., & Scheffer, M.
  (2011). Slowing down in spatially patterned ecosystems at the brink of
  collapse. *Am. Nat.*, 177, E153–E166.
- Heymann, M., & Vanden-Eijnden, E. (2008). The geometric minimum action
  method: a least action principle on the space of curves. *Comm. Pure
  Appl. Math.*, 61, 1052–1117.
- Kéfi, S., Guttal, V., Brock, W. A., et al. (2014). Early warning
  signals of ecological transitions: methods for spatial patterns. *PLoS
  ONE*, 9, e92097.
- May, R. M. (1977). Thresholds and breakpoints in ecosystems with a
  multiplicity of stable states. *Nature*, 269, 471–477.
- Nolting, B. C., & Abbott, K. C. (2016). Balls, cups, and
  quasi-potentials: quantifying stability in stochastic systems.
  *Ecology*, 97, 850–864.
- Scheffer, M., Carpenter, S., Foley, J. A., Folke, C., & Walker, B.
  (2001). Catastrophic shifts in ecosystems. *Nature*, 413, 591–596.
- Wieczorek, S., Ashwin, P., Luke, C. M., & Cox, P. M. (2011).
  Excitability in ramped systems: the compost-bomb instability.
  *Proc. R. Soc. A*, 467, 1243–1269.
