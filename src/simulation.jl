# Simulation-based resilience on SciML's integrator interface: recovery after a pulse, basin
# stability and early-warning indicators. Every function takes `(prob, alg)` as `solve` does, so
# it works for ODE, SDE, discrete-time and jump problems and for any model package whose problems
# implement the integrator contract below.
#
# The contract, as used here:
# - `init(prob, alg; kwargs...)` (with `seed` passed through when given);
# - `step!(integ, dt, true)`: advance exactly `dt`;
# - `reinit!(integ)`: restart from the problem's initial state (and, for integrators that keep
#   their own random streams, from the same streams, so the run replays exactly);
# - `integ.u`, `integ.t`;
# - to apply a pulse: `set_u!(integ, u)`, or else in-place mutation of `integ.u` followed by
#   `derivative_discontinuity!(integ, true)` (or the deprecated `u_modified!`);
# - optionally `check_error(integ)`;
# - `integ.p` assignment, only for `ramped_series` with a `ramp`;
# - for `basin_stability`: `solve` on an `EnsembleProblem` whose `prob_func(prob, ctx)` uses `remake`.

# Whether `f` has a method for these arguments other than SciMLBase's generic fallback, which only
# throws "not implemented".
function implemented(f, args...)
    hasmethod(f, Tuple{map(typeof, args)...}) || return false
    return parentmodule(which(f, Tuple{map(typeof, args)...})) !== SciMLBase
end

function mark_modified!(integ)
    if implemented(SciMLBase.derivative_discontinuity!, integ, true)
        SciMLBase.derivative_discontinuity!(integ, true)
    elseif implemented(SciMLBase.u_modified!, integ, true)
        SciMLBase.u_modified!(integ, true)
    end
    return integ
end

# Put the state `new` into the integrator; `new === integ.u` means the perturbation mutated it.
function apply_state!(integ, new)
    if new === integ.u
        mark_modified!(integ)
    elseif implemented(SciMLBase.set_u!, integ, new)
        SciMLBase.set_u!(integ, new)
    elseif integ.u isa AbstractArray
        copyto!(integ.u, new)
        mark_modified!(integ)
    else
        throw(
            ArgumentError(
                "cannot apply the perturbed state: $(typeof(integ)) implements neither " *
                    "`set_u!` nor a mutable array state; make `perturb` mutate `u` in place"
            )
        )
    end
    return integ
end

function ok(integ)
    return !implemented(SciMLBase.check_error, integ) ||
        SciMLBase.successful_retcode(SciMLBase.check_error(integ))
end

# Step to time `t` exactly (no-op if already there).
function advance_to!(integ, t)
    gap = t - integ.t
    gap > 0 && SciMLBase.step!(integ, gap, true)
    return ok(integ)
end

snapshot(x) = x isa AbstractArray ? copy(x) : x

# Only the current state is read, so SciML's own differential-equation integrators are started
# without saving every step (which OrdinaryDiffEq also requires before `set_u!`); other problem
# types get no extra keyword, since their `init` may not accept it.
init_defaults(prob) = prob isa SciMLBase.AbstractDEProblem ? (save_everystep = false,) : (;)

# Private sentinel so keyword calls to `SciMLBase.init` have a concrete, ambiguity-free
# dispatch target even when no solver package (e.g. DiffEqBase / OrdinaryDiffEq) is loaded.
struct _UninitializedSolverSentinel end

@noinline function SciMLBase.init(
        prob::_UninitializedSolverSentinel,
        alg::_UninitializedSolverSentinel;
        kwargs...,
    )
    return throw(MethodError(SciMLBase.init, (prob, alg)))
end

function init_run(prob, alg, seed; kwargs...)
    opts = merge(init_defaults(prob), values(kwargs))
    return seed === nothing ? SciMLBase.init(prob, alg; opts...) :
        SciMLBase.init(prob, alg; seed = seed, opts...)
end

"""
    recovery(prob, alg; perturb, observe = identity, t_pulse = first(prob.tspan),
             horizon = last(prob.tspan) - t_pulse, interval, distance = (a, b) -> norm(a .- b),
             seed = nothing, perturbed_seed = seed, rng = Random.default_rng(), tol = 0.01,
             window = (0.1, 1e-4), kwargs...)
        -> (t, distance, return_time, return_rate, retcode)

Recovery after a pulse, from paired simulations of `prob` with the algorithm `alg`.

The control run is integrated to `t_pulse` and then recorded every `interval` until
`t_pulse + horizon`. The perturbed run repeats it up to `t_pulse`, where the state is replaced
by `perturb(u, rng)` (which may return a new state or mutate `u` in place and return it), and is
recorded on the same grid. `t` is time since the pulse and `distance[k]` is
`distance(observe(perturbed), observe(control))` at `t[k]`; `distance[1]` is the size of the
pulse as seen through `observe`.

The two runs share their random numbers, so the distance measures the response to the pulse
rather than to different noise:

- **without `seed`** the perturbed run is the control replayed with `reinit!`. That is exact for
  deterministic problems and for integrators that restore their random streams on `reinit!`;
- **with `seed`** each run is a fresh `init(prob, alg; seed)`, the perturbed one with
  `perturbed_seed` (equal to `seed` by default; pass a different value for independent noise).
  For SDE problems the noise is then shared exactly only with fixed steps (`adaptive = false`,
  `dt = …` in `kwargs`), because adaptive steps sample the noise at state-dependent times.

`return_time` is the first `t` at which the distance falls to `tol` times its initial value
(`Inf` if it does not within the horizon). `return_rate` is minus the slope of a least-squares
fit of `log(distance)` against `t` over the points where the distance lies between
`window[2]` and `window[1]` times its initial value, so it measures the asymptotic return once
fast modes have died out; it is `NaN` if fewer than three points fall in that window. For a
small pulse to a stable equilibrium it approaches `resilience(linearise(prob, u*))`, and per
step for a map, `-log ρ(J)`.

`kwargs` are passed to `init` (so a fixed solver step is `dt = …`, separate from the recording
`interval`). `retcode` is `:Success`, or `:Failure` if either run's
`check_error` reported a failure (the series then stop there).
"""
function recovery(
        prob, alg; perturb, observe = identity, t_pulse = first(prob.tspan),
        horizon = last(prob.tspan) - t_pulse, interval,
        distance = (a, b) -> norm(a .- b),
        seed = nothing, perturbed_seed = seed, rng::AbstractRNG = Random.default_rng(),
        tol::Real = 0.01, window::Tuple{Real, Real} = (0.1, 1.0e-4), kwargs...
    )
    n = floor(Int, horizon / interval + 1.0e-9)
    n ≥ 1 || throw(ArgumentError("horizon must be at least one recording interval"))
    grid = t_pulse .+ interval .* (0:n)

    control = Vector{Any}(undef, 0)
    integ = init_run(prob, alg, seed; kwargs...)
    good = advance_to!(integ, t_pulse)
    good && push!(control, snapshot(observe(integ.u)))
    for k in 1:n
        good || break
        good = advance_to!(integ, grid[k + 1])
        good && push!(control, snapshot(observe(integ.u)))
    end

    if seed === nothing
        SciMLBase.reinit!(integ)
    else
        integ = init_run(prob, alg, perturbed_seed; kwargs...)
    end
    d = Float64[]
    good2 = advance_to!(integ, t_pulse)
    if good2
        apply_state!(integ, perturb(integ.u, rng))
        isempty(control) || push!(d, distance(observe(integ.u), control[1]))
    end
    for k in 1:n
        (good2 && k + 1 ≤ length(control)) || break
        good2 = advance_to!(integ, grid[k + 1])
        good2 && push!(d, distance(observe(integ.u), control[k + 1]))
    end

    t = collect(grid[1:length(d)]) .- t_pulse
    return (
        t = t, distance = d, return_time = return_time(t, d, tol),
        return_rate = return_rate(t, d, window),
        retcode = good && good2 ? :Success : :Failure,
    )
end

function return_time(t, d, tol)
    isempty(d) && return NaN
    k = findfirst(x -> x ≤ tol * d[1], d)
    return k === nothing ? Inf : t[k]
end

function return_rate(t, d, window)
    isempty(d) && return NaN
    hi, lo = window
    keep = [i for i in eachindex(d) if lo * d[1] ≤ d[i] ≤ hi * d[1] && d[i] > 0]
    length(keep) < 3 && return NaN
    x, y = t[keep], log.(d[keep])
    x̄, ȳ = sum(x) / length(x), sum(y) / length(y)
    return -sum((x .- x̄) .* (y .- ȳ)) / sum(abs2, x .- x̄)
end

"""
    clopper_pearson_ci(k::Integer, n::Integer; alpha::Real = 0.05) -> (p, lower, upper)

Exact Clopper–Pearson confidence interval for a binomial proportion ``k / n`` at two-sided
significance level `alpha`, computed by inverting the exact binomial tail probabilities
with zero external statistical package dependencies.
"""
function clopper_pearson_ci(k::Integer, n::Integer; alpha::Real = 0.05)
    n >= 1 || throw(ArgumentError("n must be at least 1, got $n"))
    0 <= k <= n || throw(ArgumentError("k must satisfy 0 <= k <= n, got k=$k, n=$n"))
    0.0 < alpha < 1.0 || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    kf = Int(k)
    nf = Int(n)
    af = Float64(alpha)
    p = kf / nf
    if kf == 0
        return (p = p, lower = 0.0, upper = 1.0 - (af / 2.0)^(1.0 / nf))
    elseif kf == nf
        return (p = p, lower = (af / 2.0)^(1.0 / nf), upper = 1.0)
    end
    # Precompute log-factorials up to n for exact log-binomial tail evaluation
    lfact = zeros(Float64, nf + 1)
    for i in 2:nf
        lfact[i + 1] = lfact[i] + log(Float64(i))
    end
    lfn = lfact[nf + 1]
    lchoose(j) = lfn - lfact[j + 1] - lfact[nf - j + 1]
    function tail_upper(q::Float64)
        lq = log(q)
        l1q = log(1.0 - q)
        s = 0.0
        for j in kf:nf
            s += exp(lchoose(j) + j * lq + (nf - j) * l1q)
        end
        return s
    end
    function tail_lower(q::Float64)
        lq = log(q)
        l1q = log(1.0 - q)
        s = 0.0
        for j in 0:kf
            s += exp(lchoose(j) + j * lq + (nf - j) * l1q)
        end
        return s
    end
    a, b = 1.0e-12, p
    for _ in 1:48
        m = 0.5 * (a + b)
        if tail_upper(m) < af / 2.0
            a = m
        else
            b = m
        end
    end
    lo = 0.5 * (a + b)
    a, b = p, 1.0 - 1.0e-12
    for _ in 1:48
        m = 0.5 * (a + b)
        if tail_lower(m) < af / 2.0
            b = m
        else
            a = m
        end
    end
    hi = 0.5 * (a + b)
    return (p = p, lower = lo, upper = hi)
end

"""
    basin_stability(prob, alg; sample_perturbation, returned, observe = identity,
                    trajectories = 1000, ensemble = EnsembleThreads(), tspan = prob.tspan,
                    seed = nothing, kwargs...)
        -> (fraction, se, ci95, returned, trajectories, failed)
    basin_stability(rhs::Function, u0, tspan::Tuple{Real,Real}, p, alg; kwargs...)
        -> (fraction, se, ci95, returned, trajectories, failed)

The fraction of random perturbations from which the system returns (Menck et al. 2013).
The 5-argument form constructs an `ODEProblem` from plain RHS closure `rhs(u, p, t)` (or
in-place `rhs!(du, u, p, t)`), initial state `u0`, `tspan`, and parameters `p`.

Each trajectory starts from `sample_perturbation(copy(prob.u0), rng)`, with `prob.u0` normally
the attractor and `rng` the trajectory's own random number generator (`ctx.rng` of an
`EnsembleProblem`, reproducible when `seed` is given). It is solved over `tspan` with `alg` and
counts as having returned if `returned(observe(final state))` is true. `fraction` is
`returned / (trajectories - failed)`, `se` its binomial standard error, and `ci95` the exact
95% Clopper–Pearson confidence interval `(lower, upper)`; trajectories whose solve failed are
counted in `failed` and excluded, never silently treated as not returning.
`kwargs` go to `solve` (for example `save_everystep = false`).

`noise` matters only for problems that store their own random seed (a `seed` field, as an
`SDEProblem` or the problems of the ecorecipes simulation packages do). With
`noise = :independent` (the default) each trajectory gets its own seed, drawn from its
ensemble `rng`, so trajectories differ in their noise as well as their starting state.
`noise = :common` keeps the problem's seed for every trajectory, so all share one noise
realisation and differ only in their starting state; that estimates basin stability under one
fixed noise path, not the stochastic basin stability. Deterministic problems are unaffected.
"""
function basin_stability(
        prob, alg; sample_perturbation, returned, observe = identity,
        trajectories::Integer = 1000,
        ensemble = SciMLBase.EnsembleThreads(), tspan = prob.tspan,
        seed = nothing,
        noise::Symbol = :independent, kwargs...
    )
    noise in (:independent, :common) ||
        throw(ArgumentError("noise must be :independent or :common, got :$noise"))
    base = prob.u0
    reseed = noise === :independent && hasproperty(prob, :seed)
    function pf(p, ctx)
        u0 = sample_perturbation(copy(base), ctx.rng)
        reseed || return SciMLBase.remake(p; u0 = u0, tspan = tspan)
        return SciMLBase.remake(
            p; u0 = u0, tspan = tspan,
            seed = rand(ctx.rng, UInt32) + one(UInt64)
        )
    end
    function of(sol, ctx)
        SciMLBase.successful_retcode(sol) || return (missing, false)
        return (Bool(returned(observe(sol.u[end]))), false)
    end
    ens = SciMLBase.EnsembleProblem(prob; prob_func = pf, output_func = of)
    sim = seed === nothing ?
        SciMLBase.solve(ens, alg, ensemble; trajectories = trajectories, kwargs...) :
        SciMLBase.solve(
            ens, alg, ensemble; trajectories = trajectories, seed = seed,
            kwargs...
        )
    outcomes = sim.u
    failed = count(ismissing, outcomes)
    k = count(x -> x === true, outcomes)
    m = trajectories - failed
    p = m == 0 ? NaN : k / m
    ci95 = if m == 0
        (NaN, NaN)
    else
        cp = clopper_pearson_ci(k, m; alpha = 0.05)
        (cp.lower, cp.upper)
    end
    return (
        fraction = p, se = m == 0 ? NaN : sqrt(p * (1 - p) / m), ci95 = ci95,
        returned = k, trajectories = trajectories, failed = failed,
    )
end

function basin_stability(rhs::Function, u0, tspan::Tuple{Real, Real}, p, alg; kwargs...)
    prob = _ode_from_closure(rhs, u0, tspan, p)
    return basin_stability(prob, alg; kwargs...)
end

"""
    directional_shock_threshold(prob::ODEProblem, xstar, shock_fn, alg;
                                survived, z_min = 0.0, z_max = 1.0,
                                tspan = prob.tspan, tol = 1e-4, maxiters = 40,
                                solve_kwargs...)
        -> (threshold, bracket, converged, iterations, survived_max)

Locate the deterministic directional pulse-shock threshold ``\\delta_{\\Psi,\\text{witness}}``
(upper-bound collapse witness; Halekotte & Feudel 2020) for a biological shock operator
``x^+ = \\Psi(x^*, z)`` (`shock_fn(xstar, z)`) by bisection on `z ∈ [z_min, z_max]`.

Each candidate shock `z` integrates `prob` from `u0 = shock_fn(xstar, z)` over `tspan` with
`alg` and tests `survived(u_end) -> Bool`. If the system survives even at `z_max`, returns
`threshold = z_max`, `survived_max = true`, `converged = false`.
"""
function directional_shock_threshold(
        prob::ODEProblem, xstar::AbstractVector{<:Real}, shock_fn, alg;
        survived, z_min::Real = 0.0, z_max::Real = 1.0,
        tspan = prob.tspan, tol::Real = 1.0e-4, maxiters::Integer = 40,
        solve_kwargs...
    )
    xs = collect(Float64, xstar)
    lo = Float64(z_min)
    hi = Float64(z_max)
    hi > lo || throw(ArgumentError("z_max must exceed z_min, got ($lo, $hi)"))
    tol > 0 || throw(ArgumentError("tol must be positive"))

    function _check_shock(z::Float64)
        u0 = collect(Float64, shock_fn(xs, z))
        p_z = SciMLBase.remake(prob; u0 = u0, tspan = (Float64(tspan[1]), Float64(tspan[2])))
        sol = SciMLBase.solve(p_z, alg; save_everystep = false, solve_kwargs...)
        SciMLBase.successful_retcode(sol) || return false
        u_end = collect(Float64, sol.u[end])
        any(!isfinite, u_end) && return false
        return Bool(survived(u_end))
    end

    if _check_shock(hi)
        return (threshold = hi, bracket = (hi, hi), converged = false, iterations = 0, survived_max = true)
    end
    if !_check_shock(lo)
        return (threshold = lo, bracket = (lo, lo), converged = false, iterations = 0, survived_max = false)
    end
    iters = 0
    for k in 1:Int(maxiters)
        iters = k
        mid = 0.5 * (lo + hi)
        if _check_shock(mid)
            lo = mid
        else
            hi = mid
        end
        if hi - lo <= tol * max(1.0, abs(hi))
            return (threshold = 0.5 * (lo + hi), bracket = (lo, hi), converged = true, iterations = iters, survived_max = false)
        end
    end
    return (threshold = 0.5 * (lo + hi), bracket = (lo, hi), converged = false, iterations = iters, survived_max = false)
end

"""
    trace_separatrix_2d(prob::ODEProblem, saddle, alg; p = prob.p, t = first(prob.tspan),
                        eps = 1e-4, tmax = 40.0, domain_fn = x -> true, solve_kwargs...)
        -> (branches, stable_eigvec, stable_eigval)

Reconstruct both branches of the 1D basin boundary (stable manifold) of a 2D hyperbolic
saddle `saddle` by integrating the time-reversed flow ``\\dot{x} = -f(x)`` from
`saddle ± eps * v_s`, where `v_s` is the unit eigenvector corresponding to the negative
eigenvalue of ``J(\\text{saddle})``. Stops each branch cleanly if it leaves `domain_fn(x)`.
"""
function trace_separatrix_2d(
        prob::ODEProblem, saddle::AbstractVector{<:Real}, alg;
        p = prob.p, t = first(prob.tspan),
        eps::Real = 1.0e-4, tmax::Real = 40.0,
        domain_fn = x -> true, solve_kwargs...
    )
    xs = collect(Float64, saddle)
    length(xs) == 2 || throw(ArgumentError("trace_separatrix_2d requires a 2D saddle, got length $(length(xs))"))
    J = rhs_jacobian(prob, xs, p, t)
    ev = eigen(J)
    real_vals = real.(ev.values)
    idx_s = argmin(real_vals)
    real_vals[idx_s] < 0.0 || throw(ArgumentError("saddle must have a negative eigenvalue, got $(ev.values)"))
    vs = real.(ev.vectors[:, idx_s])
    vs ./= norm(vs)

    t0 = Float64(t)
    neg_rhs = let prob = prob, p = p, t0 = t0
        (u, _p, _tau) -> -rhs(prob, u, p, t0)
    end
    branches = Matrix{Float64}[]
    for sgn in (-1.0, 1.0)
        u0 = xs .+ (sgn * Float64(eps)) .* vs
        p_rev = ODEProblem(neg_rhs, u0, (0.0, Float64(tmax)))
        sol = SciMLBase.solve(p_rev, alg; save_everystep = true, solve_kwargs...)
        pts = Vector{Vector{Float64}}()
        push!(pts, copy(xs))
        for u in sol.u
            uv = collect(Float64, u)
            (all(isfinite, uv) && domain_fn(uv)) || break
            push!(pts, uv)
        end
        mat = Matrix{Float64}(undef, 2, length(pts))
        for (j, pt) in enumerate(pts)
            mat[:, j] .= pt
        end
        push!(branches, mat)
    end
    return (branches = branches, stable_eigvec = vs, stable_eigval = real_vals[idx_s])
end

"""
    ramped_series(prob, alg; saveat, ramp = nothing, observe = identity, seed = nothing, kwargs...)
        -> (t, x)

A time series from one run of `prob`, recorded at the times `saveat`, for
[`early_warning`](@ref). With `ramp = (p0, t) -> p`, the parameter is set to `ramp(prob.p, t)`
at each recording time (piecewise constant between them, so the ramp should be slow on that
grid); the integrator must then allow `integ.p` to be assigned, as OrdinaryDiffEq and
StochasticDiffEq integrators do. With `ramp = nothing` the forcing must already be in the model.
`x[k] = observe(u(t[k]))`.
"""
function ramped_series(
        prob, alg; saveat, ramp = nothing, observe = identity, seed = nothing,
        kwargs...
    )
    times = collect(saveat)
    integ = init_run(prob, alg, seed; kwargs...)
    p0 = prob.p
    xs = Any[]
    ts = eltype(times)[]
    for τ in times
        if ramp !== nothing
            integ.p = ramp(p0, integ.t)
            mark_modified!(integ)
        end
        advance_to!(integ, τ) || break
        push!(ts, τ)
        push!(xs, snapshot(observe(integ.u)))
    end
    return (t = ts, x = [x for x in xs])
end

"""
    early_warning(x::AbstractVector; t = 1:length(x), window = 0.5, detrend = :gaussian,
                  bandwidth = 0.1)
        -> (t, variance, ac1, tau_variance, tau_ac1, residuals)

Early-warning indicators of critical slowing down (Scheffer et al. 2009; Dakos et al. 2012):
rolling variance and lag-1 autocorrelation of the detrended series, and Kendall's τ of each
against time. A rise in both, with τ well above zero, is the signature of a system losing
resilience as it approaches a bifurcation.

- `detrend`: `:gaussian` subtracts a Gaussian kernel smoother with standard deviation
  `bandwidth` (as a fraction of the series length if below 1, otherwise in samples);
  `:linear` subtracts a least-squares line; `:none` leaves the series.
- `window`: the rolling window, as a fraction of the series length if below 1, otherwise in
  samples. Indicator `k` uses the window ending at sample `window + k - 1`, and its time is
  that sample's `t`.
"""
function early_warning(
        x::AbstractVector{<:Real}; t = 1:length(x), window::Real = 0.5,
        detrend::Symbol = :gaussian,
        bandwidth::Real = 0.1
    )
    n = length(x)
    length(t) == n || throw(ArgumentError("t and x must have the same length"))
    w = window < 1 ? max(3, round(Int, window * n)) : Int(window)
    3 ≤ w ≤ n ||
        throw(ArgumentError("the window must hold between 3 and $n samples, got $w"))
    r = residuals(Float64.(x), Float64.(collect(t)), detrend, bandwidth)
    m = n - w + 1
    v, a = zeros(m), zeros(m)
    for k in 1:m
        s = view(r, k:(k + w - 1))
        μ = sum(s) / w
        c = s .- μ
        v[k] = sum(abs2, c) / (w - 1)
        a[k] = sum(c[i] * c[i + 1] for i in 1:(w - 1)) / sum(abs2, c)
    end
    te = collect(t)[w:n]
    return (
        t = te, variance = v, ac1 = a, tau_variance = kendall_tau(te, v),
        tau_ac1 = kendall_tau(te, a),
        residuals = r,
    )
end

function residuals(x, t, detrend, bandwidth)
    n = length(x)
    detrend === :none && return copy(x)
    if detrend === :linear
        t̄, x̄ = sum(t) / n, sum(x) / n
        b = sum((t .- t̄) .* (x .- x̄)) / sum(abs2, t .- t̄)
        return x .- (x̄ .+ b .* (t .- t̄))
    elseif detrend === :gaussian
        bw = bandwidth < 1 ? bandwidth * n : float(bandwidth)
        reach = ceil(Int, 4bw)
        smooth = similar(x)
        for i in 1:n
            lo, hi = max(1, i - reach), min(n, i + reach)
            wts = [exp(-((j - i) / bw)^2 / 2) for j in lo:hi]
            smooth[i] = sum(wts .* view(x, lo:hi)) / sum(wts)
        end
        return x .- smooth
    end
    return throw(ArgumentError("detrend must be :gaussian, :linear or :none, got :$detrend"))
end

# Kendall's τ-b
function kendall_tau(x, y)
    n = length(x)
    conc = disc = tx = ty = 0
    for i in 1:(n - 1), j in (i + 1):n
        sx, sy = sign(x[j] - x[i]), sign(y[j] - y[i])
        if sx == 0 && sy == 0
            continue
        elseif sx == 0
            tx += 1
        elseif sy == 0
            ty += 1
        elseif sx == sy
            conc += 1
        else
            disc += 1
        end
    end
    denom = sqrt(float(conc + disc + tx) * float(conc + disc + ty))
    return denom == 0 ? NaN : (conc - disc) / denom
end
