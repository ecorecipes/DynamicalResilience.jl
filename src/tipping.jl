# Rate-induced (R-) tipping and noise-induced (N-) tipping analysis
# (Wieczorek et al. 2011; Ashwin et al. 2012).

function _eval_rate_run(
        prob_fn, rate::Real, u0, tspan, alg, tipped_pred,
        tipped_on_failure::Bool, trajectory_pred::Bool, solve_kwargs
    )
    prob = prob_fn(float(rate))
    if u0 !== nothing || tspan !== nothing
        kw = NamedTuple()
        if u0 !== nothing
            kw = merge(kw, (u0 = collect(Float64, u0),))
        end
        if tspan !== nothing
            kw = merge(kw, (tspan = (Float64(tspan[1]), Float64(tspan[2])),))
        end
        prob = remake(prob; kw...)
    end
    sol = if trajectory_pred
        SciMLBase.solve(prob, alg; save_everystep = true, solve_kwargs...)
    else
        SciMLBase.solve(prob, alg; save_everystep = false, solve_kwargs...)
    end
    ok_rc = SciMLBase.successful_retcode(sol)
    u_end = collect(Float64, sol.u[end])
    if !ok_rc || any(!isfinite, u_end)
        return (tipped = tipped_on_failure, final_state = u_end, retcode = sol.retcode)
    end
    did_tip = trajectory_pred ? Bool(tipped_pred(sol)) : Bool(tipped_pred(u_end))
    return (tipped = did_tip, final_state = u_end, retcode = sol.retcode)
end

"""
    rate_tipping_scan(prob_fn, rates; u0 = nothing, tspan = nothing, alg, tipped_pred,
                      tipped_on_failure = true, trajectory_pred = false, solve_kwargs...)
        -> (rates, tipped, final_states, retcodes, critical_rate_bracket)

Scan a non-autonomous parameter ramp across `rates` to detect **rate-induced tipping
(R-tipping)** (Wieczorek et al. 2011; Ashwin et al. 2012): tipping driven by the speed of
environmental change even when every frozen-parameter equilibrium remains linearly stable.

`prob_fn(r)` returns a SciML problem (typically an `ODEProblem`) whose parameter ramp uses
rate `r`; optional `u0` and `tspan` override the problem via `remake`. Each problem is solved
with `alg` and classified by `tipped_pred(u_end) -> Bool` on the final state (or, when
`trajectory_pred = true`, by `tipped_pred(sol) -> Bool` over the full saved trajectory to
detect transient quasi-extinction or threshold crossings). `tipped_on_failure = true` treats
finite-time escape / solver divergence as tipped.

Returns:
- `rates`: vector of scanned rates;
- `tipped`: `BitVector` indicating whether each rate tipped;
- `final_states`: final state vector for each run;
- `retcodes`: solver return codes;
- `critical_rate_bracket`: `(r_lo, r_hi)` of the first transition from non-tipped to tipped
  (`nothing` if no such transition occurred on the grid), suitable as input to
  [`critical_tipping_rate`](@ref).
"""
function rate_tipping_scan(
        prob_fn, rates::AbstractVector{<:Real}; u0 = nothing,
        tspan = nothing, alg, tipped_pred,
        tipped_on_failure::Bool = true, trajectory_pred::Bool = false, solve_kwargs...
    )
    isempty(rates) && throw(ArgumentError("rates must be non-empty"))
    rs = collect(Float64, rates)
    n = length(rs)
    tipped = falses(n)
    final_states = Vector{Vector{Float64}}(undef, n)
    retcodes = Vector{Any}(undef, n)
    for k in 1:n
        res = _eval_rate_run(
            prob_fn, rs[k], u0, tspan, alg, tipped_pred, tipped_on_failure,
            trajectory_pred, solve_kwargs
        )
        tipped[k] = res.tipped
        final_states[k] = res.final_state
        retcodes[k] = res.retcode
    end
    bracket = nothing
    for k in 1:(n - 1)
        if !tipped[k] && tipped[k + 1]
            bracket = (rs[k], rs[k + 1])
            break
        end
    end
    return (
        rates = rs, tipped = tipped, final_states = final_states, retcodes = retcodes,
        critical_rate_bracket = bracket,
    )
end

"""
    critical_tipping_rate(prob_fn, r_low, r_high; u0 = nothing, tspan = nothing, alg,
                          tipped_pred, tol = 1e-4, maxiters = 50,
                          tipped_on_failure = true, trajectory_pred = false, solve_kwargs...)
        -> (rate, bracket, converged, iterations)

Locate the critical R-tipping rate ``r_c \\in [r_{\\text{low}}, r_{\\text{high}}]`` by
bisection, where `r_low` does not tip (`!tipped_pred`) and `r_high` tips (`tipped_pred`).
Set `trajectory_pred = true` to pass the full trajectory `sol` to `tipped_pred(sol)` for
detecting transient quasi-extinction or threshold violations. Stop when
`hi - lo <= tol * max(1, abs(hi))` or after `maxiters` bisection steps.
"""
function critical_tipping_rate(
        prob_fn, r_low::Real, r_high::Real; u0 = nothing,
        tspan = nothing, alg, tipped_pred, tol::Real = 1.0e-4,
        maxiters::Integer = 50, tipped_on_failure::Bool = true,
        trajectory_pred::Bool = false, solve_kwargs...
    )
    lo, hi = Float64(r_low), Float64(r_high)
    hi > lo || throw(ArgumentError("r_high must exceed r_low, got ($lo, $hi)"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))

    t_lo = _eval_rate_run(
        prob_fn, lo, u0, tspan, alg, tipped_pred, tipped_on_failure,
        trajectory_pred, solve_kwargs
    ).tipped
    t_hi = _eval_rate_run(
        prob_fn, hi, u0, tspan, alg, tipped_pred, tipped_on_failure,
        trajectory_pred, solve_kwargs
    ).tipped
    if t_lo || !t_hi
        return (rate = NaN, bracket = (lo, hi), converged = false, iterations = 0)
    end

    iters = 0
    for k in 1:Int(maxiters)
        iters = k
        mid = 0.5 * (lo + hi)
        t_mid = _eval_rate_run(
            prob_fn, mid, u0, tspan, alg, tipped_pred, tipped_on_failure,
            trajectory_pred, solve_kwargs
        ).tipped
        if t_mid
            hi = mid
        else
            lo = mid
        end
        if hi - lo <= tol * max(1.0, abs(hi))
            return (
                rate = 0.5 * (lo + hi), bracket = (lo, hi), converged = true,
                iterations = iters,
            )
        end
    end
    return (rate = 0.5 * (lo + hi), bracket = (lo, hi), converged = false, iterations = iters)
end

function _scale_sde_noise(sde_prob, σ::Float64)
    f_raw = hasproperty(sde_prob.f, :f) ? sde_prob.f.f : sde_prob.f
    g_orig = sde_prob.g
    if isinplace(sde_prob)
        g_scaled! = let g_orig = g_orig, σ = σ
            function (du, u, p, t)
                g_orig(du, u, p, t)
                du .*= σ
                return du
            end
        end
        return SciMLBase.SDEProblem(
            f_raw, g_scaled!, copy(sde_prob.u0), sde_prob.tspan,
            sde_prob.p
        )
    else
        g_scaled = let g_orig = g_orig, σ = σ
            (u, p, t) -> σ .* g_orig(u, p, t)
        end
        return SciMLBase.SDEProblem(
            f_raw, g_scaled, copy(sde_prob.u0), sde_prob.tspan,
            sde_prob.p
        )
    end
end

"""
    noise_tipping_probability(sde_prob, sigmas; n_trials = 200, tspan = sde_prob.tspan, alg,
                              tipped_pred, set_sigma = nothing, check_dt = nothing,
                              rng = Random.default_rng(), solve_kwargs...)
        -> (sigmas, escape_probability, se, n_escaped, n_trials, mfpt, mfpt_mle,
            kramers_slope, kramers_intercept, kramers_r2)

Monte Carlo analysis of **noise-induced tipping (N-tipping)** across noise intensities
`sigmas`.

For each `σ` in `sigmas`, `sde_prob` is adapted by `set_sigma(sde_prob, σ)` (or, when
`set_sigma === nothing`, by scaling `sde_prob.g` by `σ`). Each of `n_trials` independent
trajectories is stepped from `tspan[1]` to `tspan[2]` using SciML's integrator interface
(`init`, `step!`), stopping as soon as `tipped_pred(u)` becomes `true` and recording the
first-passage time.

Returns:
- `escape_probability`: empirical escape fraction within `tspan` and binomial `se`;
- `n_escaped`, `n_trials`: counts of escaped trials and total trials;
- `mfpt`: mean first-passage time conditional on escaping (`NaN` if no trial escaped);
- `mfpt_mle`: right-censoring-adjusted exponential MLE
  ``(\\sum_{\\text{esc}} t_i + n_{\\text{cens}} T) / n_{\\text{esc}}``, which directly estimates
  the Kramers mean escape time ``\\mathbb{E}[\\tau]`` even when not all trials escape;
- `kramers_slope`, `kramers_intercept`, `kramers_r2`: OLS regression of `log(mfpt_mle)` on
  `1 / σ²` across noise levels with at least 3 escapes; under Freidlin–Wentzell theory,
  `kramers_slope` estimates the quasipotential barrier ``V = 2\\,\\Delta U``.
"""
function noise_tipping_probability(
        sde_prob, sigmas::AbstractVector{<:Real};
        n_trials::Integer = 200, tspan = sde_prob.tspan, alg,
        tipped_pred, set_sigma = nothing,
        check_dt::Union{Nothing, Real} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        solve_kwargs...
    )
    isempty(sigmas) && throw(ArgumentError("sigmas must be non-empty"))
    n_tr = Int(n_trials)
    n_tr >= 1 || throw(ArgumentError("n_trials must be at least 1, got $n_tr"))
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    T = t1 - t0
    T > 0 || throw(ArgumentError("tspan must have positive duration"))

    sig_vec = collect(Float64, sigmas)
    all(>(0), sig_vec) || throw(ArgumentError("all sigmas must be strictly positive"))
    dt_check = check_dt === nothing ? T / 100.0 : Float64(check_dt)
    dt_check > 0 || throw(ArgumentError("check_dt must be positive"))
    n_steps = max(1, ceil(Int, T / dt_check))
    step_sz = T / n_steps

    m = length(sig_vec)
    esc_prob = Vector{Float64}(undef, m)
    se_vec = Vector{Float64}(undef, m)
    n_esc = Vector{Int}(undef, m)
    mfpt = fill(NaN, m)
    mfpt_mle = fill(NaN, m)

    for (idx, σ) in enumerate(sig_vec)
        base_prob = set_sigma === nothing ? _scale_sde_noise(sde_prob, σ) :
            set_sigma(sde_prob, σ)
        prob_σ = remake(base_prob; tspan = (t0, t1))

        escaped = 0
        sum_esc_t = 0.0
        for _ in 1:n_tr
            seed_i = rand(rng, UInt32) + one(UInt64)
            integ = init_run(prob_σ, alg, seed_i; solve_kwargs...)
            did_escape = false
            t_esc = T
            for s in 1:n_steps
                target_t = min(t1, t0 + s * step_sz)
                if !advance_to!(integ, target_t)
                    did_escape = true
                    t_esc = max(0.0, Float64(integ.t) - t0)
                    break
                end
                if any(!isfinite, integ.u) || Bool(tipped_pred(integ.u))
                    did_escape = true
                    t_esc = max(0.0, Float64(integ.t) - t0)
                    break
                end
            end
            if did_escape
                escaped += 1
                sum_esc_t += t_esc
            end
        end

        p_hat = escaped / n_tr
        esc_prob[idx] = p_hat
        se_vec[idx] = sqrt(p_hat * (1.0 - p_hat) / n_tr)
        n_esc[idx] = escaped
        if escaped > 0
            mfpt[idx] = sum_esc_t / escaped
            mfpt_mle[idx] = (sum_esc_t + (n_tr - escaped) * T) / escaped
        end
    end

    # Kramers regression: log(mfpt_mle) ≈ intercept + V * (1 / σ²)
    valid = [i for i in 1:m if n_esc[i] >= 3 && isfinite(mfpt_mle[i]) && mfpt_mle[i] > 0.0]
    k_slope = NaN
    k_intercept = NaN
    k_r2 = NaN
    if length(valid) >= 2
        x = [1.0 / (sig_vec[i]^2) for i in valid]
        y = [log(mfpt_mle[i]) for i in valid]
        x̄ = mean(x)
        ȳ = mean(y)
        sxx = sum(abs2, x .- x̄)
        if sxx > 0.0
            sxy = sum((x .- x̄) .* (y .- ȳ))
            k_slope = sxy / sxx
            k_intercept = ȳ - k_slope * x̄
            syy = sum(abs2, y .- ȳ)
            k_r2 = syy > 0.0 ? clamp((sxy^2) / (sxx * syy), 0.0, 1.0) : 1.0
        end
    end

    return (
        sigmas = sig_vec, escape_probability = esc_prob, se = se_vec,
        n_escaped = n_esc, n_trials = n_tr, mfpt = mfpt, mfpt_mle = mfpt_mle,
        kramers_slope = k_slope, kramers_intercept = k_intercept, kramers_r2 = k_r2,
    )
end
