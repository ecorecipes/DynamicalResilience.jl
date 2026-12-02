# EcologicalInterfaces.jl bridge for DynamicalResilience.jl.
#
# Provides `ResilienceDecisionProblem`, `ResilienceEvaluation`, `ResilienceDrawEnsemble`,
# and `resilience_outcome`, implementing `EcologicalInterfaces` verbs (`with_parameters`,
# `apply_action`, `simulate`, `outcome`, `parameter_draws`, `draw_weights`) without type
# piracy on foreign types.

function _default_update_parameters(prob, θ)
    if θ isa NamedTuple
        p_old = prob.p
        if p_old isa NamedTuple
            new_p = merge(p_old, θ)
        elseif p_old isa AbstractDict
            new_p = copy(p_old)
            for (k, v) in pairs(θ)
                if haskey(new_p, k)
                    new_p[k] = v
                elseif haskey(new_p, string(k))
                    new_p[string(k)] = v
                else
                    new_p[k] = v
                end
            end
        elseif p_old isa Real && length(θ) == 1
            new_p = first(values(θ))
        elseif p_old isa AbstractVector
            if haskey(θ, :p)
                new_p = collect(θ.p)
            elseif length(θ) == length(p_old)
                new_p = collect(promote_type(eltype(p_old), Float64), values(θ))
            else
                throw(
                    ArgumentError(
                        "cannot update parameter vector of length $(length(p_old)) from NamedTuple " *
                            "with keys $(collect(keys(θ))); supply a custom `parameter_updater`"
                    )
                )
            end
        else
            new_p = θ
        end
        return remake(prob; p = new_p)
    elseif θ isa AbstractVector
        return remake(prob; p = collect(θ))
    else
        return remake(prob; p = θ)
    end
end

function _default_apply_action(prob, action)
    (action === nothing || action isa NoIntervention) && return prob
    if action isa Function
        return action(prob)
    elseif action isa NamedTuple
        if haskey(action, :u0)
            rest = Base.structdiff(action, NamedTuple{(:u0,)})
            p_prob = isempty(rest) ? prob : _default_update_parameters(prob, rest)
            return remake(p_prob; u0 = collect(action.u0))
        end
        return _default_update_parameters(prob, action)
    end
    throw(
        ArgumentError(
            "unsupported action of type $(typeof(action)); pass `no_intervention`, `nothing`, " *
                "a `NamedTuple` of parameter/state overrides, a callable `prob -> new_prob`, or " *
                "supply a custom `action_applier`"
        )
    )
end

"""
    ResilienceEvaluation

Result of evaluating a [`ResilienceDecisionProblem`](@ref) via
`EcologicalInterfaces.simulate`. Holds the analysis `mode`, a `NamedTuple` of scalar
`metrics` suitable for `EcologicalInterfaces.outcome` / `DecisionAnalysis.outcomes`,
and the underlying `raw` output from `DynamicalResilience`.
"""
struct ResilienceEvaluation{M <: NamedTuple, R}
    mode::Symbol
    metrics::M
    raw::R
end

"""
    ResilienceDecisionProblem(prob; mode = :steady_state, u0 = nothing,
                              metrics = (resilience, reactivity),
                              parameter_updater = ..., action_applier = ...,
                              outcome_fn = nothing, alg = nothing, kwargs...)

Wraps a SciML problem `prob` so its resilience metrics can be evaluated directly through
the `EcologicalInterfaces` adapter verbs (`with_parameters`, `apply_action`, `simulate`,
`outcome`) — for example inside `DecisionAnalysis.outcomes`.

Supported `mode` values:
- `:steady_state` (default): finds the equilibrium with [`steady_state`](@ref), linearises
  with `linearise`, and evaluates each metric in `metrics`, alongside `converged`, `stable`,
  and `equilibrium_norm`.
- `:reproduction_number`: evaluates [`reproduction_number`](@ref) at `u0` (default `prob.u0`),
  returning `(R0 = ..., epidemic = ...)`. Pass `infected` and `new_infections` in `kwargs`.
- `:recovery`: runs [`recovery`](@ref)`(prob, alg; rng, kwargs...)`, returning
  `(return_time, return_rate, recovered, initial_distance, final_distance, succeeded)`.
- `:basin_stability`: runs [`basin_stability`](@ref)`(prob, alg; seed, kwargs...)` using a
  seed derived from `rng`, returning `(basin_stability, se, returned, failed)`.

Optional callbacks:
- `parameter_updater(prob, θ) -> new_prob`: maps a parameter draw `θ` to an updated problem.
- `action_applier(prob, action) -> new_prob`: maps an intervention `action` to an updated
  problem (defaults support `no_intervention`, `nothing`, `NamedTuple`, and callables).
- `outcome_fn(eval::ResilienceEvaluation, rdp::ResilienceDecisionProblem) -> NamedTuple`:
  custom outcome extractor replacing the default `eval.metrics`.
"""
struct ResilienceDecisionProblem{P, U, M, WP, AA, OF, A, K <: NamedTuple}
    prob::P
    u0::U
    metrics::M
    parameter_updater::WP
    action_applier::AA
    outcome_fn::OF
    mode::Symbol
    alg::A
    kwargs::K
end

const _VALID_RESILIENCE_MODES = (:steady_state, :reproduction_number, :recovery, :basin_stability)

function ResilienceDecisionProblem(
        prob;
        mode::Symbol = :steady_state,
        u0 = nothing,
        metrics = (resilience, reactivity),
        parameter_updater = _default_update_parameters,
        action_applier = _default_apply_action,
        outcome_fn = nothing,
        alg = nothing,
        kwargs...,
    )
    mode in _VALID_RESILIENCE_MODES || throw(
        ArgumentError(
            "mode must be one of $_VALID_RESILIENCE_MODES, got :$mode"
        )
    )
    kw = NamedTuple(kwargs)
    return ResilienceDecisionProblem{
        typeof(prob), typeof(u0), typeof(metrics), typeof(parameter_updater),
        typeof(action_applier), typeof(outcome_fn), typeof(alg), typeof(kw),
    }(prob, u0, metrics, parameter_updater, action_applier, outcome_fn, mode, alg, kw)
end

function _rebuild_rdp(rdp::ResilienceDecisionProblem, new_prob)
    return ResilienceDecisionProblem{
        typeof(new_prob), typeof(rdp.u0), typeof(rdp.metrics), typeof(rdp.parameter_updater),
        typeof(rdp.action_applier), typeof(rdp.outcome_fn), typeof(rdp.alg), typeof(rdp.kwargs),
    }(
        new_prob, rdp.u0, rdp.metrics, rdp.parameter_updater, rdp.action_applier,
        rdp.outcome_fn, rdp.mode, rdp.alg, rdp.kwargs
    )
end

function EcologicalInterfaces.with_parameters(rdp::ResilienceDecisionProblem, θ)
    updated = rdp.parameter_updater(rdp.prob, θ)
    updated isa ResilienceDecisionProblem && return updated
    return _rebuild_rdp(rdp, updated)
end

EcologicalInterfaces.apply_action(rdp::ResilienceDecisionProblem, ::NoIntervention) = rdp

function EcologicalInterfaces.apply_action(rdp::ResilienceDecisionProblem, action)
    action === nothing && return rdp
    updated = rdp.action_applier(rdp.prob, action)
    updated isa ResilienceDecisionProblem && return updated
    return _rebuild_rdp(rdp, updated)
end

function EcologicalInterfaces.simulate(
        rdp::ResilienceDecisionProblem;
        rng::AbstractRNG = Random.default_rng()
    )
    mode = rdp.mode
    if mode === :steady_state
        u0 = rdp.u0 === nothing ? rdp.prob.u0 : rdp.u0
        tk = get(rdp.kwargs, :t, first(rdp.prob.tspan))
        ss_kw = haskey(rdp.kwargs, :t) ? Base.structdiff(rdp.kwargs, NamedTuple{(:t,)}) : rdp.kwargs
        ss = if rdp.prob isa ODEProblem && rdp.alg !== nothing && !haskey(ss_kw, :alg)
            steady_state(rdp.prob, u0; t = tk, alg = rdp.alg, ss_kw...)
        else
            steady_state(rdp.prob, u0; t = tk, ss_kw...)
        end
        mnames = Tuple(Symbol(nameof(m)) for m in rdp.metrics)
        if ss.converged
            J = linearise(rdp.prob, ss.u; t = tk, check = false)
            st = isstable(J)
            mvals = Tuple(Float64(m(J)) for m in rdp.metrics)
            metric_nt = merge(
                NamedTuple{mnames}(mvals),
                (converged = 1.0, stable = st ? 1.0 : 0.0, equilibrium_norm = Float64(norm(ss.u))),
            )
            return ResilienceEvaluation(mode, metric_nt, (steady_state = ss, jacobian = J, stable = st))
        else
            mvals = Tuple(NaN for _ in rdp.metrics)
            metric_nt = merge(
                NamedTuple{mnames}(mvals),
                (converged = 0.0, stable = 0.0, equilibrium_norm = Float64(norm(ss.u))),
            )
            return ResilienceEvaluation(mode, metric_nt, (steady_state = ss, jacobian = nothing, stable = false))
        end
    elseif mode === :reproduction_number
        dfe = rdp.u0 === nothing ? rdp.prob.u0 : rdp.u0
        r0 = reproduction_number(rdp.prob, dfe; rdp.kwargs...)
        metric_nt = (R0 = Float64(r0.R0), epidemic = r0.R0 > 1.0 ? 1.0 : 0.0)
        return ResilienceEvaluation(mode, metric_nt, r0)
    elseif mode === :recovery
        rdp.alg === nothing && throw(
            ArgumentError(
                "ResilienceDecisionProblem with mode = :recovery requires `alg` (e.g. `alg = Tsit5()`)"
            )
        )
        rec = recovery(rdp.prob, rdp.alg; rng = rng, rdp.kwargs...)
        horizon_val = get(
            rdp.kwargs, :horizon,
            last(rdp.prob.tspan) - get(rdp.kwargs, :t_pulse, first(rdp.prob.tspan))
        )
        recovered = isfinite(rec.return_time) ? 1.0 : 0.0
        rt = isfinite(rec.return_time) ? Float64(rec.return_time) : Float64(horizon_val)
        init_d = isempty(rec.distance) ? NaN : Float64(rec.distance[1])
        final_d = isempty(rec.distance) ? NaN : Float64(rec.distance[end])
        metric_nt = (
            return_time = rt,
            return_rate = Float64(rec.return_rate),
            recovered = recovered,
            initial_distance = init_d,
            final_distance = final_d,
            succeeded = rec.retcode === :Success ? 1.0 : 0.0,
        )
        return ResilienceEvaluation(mode, metric_nt, rec)
    elseif mode === :basin_stability
        rdp.alg === nothing && throw(
            ArgumentError(
                "ResilienceDecisionProblem with mode = :basin_stability requires `alg` (e.g. `alg = Tsit5()`)"
            )
        )
        bs_kw = haskey(rdp.kwargs, :seed) ? rdp.kwargs :
            merge(rdp.kwargs, (seed = rand(rng, UInt32) + one(UInt64),))
        bs = basin_stability(rdp.prob, rdp.alg; bs_kw...)
        metric_nt = (
            basin_stability = Float64(bs.fraction),
            se = Float64(bs.se),
            returned = Float64(bs.returned),
            failed = Float64(bs.failed),
        )
        return ResilienceEvaluation(mode, metric_nt, bs)
    end
    throw(ArgumentError("unsupported mode :$mode"))
end

EcologicalInterfaces.outcome(ev::ResilienceEvaluation) = ev.metrics

function EcologicalInterfaces.outcome(rdp::ResilienceDecisionProblem, ev::ResilienceEvaluation)
    return rdp.outcome_fn === nothing ? ev.metrics : rdp.outcome_fn(ev, rdp)
end

# ─── Draw ensemble bridge for `metrics_over` ───────────────────────────────────

function _normalize_draw_table(draws, n::Int)
    if draws isa NamedTuple
        for (k, v) in pairs(draws)
            length(v) == n || throw(
                DimensionMismatch(
                    "draw column :$k has length $(length(v)), expected $n"
                )
            )
        end
        return map(collect, draws)
    elseif draws isa AbstractVector && !isempty(draws) && first(draws) isa NamedTuple
        ks = keys(first(draws))
        length(draws) == n || throw(
            DimensionMismatch(
                "draws has length $(length(draws)), expected $n"
            )
        )
        return NamedTuple{ks}(Tuple([getproperty(d, k) for d in draws] for k in ks))
    elseif draws isa AbstractVector
        length(draws) == n || throw(
            DimensionMismatch(
                "draws has length $(length(draws)), expected $n"
            )
        )
        return (parameter = collect(draws),)
    end
    throw(ArgumentError("unsupported draws table of type $(typeof(draws))"))
end

function _normalize_weights(weights, n::Int)
    n >= 1 || throw(ArgumentError("ResilienceDrawEnsemble requires at least one draw"))
    if weights === nothing
        return fill(1.0 / n, n)
    end
    w = collect(Float64, weights)
    length(w) == n || throw(DimensionMismatch("weights has length $(length(w)), expected $n"))
    all(x -> isfinite(x) && x >= 0, w) || throw(ArgumentError("weights must be finite and nonnegative"))
    s = sum(w)
    s > 0 || throw(ArgumentError("weights must sum to a positive value"))
    return w ./ s
end

"""
    ResilienceDrawEnsemble(result; draws = nothing, weights = nothing)

Wraps the output of [`metrics_over`](@ref) together with its parameter draws and optional
importance/posterior weights so it integrates with `EcologicalInterfaces.parameter_draws`,
`EcologicalInterfaces.draw_weights`, and `EcologicalInterfaces.outcome`.

If `draws` is omitted, `parameter_draws` exposes the per-draw resilience metrics from
`result.metrics` (plus `converged` and `stable` indicators). When `draws` is provided (as a
`NamedTuple` of vectors, a vector of `NamedTuple`s, or a vector of scalar parameter values),
those parameter columns are combined with the computed resilience metrics.
"""
struct ResilienceDrawEnsemble{D <: NamedTuple, W <: Vector{Float64}, R <: NamedTuple}
    draws::D
    weights::W
    result::R
end

function ResilienceDrawEnsemble(result::NamedTuple; draws = nothing, weights = nothing)
    (
        haskey(result, :metrics) && haskey(result, :n) && haskey(result, :converged) &&
            haskey(result, :stable)
    ) || throw(
        ArgumentError(
            "ResilienceDrawEnsemble expects the NamedTuple returned by `metrics_over`"
        )
    )
    metrics = result.metrics
    metrics isa NamedTuple || throw(
        ArgumentError(
            "ResilienceDrawEnsemble expects `result.metrics` to be a NamedTuple"
        )
    )
    n = Int(result.n)
    w = _normalize_weights(weights, n)
    metric_cols = merge(
        map(v -> collect(Float64, v), metrics),
        (converged = Float64.(result.converged), stable = Float64.(result.stable)),
    )
    draw_cols = draws === nothing ? metric_cols : merge(_normalize_draw_table(draws, n), metric_cols)
    return ResilienceDrawEnsemble(draw_cols, w, result)
end

EcologicalInterfaces.parameter_draws(ens::ResilienceDrawEnsemble) = ens.draws
EcologicalInterfaces.draw_weights(ens::ResilienceDrawEnsemble) = ens.weights

function EcologicalInterfaces.outcome(ens::ResilienceDrawEnsemble)
    return resilience_outcome(ens.result)
end

"""
    resilience_outcome(x) -> NamedTuple

Extract a `NamedTuple` of scalar real metrics from a `DynamicalResilience` result
([`ResilienceEvaluation`](@ref), [`ResilienceDrawEnsemble`](@ref), or the `NamedTuple`
returned by [`metrics_over`](@ref), [`recovery`](@ref), [`basin_stability`](@ref), or
[`reproduction_number`](@ref)), or from a `ResilienceCore` operator (`ContinuousJacobian`,
`DiscreteJacobian`).
"""
resilience_outcome(ev::ResilienceEvaluation) = ev.metrics
resilience_outcome(ens::ResilienceDrawEnsemble) = resilience_outcome(ens.result)

function resilience_outcome(J::Union{ContinuousJacobian, DiscreteJacobian})
    return (
        resilience = Float64(resilience(J)),
        reactivity = Float64(reactivity(J)),
        stable = isstable(J) ? 1.0 : 0.0,
    )
end

function resilience_outcome(res::NamedTuple)
    if haskey(res, :R0) && haskey(res, :K)
        return (R0 = Float64(res.R0), epidemic = res.R0 > 1.0 ? 1.0 : 0.0)
    elseif haskey(res, :fraction) && haskey(res, :se) && haskey(res, :returned)
        return (
            basin_stability = Float64(res.fraction),
            se = Float64(res.se),
            returned = Float64(res.returned),
            failed = Float64(res.failed),
        )
    elseif haskey(res, :return_time) && haskey(res, :return_rate) && haskey(res, :retcode)
        return (
            return_time = Float64(res.return_time),
            return_rate = Float64(res.return_rate),
            recovered = isfinite(res.return_time) ? 1.0 : 0.0,
            succeeded = res.retcode === :Success ? 1.0 : 0.0,
        )
    elseif haskey(res, :metrics) && haskey(res, :n) && haskey(res, :n_converged) && haskey(res, :n_stable)
        n = res.n
        stable_mask = res.stable
        summary_pairs = Pair{Symbol, Float64}[]
        for (k, v) in pairs(res.metrics)
            kept = [Float64(v[i]) for i in eachindex(v) if stable_mask[i] && isfinite(v[i])]
            push!(summary_pairs, Symbol("mean_", k) => isempty(kept) ? NaN : mean(kept))
            push!(summary_pairs, Symbol("median_", k) => isempty(kept) ? NaN : median(kept))
        end
        push!(summary_pairs, :fraction_converged => n == 0 ? NaN : res.n_converged / n)
        push!(summary_pairs, :fraction_stable => n == 0 ? NaN : res.n_stable / n)
        push!(summary_pairs, :n => Float64(n))
        return NamedTuple(summary_pairs)
    end
    throw(
        ArgumentError(
            "resilience_outcome does not recognize NamedTuple with keys $(collect(keys(res)))"
        )
    )
end
