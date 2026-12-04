module DynamicalResilienceDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis
using DynamicalResilience: DynamicalResilience
using Statistics: quantile

function _extract_ref_experiment(ref_channel)
    if ref_channel isa DecisionAnalysis.Experiment
        return ref_channel
    elseif ref_channel isa NamedTuple && haskey(ref_channel, :experiment) &&
            ref_channel.experiment isa DecisionAnalysis.Experiment
        return ref_channel.experiment
    end
    return throw(
        ArgumentError(
            "ref_channel must be nothing, a DecisionAnalysis.Experiment, or a NamedTuple " *
                "with field `experiment::DecisionAnalysis.Experiment`"
        )
    )
end

function _ews_blackwell_channel(
        safe_scores::AbstractVector{<:Real},
        tipping_scores::AbstractVector{<:Real};
        n_bins::Int = 4,
        states = [:safe, :near_tipping],
        cost::Real = 0.0,
        ref_channel = nothing,
        pseudocount::Real = 0.0
    )
    (!isempty(safe_scores) && !isempty(tipping_scores)) ||
        throw(ArgumentError("safe_scores and tipping_scores must both be non-empty"))
    n_bins >= 2 || throw(ArgumentError("n_bins must be at least 2, got $n_bins"))
    state_syms = Symbol[Symbol(s) for s in states]
    (length(state_syms) == 2 && state_syms[1] !== state_syms[2]) ||
        throw(ArgumentError("states must contain 2 distinct labels, got $state_syms"))
    cost_f = Float64(cost)
    isfinite(cost_f) || throw(ArgumentError("cost must be finite, got $cost"))
    pc = Float64(pseudocount)
    (isfinite(pc) && pc >= 0.0) ||
        throw(ArgumentError("pseudocount must be finite and nonnegative, got $pseudocount"))

    safe_v = collect(Float64, safe_scores)
    tip_v = collect(Float64, tipping_scores)
    (all(isfinite, safe_v) && all(isfinite, tip_v)) ||
        throw(ArgumentError("safe_scores and tipping_scores must be finite"))

    pooled = vcat(safe_v, tip_v)
    probs = Float64[k / n_bins for k in 1:(n_bins - 1)]
    interior = Float64[Float64(q) for q in quantile(pooled, probs)]
    bin_edges = vcat(Float64[-Inf], interior, Float64[Inf])

    counts = zeros(Int, n_bins, 2)
    for x in safe_v
        b = count(e -> x > e, interior) + 1
        counts[b, 1] += 1
    end
    for x in tip_v
        b = count(e -> x > e, interior) + 1
        counts[b, 2] += 1
    end

    L = Matrix{Float64}(undef, n_bins, 2)
    for j in 1:2
        denom = Float64(sum(view(counts, :, j))) + n_bins * pc
        for b in 1:n_bins
            L[b, j] = (counts[b, j] + pc) / denom
        end
        col_sum = sum(view(L, :, j))
        L[:, j] ./= col_sum
    end

    signals = Symbol[Symbol("bin_", k) for k in 1:n_bins]
    exp = DecisionAnalysis.Experiment(L; signals = signals, states = state_syms, cost = cost_f)

    if ref_channel === nothing
        return (
            experiment = exp,
            bin_edges = bin_edges,
            counts = counts,
            deficiency = nothing,
            is_garbling = nothing,
        )
    end
    ref_exp = _extract_ref_experiment(ref_channel)
    def = Float64(DecisionAnalysis.deficiency(exp, ref_exp))
    garb = DecisionAnalysis.is_garbling(exp, ref_exp)
    return (
        experiment = exp,
        bin_edges = bin_edges,
        counts = counts,
        deficiency = def,
        is_garbling = garb,
    )
end

end # module DynamicalResilienceDecisionAnalysisExt
