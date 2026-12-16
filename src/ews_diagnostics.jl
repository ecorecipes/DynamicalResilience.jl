# EWS observability, observation-noise-debiased multivariate & irregular EWS,
# lag-ratio IV AR(1) estimation, IAAFT surrogate significance, and ROC-AUC / Brier skill.

# ─── EWS observability (eigenvector loadings & Lyapunov variance shares) ──────

"""
    ews_observability(J::AbstractMatrix; Q = I)
        -> (dominant_eigenvalue, right_eigenvector, left_eigenvector,
            eigenvector_loading_share, lyapunov_cov, variance_share,
            dominant_var_share, blind_indices)
    ews_observability(op::ContinuousJacobian; Q = I)

Diagnose which state variables carry early-warning signal as an `n`-dimensional system
approaches a local bifurcation (`Re(λ₁) → 0⁻`):

- `eigenvector_loading_share`: squared modulus share ``|v_{1,i}|^2 / \\|v_1\\|_2^2`` of the
  dominant (slowest-decaying) right eigenvector `v₁` on each coordinate `i`;
- `lyapunov_cov`: stationary covariance ``\\Sigma`` solving ``J \\Sigma + \\Sigma J^\\top = -Q``
  via [`solve_lyapunov`](@ref) (when `J` is Hurwitz-stable; `fill(NaN, n, n)` otherwise);
- `variance_share`: ``\\Sigma_{ii} / \\operatorname{tr}(\\Sigma)``, the fraction of total
  stationary variance carried by variable `i`;
- `dominant_var_share`: variance share projected onto the dominant mode
  ``(|v_{1,i}|^2 \\sigma_{\\mathrm{dom}}^2) / \\Sigma_{ii}`` (signal-to-total variance ratio
  of the critical mode inside coordinate `i`, diagnosing focal-monitoring blindness);
- `blind_indices`: coordinates with `eigenvector_loading_share[i] < 0.10`.
"""
function ews_observability(J::AbstractMatrix{<:Real}; Q = I)
    n = size(J, 1)
    size(J, 2) == n || throw(ArgumentError("J must be square, got $(size(J))"))
    Jf = Matrix{Float64}(J)
    Qm = Q isa UniformScaling ? Matrix{Float64}(Q, n, n) : Matrix{Float64}(Q)
    size(Qm) == (n, n) || throw(DimensionMismatch("Q must be $n × $n, got $(size(Qm))"))

    F = eigen(Jf)
    idx = argmax(real.(F.values))
    λ_dom = F.values[idx]
    v_dom = ComplexF64.(F.vectors[:, idx])
    v_dom ./= norm(v_dom)

    G = eigen(Matrix(Jf'))
    l_idx = argmin(abs.(G.values .- conj(λ_dom)))
    w_dom = ComplexF64.(G.vectors[:, l_idx])
    wv = dot(w_dom, v_dom)
    abs(wv) > 1.0e-12 && (w_dom ./= conj(wv))

    v_share = Float64[abs2(v_dom[i]) for i in 1:n]
    v_share ./= sum(v_share)

    if real(λ_dom) < -1.0e-12
        # solve_lyapunov(A, Q) solves A' P + P A = -Q; pass J' for stationary covariance J Σ + Σ J' = -Q
        Σ = solve_lyapunov(Matrix(Jf'), Qm)
        Σ = 0.5 .* (Σ .+ Σ')
        dΣ = Float64[max(0.0, Σ[i, i]) for i in 1:n]
        tot = sum(dΣ)
        var_share = tot > 0.0 ? dΣ ./ tot : fill(NaN, n)
        # Critical-mode variance contribution: |wᵀ Q w| / (2 |Re(λ₁)|) * |v_i|²
        q_dom = real(dot(w_dom, Qm * w_dom))
        σ_dom2 = max(0.0, q_dom / (2.0 * abs(real(λ_dom))))
        dom_share = Float64[
            dΣ[i] > 0.0 ? clamp(abs2(v_dom[i]) * σ_dom2 / dΣ[i], 0.0, 1.0) : NaN
                for i in 1:n
        ]
    else
        Σ = fill(NaN, n, n)
        var_share = fill(NaN, n)
        dom_share = fill(NaN, n)
    end

    blind = findall(<(0.10), v_share)
    return (
        dominant_eigenvalue = λ_dom,
        right_eigenvector = v_dom,
        left_eigenvector = w_dom,
        eigenvector_loading_share = v_share,
        lyapunov_cov = Σ,
        variance_share = var_share,
        dominant_var_share = dom_share,
        blind_indices = blind,
    )
end

ews_observability(op::ContinuousJacobian; Q = I) = ews_observability(op.J; Q = Q)

# ─── Multivariate debiased EWS (subtracting known observation covariance) ─────

function _project_psd(M::Matrix{Float64})
    F = eigen(Symmetric(0.5 .* (M .+ M')))
    vals = max.(F.values, 0.0)
    return F.vectors * Diagonal(vals) * F.vectors'
end

"""
    multivariate_debiased_ews(X::AbstractMatrix, obs_cov::AbstractMatrix;
                              t = 1:size(X, 1), window = 0.5, detrend = :none,
                              bandwidth = 0.1)
        -> (t, max_cov_eig_raw, max_cov_eig_debiased, total_variance_raw,
            total_variance_debiased, max_ar1_eig_raw, max_ar1_eig_debiased,
            tau_max_cov_eig_raw, tau_max_cov_eig_debiased,
            tau_total_variance_debiased, tau_max_ar1_eig_debiased, residuals)

Observation-noise-debiased multivariate early-warning indicators on a `T × n` community
time series `X` with known additive white observation-error covariance `obs_cov` (`n × n`,
or diagonal vector of variances).

In each sliding window, forms the PSD-projected debiased covariance
``\\hat{\\Sigma}_{\\mathrm{true}} = \\Pi_{\\mathrm{PSD}}(\\hat{\\Sigma}_{\\mathrm{obs}} - \\Sigma_{\\mathrm{obs}})``
and estimates the debiased VAR(1) transition matrix
``\\hat{A}_{\\mathrm{debiased}} = \\hat{\\Gamma}_1 \\hat{\\Sigma}_{\\mathrm{true}}^{+}``
(since white observation noise leaves lag-1 cross-covariance ``\\hat{\\Gamma}_1`` unbiased).
"""
function multivariate_debiased_ews(
        X::AbstractMatrix{<:Real}, obs_cov::AbstractMatrix{<:Real};
        t = 1:size(X, 1), window::Real = 0.5,
        detrend::Symbol = :none, bandwidth::Real = 0.1
    )
    T, n = size(X)
    n >= 2 || throw(ArgumentError("multivariate_debiased_ews requires at least 2 columns, got $n"))
    size(obs_cov) == (n, n) ||
        throw(DimensionMismatch("obs_cov must be $n × $n, got $(size(obs_cov))"))
    length(t) == T || throw(ArgumentError("t must have length $T, got $(length(t))"))
    w = window < 1 ? max(3, round(Int, window * T)) : Int(window)
    3 <= w <= T || throw(ArgumentError("window must lie between 3 and $T, got $w"))

    Σ_obs = 0.5 .* (Matrix{Float64}(obs_cov) .+ Matrix{Float64}(obs_cov)')
    tv = collect(Float64, t)
    R = Matrix{Float64}(undef, T, n)
    for j in 1:n
        R[:, j] .= residuals(Float64.(view(X, :, j)), tv, detrend, bandwidth)
    end

    m = T - w + 1
    max_cov_raw = Vector{Float64}(undef, m)
    max_cov_deb = Vector{Float64}(undef, m)
    tot_var_raw = Vector{Float64}(undef, m)
    tot_var_deb = Vector{Float64}(undef, m)
    max_ar1_raw = Vector{Float64}(undef, m)
    max_ar1_deb = Vector{Float64}(undef, m)

    C = Matrix{Float64}(undef, w, n)
    for k in 1:m
        W = view(R, k:(k + w - 1), :)
        for j in 1:n
            μ = mean(view(W, :, j))
            for i in 1:w
                C[i, j] = W[i, j] - μ
            end
        end
        Σ_raw = (C' * C) ./ (w - 1)
        Σ_raw = 0.5 .* (Σ_raw .+ Σ_raw')
        Σ_deb = _project_psd(Σ_raw .- Σ_obs)

        max_cov_raw[k] = maximum(eigvals(Symmetric(Σ_raw)))
        max_cov_deb[k] = maximum(eigvals(Symmetric(Σ_deb)))
        tot_var_raw[k] = sum(Σ_raw[j, j] for j in 1:n)
        tot_var_deb[k] = sum(Σ_deb[j, j] for j in 1:n)

        C0 = view(C, 1:(w - 1), :)
        C1 = view(C, 2:w, :)
        Γ1 = (C1' * C0) ./ (w - 1)
        S0_raw = (C0' * C0) ./ (w - 1)
        S0_deb = _project_psd(0.5 .* (S0_raw .+ S0_raw') .- Σ_obs)
        A_raw = Γ1 * pinv(S0_raw)
        max_ar1_raw[k] = maximum(abs, eigvals(A_raw))
        if maximum(eigvals(Symmetric(S0_deb))) > 1.0e-12
            A_deb = Γ1 * pinv(S0_deb; rtol = 1.0e-6)
            max_ar1_deb[k] = min(2.0, maximum(abs, eigvals(A_deb)))
        else
            max_ar1_deb[k] = NaN
        end
    end

    t_out = tv[w:T]
    return (
        t = t_out,
        max_cov_eig_raw = max_cov_raw,
        max_cov_eig_debiased = max_cov_deb,
        total_variance_raw = tot_var_raw,
        total_variance_debiased = tot_var_deb,
        max_ar1_eig_raw = max_ar1_raw,
        max_ar1_eig_debiased = max_ar1_deb,
        tau_max_cov_eig_raw = _nonnan_kendall_tau(t_out, max_cov_raw),
        tau_max_cov_eig_debiased = _nonnan_kendall_tau(t_out, max_cov_deb),
        tau_total_variance_debiased = _nonnan_kendall_tau(t_out, tot_var_deb),
        tau_max_ar1_eig_debiased = _nonnan_kendall_tau(t_out, max_ar1_deb),
        residuals = R,
    )
end

function multivariate_debiased_ews(
        X::AbstractMatrix{<:Real}, obs_var::AbstractVector{<:Real}; kwargs...
    )
    return multivariate_debiased_ews(X, Matrix(Diagonal(Float64.(obs_var))); kwargs...)
end

# ─── Irregular + observation-noise-debiased EWS ──────────────────────────────

"""
    irregular_debiased_ews(t::AbstractVector, x::AbstractVector, obs_noise_var::Real;
                           window, step = nothing, min_points = 8,
                           detrend = :none, bandwidth = 0.1, dt_ref = nothing,
                           kernel_width = nothing)
        -> (t, obs_noise_var, dt_ref, variance_raw, variance_debiased,
            ac1_ou_raw, ac1_ou_debiased, recovery_rate_raw, recovery_rate_debiased,
            tau_variance_debiased, tau_ac1_ou_debiased, tau_recovery_rate_debiased,
            residuals)

Jointly corrects an irregularly sampled time series `(t, x)` for both irregular sampling
intervals (via [`irregular_ews`](@ref), where `window` is the sliding-window width in the
time units of `t`) and known additive white observation-error variance `obs_noise_var`
(``\\sigma_{\\mathrm{obs}}^2``):

- `variance_debiased = max(0, variance_raw - obs_noise_var)`;
- `ac1_ou_debiased = clamp(ac1_ou_raw * variance_raw / variance_debiased, 0, 1)` (`NaN` when
  `variance_debiased == 0`), reversing observation-noise attenuation of the OU persistence;
- `recovery_rate_debiased = -log(ac1_ou_debiased) / dt_ref`.
"""
function irregular_debiased_ews(
        t::AbstractVector{<:Real}, x::AbstractVector{<:Real}, obs_noise_var::Real;
        window::Real, step::Union{Nothing, Real} = nothing,
        min_points::Int = 8, detrend::Symbol = :none, bandwidth::Real = 0.1,
        dt_ref::Union{Nothing, Real} = nothing,
        kernel_width::Union{Nothing, Real} = nothing
    )
    σ2 = Float64(obs_noise_var)
    σ2 >= 0.0 || throw(ArgumentError("obs_noise_var must be nonnegative, got $obs_noise_var"))
    ir = irregular_ews(
        t, x; window = window, step = step, min_points = min_points,
        detrend = detrend, bandwidth = bandwidth, dt_ref = dt_ref,
        kernel_width = kernel_width
    )
    m = length(ir.t)
    v_deb = Vector{Float64}(undef, m)
    ac_deb = Vector{Float64}(undef, m)
    rr_deb = Vector{Float64}(undef, m)
    for k in 1:m
        vr = ir.variance[k]
        vd = isnan(vr) ? NaN : max(0.0, vr - σ2)
        v_deb[k] = vd
        if isnan(vd) || vd <= 0.0 || isnan(ir.ac1_ou[k])
            ac_deb[k] = NaN
            rr_deb[k] = NaN
        else
            phi = clamp(ir.ac1_ou[k] * (vr / vd), 0.0, 1.0)
            ac_deb[k] = phi
            rr_deb[k] = phi > 0.0 ? -log(phi) / ir.dt_ref : Inf
        end
    end
    return (
        t = ir.t,
        obs_noise_var = σ2,
        dt_ref = ir.dt_ref,
        variance_raw = ir.variance,
        variance_debiased = v_deb,
        ac1_ou_raw = ir.ac1_ou,
        ac1_ou_debiased = ac_deb,
        recovery_rate_raw = ir.recovery_rate,
        recovery_rate_debiased = rr_deb,
        tau_variance_debiased = _nonnan_kendall_tau(ir.t, v_deb),
        tau_ac1_ou_debiased = _nonnan_kendall_tau(ir.t, ac_deb),
        tau_recovery_rate_debiased = _nonnan_kendall_tau(ir.t, rr_deb),
        residuals = ir.residuals,
    )
end

# ─── Instrumental-variable lag-ratio AR(1) estimator (γ̂₂ / γ̂₁) ──────────────

"""
    lag_ratio_ar1(x::AbstractVector; clamp_unit = true)
        -> (phi_iv, gamma1, gamma2, phi_raw)

Instrumental-variable lag-ratio AR(1) estimator ``\\hat{\\phi}_{\\mathrm{IV}} = \\hat{\\gamma}_2 / \\hat{\\gamma}_1``
for a regularly sampled series ``y_t = x_t + \\eta_t`` corrupted by **unknown** white
observation noise ``\\eta_t``. Because white observation error inflates only the lag-0
variance ``\\hat{\\gamma}_0`` while leaving ``\\hat{\\gamma}_1`` and ``\\hat{\\gamma}_2``
asymptotically unbiased, ``\\hat{\\gamma}_2 / \\hat{\\gamma}_1`` consistently recovers the
true latent AR(1) coefficient ``\\phi`` without knowing ``\\sigma_{\\mathrm{obs}}^2``.

Returns `(phi_iv, gamma1, gamma2, phi_raw)` (setting `phi_iv = NaN` if `|gamma1| <= 1e-12`).
"""
function lag_ratio_ar1(x::AbstractVector{<:Real}; clamp_unit::Bool = true)
    n = length(x)
    n >= 4 || throw(ArgumentError("lag_ratio_ar1 requires at least 4 samples, got $n"))
    xf = Float64.(x)
    μ = mean(xf)
    c = xf .- μ
    g0 = sum(abs2, c) / n
    g1 = sum(c[i] * c[i + 1] for i in 1:(n - 1)) / n
    g2 = sum(c[i] * c[i + 2] for i in 1:(n - 2)) / n
    phi_raw = g0 > 0.0 ? g1 / g0 : NaN
    phi_iv = if abs(g1) > 1.0e-12
        val = g2 / g1
        clamp_unit ? clamp(val, -1.0, 1.0) : val
    else
        NaN
    end
    return (phi_iv = phi_iv, gamma1 = g1, gamma2 = g2, phi_raw = phi_raw)
end

# ─── IAAFT / phase-randomized surrogate significance testing ─────────────────

function _iaaft_surrogate(
        x::Vector{Float64}, x_sorted::Vector{Float64}, amp::Vector{Float64},
        F::Matrix{ComplexF64}, Finv::Matrix{ComplexF64}, rng::AbstractRNG;
        max_iter::Int = 50
    )
    n = length(x)
    # Start from random permutation of x
    s = x[Random.randperm(rng, n)]
    for _ in 1:max_iter
        # Match power spectrum magnitudes
        Shat = F * ComplexF64.(s)
        for k in 1:n
            ak = abs(Shat[k])
            Shat[k] = ak > 0.0 ? (amp[k] / ak) * Shat[k] : ComplexF64(amp[k], 0.0)
        end
        s_spec = real.(Finv * Shat)
        # Match exact amplitude distribution by rank-ordering
        perm = sortperm(s_spec)
        s_new = Vector{Float64}(undef, n)
        @inbounds for rank in 1:n
            s_new[perm[rank]] = x_sorted[rank]
        end
        if s_new == s
            return s_new
        end
        s = s_new
    end
    return s
end

function _ft_surrogate(
        amp::Vector{Float64}, Finv::Matrix{ComplexF64}, rng::AbstractRNG
    )
    n = length(amp)
    Shat = Vector{ComplexF64}(undef, n)
    Shat[1] = ComplexF64(amp[1], 0.0)
    half = div(n - 1, 2)
    for k in 1:half
        θ = 2.0 * Float64(pi) * rand(rng)
        c = amp[k + 1] * cis(θ)
        Shat[k + 1] = c
        Shat[n - k + 1] = conj(c)
    end
    if iseven(n)
        Shat[div(n, 2) + 1] = ComplexF64(amp[div(n, 2) + 1] * (rand(rng, Bool) ? 1.0 : -1.0), 0.0)
    end
    return real.(Finv * Shat)
end

"""
    ews_significance(x::AbstractVector, stat_fn::Function; n_surrogates = 200,
                     method = :iaaft, max_iter = 50, rng = Random.default_rng())
        -> (observed, p_value_upper, p_value_lower, p_value_two_sided, z_score, surrogates)

Non-parametric surrogate significance test for any scalar early-warning test statistic
`stat_fn(series) -> Real` (e.g. `s -> early_warning(s).tau_ar1`):

- `method = :iaaft` (default): Iterative Amplitude Adjusted Fourier Transform surrogates
  (Schreiber & Schmitz 1996), preserving both the exact empirical amplitude distribution
  and the power spectrum (autocorrelation structure) of `x`;
- `method = :ft`: phase-randomised Fourier-transform surrogates preserving the power
  spectrum.

Returns the observed statistic, upper/lower/two-sided Monte Carlo p-values
(`(1 + count) / (n_surrogates + 1)`), standardized `z_score`, and the vector of surrogate
statistics.
"""
function ews_significance(
        x::AbstractVector{<:Real}, stat_fn::Function;
        n_surrogates::Integer = 200, method::Symbol = :iaaft,
        max_iter::Integer = 50, rng::AbstractRNG = Random.default_rng()
    )
    ns = Int(n_surrogates)
    ns >= 1 || throw(ArgumentError("n_surrogates must be >= 1, got $ns"))
    method in (:iaaft, :ft) ||
        throw(ArgumentError("method must be :iaaft or :ft, got :$method"))
    xf = Float64.(collect(x))
    n = length(xf)
    n >= 4 || throw(ArgumentError("series must have at least 4 points, got $n"))

    obs = Float64(stat_fn(xf))
    x_sorted = sort(xf)
    F = _dft_matrix(n)
    Finv = conj.(F) ./ n
    Xhat = F * ComplexF64.(xf)
    amp = abs.(Xhat)

    surrs = Vector{Float64}(undef, ns)
    for k in 1:ns
        s = method === :iaaft ?
            _iaaft_surrogate(xf, x_sorted, amp, F, Finv, rng; max_iter = Int(max_iter)) :
            _ft_surrogate(amp, Finv, rng)
        surrs[k] = Float64(stat_fn(s))
    end

    fin = filter(isfinite, surrs)
    nf = length(fin)
    if nf == 0 || !isfinite(obs)
        return (
            observed = obs, p_value_upper = NaN, p_value_lower = NaN,
            p_value_two_sided = NaN, z_score = NaN, surrogates = surrs,
        )
    end
    p_up = (1 + count(>=(obs), fin)) / (nf + 1)
    p_lo = (1 + count(<=(obs), fin)) / (nf + 1)
    μs = mean(fin)
    σs = sqrt(sum(abs2, fin .- μs) / max(1, nf - 1))
    z = σs > 0.0 ? (obs - μs) / σs : NaN
    p_two = min(1.0, 2.0 * min(p_up, p_lo))
    return (
        observed = obs,
        p_value_upper = p_up,
        p_value_lower = p_lo,
        p_value_two_sided = p_two,
        z_score = z,
        surrogates = surrs,
    )
end

# ─── ROC-AUC, Youden threshold, and Brier skill evaluation ───────────────────

"""
    ews_skill(scores::AbstractVector, labels::AbstractVector{Bool};
              probabilities = nothing)
        -> (auc, brier, youden_j, optimal_threshold, fpr, tpr, thresholds)

Evaluate binary tipping-forecast skill of an early-warning indicator vector `scores` against
true binary event outcomes `labels` (`true` = tipped / approaching transition, `false` =
null / stationary):

- `auc`: exact tie-adjusted Mann–Whitney ROC-AUC in `[0, 1]` (`0.5` = chance, `1.0` =
  perfect separation);
- `brier`: Brier score ``\\frac{1}{N} \\sum_i (p_i - y_i)^2`` computed on `probabilities`
  if supplied, or on `scores` when all scores lie in `[0, 1]` (otherwise on min–max scaled
  scores);
- `youden_j`, `optimal_threshold`: threshold maximizing `TPR - FPR`;
- `fpr`, `tpr`, `thresholds`: full empirical ROC curve.
"""
function ews_skill(
        scores::AbstractVector{<:Real}, labels::AbstractVector{Bool};
        probabilities::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    n = length(scores)
    n == length(labels) ||
        throw(DimensionMismatch("scores ($n) and labels ($(length(labels))) must have equal length"))
    n >= 2 || throw(ArgumentError("at least 2 samples are required"))

    valid = findall(i -> isfinite(scores[i]), 1:n)
    sv = Float64[scores[i] for i in valid]
    yv = Bool[labels[i] for i in valid]
    n_pos = count(yv)
    n_neg = length(yv) - n_pos
    (n_pos >= 1 && n_neg >= 1) ||
        throw(ArgumentError("labels must contain at least one true and one false outcome"))

    # Exact tie-adjusted Mann–Whitney ROC-AUC
    wins = 0.0
    for i in eachindex(sv)
        yv[i] || continue
        si = sv[i]
        for j in eachindex(sv)
            yv[j] && continue
            sj = sv[j]
            if si > sj
                wins += 1.0
            elseif si == sj
                wins += 0.5
            end
        end
    end
    auc = wins / (n_pos * n_neg)

    # Full ROC curve & Youden's J
    uniq = sort(unique(sv); rev = true)
    thresholds = vcat(Inf, uniq, -Inf)
    m = length(thresholds)
    tpr = Vector{Float64}(undef, m)
    fpr = Vector{Float64}(undef, m)
    best_j = -Inf
    best_thr = thresholds[1]
    for (k, thr) in enumerate(thresholds)
        tp = count(i -> yv[i] && sv[i] >= thr, eachindex(sv))
        fp = count(i -> !yv[i] && sv[i] >= thr, eachindex(sv))
        tpr[k] = tp / n_pos
        fpr[k] = fp / n_neg
        j_val = tpr[k] - fpr[k]
        if j_val > best_j
            best_j = j_val
            best_thr = thr
        end
    end

    probs = if probabilities !== nothing
        length(probabilities) == n ||
            throw(DimensionMismatch("probabilities length ($(length(probabilities))) must match scores ($n)"))
        Float64[probabilities[i] for i in valid]
    elseif all(s -> 0.0 <= s <= 1.0, sv)
        sv
    else
        lo, hi = extrema(sv)
        hi > lo ? (sv .- lo) ./ (hi - lo) : fill(0.5, length(sv))
    end
    brier = mean((probs[i] - (yv[i] ? 1.0 : 0.0))^2 for i in eachindex(yv))

    return (
        auc = auc,
        brier = brier,
        youden_j = best_j,
        optimal_threshold = best_thr,
        fpr = fpr,
        tpr = tpr,
        thresholds = thresholds,
    )
end
