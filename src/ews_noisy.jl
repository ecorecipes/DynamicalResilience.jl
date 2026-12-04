# Observation-noise debiased and irregular-sampling early-warning signals (EWS),
# plus the weak-dependency DecisionAnalysis Blackwell channel bridge.

"""
    IrregularEWSResult

Result of [`irregular_ews`](@ref) for irregularly sampled time series.

# Fields
- `t::Vector{Float64}`: window end timestamps.
- `variance::Vector{Float64}`: sample variance inside each sliding window.
- `skewness::Vector{Float64}`: sample skewness inside each sliding window.
- `recovery_rate::Vector{Float64}`: Ornstein–Uhlenbeck recovery rate ``\\hat{\\lambda}``
  fitted by exact irregular-lag nonlinear least squares
  ``\\min_{\\phi \\in [0, 1]} \\sum_i (c_{i+1} - \\phi^{\\Delta t_i / \\Delta t_{\\mathrm{ref}}} c_i)^2``
  with ``\\hat{\\lambda} = -\\log(\\hat{\\phi}) / \\Delta t_{\\mathrm{ref}}``.
- `ac1_ou::Vector{Float64}`: implied reference-lag OU autocorrelation
  ``\\hat{\\phi} = \\exp(-\\hat{\\lambda} \\Delta t_{\\mathrm{ref}}) \\in [0, 1]``.
- `ac1_kernel::Vector{Float64}`: Gaussian-kernel slotting autocorrelation at reference lag
  ``\\Delta t_{\\mathrm{ref}}``, clamped to `[-1, 1]`.
- `n_points::Vector{Int}`: number of observations falling in each window.
- `dt_ref::Float64`: reference lag ``\\Delta t_{\\mathrm{ref}}`` used to parameterise
  `ac1_ou` and `ac1_kernel`.
- `tau_variance`, `tau_skewness`, `tau_recovery_rate`, `tau_ac1_ou`, `tau_ac1_kernel`:
  Kendall's ``\\tau_b`` trends of each indicator against `t`.
- `residuals::Vector{Float64}`: detrended series used to compute the rolling indicators.
"""
struct IrregularEWSResult
    t::Vector{Float64}
    variance::Vector{Float64}
    skewness::Vector{Float64}
    recovery_rate::Vector{Float64}
    ac1_ou::Vector{Float64}
    ac1_kernel::Vector{Float64}
    n_points::Vector{Int}
    dt_ref::Float64
    tau_variance::Float64
    tau_skewness::Float64
    tau_recovery_rate::Float64
    tau_ac1_ou::Float64
    tau_ac1_kernel::Float64
    residuals::Vector{Float64}
end

"""
    DebiasedEWSResult

Result of [`debiased_ews`](@ref) correcting rolling variance and lag-1 autocorrelation for
known additive white observation-error variance ``\\sigma_{\\mathrm{obs}}^2``.

# Fields
- `t::Vector{Float64}`: window end times (or sample indices).
- `obs_noise_var::Float64`: supplied observation-error variance ``\\sigma_{\\mathrm{obs}}^2``.
- `variance_raw::Vector{Float64}`: uncorrected rolling sample variance.
- `variance_debiased::Vector{Float64}`: noise-corrected variance
  ``\\max(0, \\hat{v}_{\\mathrm{obs}} - \\sigma_{\\mathrm{obs}}^2)``.
- `ac1_raw::Vector{Float64}`: uncorrected lag-1 autocorrelation (attenuated by observation
  noise).
- `ac1_debiased::Vector{Float64}`: debiased lag-1 autocorrelation
  ``\\operatorname{clamp}(\\hat{\\gamma}_1 / \\hat{v}_{\\mathrm{true}}, -1, 1)`` (`NaN`
  where ``\\hat{v}_{\\mathrm{true}} = 0``).
- `attenuation_factor::Vector{Float64}`: estimated signal-variance fraction
  ``\\hat{v}_{\\mathrm{true}} / \\hat{v}_{\\mathrm{obs}} \\in [0, 1]``.
- `tau_variance_raw`, `tau_variance_debiased`, `tau_ac1_raw`, `tau_ac1_debiased`:
  Kendall's ``\\tau_b`` trends against `t`.
- `residuals::Vector{Float64}`: detrended series used to compute the rolling indicators.
"""
struct DebiasedEWSResult
    t::Vector{Float64}
    obs_noise_var::Float64
    variance_raw::Vector{Float64}
    variance_debiased::Vector{Float64}
    ac1_raw::Vector{Float64}
    ac1_debiased::Vector{Float64}
    attenuation_factor::Vector{Float64}
    tau_variance_raw::Float64
    tau_variance_debiased::Float64
    tau_ac1_raw::Float64
    tau_ac1_debiased::Float64
    residuals::Vector{Float64}
end

function _nonnan_kendall_tau(t::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(t)
    tx = Float64[]
    ty = Float64[]
    sizehint!(tx, n)
    sizehint!(ty, n)
    for i in 1:n
        if !isnan(t[i]) && !isnan(y[i])
            push!(tx, t[i])
            push!(ty, y[i])
        end
    end
    length(tx) >= 2 || return NaN
    return kendall_tau(tx, ty)
end

function _irregular_detrend(
        x::Vector{Float64}, t::Vector{Float64}, detrend::Symbol, bandwidth::Float64
    )
    detrend === :none && return copy(x)
    n = length(x)
    if detrend === :linear
        tbar = sum(t) / n
        xbar = sum(x) / n
        denom = sum(abs2, t .- tbar)
        denom > 0.0 || return x .- xbar
        slope = sum((t[i] - tbar) * (x[i] - xbar) for i in 1:n) / denom
        return Float64[x[i] - (xbar + slope * (t[i] - tbar)) for i in 1:n]
    elseif detrend === :gaussian
        span = t[end] - t[1]
        bw = bandwidth < 1.0 ? bandwidth * span : bandwidth
        bw > 0.0 || throw(ArgumentError("bandwidth must be positive, got $bandwidth"))
        inv_2bw2 = 0.5 / (bw * bw)
        smooth = Vector{Float64}(undef, n)
        for i in 1:n
            ti = t[i]
            wsum = 0.0
            vsum = 0.0
            for j in 1:n
                d = t[j] - ti
                w = exp(-(d * d) * inv_2bw2)
                wsum += w
                vsum += w * x[j]
            end
            smooth[i] = vsum / wsum
        end
        return x .- smooth
    end
    return throw(ArgumentError("detrend must be :none, :linear, or :gaussian, got :$detrend"))
end

function _ou_nlls_loss(
        phi::Float64, c::Vector{Float64}, ratios::Vector{Float64}
    )
    s = 0.0
    m = length(ratios)
    @inbounds for i in 1:m
        pred = phi == 0.0 ? 0.0 : (phi^ratios[i]) * c[i]
        diff = c[i + 1] - pred
        s += diff * diff
    end
    return s
end

function _ou_nlls_grad(
        phi::Float64, c::Vector{Float64}, ratios::Vector{Float64}
    )
    g = 0.0
    m = length(ratios)
    @inbounds for i in 1:m
        ri = ratios[i]
        ci = c[i]
        pr = phi^ri
        dpr = ri * (phi^(ri - 1.0))
        g -= 2.0 * (c[i + 1] - pr * ci) * dpr * ci
    end
    return g
end

function _lower_bound(v::Vector{Float64}, x::Float64)::Int
    lo = 1
    hi = length(v) + 1
    while lo < hi
        mid = (lo + hi) >>> 1
        if @inbounds v[mid] < x
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo
end

function _upper_bound(v::Vector{Float64}, x::Float64)::Int
    lo = 0
    hi = length(v)
    while lo < hi
        mid = (lo + hi + 1) >>> 1
        if @inbounds v[mid] <= x
            lo = mid
        else
            hi = mid - 1
        end
    end
    return lo
end

# Pure-Julia bounded 1D Brent minimisation on [a, b] with coarse scan bracketing (zero Box).
function _fit_irregular_ou_phi(c::Vector{Float64}, ratios::Vector{Float64})
    # Check if signal has zero variance
    vsum = sum(abs2, c)
    vsum > 0.0 || return NaN

    # Coarse 41-point scan on [0.0, 1.0] to isolate global basin
    n_grid = 41
    best_idx = 1
    best_val = _ou_nlls_loss(0.0, c, ratios)
    for k in 2:n_grid
        p = (k - 1) / (n_grid - 1)
        val = _ou_nlls_loss(p, c, ratios)
        if val < best_val
            best_val = val
            best_idx = k
        end
    end

    a = best_idx == 1 ? 0.0 : (best_idx - 2) / (n_grid - 1)
    b = best_idx == n_grid ? 1.0 : best_idx / (n_grid - 1)

    # Brent's method on [a, b]
    golden = 0.3819660112501051
    x = a + golden * (b - a)
    w = x
    v = x
    fx = _ou_nlls_loss(x, c, ratios)
    fw = fx
    fv = fx
    d = 0.0
    e = 0.0
    tol = 1.0e-12

    for _ in 1:80
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1.0e-14
        tol2 = 2.0 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a)
            break
        end
        use_golden = true
        u = x
        if abs(e) > tol1
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0
                p = -p
            else
                q = -q
            end
            etemp = e
            e = d
            if abs(p) < abs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)
                d = p / q
                u = x + d
                if (u - a) < tol2 || (b - u) < tol2
                    d = x < xm ? tol1 : -tol1
                end
                use_golden = false
            end
        end
        if use_golden
            e = x >= xm ? (a - x) : (b - x)
            d = golden * e
        end
        u = abs(d) >= tol1 ? (x + d) : (x + (d >= 0.0 ? tol1 : -tol1))
        u = clamp(u, a, b)
        fu = _ou_nlls_loss(u, c, ratios)
        if fu <= fx
            if u >= x
                a = x
            else
                b = x
            end
            v = w
            fv = fw
            w = x
            fw = fx
            x = u
            fx = fu
        else
            if u < x
                a = u
            else
                b = u
            end
            if fu <= fw || w == x
                v = w
                fv = fw
                w = u
                fw = fu
            elseif fu <= fv || v == x || v == w
                v = u
                fv = fu
            end
        end
    end

    # Refine interior root of derivative f'(phi) = 0 to machine precision via bisection
    if 1.0e-10 < x < 1.0 - 1.0e-10
        lo = max(1.0e-11, x - 1.0e-6)
        hi = min(1.0 - 1.0e-11, x + 1.0e-6)
        glo = _ou_nlls_grad(lo, c, ratios)
        ghi = _ou_nlls_grad(hi, c, ratios)
        if glo <= 0.0 && ghi >= 0.0
            for _ in 1:52
                mid = 0.5 * (lo + hi)
                gmid = _ou_nlls_grad(mid, c, ratios)
                if gmid <= 0.0
                    lo = mid
                else
                    hi = mid
                end
            end
            cand = 0.5 * (lo + hi)
            fcand = _ou_nlls_loss(cand, c, ratios)
            if fcand <= fx + 1.0e-12 * max(1.0, fx)
                x = cand
                fx = fcand
            end
        end
    end

    # Check exact endpoints in case global min is on boundary
    f0 = _ou_nlls_loss(0.0, c, ratios)
    if f0 < fx
        x = 0.0
        fx = f0
    end
    f1 = _ou_nlls_loss(1.0, c, ratios)
    if f1 < fx
        x = 1.0
    end
    return clamp(x, 0.0, 1.0)
end

function _gaussian_kernel_ac1(
        s::AbstractVector{Float64}, c::Vector{Float64},
        dt_ref::Float64, h::Float64
    )
    m = length(c)
    v0 = sum(abs2, c) / m
    v0 > 0.0 || return NaN
    inv_2h2 = 0.5 / (h * h)
    num = 0.0
    wsum = 0.0
    @inbounds for i in 1:(m - 1)
        si = s[i]
        ci = c[i]
        for j in (i + 1):m
            lag = s[j] - si
            diff = lag - dt_ref
            # Cut off weights beyond 6 bandwidths for O(m) effective work on long windows
            if diff > 6.0 * h
                break
            elseif diff < -6.0 * h
                continue
            end
            w = exp(-(diff * diff) * inv_2h2)
            num += w * ci * c[j]
            wsum += w
        end
    end
    wsum > 0.0 || return NaN
    return clamp((num / wsum) / v0, -1.0, 1.0)
end

"""
    irregular_ews(times::AbstractVector{<:Real}, values::AbstractVector{<:Real};
                  window::Real, step::Union{Nothing, Real} = nothing,
                  min_points::Int = 8, dt_ref::Union{Nothing, Real} = nothing,
                  detrend::Symbol = :none, bandwidth::Real = 0.1,
                  kernel_width::Union{Nothing, Real} = nothing) -> IrregularEWSResult

Compute sliding-window early-warning signals for an irregularly sampled time series
`(times, values)` without interpolating onto a regular grid.

Within each time window `[t_end - window, t_end]` containing at least `min_points`
observations (stepping `t_end` from `times[1] + window` to `times[end]` by `step`, default
`window / 10`), computes:

- sample `variance` and `skewness`;
- exact irregular-lag Ornstein–Uhlenbeck AR(1) autocorrelation
  ``\\hat{\\phi} = \\exp(-\\hat{\\lambda} \\Delta t_{\\mathrm{ref}})`` and recovery rate
  ``\\hat{\\lambda}`` by minimising the exact irregular-step nonlinear least-squares
  objective ``\\sum_i (c_{i+1} - \\phi^{\\Delta t_i / \\Delta t_{\\mathrm{ref}}} c_i)^2``
  over ``\\phi \\in [0, 1]`` (where ``\\Delta t_{\\mathrm{ref}} =`` `dt_ref`, defaulting to
  `median(diff(times))`);
- Gaussian-kernel slotting autocorrelation `ac1_kernel` at lag ``\\Delta t_{\\mathrm{ref}}``
  (with lag bandwidth `kernel_width`, defaulting to `0.25 * dt_ref`);
- Kendall's ``\\tau_b`` trends of all indicators against window end time `t`.

Optional detrending supports `detrend = :none` (default), `:linear`, or `:gaussian`.
"""
function irregular_ews(
        times::AbstractVector{<:Real},
        values::AbstractVector{<:Real};
        window::Real,
        step::Union{Nothing, Real} = nothing,
        min_points::Int = 8,
        dt_ref::Union{Nothing, Real} = nothing,
        detrend::Symbol = :none,
        bandwidth::Real = 0.1,
        kernel_width::Union{Nothing, Real} = nothing
    )
    n = length(times)
    length(values) == n ||
        throw(ArgumentError("times and values must have the same length (got $n and $(length(values)))"))
    min_points >= 4 ||
        throw(ArgumentError("min_points must be at least 4, got $min_points"))
    n >= min_points ||
        throw(ArgumentError("need at least min_points = $min_points samples, got $n"))

    tv = collect(Float64, times)
    xv = collect(Float64, values)
    (all(isfinite, tv) && all(isfinite, xv)) ||
        throw(ArgumentError("times and values must be finite"))
    dts = Vector{Float64}(undef, n - 1)
    for i in 1:(n - 1)
        dt_i = tv[i + 1] - tv[i]
        dt_i > 0.0 ||
            throw(ArgumentError("times must be strictly increasing (failed at index $i)"))
        dts[i] = dt_i
    end

    span = tv[end] - tv[1]
    win = Float64(window)
    (isfinite(win) && 0.0 < win <= span) ||
        throw(ArgumentError("window must lie in (0, $(span)], got $window"))
    step_f = step === nothing ? max(win / 10.0, 1.0e-12) : Float64(step)
    (isfinite(step_f) && step_f > 0.0) ||
        throw(ArgumentError("step must be positive and finite, got $step"))

    dt_ref_f = dt_ref === nothing ? Float64(median(dts)) : Float64(dt_ref)
    (isfinite(dt_ref_f) && dt_ref_f > 0.0) ||
        throw(ArgumentError("dt_ref must be positive and finite, got $dt_ref"))
    h_kern = kernel_width === nothing ? 0.25 * dt_ref_f : Float64(kernel_width)
    (isfinite(h_kern) && h_kern > 0.0) ||
        throw(ArgumentError("kernel_width must be positive and finite, got $kernel_width"))

    res = _irregular_detrend(xv, tv, detrend, Float64(bandwidth))

    t_out = Float64[]
    var_out = Float64[]
    skew_out = Float64[]
    lam_out = Float64[]
    ac1_ou_out = Float64[]
    ac1_kern_out = Float64[]
    npts_out = Int[]

    t_first_end = tv[1] + win
    n_steps = floor(Int, (tv[end] - t_first_end) / step_f + 1.0e-12)
    for k in 0:n_steps
        t_end = min(tv[end], t_first_end + k * step_f)
        t_start = t_end - win
        i_lo = _lower_bound(tv, t_start - 1.0e-12 * max(1.0, abs(t_start)))
        i_hi = _upper_bound(tv, t_end + 1.0e-12 * max(1.0, abs(t_end)))
        m = i_hi - i_lo + 1
        m >= min_points || continue

        s_win = view(tv, i_lo:i_hi)
        r_win = view(res, i_lo:i_hi)
        μ = sum(r_win) / m
        c = Float64[r_win[j] - μ for j in 1:m]

        m2_sum = 0.0
        m3_sum = 0.0
        for d in c
            d2 = d * d
            m2_sum += d2
            m3_sum += d2 * d
        end
        v_sample = m2_sum / (m - 1)
        m2 = m2_sum / m
        sk = m2 > 0.0 ? (m3_sum / m) / (m2^1.5) : NaN

        ratios = Float64[(s_win[j + 1] - s_win[j]) / dt_ref_f for j in 1:(m - 1)]
        phi = _fit_irregular_ou_phi(c, ratios)
        lam = if isnan(phi)
            NaN
        elseif phi <= 0.0
            Inf
        else
            -log(phi) / dt_ref_f
        end
        rk = _gaussian_kernel_ac1(s_win, c, dt_ref_f, h_kern)

        push!(t_out, t_end)
        push!(var_out, v_sample)
        push!(skew_out, sk)
        push!(lam_out, lam)
        push!(ac1_ou_out, phi)
        push!(ac1_kern_out, rk)
        push!(npts_out, m)
    end

    isempty(t_out) && throw(
        ArgumentError(
            "no sliding window of width $win contained at least min_points = $min_points observations"
        )
    )

    return IrregularEWSResult(
        t_out,
        var_out,
        skew_out,
        lam_out,
        ac1_ou_out,
        ac1_kern_out,
        npts_out,
        dt_ref_f,
        _nonnan_kendall_tau(t_out, var_out),
        _nonnan_kendall_tau(t_out, skew_out),
        _nonnan_kendall_tau(t_out, lam_out),
        _nonnan_kendall_tau(t_out, ac1_ou_out),
        _nonnan_kendall_tau(t_out, ac1_kern_out),
        res
    )
end

"""
    debiased_ews(values::AbstractVector{<:Real}, obs_noise_var::Real;
                 window::Int = 20, step::Int = 1, t = 1:length(values),
                 detrend::Symbol = :none, bandwidth::Real = 0.1) -> DebiasedEWSResult

Compute observation-noise-debiased rolling early-warning signals given a known additive
white measurement-error variance ``\\sigma_{\\mathrm{obs}}^2 = \\text{obs\\_noise\\_var}``.

Under an additive observation model ``Y_t = X_t + \\varepsilon_t`` with independent white
noise ``\\operatorname{Var}(\\varepsilon_t) = \\sigma_{\\mathrm{obs}}^2``, sample variance is
inflated by ``+\\sigma_{\\mathrm{obs}}^2`` while lag-1 autocovariance is unbiased, so raw
lag-1 autocorrelation is attenuated by ``\\operatorname{Var}(X_t) / (\\operatorname{Var}(X_t)
+ \\sigma_{\\mathrm{obs}}^2)``. For each sliding window of length `window` advancing by
`step`, this function computes:

- `variance_debiased = max(0.0, variance_raw - obs_noise_var)`;
- `ac1_debiased = clamp(cov_1 / variance_debiased, -1.0, 1.0)` (`NaN` when
  `variance_debiased == 0.0`);
- raw versus debiased Kendall's ``\\tau_b`` trends across windows.

When `obs_noise_var == 0`, `variance_debiased` and `ac1_debiased` agree identically with
the uncorrected rolling variance and [`early_warning`](@ref) lag-1 autocorrelation.
"""
function debiased_ews(
        values::AbstractVector{<:Real},
        obs_noise_var::Real;
        window::Int = 20,
        step::Int = 1,
        t = 1:length(values),
        detrend::Symbol = :none,
        bandwidth::Real = 0.1
    )
    n = length(values)
    length(t) == n ||
        throw(ArgumentError("t and values must have the same length (got $(length(t)) and $n)"))
    (3 <= window <= n) ||
        throw(ArgumentError("window must lie between 3 and $n, got $window"))
    step >= 1 || throw(ArgumentError("step must be at least 1, got $step"))
    sig2 = Float64(obs_noise_var)
    (isfinite(sig2) && sig2 >= 0.0) ||
        throw(ArgumentError("obs_noise_var must be finite and nonnegative, got $obs_noise_var"))

    xv = collect(Float64, values)
    tv = collect(Float64, t)
    (all(isfinite, xv) && all(isfinite, tv)) ||
        throw(ArgumentError("values and t must be finite"))

    res = residuals(xv, tv, detrend, bandwidth)
    starts = 1:step:(n - window + 1)
    m = length(starts)

    t_out = Vector{Float64}(undef, m)
    v_raw = Vector{Float64}(undef, m)
    v_deb = Vector{Float64}(undef, m)
    a_raw = Vector{Float64}(undef, m)
    a_deb = Vector{Float64}(undef, m)
    atten = Vector{Float64}(undef, m)

    denom = Float64(window - 1)
    for (idx, k) in enumerate(starts)
        wslice = view(res, k:(k + window - 1))
        μ = sum(wslice) / window
        s2 = 0.0
        s12 = 0.0
        c_prev = wslice[1] - μ
        s2 += c_prev * c_prev
        for j in 2:window
            c_cur = wslice[j] - μ
            s2 += c_cur * c_cur
            s12 += c_prev * c_cur
            c_prev = c_cur
        end
        vr = s2 / denom
        cov1 = s12 / denom
        vt = max(0.0, vr - sig2)

        t_out[idx] = tv[k + window - 1]
        v_raw[idx] = vr
        v_deb[idx] = vt
        a_raw[idx] = vr > 0.0 ? clamp(cov1 / vr, -1.0, 1.0) : NaN
        a_deb[idx] = vt > 0.0 ? clamp(cov1 / vt, -1.0, 1.0) : NaN
        atten[idx] = vr > 0.0 ? vt / vr : NaN
    end

    return DebiasedEWSResult(
        t_out,
        sig2,
        v_raw,
        v_deb,
        a_raw,
        a_deb,
        atten,
        _nonnan_kendall_tau(t_out, v_raw),
        _nonnan_kendall_tau(t_out, v_deb),
        _nonnan_kendall_tau(t_out, a_raw),
        _nonnan_kendall_tau(t_out, a_deb),
        res
    )
end

"""
    ews_blackwell_channel(safe_scores::AbstractVector{<:Real},
                          tipping_scores::AbstractVector{<:Real};
                          n_bins::Int = 4, states = [:safe, :near_tipping],
                          cost::Real = 0.0, ref_channel = nothing,
                          pseudocount::Real = 0.0)
        -> (experiment, bin_edges, counts, deficiency, is_garbling)

Discretise simulated early-warning indicator distributions under safe (`safe_scores`) versus
near-tipping (`tipping_scores`) regimes into a calibrated column-stochastic
`DecisionAnalysis.Experiment` using `n_bins` pooled quantile bins.

Returns a `NamedTuple` containing:
- `experiment`: `DecisionAnalysis.Experiment` with signal labels `:bin_1, …, :bin_<n_bins>`
  and state labels `states` (default `[:safe, :near_tipping]`);
- `bin_edges`: length-`n_bins + 1` quantile bin edges `[-Inf, q_1, …, q_{n_bins-1}, Inf]`;
- `counts`: `n_bins × 2` empirical bin count matrix;
- `deficiency`: Le Cam / Blackwell deficiency `DecisionAnalysis.deficiency(experiment, ref)`
  against `ref_channel` (a `DecisionAnalysis.Experiment` or previous result `NamedTuple`),
  or `nothing` when `ref_channel === nothing`;
- `is_garbling`: `DecisionAnalysis.is_garbling(experiment, ref)` when `ref_channel` is
  provided, or `nothing` otherwise.

Implemented by `DynamicalResilienceDecisionAnalysisExt` when `DecisionAnalysis` is loaded;
throws `ArgumentError` otherwise.
"""
function ews_blackwell_channel(
        safe_scores::AbstractVector{<:Real},
        tipping_scores::AbstractVector{<:Real};
        n_bins::Int = 4,
        states = [:safe, :near_tipping],
        cost::Real = 0.0,
        ref_channel = nothing,
        pseudocount::Real = 0.0
    )
    ext = Base.get_extension(DynamicalResilience, :DynamicalResilienceDecisionAnalysisExt)
    ext === nothing && throw(
        ArgumentError(
            "ews_blackwell_channel requires the weak-dependency package DecisionAnalysis; " *
                "run `using DecisionAnalysis` first."
        )
    )
    return ext._ews_blackwell_channel(
        safe_scores, tipping_scores; n_bins, states, cost, ref_channel, pseudocount
    )
end
