# 1D potentials, Kramers escape-time scaling, geometric Minimum Action Method (gMAM),
# and 2D Freidlin–Wentzell quasipotentials with gradient–circulatory decomposition
# (Heymann & Vanden-Eijnden 2008; Cameron 2012; Nolting & Abbott 2016).

"""
    kramers_escape_time(barrier, fprime_attr, fprime_saddle, sigma) -> Float64

Kramers (1940) / Freidlin–Wentzell asymptotic mean escape time for a 1D overdamped stochastic
system `dx = f(x) dt + sigma dW` escaping an attractor with slope `fprime_attr` (< 0) across
a saddle with slope `fprime_saddle` (> 0) separated by potential barrier
`barrier = U(x_saddle) - U(x_attr)`:

```math
\\mathbb{E}[\\tau] \\approx \\frac{2\\pi}{\\sqrt{|f'(x_{\\text{attr}})|\\,|f'(x_{\\text{saddle}})|}}
\\exp\\!\\left(\\frac{2\\,\\Delta U}{\\sigma^2}\\right).
```
"""
function kramers_escape_time(
        barrier::Real, fprime_attr::Real, fprime_saddle::Real,
        sigma::Real
    )
    barrier >= 0 || throw(ArgumentError("barrier must be nonnegative, got $barrier"))
    sigma > 0 || throw(ArgumentError("sigma must be positive, got $sigma"))
    (fprime_attr != 0 && fprime_saddle != 0) ||
        throw(ArgumentError("fprime_attr and fprime_saddle must be nonzero"))
    prefactor = 2 * Float64(pi) /
        sqrt(abs(Float64(fprime_attr)) * abs(Float64(fprime_saddle)))
    return prefactor * exp(2 * Float64(barrier) / Float64(sigma)^2)
end

"""
    langer_escape_time(V::Real, J_attr::AbstractMatrix, J_saddle::AbstractMatrix,
                       sigma::Real) -> (escape_time, prefactor, unstable_eigenvalue,
                       det_ratio, quasipotential, log_escape_time)
    langer_escape_time(prob::ODEProblem, u_attr::AbstractVector, u_saddle::AbstractVector,
                       V::Real, sigma::Real; p = prob.p, t = first(prob.tspan))

Multidimensional Eyring–Kramers / Langer (1969) asymptotic mean escape time for an
`n`-dimensional stochastic flow ``du = f(u)\\,dt + \\sigma\\,dW`` escaping an attractor
with Jacobian `J_attr` across an index-1 saddle with Jacobian `J_saddle`, separated by
Freidlin–Wentzell quasipotential action `V` (as returned by [`minimum_action_path`](@ref),
equal to `2 * barrier` in 1D gradient systems):

```math
\\mathbb{E}[\\tau] \\approx \\frac{2\\pi}{\\lambda_+^{\\mathrm{saddle}}}
\\sqrt{\\frac{|\\det J_{\\mathrm{saddle}}|}{|\\det J_{\\mathrm{attr}}|}}
\\exp\\!\\left(\\frac{V}{\\sigma^2}\\right),
```

where ``\\lambda_+^{\\mathrm{saddle}} > 0`` is the unique positive real eigenvalue of
`J_saddle`. Reduces identically to [`kramers_escape_time`](@ref) in 1D.
"""
function langer_escape_time(
        V::Real, J_attr::AbstractMatrix{<:Real}, J_saddle::AbstractMatrix{<:Real},
        sigma::Real
    )
    Vf = Float64(V)
    σ = Float64(sigma)
    Vf >= 0.0 || throw(ArgumentError("quasipotential V must be nonnegative, got $V"))
    σ > 0.0 || throw(ArgumentError("sigma must be positive, got $sigma"))
    n = size(J_attr, 1)
    size(J_attr) == (n, n) && size(J_saddle) == (n, n) ||
        throw(DimensionMismatch("J_attr and J_saddle must be square matrices of equal size"))

    Ja = Matrix{Float64}(J_attr)
    Js = Matrix{Float64}(J_saddle)
    ev_s = eigvals(Js)
    pos_re = [real(λ) for λ in ev_s if real(λ) > 1.0e-12]
    isempty(pos_re) &&
        throw(ArgumentError("J_saddle must have at least one positive real-part eigenvalue"))
    λ_plus = maximum(pos_re)

    da = abs(det(Ja))
    ds = abs(det(Js))
    (da > 0.0 && ds > 0.0) ||
        throw(ArgumentError("J_attr and J_saddle must be nonsingular"))
    det_ratio = ds / da
    pref = (2.0 * Float64(pi) / λ_plus) * sqrt(det_ratio)
    log_tau = log(pref) + Vf / (σ * σ)
    tau = exp(log_tau)
    return (
        escape_time = tau,
        prefactor = pref,
        unstable_eigenvalue = λ_plus,
        det_ratio = det_ratio,
        quasipotential = Vf,
        log_escape_time = log_tau,
    )
end

function langer_escape_time(
        prob::ODEProblem, u_attr::AbstractVector{<:Real}, u_saddle::AbstractVector{<:Real},
        V::Real, sigma::Real; p = prob.p, t = first(prob.tspan)
    )
    Ja = rhs_jacobian(prob, collect(Float64, u_attr), p, t)
    Js = rhs_jacobian(prob, collect(Float64, u_saddle), p, t)
    return langer_escape_time(V, Ja, Js, sigma)
end

function _eval_1d_rhs(prob::ODEProblem, x::Real, p, t)
    return Float64(rhs(prob, [Float64(x)], p, t)[1])
end

function _eval_1d_fp(prob::ODEProblem, x::Real, p, t)
    return Float64(rhs_jacobian(prob, [Float64(x)], p, t)[1, 1])
end

# Refine a bracketed 1D root on [a, b] via safeguarded Newton–bisection.
function _refine_root_1d(
        prob::ODEProblem, a::Float64, b::Float64, fa::Float64, fb::Float64,
        p, t; tol::Float64 = 1.0e-12, maxiters::Int = 80
    )
    abs(fa) <= tol && return a
    abs(fb) <= tol && return b
    lo, hi = a, b
    flo, fhi = fa, fb
    x = 0.5 * (lo + hi)
    for _ in 1:maxiters
        fx = _eval_1d_rhs(prob, x, p, t)
        if abs(fx) <= tol || abs(hi - lo) <= tol * max(1.0, abs(x))
            return x
        end
        if (flo <= 0 && fx <= 0) || (flo >= 0 && fx >= 0)
            lo, flo = x, fx
        else
            hi, fhi = x, fx
        end
        fp = _eval_1d_fp(prob, x, p, t)
        cand = isfinite(fp) && abs(fp) > 1.0e-14 ? x - fx / fp : NaN
        if isfinite(cand) && lo < cand < hi
            x = cand
        else
            x = 0.5 * (lo + hi)
        end
    end
    return x
end

# Composite Simpson integral of -f(u) from x0 to x1 (exact for polynomials up to degree 3).
function _simpson_potential_step(prob::ODEProblem, x0::Float64, x1::Float64, p, t)
    h = x1 - x0
    h == 0.0 && return 0.0
    f0 = _eval_1d_rhs(prob, x0, p, t)
    fm = _eval_1d_rhs(prob, 0.5 * (x0 + x1), p, t)
    f1 = _eval_1d_rhs(prob, x1, p, t)
    return -(h / 6.0) * (f0 + 4.0 * fm + f1)
end

"""
    potential_1d(prob::ODEProblem, xrange; n = 400, p = prob.p, t = first(prob.tspan),
                 sigma = nothing)
        -> (x, U, f, attractors, saddles, barriers, barrier)
    potential_1d(rhs::Function, u0, tspan::Tuple{Real,Real}, p, xrange; kwargs...)
        -> (x, U, f, attractors, saddles, barriers, barrier)
    potential_1d(f::Function, xrange; p = SciMLBase.NullParameters(), t = 0.0, kwargs...)
        -> (x, U, f, attractors, saddles, barriers, barrier)

Compute the exact 1D potential landscape ``U(x) = -\\int_{x_0}^x f(u)\\,du`` (shifted so
``\\min U = 0``) for a scalar `ODEProblem` or plain Julia RHS closure over `xrange` (either a
`(xmin, xmax)` tuple discretised into `n` points or an explicit grid vector), using composite
Simpson integration. The 2-argument form accepts either a 1-argument scalar function `f(x)`,
a 3-argument RHS `f(u, p, t)` (scalar or 1-element vector), or an in-place 4-argument RHS
`f!(du, u, p, t)`.

Equilibria (`f(x*) = 0`) inside `xrange` are located from sign changes and refined by
safeguarded Newton–bisection, then classified by `f'(x*)`:

- `attractors`: vector of `(x, U, fp)` with `fp < 0` (local potential minima);
- `saddles`: vector of `(x, U, fp)` with `fp > 0` (local potential maxima / basin boundaries);
- `barriers`: vector of `(attractor, saddle, barrier, quasipotential, direction,
  kramers_prefactor, kramers_time)` for every attractor adjacent to a saddle, where
  `barrier = U(saddle) - U(attractor)`, `quasipotential = 2 * barrier` (the Freidlin–Wentzell
  exponent in ``\\exp(-V/\\sigma^2)``), and `kramers_time` is evaluated with
  [`kramers_escape_time`](@ref) when `sigma` is supplied (`NaN` otherwise);
- `barrier`: minimum positive barrier height across `barriers` (`NaN` if monostable).
"""
function potential_1d(
        prob::ODEProblem, xrange; n::Integer = 400, p = prob.p,
        t = first(prob.tspan), sigma::Union{Nothing, Real} = nothing
    )
    xs = if xrange isa Tuple{Real, Real}
        xmin, xmax = Float64(xrange[1]), Float64(xrange[2])
        xmax > xmin || throw(ArgumentError("xrange upper bound must exceed lower bound"))
        n >= 3 || throw(ArgumentError("n must be at least 3, got $n"))
        collect(range(xmin, xmax; length = Int(n)))
    elseif xrange isa AbstractVector{<:Real}
        v = collect(Float64, xrange)
        length(v) >= 3 || throw(ArgumentError("xrange grid must have at least 3 points"))
        issorted(v; lt = <=) ||
            throw(ArgumentError("xrange grid must be strictly increasing"))
        v
    else
        throw(ArgumentError("xrange must be a (xmin, xmax) tuple or sorted vector of reals"))
    end

    m = length(xs)
    fs = Vector{Float64}(undef, m)
    for i in 1:m
        fs[i] = _eval_1d_rhs(prob, xs[i], p, t)
    end

    U = zeros(Float64, m)
    for i in 1:(m - 1)
        fm = _eval_1d_rhs(prob, 0.5 * (xs[i] + xs[i + 1]), p, t)
        U[i + 1] = U[i] - ((xs[i + 1] - xs[i]) / 6.0) * (fs[i] + 4.0 * fm + fs[i + 1])
    end

    # Locate and refine all equilibria inside [xs[1], xs[end]].
    span = xs[end] - xs[1]
    dedup_tol = 1.0e-7 * max(1.0, span)
    roots = Float64[]
    for i in 1:(m - 1)
        f0, f1 = fs[i], fs[i + 1]
        if f0 == 0.0
            r = xs[i]
            if isempty(roots) || abs(r - roots[end]) > dedup_tol
                push!(roots, r)
            end
        elseif f0 * f1 < 0.0
            r = _refine_root_1d(prob, xs[i], xs[i + 1], f0, f1, p, t)
            if isempty(roots) || abs(r - roots[end]) > dedup_tol
                push!(roots, r)
            end
        end
    end
    if fs[end] == 0.0 && (isempty(roots) || abs(xs[end] - roots[end]) > dedup_tol)
        push!(roots, xs[end])
    end

    raw_eq = NamedTuple{(:x, :U, :fp, :kind), Tuple{Float64, Float64, Float64, Symbol}}[]
    for r in roots
        idx = clamp(searchsortedlast(xs, r), 1, m)
        Ur = U[idx] + _simpson_potential_step(prob, xs[idx], r, p, t)
        fp = _eval_1d_fp(prob, r, p, t)
        if fp < -1.0e-12
            push!(raw_eq, (x = r, U = Ur, fp = fp, kind = :attractor))
        elseif fp > 1.0e-12
            push!(raw_eq, (x = r, U = Ur, fp = fp, kind = :saddle))
        end
    end

    # Shift U so the true minimum (across both grid points and refined attractors) is 0.
    Umin = minimum(U)
    for eq in raw_eq
        if eq.U < Umin
            Umin = eq.U
        end
    end
    U .-= Umin

    attractors = NamedTuple{(:x, :U, :fp), Tuple{Float64, Float64, Float64}}[]
    saddles = NamedTuple{(:x, :U, :fp), Tuple{Float64, Float64, Float64}}[]
    equilibria = NamedTuple{(:x, :U, :fp, :kind), Tuple{Float64, Float64, Float64, Symbol}}[]
    for eq in raw_eq
        Us = eq.U - Umin
        push!(equilibria, (x = eq.x, U = Us, fp = eq.fp, kind = eq.kind))
        if eq.kind === :attractor
            push!(attractors, (x = eq.x, U = Us, fp = eq.fp))
        else
            push!(saddles, (x = eq.x, U = Us, fp = eq.fp))
        end
    end

    BarT = NamedTuple{
        (
            :attractor, :saddle, :barrier, :quasipotential, :direction,
            :kramers_prefactor, :kramers_time,
        ),
        Tuple{Float64, Float64, Float64, Float64, Symbol, Float64, Float64},
    }
    barriers = BarT[]
    for k in eachindex(equilibria)
        eq = equilibria[k]
        eq.kind === :attractor || continue
        for (nb_idx, dir) in ((k - 1, :left), (k + 1, :right))
            (1 <= nb_idx <= length(equilibria)) || continue
            nb = equilibria[nb_idx]
            nb.kind === :saddle || continue
            ΔU = max(0.0, nb.U - eq.U)
            pref = 2 * Float64(pi) / sqrt(abs(eq.fp) * abs(nb.fp))
            kt = sigma === nothing ? NaN : kramers_escape_time(ΔU, eq.fp, nb.fp, sigma)
            push!(
                barriers,
                (
                    attractor = eq.x, saddle = nb.x, barrier = ΔU, quasipotential = 2.0 * ΔU,
                    direction = dir, kramers_prefactor = pref, kramers_time = kt,
                )
            )
        end
    end

    min_barrier = isempty(barriers) ? NaN : minimum(b.barrier for b in barriers)
    return (
        x = xs, U = U, f = fs, attractors = attractors, saddles = saddles,
        barriers = barriers, barrier = min_barrier,
    )
end

@inline _to_vec1(y::AbstractVector) = y
@inline _to_vec1(y) = [y]

function _potential_1d_ode(rhs::Function, x0::Float64, t0::Float64, t1::Float64, p)
    if hasmethod(rhs, Tuple{Vector{Float64}, Vector{Float64}, typeof(p), Float64})
        return _ode_from_closure(rhs, [x0], (t0, t1), p)
    end
    vec_kind = try
        y = rhs([x0], p, t0)
        y isa AbstractVector ? :vec : :vec_to_scalar
    catch err
        err isa MethodError ? :scalar : rethrow()
    end
    if vec_kind === :vec
        return _ode_from_closure(rhs, [x0], (t0, t1), p)
    elseif vec_kind === :vec_to_scalar
        wrapped = let fn = rhs
            (u, pp, tt) -> [fn(u, pp, tt)]
        end
        return _ode_from_closure(wrapped, [x0], (t0, t1), p)
    else
        wrapped = let fn = rhs
            (u, pp, tt) -> _to_vec1(fn(u[1], pp, tt))
        end
        return _ode_from_closure(wrapped, [x0], (t0, t1), p)
    end
end

function potential_1d(rhs::Function, u0, tspan::Tuple{Real, Real}, p, xrange; kwargs...)
    prob = if u0 isa Real
        _potential_1d_ode(rhs, Float64(u0), Float64(tspan[1]), Float64(tspan[2]), p)
    else
        _ode_from_closure(rhs, u0, tspan, p)
    end
    return potential_1d(prob, xrange; kwargs...)
end

function potential_1d(f::Function, xrange; p = SciMLBase.NullParameters(), t = 0.0, kwargs...)
    x_probe = if xrange isa Tuple{Real, Real}
        0.5 * (Float64(xrange[1]) + Float64(xrange[2]))
    elseif xrange isa AbstractVector{<:Real} && !isempty(xrange)
        Float64(xrange[cld(length(xrange), 2)])
    else
        0.0
    end
    t0 = Float64(t)
    has1_sca = hasmethod(f, Tuple{Float64})
    has1_vec = hasmethod(f, Tuple{Vector{Float64}})
    has3 = hasmethod(f, Tuple{Vector{Float64}, typeof(p), Float64}) ||
        hasmethod(f, Tuple{Float64, typeof(p), Float64})
    has4 = hasmethod(f, Tuple{Vector{Float64}, Vector{Float64}, typeof(p), Float64})

    prob = if (p !== SciMLBase.NullParameters() && (has3 || has4)) ||
            (!(has1_sca || has1_vec) && (has3 || has4))
        _potential_1d_ode(f, x_probe, t0, t0 + 1.0, p)
    elseif has1_sca
        wrapped = let fn = f
            (u, _p, _t) -> _to_vec1(fn(u[1]))
        end
        _ode_from_closure(wrapped, [x_probe], (t0, t0 + 1.0), p)
    elseif has1_vec
        wrapped = let fn = f
            (u, _p, _t) -> _to_vec1(fn(u))
        end
        _ode_from_closure(wrapped, [x_probe], (t0, t0 + 1.0), p)
    else
        throw(ArgumentError("potential_1d expects a callable f(x), f(u, p, t), or f!(du, u, p, t)"))
    end
    return potential_1d(prob, xrange; p = p, t = t, kwargs...)
end

# ─── Geometric Minimum Action Method (gMAM; Heymann & Vanden-Eijnden 2008) ────

function _eval_diffusion_inv(diffusion, x::AbstractVector{T}, d::Int) where {T}
    if diffusion === nothing
        return nothing
    elseif diffusion isa AbstractMatrix
        return inv(Matrix{Float64}(diffusion))
    else
        Dm = diffusion(x)
        return inv(Matrix{T}(Dm))
    end
end

function _gmam_action_value(
        prob::ODEProblem, z::AbstractVector{T},
        x_start::Vector{Float64},
        x_end::Vector{Float64}, d::Int, n_points::Int, p, t,
        eps_reg::Float64, Dinv_const = nothing, diffusion_fn = nothing
    ) where {T}
    eps2 = eps_reg * eps_reg
    total = zero(T)
    for k in 1:(n_points - 1)
        # Segment endpoints p0 -> p1
        p0 = k == 1 ? x_start : view(z, ((k - 2) * d + 1):((k - 1) * d))
        p1 = k == n_points - 1 ? x_end : view(z, ((k - 1) * d + 1):(k * d))
        mid = Vector{T}(undef, d)
        Δ = Vector{T}(undef, d)
        for j in 1:d
            v0 = T(p0[j])
            v1 = T(p1[j])
            mid[j] = T(0.5) * (v0 + v1)
            Δ[j] = v1 - v0
        end
        fm = rhs(prob, mid, p, t)
        if Dinv_const === nothing && diffusion_fn === nothing
            Δ2 = zero(T)
            f2 = zero(T)
            dot_val = zero(T)
            for j in 1:d
                dj = Δ[j]
                fj = T(fm[j])
                Δ2 += dj * dj
                f2 += fj * fj
                dot_val += dj * fj
            end
            total += sqrt(Δ2 + eps2) * sqrt(f2 + eps2) - dot_val
        else
            Dinv = Dinv_const !== nothing ? Dinv_const : inv(Matrix{T}(diffusion_fn(mid)))
            fvec = Vector{T}(undef, d)
            for j in 1:d
                fvec[j] = T(fm[j])
            end
            DΔ = Dinv * Δ
            Df = Dinv * fvec
            Δ2 = dot(Δ, DΔ)
            f2 = dot(fvec, Df)
            dot_val = dot(Δ, Df)
            total += sqrt(Δ2 + eps2) * sqrt(f2 + eps2) - dot_val
        end
    end
    return total
end

function _reparameterize_equal_arclength(Φ::Matrix{Float64}, Dinv = nothing)
    d, n = size(Φ)
    cum = zeros(Float64, n)
    for k in 1:(n - 1)
        if Dinv === nothing
            seg = 0.0
            for j in 1:d
                diff = Φ[j, k + 1] - Φ[j, k]
                seg += diff * diff
            end
            cum[k + 1] = cum[k] + sqrt(seg)
        else
            Δ = Φ[:, k + 1] .- Φ[:, k]
            cum[k + 1] = cum[k] + sqrt(max(0.0, dot(Δ, Dinv * Δ)))
        end
    end
    total_len = cum[end]
    total_len <= 1.0e-15 && return copy(Φ)
    out = Matrix{Float64}(undef, d, n)
    out[:, 1] .= view(Φ, :, 1)
    out[:, n] .= view(Φ, :, n)
    idx = 1
    for i in 2:(n - 1)
        target = total_len * (i - 1) / (n - 1)
        while idx < n - 1 && cum[idx + 1] < target
            idx += 1
        end
        denom = cum[idx + 1] - cum[idx]
        w = denom > 0.0 ? (target - cum[idx]) / denom : 0.0
        for j in 1:d
            out[j, i] = (1.0 - w) * Φ[j, idx] + w * Φ[j, idx + 1]
        end
    end
    return out
end

function _pack_interior(Φ::Matrix{Float64})
    d, n = size(Φ)
    return vec(copy(view(Φ, :, 2:(n - 1))))
end

function _unpack_path(
        z::Vector{Float64}, x_start::Vector{Float64}, x_end::Vector{Float64},
        d::Int, n::Int
    )
    Φ = Matrix{Float64}(undef, d, n)
    Φ[:, 1] .= x_start
    Φ[:, n] .= x_end
    if n > 2
        Φ[:, 2:(n - 1)] .= reshape(z, d, n - 2)
    end
    return Φ
end

# Two-loop L-BFGS direction with memory m.
function _lbfgs_direction(
        g::Vector{Float64}, s_hist::Vector{Vector{Float64}},
        y_hist::Vector{Vector{Float64}}, rho_hist::Vector{Float64}
    )
    m = length(s_hist)
    m == 0 && return -g
    q = copy(g)
    alphas = Vector{Float64}(undef, m)
    for i in m:-1:1
        α = rho_hist[i] * sum(s_hist[i] .* q)
        alphas[i] = α
        q .-= α .* y_hist[i]
    end
    ys = sum(y_hist[end] .* s_hist[end])
    yy = sum(abs2, y_hist[end])
    γ = yy > 1.0e-30 ? ys / yy : 1.0
    r = γ .* q
    for i in 1:m
        β = rho_hist[i] * sum(y_hist[i] .* r)
        r .+= (alphas[i] - β) .* s_hist[i]
    end
    return -r
end

"""
    minimum_action_path(prob::ODEProblem, x_start, x_end; p = prob.p, t = first(prob.tspan),
                        n_points = 50, max_iter = 500, tol = 1e-7, init_path = nothing,
                        diffusion = nothing, domain_proj = nothing)
        -> (path, quasipotential, action, cumulative_action, saddle, converged, iterations)
    minimum_action_path(f::Function, x_start, x_end; kwargs...)
        -> (path, quasipotential, action, cumulative_action, saddle, converged, iterations)

Compute the Freidlin–Wentzell minimum action path (instanton) from `x_start` to `x_end` for a
general (possibly non-gradient) ODE drift ``\\dot{x} = f(x)`` using the Heymann & Vanden-Eijnden
(2008) **Geometric Minimum Action Method (gMAM)** with exact `ForwardDiff` gradients,
L-BFGS quasi-Newton steps, and equal-arclength reparameterisation.

The discrete ``D^{-1}``-weighted geometric action minimised is

```math
V(\\phi) = \\int_0^1 \\bigl(\\|\\phi'(s)\\|_{D^{-1}}\\,\\|f(\\phi(s))\\|_{D^{-1}} - \\langle \\phi'(s), f(\\phi(s)) \\rangle_{D^{-1}}\\bigr)\\,ds,
```

which equals the Freidlin–Wentzell quasipotential ``V(x_{\\text{start}}, x_{\\text{end}})``
governing rare transitions ``\\mathbb{P} \\asymp \\exp(-V/\\sigma^2)`` under diffusion covariance
``D = G G^\\top`` (isotropic `I` when `diffusion === nothing`, a constant symmetric
positive-definite matrix `D`, or a state-dependent callable `D(x)`). Optional `domain_proj(x)`
projects interior path nodes onto a forward-invariant ecological domain (such as a simplex).
Every converged admissible path yields a valid **upper bound** ``V_{\\text{gMAM}} \\ge V_{\\text{true}}``.
The closure form accepts an autonomous vector field `f(x)` returning a vector.

Returns:
- `path`: `d × n_points` matrix of states along the converged path;
- `quasipotential`: Freidlin–Wentzell quasipotential ``V(x_{\\text{start}}, x_{\\text{end}})``;
- `action`: normalised Nolting–Abbott action ``S(\\phi^*) = V / 2``;
- `cumulative_action`: cumulative quasipotential along the `n_points` nodes;
- `saddle`: estimated saddle point along the transition path (refined by Newton if a nearby
  equilibrium exists);
- `converged`, `iterations`.
"""
function minimum_action_path(
        prob::ODEProblem, x_start::AbstractVector{<:Real},
        x_end::AbstractVector{<:Real}; p = prob.p,
        t = first(prob.tspan), n_points::Integer = 50,
        max_iter::Integer = 500, tol::Real = 1.0e-7,
        init_path::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        diffusion = nothing,
        domain_proj = nothing
    )
    xs = collect(Float64, x_start)
    xe = collect(Float64, x_end)
    d = length(xs)
    length(xe) == d ||
        throw(DimensionMismatch("x_start and x_end must have the same dimension"))
    N = Int(n_points)
    N >= 5 || throw(ArgumentError("n_points must be at least 5, got $N"))
    max_it = Int(max_iter)
    max_it >= 1 || throw(ArgumentError("max_iter must be at least 1"))

    Dinv_const = if diffusion === nothing
        nothing
    elseif diffusion isa AbstractMatrix
        size(diffusion) == (d, d) ||
            throw(DimensionMismatch("diffusion matrix must be ($d, $d), got $(size(diffusion))"))
        inv(Matrix{Float64}(diffusion))
    else
        nothing
    end
    diffusion_fn = (diffusion !== nothing && !(diffusion isa AbstractMatrix)) ? diffusion : nothing

    Φ = if init_path === nothing
        M = Matrix{Float64}(undef, d, N)
        for k in 1:N
            s = (k - 1) / (N - 1)
            pt = (1.0 - s) .* xs .+ s .* xe
            M[:, k] .= (domain_proj === nothing || k == 1 || k == N) ? pt : collect(Float64, domain_proj(pt))
        end
        M
    else
        size(init_path) == (d, N) ||
            throw(DimensionMismatch("init_path must have size ($d, $N), got $(size(init_path))"))
        M = Matrix{Float64}(init_path)
        M[:, 1] .= xs
        M[:, N] .= xe
        if domain_proj !== nothing
            for k in 2:(N - 1)
                M[:, k] .= collect(Float64, domain_proj(M[:, k]))
            end
        end
        _reparameterize_equal_arclength(M, Dinv_const)
    end

    eps_reg = 1.0e-10
    obj = let prob = prob, xs = xs, xe = xe, d = d, N = N, p = p, t = t,
            eps_reg = eps_reg, Dinv_const = Dinv_const, diffusion_fn = diffusion_fn
        z -> _gmam_action_value(prob, z, xs, xe, d, N, p, t, eps_reg, Dinv_const, diffusion_fn)
    end

    function _project_z(zv::Vector{Float64})
        domain_proj === nothing && return zv
        Φp = _unpack_path(zv, xs, xe, d, N)
        for k in 2:(N - 1)
            Φp[:, k] .= collect(Float64, domain_proj(Φp[:, k]))
        end
        return _pack_interior(Φp)
    end

    z = _pack_interior(Φ)
    val = obj(z)
    grad = ForwardDiff.gradient(obj, z)
    m_mem = 10
    s_hist = Vector{Float64}[]
    y_hist = Vector{Float64}[]
    rho_hist = Float64[]

    reparam_every = 20
    converged = false
    iters = 0
    prev_round_val = val
    prev_round_z = copy(z)

    for iter in 1:max_it
        iters = iter
        g_norm = norm(grad, Inf)
        if g_norm <= tol
            converged = true
            break
        end

        dir = _lbfgs_direction(grad, s_hist, y_hist, rho_hist)
        gtd = sum(grad .* dir)
        if !isfinite(gtd) || gtd >= 0.0
            empty!(s_hist)
            empty!(y_hist)
            empty!(rho_hist)
            dir = -grad
            gtd = -sum(abs2, grad)
        end

        # Cap initial step length so nodes cannot jump wildly across state space.
        dir_norm = norm(dir, Inf)
        seg_scale = max(norm(xe .- xs) / (N - 1), 1.0e-3)
        step = dir_norm > 2.0 * seg_scale ? (2.0 * seg_scale / dir_norm) : 1.0

        # Armijo backtracking line search.
        accepted = false
        z_new = z
        val_new = val
        for _ in 1:25
            cand = _project_z(z .+ step .* dir)
            v_cand = obj(cand)
            if isfinite(v_cand) && (
                    domain_proj === nothing ? (v_cand <= val + 1.0e-4 * step * gtd) :
                        (v_cand < val - 1.0e-13)
                )
                z_new = cand
                val_new = v_cand
                accepted = true
                break
            end
            step *= 0.5
        end

        if !accepted
            # Try a pure steepest-descent fallback before reparameterising.
            if !isempty(s_hist)
                empty!(s_hist)
                empty!(y_hist)
                empty!(rho_hist)
                continue
            end
            converged = abs(val - prev_round_val) <= tol * max(1.0, abs(val))
            break
        end

        grad_new = ForwardDiff.gradient(obj, z_new)
        sk = z_new .- z
        yk = grad_new .- grad
        sy = sum(sk .* yk)
        if sy > 1.0e-18 * norm(sk) * norm(yk)
            if length(s_hist) == m_mem
                popfirst!(s_hist)
                popfirst!(y_hist)
                popfirst!(rho_hist)
            end
            push!(s_hist, sk)
            push!(y_hist, yk)
            push!(rho_hist, 1.0 / sy)
        end
        z = z_new
        val = val_new
        grad = grad_new

        if iter % reparam_every == 0
            Φ_cur = _unpack_path(z, xs, xe, d, N)
            Φ_rep = _reparameterize_equal_arclength(Φ_cur, Dinv_const)
            if domain_proj !== nothing
                for k in 2:(N - 1)
                    Φ_rep[:, k] .= collect(Float64, domain_proj(Φ_rep[:, k]))
                end
            end
            z_rep = _pack_interior(Φ_rep)
            val_rep = obj(z_rep)
            if isfinite(val_rep)
                z = z_rep
                val = val_rep
                grad = ForwardDiff.gradient(obj, z)
                empty!(s_hist)
                empty!(y_hist)
                empty!(rho_hist)
            end
            rel_dv = abs(prev_round_val - val) / max(1.0, abs(val))
            dz = norm(z .- prev_round_z, Inf)
            if rel_dv <= tol && dz <= 10.0 * sqrt(float(tol))
                converged = true
                break
            end
            prev_round_val = val
            prev_round_z = copy(z)
        end
    end

    # Final action breakdown along the converged path.
    Φ_final = _unpack_path(z, xs, xe, d, N)
    cum = zeros(Float64, N)
    for k in 1:(N - 1)
        p0 = view(Φ_final, :, k)
        p1 = view(Φ_final, :, k + 1)
        Δ = collect(Float64, p1 .- p0)
        mid = 0.5 .* (p0 .+ p1)
        fm = collect(Float64, rhs(prob, mid, p, t))
        seg_action = if Dinv_const === nothing && diffusion_fn === nothing
            max(0.0, norm(Δ) * norm(fm) - dot(Δ, fm))
        else
            Dinv = Dinv_const !== nothing ? Dinv_const : inv(Matrix{Float64}(diffusion_fn(mid)))
            nd = sqrt(max(0.0, dot(Δ, Dinv * Δ)))
            nf = sqrt(max(0.0, dot(fm, Dinv * fm)))
            max(0.0, nd * nf - dot(Δ, Dinv * fm))
        end
        cum[k + 1] = cum[k] + seg_action
    end
    V = cum[end]

    # Estimate saddle along the transition path: look at interior nodes after action has
    # climbed to at least 85% of total V (or all interior nodes if monotonic) and pick
    # the minimum of ‖f(ϕ_k)‖, then optionally refine via Newton if a genuine saddle is close.
    f_norms = [norm(rhs(prob, view(Φ_final, :, k), p, t)) for k in 1:N]
    climb_candidates = [k for k in 2:(N - 1) if cum[k] >= 0.85 * V]
    if isempty(climb_candidates)
        climb_candidates = collect(2:(N - 1))
    end
    best_k = climb_candidates[argmin(f_norms[climb_candidates])]
    saddle_est = copy(Φ_final[:, best_k])
    if f_norms[best_k] < 0.5 * maximum(f_norms)
        ss = steady_state(
            prob, saddle_est; p = p, t = t, method = :newton, tol = 1.0e-10,
            maxiters = 40
        )
        if ss.converged && norm(ss.u .- xs) > 1.0e-5 && norm(ss.u .- xe) > 1.0e-5 &&
                norm(ss.u .- saddle_est) < 0.25 * max(norm(xe .- xs), 1.0)
            saddle_est = ss.u
        end
    end

    return (
        path = Φ_final, quasipotential = V, action = 0.5 * V,
        cumulative_action = cum, saddle = saddle_est, converged = converged,
        iterations = iters,
    )
end

function minimum_action_path(
        f::Function, x_start::AbstractVector{<:Real},
        x_end::AbstractVector{<:Real}; kwargs...
    )
    prob = _ode_from_closure((u, _p, _t) -> f(u), collect(Float64, x_start), (0.0, 1.0))
    return minimum_action_path(prob, x_start, x_end; kwargs...)
end

"""
    multistart_minimum_action_path(prob::ODEProblem, x_start, x_end;
                                   bows = (-0.15, -0.06, 0.0, 0.06, 0.15), kwargs...)
        -> (path, quasipotential, action, cumulative_action, saddle, converged, iterations,
            all_quasipotentials)
    multistart_minimum_action_path(f::Function, x_start, x_end; kwargs...)

Run [`minimum_action_path`](@ref) from multiple curved perpendicular initialisations
(`bows`) to guard against local action minimisers and return the lowest admissible escape
path together with `all_quasipotentials` across all starts. Every returned value is a valid
upper bound ``V_{\\text{gMAM}} \\ge V_{\\text{true}}``.
"""
function multistart_minimum_action_path(
        prob::ODEProblem, x_start::AbstractVector{<:Real},
        x_end::AbstractVector{<:Real};
        bows = (-0.15, -0.06, 0.0, 0.06, 0.15),
        n_points::Integer = 50,
        domain_proj = nothing,
        kwargs...
    )
    xs = collect(Float64, x_start)
    xe = collect(Float64, x_end)
    d = length(xs)
    N = Int(n_points)
    isempty(bows) && throw(ArgumentError("bows must be non-empty"))

    Δ = xe .- xs
    perp = zeros(Float64, d)
    if d >= 2
        perp[1] = -Δ[2]
        perp[2] = Δ[1]
        pn = norm(perp)
        if pn > 1.0e-12
            perp ./= pn
        end
    end

    all_V = Float64[]
    bow_list = collect(Float64, bows)
    function _run_bow(bow::Float64)
        init_P = Matrix{Float64}(undef, d, N)
        for k in 1:N
            s = (k - 1) / (N - 1)
            pt = (1.0 - s) .* xs .+ s .* xe .+ (bow * sin(pi * s)) .* perp
            init_P[:, k] .= (domain_proj === nothing || k == 1 || k == N) ? pt : collect(Float64, domain_proj(pt))
        end
        return minimum_action_path(
            prob, xs, xe; n_points = N, init_path = init_P, domain_proj = domain_proj, kwargs...
        )
    end
    best = _run_bow(bow_list[1])
    push!(all_V, best.quasipotential)
    for idx in 2:length(bow_list)
        res = _run_bow(bow_list[idx])
        push!(all_V, res.quasipotential)
        if res.quasipotential < best.quasipotential
            best = res
        end
    end
    return merge(best, (all_quasipotentials = all_V,))
end

function multistart_minimum_action_path(
        f::Function, x_start::AbstractVector{<:Real},
        x_end::AbstractVector{<:Real}; kwargs...
    )
    prob = _ode_from_closure((u, _p, _t) -> f(u), collect(Float64, x_start), (0.0, 1.0))
    return multistart_minimum_action_path(prob, x_start, x_end; kwargs...)
end

"""
    action_sensitivity(f_of_u, path, u0; diffusion = nothing, diffusion_deriv = nothing,
                       du = 1e-6) -> (dV_du, drift_term, diffusion_term)

Evaluate the exact Freidlin–Wentzell **action-sensitivity envelope integral** along a
converged minimum-action escape path `path` (`d × n_points` matrix from
[`minimum_action_path`](@ref)):

```math
\\frac{dV}{du} = -\\int \\left[p^\\top f_u(\\phi, u) + \\frac{1}{2} p^\\top D_u(\\phi, u)\\,p\\right] dt,
```

reparameterised in geometric arclength via ``dt = \\|\\phi'\\|_{D^{-1}} / \\|f\\|_{D^{-1}}\\,ds``
and conjugate momentum ``p = D^{-1}(\\lambda\\,\\phi' - f)`` with ``\\lambda = \\|f\\|_{D^{-1}}/\\|\\phi'\\|_{D^{-1}}``.
`f_of_u(x, u)` returns the drift vector at state `x` and scalar intervention parameter `u`;
optional `diffusion` is a constant matrix `D` or callable `D(x, u)` and `diffusion_deriv(x, u)`
supplies ``\\partial_u D`` (computed by central finite difference if `diffusion` is a callable
and `diffusion_deriv === nothing`).
"""
function action_sensitivity(
        f_of_u::Function, path::AbstractMatrix{<:Real}, u0::Real;
        diffusion = nothing, diffusion_deriv = nothing, du::Real = 1.0e-6
    )
    d, M = size(path)
    M >= 3 || throw(ArgumentError("path must have at least 3 columns"))
    du_f = Float64(du)
    du_f > 0 || throw(ArgumentError("du must be positive"))
    u_val = Float64(u0)

    drift_sum = 0.0
    diff_sum = 0.0
    for k in 1:(M - 1)
        x0 = collect(Float64, view(path, :, k))
        x1 = collect(Float64, view(path, :, k + 1))
        xm = 0.5 .* (x0 .+ x1)
        dphi = x1 .- x0
        fm = collect(Float64, f_of_u(xm, u_val))
        fu = (collect(Float64, f_of_u(xm, u_val + du_f)) .-
              collect(Float64, f_of_u(xm, u_val - du_f))) ./ (2.0 * du_f)

        Dinv = if diffusion === nothing
            Matrix{Float64}(I, d, d)
        elseif diffusion isa AbstractMatrix
            inv(Matrix{Float64}(diffusion))
        else
            inv(Matrix{Float64}(diffusion(xm, u_val)))
        end
        Du = if diffusion_deriv !== nothing
            Matrix{Float64}(diffusion_deriv(xm, u_val))
        elseif diffusion !== nothing && !(diffusion isa AbstractMatrix)
            (Matrix{Float64}(diffusion(xm, u_val + du_f)) .-
             Matrix{Float64}(diffusion(xm, u_val - du_f))) ./ (2.0 * du_f)
        else
            nothing
        end

        nd = sqrt(max(0.0, dot(dphi, Dinv * dphi)))
        nf = sqrt(max(0.0, dot(fm, Dinv * fm)))
        if nd <= 1.0e-14 || nf <= 1.0e-14
            continue
        end
        # On the instanton, dphi/dt = (nf / nd) * dphi, dt = nd / nf,
        # and p = D^{-1}(dphi/dt - f) = D^{-1}((nf/nd)*dphi - f).
        dt_k = nd / nf
        p_mom = Dinv * ((nf / nd) .* dphi .- fm)
        drift_sum -= dot(p_mom, fu) * dt_k
        if Du !== nothing
            diff_sum -= 0.5 * dot(p_mom, Du * p_mom) * dt_k
        end
    end
    return (dV_du = drift_sum + diff_sum, drift_term = drift_sum, diffusion_term = diff_sum)
end

# ─── 2D Quasipotential Solver (Cameron 2012 Ordered Upwind / Multi-stencil) ──

# Minimal binary min-heap keyed by Float64 priority on integer node IDs 1..M.
mutable struct _MinHeap
    nodes::Vector{Int}
    keys::Vector{Float64}
    pos::Vector{Int}
    size::Int
end

function _MinHeap(capacity::Int)
    return _MinHeap(
        Vector{Int}(undef, capacity),
        Vector{Float64}(undef, capacity),
        zeros(Int, capacity), 0
    )
end

function _heap_swap!(h::_MinHeap, a::Int, b::Int)
    na, nb = h.nodes[a], h.nodes[b]
    ka, kb = h.keys[a], h.keys[b]
    h.nodes[a], h.nodes[b] = nb, na
    h.keys[a], h.keys[b] = kb, ka
    h.pos[na] = b
    h.pos[nb] = a
    return nothing
end

function _heap_sift_up!(h::_MinHeap, idx::Int)
    i = idx
    while i > 1
        parent = i >>> 1
        if h.keys[i] < h.keys[parent]
            _heap_swap!(h, i, parent)
            i = parent
        else
            break
        end
    end
    return nothing
end

function _heap_sift_down!(h::_MinHeap, idx::Int)
    i = idx
    n = h.size
    while true
        l = i << 1
        r = l + 1
        smallest = i
        if l <= n && h.keys[l] < h.keys[smallest]
            smallest = l
        end
        if r <= n && h.keys[r] < h.keys[smallest]
            smallest = r
        end
        if smallest != i
            _heap_swap!(h, i, smallest)
            i = smallest
        else
            break
        end
    end
    return nothing
end

function _heap_push_or_decrease!(h::_MinHeap, node::Int, key::Float64)
    p = h.pos[node]
    if p == 0
        h.size += 1
        idx = h.size
        h.nodes[idx] = node
        h.keys[idx] = key
        h.pos[node] = idx
        _heap_sift_up!(h, idx)
    elseif key < h.keys[p]
        h.keys[p] = key
        _heap_sift_up!(h, p)
    end
    return nothing
end

function _heap_pop!(h::_MinHeap)
    node = h.nodes[1]
    key = h.keys[1]
    h.pos[node] = 0
    n = h.size
    if n > 1
        last_node = h.nodes[n]
        h.nodes[1] = last_node
        h.keys[1] = h.keys[n]
        h.pos[last_node] = 1
        h.size = n - 1
        _heap_sift_down!(h, 1)
    else
        h.size = 0
    end
    return node, key
end

# 2-point Gauss–Legendre segment action between 2D points (x0,y0) -> (x1,y1).
@inline function _segment_action_2d(
        prob::ODEProblem, x0::Float64, y0::Float64,
        x1::Float64, y1::Float64, p, t
    )
    dx = x1 - x0
    dy = y1 - y0
    len = hypot(dx, dy)
    len == 0.0 && return 0.0
    # 2-point Gauss–Legendre nodes on [0, 1]
    c1 = 0.21132486540518713
    c2 = 0.7886751345948129
    f1 = rhs(prob, [x0 + c1 * dx, y0 + c1 * dy], p, t)
    f2 = rhs(prob, [x0 + c2 * dx, y0 + c2 * dy], p, t)
    a1 = len * hypot(Float64(f1[1]), Float64(f1[2])) -
        (dx * Float64(f1[1]) + dy * Float64(f1[2]))
    a2 = len * hypot(Float64(f2[1]), Float64(f2[2])) -
        (dx * Float64(f2[1]) + dy * Float64(f2[2]))
    return max(0.0, 0.5 * (a1 + a2))
end

# Triangle upwind cost from accepted edge (p1, p2) to target (xt, yt) using precomputed grid drift.
@inline function _triangle_upwind_cost(
        xt::Float64, yt::Float64, fxt::Float64, fyt::Float64,
        x1::Float64, y1::Float64, fx1::Float64, fy1::Float64,
        V1::Float64,
        x2::Float64, y2::Float64, fx2::Float64, fy2::Float64,
        V2::Float64
    )
    # Golden-section minimisation of strictly convex ray cost C(θ) on θ ∈ [0, 1]
    # using linearly interpolated midpoint drift along the ray.
    a = 0.0
    b = 1.0
    invphi = 0.6180339887498949
    invphi2 = 0.3819660112501051

    @inline function eval_c(θ::Float64)
        xb = (1.0 - θ) * x1 + θ * x2
        yb = (1.0 - θ) * y1 + θ * y2
        fxb = (1.0 - θ) * fx1 + θ * fx2
        fyb = (1.0 - θ) * fy1 + θ * fy2
        fxm = 0.5 * (fxb + fxt)
        fym = 0.5 * (fyb + fyt)
        dx = xt - xb
        dy = yt - yb
        seg = max(0.0, hypot(dx, dy) * hypot(fxm, fym) - (dx * fxm + dy * fym))
        return (1.0 - θ) * V1 + θ * V2 + seg
    end

    c = a + invphi2 * (b - a)
    d = a + invphi * (b - a)
    fc = eval_c(c)
    fd = eval_c(d)
    for _ in 1:9
        if fc < fd
            b, d, fd = d, c, fc
            c = a + invphi2 * (b - a)
            fc = eval_c(c)
        else
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = eval_c(d)
        end
    end
    return min(eval_c(0.5 * (a + b)), min(eval_c(0.0), eval_c(1.0)))
end

function _primitive_offsets(radius::Int)
    offs = Tuple{Int, Int}[]
    for di in (-radius):radius, dj in (-radius):radius
        (di == 0 && dj == 0) && continue
        gcd(abs(di), abs(dj)) == 1 && push!(offs, (di, dj))
    end
    return offs
end

"""
    quasipotential_2d(prob::ODEProblem, attractor, xs, ys; p = prob.p, t = first(prob.tspan),
                      radius = 2)
        -> (xs, ys, V, U, fx, fy, f_grad_x, f_grad_y, f_circ_x, f_circ_y, attractor)

Compute the 2D Freidlin–Wentzell quasipotential surface ``V(x, y)`` anchored at `attractor`
(``V(x_{\\text{attr}}) = 0``) on the Cartesian grid `(xs, ys)` via a Cameron (2012)
multi-stencil Ordered Upwind / Dijkstra-augmented action solver, and decompose the vector
field into orthogonal gradient and circulatory (rotational) components (Nolting & Abbott 2016):

```math
f(x, y) = f_{\\text{grad}}(x, y) + f_{\\text{circ}}(x, y), \\qquad
f_{\\text{grad}} = -\\nabla U = -\\tfrac{1}{2}\\nabla V, \\qquad
f_{\\text{circ}} = f - f_{\\text{grad}}.
```

By the Freidlin–Wentzell Hamilton–Jacobi equation ``\\|\\nabla V\\|^2 + 2\\langle f, \\nabla V\\rangle = 0``,
the two components satisfy ``\\langle f_{\\text{grad}}, f_{\\text{circ}} \\rangle = 0`` everywhere
(and ``f_{\\text{circ}} \\equiv 0`` for a pure gradient system ``f = -\\nabla U``).

`radius` sets the multi-stencil search fan (default `2`, giving 16 primitive directions plus
continuous-angle upwind triangles; increase to `3` for strongly rotational fields).
Returns matrices indexed `[i, j]` corresponding to `(xs[i], ys[j])`.
"""
function quasipotential_2d(
        prob::ODEProblem, attractor::AbstractVector{<:Real},
        xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real};
        p = prob.p, t = first(prob.tspan), radius::Integer = 2
    )
    length(attractor) == 2 ||
        throw(ArgumentError("quasipotential_2d requires a 2D attractor"))
    xv = collect(Float64, xs)
    yv = collect(Float64, ys)
    nx, ny = length(xv), length(yv)
    (nx >= 3 && ny >= 3) ||
        throw(ArgumentError("xs and ys must each have at least 3 grid points"))
    issorted(xv; lt = <=) && issorted(yv; lt = <=) ||
        throw(ArgumentError("xs and ys must be strictly increasing"))
    rad = Int(radius)
    rad >= 1 || throw(ArgumentError("radius must be at least 1, got $rad"))

    ax, ay = Float64(attractor[1]), Float64(attractor[2])
    fx = Matrix{Float64}(undef, nx, ny)
    fy = Matrix{Float64}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        fv = rhs(prob, [xv[i], yv[j]], p, t)
        fx[i, j] = Float64(fv[1])
        fy[i, j] = Float64(fv[2])
    end

    V = fill(Inf, nx, ny)
    accepted = falses(nx, ny)
    total_nodes = nx * ny
    heap = _MinHeap(total_nodes)

    @inline linidx(i::Int, j::Int) = (j - 1) * nx + i
    @inline gridij(id::Int) = ((id - 1) % nx + 1, (id - 1) ÷ nx + 1)

    # Seed the grid cell surrounding the attractor with exact Gauss–Legendre action.
    ix = clamp(searchsortedlast(xv, ax), 1, nx - 1)
    iy = clamp(searchsortedlast(yv, ay), 1, ny - 1)
    for di in 0:1, dj in 0:1
        i, j = ix + di, iy + dj
        v0 = _segment_action_2d(prob, ax, ay, xv[i], yv[j], p, t)
        V[i, j] = v0
        _heap_push_or_decrease!(heap, linidx(i, j), v0)
    end

    offs = _primitive_offsets(rad)
    cardinals = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while heap.size > 0
        uid, vu = _heap_pop!(heap)
        ui, uj = gridij(uid)
        accepted[ui, uj] && continue
        accepted[ui, uj] = true
        xu, yu = xv[ui], yv[uj]
        fxu, fyu = fx[ui, uj], fy[ui, uj]

        # Collect accepted 4-neighbors of u for continuous-angle triangle upwind updates.
        acc_nb = Tuple{Int, Int}[]
        for (ci, cj) in cardinals
            wi, wj = ui + ci, uj + cj
            if 1 <= wi <= nx && 1 <= wj <= ny && accepted[wi, wj]
                push!(acc_nb, (wi, wj))
            end
        end

        for (di, dj) in offs
            vi, vj = ui + di, uj + dj
            (1 <= vi <= nx && 1 <= vj <= ny) || continue
            accepted[vi, vj] && continue

            xt, yt = xv[vi], yv[vj]
            fxt, fyt = fx[vi, vj], fy[vi, vj]

            # 1. Direct multi-stencil edge update (midpoint drift).
            dx = xt - xu
            dy = yt - yu
            fxm = 0.5 * (fxu + fxt)
            fym = 0.5 * (fyu + fyt)
            best = vu + max(0.0, hypot(dx, dy) * hypot(fxm, fym) - (dx * fxm + dy * fym))

            # 2. Triangle upwind update with accepted neighbors adjacent to u.
            for (wi, wj) in acc_nb
                cand = _triangle_upwind_cost(
                    xt, yt, fxt, fyt,
                    xu, yu, fxu, fyu, vu,
                    xv[wi], yv[wj], fx[wi, wj], fy[wi, wj],
                    V[wi, wj]
                )
                if cand < best
                    best = cand
                end
            end

            if best < V[vi, vj]
                V[vi, vj] = best
                _heap_push_or_decrease!(heap, linidx(vi, vj), best)
            end
        end
    end

    U = 0.5 .* V

    # Vector field decomposition: f_grad = -∇U, f_circ = f - f_grad (Nolting & Abbott 2016).
    f_grad_x = Matrix{Float64}(undef, nx, ny)
    f_grad_y = Matrix{Float64}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        dudx = if i == 1
            (U[2, j] - U[1, j]) / (xv[2] - xv[1])
        elseif i == nx
            (U[nx, j] - U[nx - 1, j]) / (xv[nx] - xv[nx - 1])
        else
            (U[i + 1, j] - U[i - 1, j]) / (xv[i + 1] - xv[i - 1])
        end
        dudy = if j == 1
            (U[i, 2] - U[i, 1]) / (yv[2] - yv[1])
        elseif j == ny
            (U[i, ny] - U[i, ny - 1]) / (yv[ny] - yv[ny - 1])
        else
            (U[i, j + 1] - U[i, j - 1]) / (yv[j + 1] - yv[j - 1])
        end
        f_grad_x[i, j] = -dudx
        f_grad_y[i, j] = -dudy
    end
    f_circ_x = fx .- f_grad_x
    f_circ_y = fy .- f_grad_y

    return (
        xs = xv, ys = yv, V = V, U = U, fx = fx, fy = fy,
        f_grad_x = f_grad_x, f_grad_y = f_grad_y,
        f_circ_x = f_circ_x, f_circ_y = f_circ_y,
        attractor = [ax, ay],
    )
end
