# 2D codimension-2 bifurcation continuation: fold curves, cusp points, and Hopf curves
# using exact ForwardDiff Jacobians on augmented Newton systems (Kuznetsov 2004).

function _get_param(p, idx)
    if p isa NamedTuple
        return Float64(getproperty(p, idx::Symbol))
    elseif p isa AbstractVector
        return Float64(p[idx::Integer])
    elseif idx isa Symbol && hasproperty(p, idx)
        return Float64(getproperty(p, idx))
    end
    return throw(ArgumentError("parameters must be a NamedTuple, AbstractVector, or struct with property $idx (or supply `get_param`), got $(typeof(p))"))
end

function _set_param(p::NamedTuple, idx::Symbol, val)
    return merge(p, NamedTuple{(idx,)}((val,)))
end

function _set_param(p::AbstractVector, idx::Integer, val)
    T = promote_type(eltype(p), typeof(val))
    out = Vector{T}(undef, length(p))
    for i in eachindex(p)
        out[i] = T(p[i])
    end
    out[idx] = T(val)
    return out
end

function _set_param(p, idx, val)
    return throw(ArgumentError("cannot update parameter index $idx of type $(typeof(idx)) on $(typeof(p)); pass custom `set_param = (p, idx, val) -> ...`"))
end

@inline _param_get(getter, p, idx) = getter === nothing ? _get_param(p, idx) : Float64(getter(p, idx))
@inline _param_set(setter, p, idx, val) = setter === nothing ? _set_param(p, idx, val) : setter(p, idx, val)

# ForwardDiff-safe determinant for arbitrary square matrices.
function _det_ad(M::AbstractMatrix{T}) where {T}
    n = size(M, 1)
    if n == 1
        return M[1, 1]
    elseif n == 2
        return M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]
    elseif n == 3
        return M[1, 1] * (M[2, 2] * M[3, 3] - M[2, 3] * M[3, 2]) -
            M[1, 2] * (M[2, 1] * M[3, 3] - M[2, 3] * M[3, 1]) +
            M[1, 3] * (M[2, 1] * M[3, 2] - M[2, 2] * M[3, 1])
    end
    # Gaussian elimination with partial pivoting based on primal magnitude.
    A = Matrix{T}(M)
    sgn = one(T)
    for k in 1:n
        piv = k
        best = abs(ForwardDiff.value(A[k, k]))
        for i in (k + 1):n
            v = abs(ForwardDiff.value(A[i, k]))
            if v > best
                best = v
                piv = i
            end
        end
        best == 0.0 && return zero(T)
        if piv != k
            for j in k:n
                A[k, j], A[piv, j] = A[piv, j], A[k, j]
            end
            sgn = -sgn
        end
        akk = A[k, k]
        for i in (k + 1):n
            fac = A[i, k] / akk
            for j in (k + 1):n
                A[i, j] -= fac * A[k, j]
            end
        end
    end
    prod_diag = sgn
    for k in 1:n
        prod_diag *= A[k, k]
    end
    return prod_diag
end

function _rhs_generic(prob::ODEProblem, u::AbstractVector{T}, p, t) where {T}
    if isinplace(prob)
        du = Vector{T}(undef, length(u))
        prob.f(du, u, p, t)
        return du
    end
    res = prob.f(u, p, t)
    return T[res[i] for i in eachindex(res)]
end

function _jac_ad(prob::ODEProblem, u::AbstractVector{T}, p, t) where {T}
    return ForwardDiff.jacobian(x -> _rhs_generic(prob, x, p, t), u)
end

# Generic damped Newton solver on G(z) = 0 with exact ForwardDiff Jacobian.
function _newton_system(G, z0::Vector{Float64}; tol::Float64 = 1.0e-12, maxiters::Int = 50)
    z = copy(z0)
    f = G(z)
    r = norm(f, Inf)
    for k in 1:maxiters
        J = ForwardDiff.jacobian(G, z)
        step = try
            J \ f
        catch
            return (
                z = z, converged = r <= tol * max(1.0, norm(z, Inf)), residual = r,
                iterations = k,
            )
        end
        all(isfinite, step) ||
            return (
            z = z, converged = r <= tol * max(1.0, norm(z, Inf)), residual = r,
            iterations = k,
        )
        if r <= tol * max(1.0, norm(z, Inf)) &&
                norm(step, Inf) <= tol * max(1.0, norm(z, Inf))
            return (z = z, converged = true, residual = r, iterations = k - 1)
        end
        λ = 1.0
        accepted = false
        for _ in 1:25
            trial = z .- λ .* step
            ft = G(trial)
            rt = norm(ft, Inf)
            if all(isfinite, ft) && (rt < r || rt <= tol * max(1.0, norm(trial, Inf)))
                z, f, r, accepted = trial, ft, rt, true
                break
            end
            λ *= 0.5
        end
        if accepted && r <= tol * max(1.0, norm(z, Inf)) &&
                λ * norm(step, Inf) <= tol * max(1.0, norm(z, Inf))
            return (z = z, converged = true, residual = r, iterations = k)
        end
        accepted || return (
            z = z, converged = r <= tol * max(1.0, norm(z, Inf)),
            residual = r, iterations = k,
        )
    end
    return (
        z = z, converged = r <= tol * max(1.0, norm(z, Inf)), residual = r,
        iterations = maxiters,
    )
end

# Deterministically oriented null vectors (v, w) of singular Jacobian J with ‖v‖₂ = 1 and wᵀ v = 1.
# When `v_ref` is supplied (continuation along a fold curve), aligns sign(v) continuously with v_ref.
function _oriented_fold_null_vectors(J::AbstractMatrix{Float64}; v_ref::Union{Nothing, Vector{Float64}} = nothing)
    F = svd(J)
    v = Vector{Float64}(F.V[:, end])
    w = Vector{Float64}(F.U[:, end])
    nv = norm(v)
    nv > 0.0 && (v ./= nv)
    if v_ref !== nothing && length(v_ref) == length(v) && abs(dot(v, v_ref)) > 1.0e-12
        dot(v, v_ref) < 0.0 && (v .= -v)
    else
        kmax = argmax(abs.(v))
        v[kmax] < 0.0 && (v .= -v)
    end
    wv = sum(w .* v)
    if abs(wv) > 1.0e-12
        w ./= wv
    else
        kmax_w = argmax(abs.(w))
        w[kmax_w] < 0.0 && (w .= -w)
    end
    return v, w
end

# Fold normal-form quadratic coefficient a = (1/2) wᵀ D²f(u)[v, v] (in 1D: f_uu / 2),
# returning (a, v, w) with deterministic / continuation-aligned orientation.
function _fold_quadratic_core(
        prob::ODEProblem, u::Vector{Float64}, p, t;
        v_ref::Union{Nothing, Vector{Float64}} = nothing
    )
    n = length(u)
    if n == 1
        fuu = ForwardDiff.derivative(
            s -> ForwardDiff.derivative(
                x -> _rhs_generic(prob, [x], p, t)[1], s
            ),
            u[1]
        )
        return 0.5 * Float64(fuu), [1.0], [1.0]
    end
    J = rhs_jacobian(prob, u, p, t)
    v, w = _oriented_fold_null_vectors(J; v_ref = v_ref)
    d2 = ForwardDiff.derivative(
        s -> ForwardDiff.derivative(
            τ -> sum(w .* _rhs_generic(prob, u .+ τ .* v, p, t)), s
        ),
        0.0
    )
    return 0.5 * Float64(d2), v, w
end

function _fold_quadratic_coeff(
        prob::ODEProblem, u::Vector{Float64}, p, t;
        v_ref::Union{Nothing, Vector{Float64}} = nothing
    )
    a, _, _ = _fold_quadratic_core(prob, u, p, t; v_ref = v_ref)
    return a
end

"""
    cusp_point(prob::ODEProblem, p1_idx, p2_idx, u0; p = prob.p, t = first(prob.tspan),
               p1_init = nothing, p2_init = nothing, tol = 1e-10, maxiters = 60)
        -> (u, p1, p2, converged, residual, iterations)
    cusp_point(rhs::Function, u0::AbstractVector{<:Real}, tspan::Tuple{Real,Real}, p,
               p1_idx, p2_idx; kwargs...)
        -> (u, p1, p2, converged, residual, iterations)

Locate a codimension-2 **cusp bifurcation** in `(p1, p2)` parameter space by solving the
augmented Newton system ``(f(u, p_1, p_2), \\det J_u, a(u, p_1, p_2)) = 0``, where ``a`` is
the quadratic fold normal-form coefficient (``f_{uu}/2`` in 1D; ``\\frac{1}{2} w^\\top
D^2 f(u)[v, v]`` in higher dimensions).

`p1_idx` and `p2_idx` may be integer indices (when `p` is an `AbstractVector`) or `Symbol`
field names (when `p` is a `NamedTuple`). The plain-closure form constructs an `ODEProblem`
from `rhs(u, p, t)` (or in-place `rhs!(du, u, p, t)`), `u0`, `tspan`, and `p`.
"""
function cusp_point(
        prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real};
        p = prob.p, t = first(prob.tspan), p1_init = nothing, p2_init = nothing,
        tol::Real = 1.0e-10, maxiters::Integer = 60,
        get_param = nothing, set_param = nothing
    )
    n = length(u0)
    p1_0 = p1_init === nothing ? _param_get(get_param, p, p1_idx) : Float64(p1_init)
    p2_0 = p2_init === nothing ? _param_get(get_param, p, p2_idx) : Float64(p2_init)
    z0 = vcat(collect(Float64, u0), p1_0, p2_0)

    if n == 1
        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, t = t,
                set_param = set_param
            function (z)
                u1, p1v, p2v = z[1], z[2], z[3]
                pcur = _param_set(set_param, _param_set(set_param, p, p1_idx, p1v), p2_idx, p2v)
                fval = _rhs_generic(prob, [u1], pcur, t)[1]
                fu = ForwardDiff.derivative(x -> _rhs_generic(prob, [x], pcur, t)[1], u1)
                fuu = ForwardDiff.derivative(
                    s -> ForwardDiff.derivative(
                        x -> _rhs_generic(prob, [x], pcur, t)[1], s
                    ),
                    u1
                )
                return [fval, fu, fuu]
            end
        end
        sol = _newton_system(H, z0; tol = Float64(tol), maxiters = Int(maxiters))
        return (
            u = [sol.z[1]], p1 = sol.z[2], p2 = sol.z[3], converged = sol.converged,
            residual = sol.residual, iterations = sol.iterations,
        )
    end

    # General n-D cusp via bordered null-vector normal-form system:
    # solve [f; det(J); wᵀ D²f[v,v]] where v, w are refreshed from SVD each outer step.
    z = copy(z0)
    converged = false
    res = Inf
    iters = 0
    v_prev = nothing
    for outer in 1:Int(maxiters)
        iters = outer
        u_cur = z[1:n]
        pcur_val = _param_set(set_param, _param_set(set_param, p, p1_idx, z[n + 1]), p2_idx, z[n + 2])
        J0 = rhs_jacobian(prob, u_cur, pcur_val, t)
        v, w = _oriented_fold_null_vectors(J0; v_ref = v_prev)
        v_prev = v

        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, t = t, n = n, v = v,
                w = w, set_param = set_param

            function (zvec)
                uv = zvec[1:n]
                p1v, p2v = zvec[n + 1], zvec[n + 2]
                pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                dJ = _det_ad(Jv)
                d2 = ForwardDiff.derivative(
                    s -> ForwardDiff.derivative(
                        τ -> sum(w .* _rhs_generic(prob, uv .+ τ .* v, pc, t)),
                        s
                    ), 0.0
                )
                return vcat(fv, dJ, d2)
            end
        end
        sol = _newton_system(H, z; tol = Float64(tol), maxiters = 10)
        z = sol.z
        res = sol.residual
        if sol.converged
            converged = true
            break
        end
    end
    return (
        u = z[1:n], p1 = z[n + 1], p2 = z[n + 2], converged = converged,
        residual = res, iterations = iters,
    )
end

function cusp_point(
        rhs::Function, u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real}, p, p1_idx, p2_idx; kwargs...
    )
    prob = _ode_from_closure(rhs, u0, tspan, p)
    return cusp_point(prob, p1_idx, p2_idx, u0; kwargs...)
end

"""
    fold_curve_2d(prob::ODEProblem, p1_idx, p2_idx, u0, p2_range; p = prob.p,
                  t = first(prob.tspan), p1_init = nothing, tol = 1e-10, maxiters = 50)
        -> (p1, p2, u, converged, quad_coeff, cusps)
    fold_curve_2d(rhs::Function, u0::AbstractVector{<:Real}, tspan::Tuple{Real,Real}, p,
                  p1_idx, p2_idx, p2_range::AbstractVector{<:Real}; kwargs...)
        -> (p1, p2, u, converged, quad_coeff, cusps)

Trace a 2D saddle-node (**fold**) bifurcation curve in `(p1, p2)` parameter space across
`p2_range` by solving the augmented system

```math
F(u, p_1; p_2) = \\begin{pmatrix} f(u, p_1, p_2) \\\\ \\det J_u(u, p_1, p_2) \\end{pmatrix} = 0
```

with damped Newton iterations using exact `ForwardDiff` Jacobians and warm-started secant
prediction along `p2_range`. The plain-closure form constructs an `ODEProblem` from
`rhs(u, p, t)` (or in-place `rhs!(du, u, p, t)`), `u0`, `tspan`, and `p`.

At each converged fold point, the quadratic normal-form coefficient `quad_coeff`
(``f_{uu}/2`` in 1D; ``\\frac{1}{2} w^\\top D^2 f[v, v]`` in general) is evaluated; any sign
change is refined via [`cusp_point`](@ref) and returned in `cusps`.
"""
function fold_curve_2d(
        prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real},
        p2_range::AbstractVector{<:Real}; p = prob.p,
        t = first(prob.tspan), p1_init = nothing, tol::Real = 1.0e-10,
        maxiters::Integer = 50, get_param = nothing, set_param = nothing
    )
    isempty(p2_range) && throw(ArgumentError("p2_range must be non-empty"))
    n = length(u0)
    p2s = collect(Float64, p2_range)
    m = length(p2s)

    p1s = fill(NaN, m)
    us = Vector{Vector{Float64}}(undef, m)
    conv = falses(m)
    quad = fill(NaN, m)

    p1_guess = p1_init === nothing ? _param_get(get_param, p, p1_idx) : Float64(p1_init)
    z_prev = vcat(collect(Float64, u0), p1_guess)
    z_prev2 = copy(z_prev)
    p2_prev = NaN
    p2_prev2 = NaN
    n_conv_run = 0
    v_prev = nothing

    for k in 1:m
        p2v = p2s[k]
        z_start = if n_conv_run >= 2 && p2_prev != p2_prev2
            slope = (p2v - p2_prev) / (p2_prev - p2_prev2)
            z_prev .+ slope .* (z_prev .- z_prev2)
        else
            copy(z_prev)
        end

        G = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, p2v = p2v, t = t,
                n = n, set_param = set_param

            function (z)
                uv = z[1:n]
                p1v = z[n + 1]
                pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                return vcat(fv, _det_ad(Jv))
            end
        end

        sol = _newton_system(G, z_start; tol = Float64(tol), maxiters = Int(maxiters))
        if !sol.converged && n_conv_run >= 2
            # Retry without secant extrapolation if the predictor overshot.
            sol = _newton_system(G, z_prev; tol = Float64(tol), maxiters = Int(maxiters))
        end

        us[k] = sol.z[1:n]
        if sol.converged
            conv[k] = true
            p1s[k] = sol.z[n + 1]
            pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1s[k]), p2_idx, p2v)
            q_val, v_cur, _ = _fold_quadratic_core(prob, us[k], pc, t; v_ref = v_prev)
            quad[k] = q_val
            v_prev = v_cur
            z_prev2, p2_prev2 = z_prev, p2_prev
            z_prev, p2_prev = sol.z, p2v
            n_conv_run += 1
        else
            n_conv_run = 0
        end
    end

    # Detect and refine cusp bifurcations where quad_coeff changes sign across consecutive
    # converged fold points.
    CuspT = NamedTuple{
        (:u, :p1, :p2, :converged, :residual, :iterations),
        Tuple{Vector{Float64}, Float64, Float64, Bool, Float64, Int},
    }
    cusps = CuspT[]
    conv_idx = findall(i -> conv[i] && isfinite(quad[i]), 1:m)
    for j in 1:(length(conv_idx) - 1)
        k1, k2 = conv_idx[j], conv_idx[j + 1]
        if quad[k1] == 0.0 || quad[k1] * quad[k2] < 0.0
            u_g = 0.5 .* (us[k1] .+ us[k2])
            p1_g = 0.5 * (p1s[k1] + p1s[k2])
            p2_g = 0.5 * (p2s[k1] + p2s[k2])
            cp = cusp_point(
                prob, p1_idx, p2_idx, u_g; p = p, t = t,
                p1_init = p1_g, p2_init = p2_g, tol = tol,
                get_param = get_param, set_param = set_param
            )
            cp.converged && push!(cusps, cp)
        end
    end

    return (p1 = p1s, p2 = p2s, u = us, converged = conv, quad_coeff = quad, cusps = cusps)
end

function fold_curve_2d(
        rhs::Function, u0::AbstractVector{<:Real},
        tspan::Tuple{Real, Real}, p, p1_idx, p2_idx,
        p2_range::AbstractVector{<:Real}; kwargs...
    )
    prob = _ode_from_closure(rhs, u0, tspan, p)
    return fold_curve_2d(prob, p1_idx, p2_idx, u0, p2_range; kwargs...)
end

"""
    hopf_curve_2d(prob::ODEProblem, p1_idx, p2_idx, u0, p2_range; p = prob.p,
                  t = first(prob.tspan), p1_init = nothing, tol = 1e-10, maxiters = 50)
        -> (p1, p2, u, converged, is_hopf, frequency, det_J)

Trace a 2D **Hopf bifurcation** curve in `(p1, p2)` parameter space for a 2-dimensional ODE
system by solving the augmented system

```math
H(u, p_1; p_2) = \\begin{pmatrix} f(u, p_1, p_2) \\\\ \\operatorname{tr} J_u(u, p_1, p_2) \\end{pmatrix} = 0
```

with damped Newton iterations using exact `ForwardDiff` Jacobians and warm-started secant
prediction along `p2_range`.

A converged point is a genuine Hopf bifurcation when ``\\det J_u > 0`` (`is_hopf == true`),
with angular frequency ``\\omega = \\sqrt{\\det J_u}`` (`frequency`), whereas ``\\det J_u < 0``
corresponds to a neutral saddle.
"""
function hopf_curve_2d(
        prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real},
        p2_range::AbstractVector{<:Real}; p = prob.p,
        t = first(prob.tspan), p1_init = nothing, tol::Real = 1.0e-10,
        maxiters::Integer = 50, get_param = nothing, set_param = nothing
    )
    length(u0) == 2 ||
        throw(ArgumentError("hopf_curve_2d requires a 2D ODE system, got $(length(u0))D; use hopf_curve_nd for n >= 3"))
    isempty(p2_range) && throw(ArgumentError("p2_range must be non-empty"))
    p2s = collect(Float64, p2_range)
    m = length(p2s)

    p1s = fill(NaN, m)
    us = Vector{Vector{Float64}}(undef, m)
    conv = falses(m)
    is_hopf = falses(m)
    freq = fill(NaN, m)
    detJ = fill(NaN, m)

    p1_guess = p1_init === nothing ? _param_get(get_param, p, p1_idx) : Float64(p1_init)
    z_prev = Float64[u0[1], u0[2], p1_guess]
    z_prev2 = copy(z_prev)
    p2_prev = NaN
    p2_prev2 = NaN
    n_conv_run = 0

    for k in 1:m
        p2v = p2s[k]
        z_start = if n_conv_run >= 2 && p2_prev != p2_prev2
            slope = (p2v - p2_prev) / (p2_prev - p2_prev2)
            z_prev .+ slope .* (z_prev .- z_prev2)
        else
            copy(z_prev)
        end

        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, p2v = p2v, t = t,
                set_param = set_param
            function (z)
                uv = z[1:2]
                p1v = z[3]
                pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                return [fv[1], fv[2], Jv[1, 1] + Jv[2, 2]]
            end
        end

        sol = _newton_system(H, z_start; tol = Float64(tol), maxiters = Int(maxiters))
        if !sol.converged && n_conv_run >= 2
            sol = _newton_system(H, z_prev; tol = Float64(tol), maxiters = Int(maxiters))
        end

        us[k] = sol.z[1:2]
        if sol.converged
            conv[k] = true
            p1s[k] = sol.z[3]
            pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1s[k]), p2_idx, p2v)
            Jval = rhs_jacobian(prob, us[k], pc, t)
            dj = Jval[1, 1] * Jval[2, 2] - Jval[1, 2] * Jval[2, 1]
            detJ[k] = dj
            if dj > 0.0
                is_hopf[k] = true
                freq[k] = sqrt(dj)
            else
                freq[k] = 0.0
            end
            z_prev2, p2_prev2 = z_prev, p2_prev
            z_prev, p2_prev = sol.z, p2v
            n_conv_run += 1
        else
            n_conv_run = 0
        end
    end

    return (
        p1 = p1s, p2 = p2s, u = us, converged = conv, is_hopf = is_hopf,
        frequency = freq, det_J = detJ,
    )
end

# ─── General n-D Hopf continuation (Routh–Hurwitz 3D & bialternate product n >= 4) ───

# Bialternate product 2 J ⊙ I_n of size m × m with m = n(n-1)/2 (Kuznetsov 2004 §10.2.3).
# Eigenvalues of B are λ_i + λ_j (i > j), so det(B) = 0 iff a pair of eigenvalues sums to 0.
function _bialternate_2J_I(J::AbstractMatrix{T}) where {T}
    n = size(J, 1)
    pairs = Tuple{Int, Int}[]
    for p in 2:n, q in 1:(p - 1)
        push!(pairs, (p, q))
    end
    m = length(pairs)
    B = Matrix{T}(undef, m, m)
    fill!(B, zero(T))
    for (row, (p, q)) in enumerate(pairs), (col, (r, s)) in enumerate(pairs)
        if r == q
            B[row, col] = -J[p, s]
        elseif r != p && s == q
            B[row, col] = J[p, r]
        elseif r == p && s == q
            B[row, col] = J[p, p] + J[q, q]
        elseif r == p && s != q
            B[row, col] = J[q, s]
        elseif s == p
            B[row, col] = -J[q, r]
        end
    end
    return B
end

function _hopf_test_fn(J::AbstractMatrix{T}) where {T}
    n = size(J, 1)
    if n == 2
        return J[1, 1] + J[2, 2]
    elseif n == 3
        # Exact Orlando / Routh–Hurwitz determinant H₂ = c₁ c₂ - c₃ for λ³ + c₁ λ² + c₂ λ + c₃
        trJ = J[1, 1] + J[2, 2] + J[3, 3]
        c1 = -trJ
        # c2 = sum of principal 2×2 minors
        c2 = (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) +
            (J[1, 1] * J[3, 3] - J[1, 3] * J[3, 1]) +
            (J[2, 2] * J[3, 3] - J[2, 3] * J[3, 2])
        c3 = -_det_ad(J)
        return c1 * c2 - c3
    else
        return _det_ad(_bialternate_2J_I(J))
    end
end

"""
    hopf_curve_nd(prob::ODEProblem, p1_idx, p2_idx, u0, p2_range; p = prob.p,
                  t = first(prob.tspan), p1_init = nothing, tol = 1e-10, maxiters = 50,
                  get_param = nothing, set_param = nothing)
        -> (p1, p2, u, converged, is_hopf, frequency, hopf_test_val)

Trace a codimension-2 **Hopf bifurcation** curve in `(p1, p2)` parameter space for an
arbitrary `n`-dimensional ODE system (`n >= 2`):

- `n = 2`: solves ``\\operatorname{tr}(J) = 0``;
- `n = 3`: solves the exact Routh–Hurwitz / Orlando condition ``H_2(J) = c_1 c_2 - c_3 = 0``;
- `n >= 4`: solves ``\\det(2 J \\odot I_n) = 0`` using the bialternate matrix product
  (Kuznetsov 2004).

A converged point is classified as a genuine Hopf bifurcation (`is_hopf == true`) when `J`
possesses a conjugate pair with `|Re(λ)| <= 1e-4` and `Im(λ) > 1e-6`, reporting its angular
frequency `frequency = Im(λ)` (`0.0` for neutral saddles). Supports custom `get_param` /
`set_param` hooks for immutable parameter structs.
"""
function hopf_curve_nd(
        prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real},
        p2_range::AbstractVector{<:Real}; p = prob.p,
        t = first(prob.tspan), p1_init = nothing, tol::Real = 1.0e-10,
        maxiters::Integer = 50, get_param = nothing, set_param = nothing
    )
    n = length(u0)
    n >= 2 || throw(ArgumentError("hopf_curve_nd requires n >= 2, got $n"))
    isempty(p2_range) && throw(ArgumentError("p2_range must be non-empty"))
    p2s = collect(Float64, p2_range)
    m = length(p2s)

    p1s = fill(NaN, m)
    us = Vector{Vector{Float64}}(undef, m)
    conv = falses(m)
    is_hopf = falses(m)
    freq = fill(NaN, m)
    hval = fill(NaN, m)

    p1_guess = p1_init === nothing ? _param_get(get_param, p, p1_idx) : Float64(p1_init)
    z_prev = vcat(collect(Float64, u0), p1_guess)
    z_prev2 = copy(z_prev)
    p2_prev = NaN
    p2_prev2 = NaN
    n_conv_run = 0

    for k in 1:m
        p2v = p2s[k]
        z_start = if n_conv_run >= 2 && p2_prev != p2_prev2
            slope = (p2v - p2_prev) / (p2_prev - p2_prev2)
            z_prev .+ slope .* (z_prev .- z_prev2)
        else
            copy(z_prev)
        end

        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, p2v = p2v, t = t,
                n = n, set_param = set_param
            function (z)
                uv = z[1:n]
                p1v = z[n + 1]
                pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                return vcat(fv, _hopf_test_fn(Jv))
            end
        end

        sol = _newton_system(H, z_start; tol = Float64(tol), maxiters = Int(maxiters))
        if !sol.converged && n_conv_run >= 2
            sol = _newton_system(H, z_prev; tol = Float64(tol), maxiters = Int(maxiters))
        end

        us[k] = sol.z[1:n]
        if sol.converged
            conv[k] = true
            p1s[k] = sol.z[n + 1]
            pc = _param_set(set_param, _param_set(set_param, p, p1_idx, p1s[k]), p2_idx, p2v)
            Jval = rhs_jacobian(prob, us[k], pc, t)
            hval[k] = Float64(_hopf_test_fn(Jval))
            evs = eigvals(Jval)
            best_ω = 0.0
            found = false
            for ev in evs
                if abs(real(ev)) <= 1.0e-4 && imag(ev) > 1.0e-6
                    found = true
                    if imag(ev) > best_ω
                        best_ω = Float64(imag(ev))
                    end
                end
            end
            is_hopf[k] = found
            freq[k] = found ? best_ω : 0.0
            z_prev2, p2_prev2 = z_prev, p2_prev
            z_prev, p2_prev = sol.z, p2v
            n_conv_run += 1
        else
            n_conv_run = 0
        end
    end

    return (
        p1 = p1s, p2 = p2s, u = us, converged = conv, is_hopf = is_hopf,
        frequency = freq, hopf_test_val = hval,
    )
end

# ─── Fold normal form & saddle-node ghost transient analyzer ─────────────────

"""
    fold_normal_form(prob::ODEProblem, u_fold, p_idx; p = prob.p, t = first(prob.tspan),
                     get_param = nothing, set_param = nothing)
        -> (a, b, v, w, C_theory, nondegenerate, fold_direction)

Compute the exact 1D center-manifold normal form ``\\dot{y} = b\\,\\Delta\\mu + a\\,y^2`` at
a saddle-node (fold) bifurcation `(u_fold, p)` with respect to bifurcation parameter `p_idx`:

- `v`, `w`: deterministically oriented right and left null vectors (`‖v‖₂ = 1`, `wᵀ v = 1`);
- `a`: quadratic coefficient ``\\frac{1}{2} w^\\top D^2 f(u_{\\mathrm{fold}})[v, v]``;
- `b`: unfolding coefficient ``w^\\top (\\partial f / \\partial \\mu)``;
- `C_theory`: exact analytical saddle-node ghost passage-time prefactor
  ``\\pi / \\sqrt{|a\\,b|}`` such that ``\\tau_{\\mathrm{ghost}}(\\Delta\\mu) \\approx
  C_{\\mathrm{theory}} |\\Delta\\mu|^{-1/2}`` (Strogatz 2015);
- `fold_direction`: `+1` if increasing `p_idx` destroys the equilibrium (`a * b > 0`), `-1`
  if decreasing `p_idx` destroys it (`a * b < 0`), `0` if degenerate.
"""
function fold_normal_form(
        prob::ODEProblem, u_fold::AbstractVector{<:Real}, p_idx;
        p = prob.p, t = first(prob.tspan),
        get_param = nothing, set_param = nothing
    )
    uf = collect(Float64, u_fold)
    a, v, w = _fold_quadratic_core(prob, uf, p, t)
    μ0 = _param_get(get_param, p, p_idx)
    df_dμ = ForwardDiff.derivative(
        μ -> _rhs_generic(prob, convert(Vector{typeof(μ)}, uf), _param_set(set_param, p, p_idx, μ), t),
        μ0
    )
    b = Float64(dot(w, df_dμ))
    ab = a * b
    nondeg = abs(a) > 1.0e-10 && abs(b) > 1.0e-10
    C_th = nondeg ? Float64(pi) / sqrt(abs(ab)) : NaN
    fdir = nondeg ? (ab > 0.0 ? 1 : -1) : 0
    return (
        a = a, b = b, v = v, w = w, C_theory = C_th,
        nondegenerate = nondeg, fold_direction = fdir,
    )
end

"""
    saddle_node_ghost(prob::ODEProblem, u_fold, p_idx, deltas; alg, collapse_pred,
                      p = prob.p, t = first(prob.tspan), tspan = (0.0, 500.0),
                      direction = nothing, get_param = nothing, set_param = nothing,
                      solve_kwargs...)
        -> (deltas, ghost_times, normal_form, exponent, prefactor, r2, theory_ratio)

Quantify **saddle-node ghost bottleneck transients** immediately past a fold bifurcation
`(u_fold, p)` across positive overshoots `deltas` along the equilibrium-destroying direction
(`direction = normal_form.fold_direction` unless overridden).

Integrates from `u_fold` for each `Δ` in `deltas` and records the first time `collapse_pred(u)`
holds (`NaN` if the trajectory has not collapsed by `tspan[2]`), then fits the log-log scaling
law ``\\tau_{\\mathrm{ghost}}(\\Delta) \\approx C_{\\mathrm{emp}}\\,\\Delta^{\\alpha}``
(theoretically ``\\alpha = -1/2`` and ``C_{\\mathrm{emp}} \\approx C_{\\mathrm{theory}} =
\\pi / \\sqrt{|a b|}``).
"""
function saddle_node_ghost(
        prob::ODEProblem, u_fold::AbstractVector{<:Real}, p_idx,
        deltas::AbstractVector{<:Real};
        alg, collapse_pred, p = prob.p, t = first(prob.tspan),
        tspan::Tuple{Real, Real} = (0.0, 500.0),
        direction::Union{Nothing, Integer} = nothing,
        get_param = nothing, set_param = nothing,
        solve_kwargs...
    )
    isempty(deltas) && throw(ArgumentError("deltas must be non-empty"))
    ds = collect(Float64, deltas)
    all(>(0.0), ds) || throw(ArgumentError("all deltas must be strictly positive"))

    uf = collect(Float64, u_fold)
    nf = fold_normal_form(prob, uf, p_idx; p = p, t = t, get_param = get_param, set_param = set_param)
    dir = direction === nothing ? (nf.fold_direction == 0 ? 1 : nf.fold_direction) : sign(Int(direction))
    μ0 = _param_get(get_param, p, p_idx)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])

    times = fill(NaN, length(ds))
    for (k, Δ) in enumerate(ds)
        pc = _param_set(set_param, p, p_idx, μ0 + dir * Δ)
        pr = remake(prob; u0 = copy(uf), p = pc, tspan = (t0, t1))
        sol = SciMLBase.solve(pr, alg; solve_kwargs...)
        for idx in eachindex(sol.t)
            if Bool(collapse_pred(sol.u[idx]))
                if idx == 1
                    times[k] = 0.0
                else
                    # Refine crossing time linearly? Use exact sample time or midpoint
                    times[k] = Float64(sol.t[idx]) - t0
                end
                break
            end
        end
    end

    valid = findall(i -> isfinite(times[i]) && times[i] > 0.0, eachindex(ds))
    exponent = NaN
    prefactor = NaN
    r2 = NaN
    if length(valid) >= 2
        lx = [log(ds[i]) for i in valid]
        ly = [log(times[i]) for i in valid]
        mx = mean(lx)
        my = mean(ly)
        sxx = sum((x - mx)^2 for x in lx)
        sxy = sum((lx[i] - mx) * (ly[i] - my) for i in eachindex(lx))
        syy = sum((y - my)^2 for y in ly)
        if sxx > 0.0
            exponent = sxy / sxx
            intercept = my - exponent * mx
            prefactor = exp(intercept)
            r2 = syy > 0.0 ? (sxy * sxy) / (sxx * syy) : 1.0
        end
    end
    ratio = (isfinite(prefactor) && isfinite(nf.C_theory) && nf.C_theory > 0.0) ?
        prefactor / nf.C_theory : NaN

    return (
        deltas = ds,
        ghost_times = times,
        normal_form = nf,
        exponent = exponent,
        prefactor = prefactor,
        r2 = r2,
        theory_ratio = ratio,
    )
end
