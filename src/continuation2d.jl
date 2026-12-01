# 2D codimension-2 bifurcation continuation: fold curves, cusp points, and Hopf curves
# using exact ForwardDiff Jacobians on augmented Newton systems (Kuznetsov 2004).

function _get_param(p, idx)
    if p isa NamedTuple
        return Float64(getproperty(p, idx::Symbol))
    elseif p isa AbstractVector
        return Float64(p[idx::Integer])
    end
    return throw(ArgumentError("parameters must be a NamedTuple or AbstractVector, got $(typeof(p))"))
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
    return throw(ArgumentError("cannot update parameter index $idx of type $(typeof(idx)) on $(typeof(p))"))
end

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
function _newton_system(G, z0::Vector{Float64}; tol::Float64=1e-12, maxiters::Int=50)
    z = copy(z0)
    f = G(z)
    r = norm(f, Inf)
    for k in 1:maxiters
        J = ForwardDiff.jacobian(G, z)
        step = try
            J \ f
        catch
            return (z=z, converged=r <= tol * max(1.0, norm(z, Inf)), residual=r,
                    iterations=k)
        end
        all(isfinite, step) ||
            return (z=z, converged=r <= tol * max(1.0, norm(z, Inf)), residual=r,
                    iterations=k)
        if r <= tol * max(1.0, norm(z, Inf)) &&
           norm(step, Inf) <= tol * max(1.0, norm(z, Inf))
            return (z=z, converged=true, residual=r, iterations=k - 1)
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
            return (z=z, converged=true, residual=r, iterations=k)
        end
        accepted || return (z=z, converged=r <= tol * max(1.0, norm(z, Inf)),
                residual=r, iterations=k)
    end
    return (z=z, converged=r <= tol * max(1.0, norm(z, Inf)), residual=r,
            iterations=maxiters)
end

# Fold normal-form quadratic coefficient a = (1/2) wᵀ D²f(u)[v, v] (in 1D: f_uu / 2).
function _fold_quadratic_coeff(prob::ODEProblem, u::Vector{Float64}, p, t)
    n = length(u)
    if n == 1
        fuu = ForwardDiff.derivative(s -> ForwardDiff.derivative(x -> _rhs_generic(prob,
                                                                                   [x], p,
                                                                                   t)[1], s),
                                     u[1])
        return 0.5 * Float64(fuu)
    end
    J = rhs_jacobian(prob, u, p, t)
    F = svd(J)
    v = Vector{Float64}(F.V[:, end])
    w = Vector{Float64}(F.U[:, end])
    wv = sum(w .* v)
    if abs(wv) > 1e-12
        w ./= wv
    end
    d2 = ForwardDiff.derivative(s -> ForwardDiff.derivative(τ -> sum(w .*
                                                                     _rhs_generic(prob,
                                                                                  u .+
                                                                                  τ .* v, p,
                                                                                  t)), s),
                                0.0)
    return 0.5 * Float64(d2)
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
function cusp_point(prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real};
                    p=prob.p, t=first(prob.tspan), p1_init=nothing, p2_init=nothing,
                    tol::Real=1e-10, maxiters::Integer=60)
    n = length(u0)
    p1_0 = p1_init === nothing ? _get_param(p, p1_idx) : Float64(p1_init)
    p2_0 = p2_init === nothing ? _get_param(p, p2_idx) : Float64(p2_init)
    z0 = vcat(collect(Float64, u0), p1_0, p2_0)

    if n == 1
        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, t = t
            function (z)
                u1, p1v, p2v = z[1], z[2], z[3]
                pcur = _set_param(_set_param(p, p1_idx, p1v), p2_idx, p2v)
                fval = _rhs_generic(prob, [u1], pcur, t)[1]
                fu = ForwardDiff.derivative(x -> _rhs_generic(prob, [x], pcur, t)[1], u1)
                fuu = ForwardDiff.derivative(s -> ForwardDiff.derivative(x -> _rhs_generic(prob,
                                                                                           [x],
                                                                                           pcur,
                                                                                           t)[1],
                                                                         s),
                                             u1)
                return [fval, fu, fuu]
            end
        end
        sol = _newton_system(H, z0; tol=Float64(tol), maxiters=Int(maxiters))
        return (u=[sol.z[1]], p1=sol.z[2], p2=sol.z[3], converged=sol.converged,
                residual=sol.residual, iterations=sol.iterations)
    end

    # General n-D cusp via bordered null-vector normal-form system:
    # solve [f; det(J); wᵀ D²f[v,v]] where v, w are refreshed from SVD each outer step.
    z = copy(z0)
    converged = false
    res = Inf
    iters = 0
    for outer in 1:Int(maxiters)
        iters = outer
        u_cur = z[1:n]
        pcur_val = _set_param(_set_param(p, p1_idx, z[n + 1]), p2_idx, z[n + 2])
        J0 = rhs_jacobian(prob, u_cur, pcur_val, t)
        F = svd(J0)
        v = Vector{Float64}(F.V[:, end])
        w = Vector{Float64}(F.U[:, end])
        wv = sum(w .* v)
        abs(wv) > 1e-12 && (w ./= wv)

        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, t = t, n = n, v = v,
            w = w

            function (zvec)
                uv = zvec[1:n]
                p1v, p2v = zvec[n + 1], zvec[n + 2]
                pc = _set_param(_set_param(p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                dJ = _det_ad(Jv)
                d2 = ForwardDiff.derivative(s -> ForwardDiff.derivative(τ -> sum(w .*
                                                                                 _rhs_generic(prob,
                                                                                              uv .+
                                                                                              τ .*
                                                                                              v,
                                                                                              pc,
                                                                                              t)),
                                                                        s), 0.0)
                return vcat(fv, dJ, d2)
            end
        end
        sol = _newton_system(H, z; tol=Float64(tol), maxiters=10)
        z = sol.z
        res = sol.residual
        if sol.converged
            converged = true
            break
        end
    end
    return (u=z[1:n], p1=z[n + 1], p2=z[n + 2], converged=converged,
            residual=res, iterations=iters)
end

function cusp_point(rhs::Function, u0::AbstractVector{<:Real},
                    tspan::Tuple{Real,Real}, p, p1_idx, p2_idx; kwargs...)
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
function fold_curve_2d(prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real},
                       p2_range::AbstractVector{<:Real}; p=prob.p,
                       t=first(prob.tspan), p1_init=nothing, tol::Real=1e-10,
                       maxiters::Integer=50)
    isempty(p2_range) && throw(ArgumentError("p2_range must be non-empty"))
    n = length(u0)
    p2s = collect(Float64, p2_range)
    m = length(p2s)

    p1s = fill(NaN, m)
    us = Vector{Vector{Float64}}(undef, m)
    conv = falses(m)
    quad = fill(NaN, m)

    p1_guess = p1_init === nothing ? _get_param(p, p1_idx) : Float64(p1_init)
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

        G = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, p2v = p2v, t = t,
            n = n

            function (z)
                uv = z[1:n]
                p1v = z[n + 1]
                pc = _set_param(_set_param(p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                return vcat(fv, _det_ad(Jv))
            end
        end

        sol = _newton_system(G, z_start; tol=Float64(tol), maxiters=Int(maxiters))
        if !sol.converged && n_conv_run >= 2
            # Retry without secant extrapolation if the predictor overshot.
            sol = _newton_system(G, z_prev; tol=Float64(tol), maxiters=Int(maxiters))
        end

        us[k] = sol.z[1:n]
        if sol.converged
            conv[k] = true
            p1s[k] = sol.z[n + 1]
            pc = _set_param(_set_param(p, p1_idx, p1s[k]), p2_idx, p2v)
            quad[k] = _fold_quadratic_coeff(prob, us[k], pc, t)
            z_prev2, p2_prev2 = z_prev, p2_prev
            z_prev, p2_prev = sol.z, p2v
            n_conv_run += 1
        else
            n_conv_run = 0
        end
    end

    # Detect and refine cusp bifurcations where quad_coeff changes sign across consecutive
    # converged fold points.
    CuspT = NamedTuple{(:u, :p1, :p2, :converged, :residual, :iterations),
                       Tuple{Vector{Float64},Float64,Float64,Bool,Float64,Int}}
    cusps = CuspT[]
    conv_idx = findall(i -> conv[i] && isfinite(quad[i]), 1:m)
    for j in 1:(length(conv_idx) - 1)
        k1, k2 = conv_idx[j], conv_idx[j + 1]
        if quad[k1] == 0.0 || quad[k1] * quad[k2] < 0.0
            u_g = 0.5 .* (us[k1] .+ us[k2])
            p1_g = 0.5 * (p1s[k1] + p1s[k2])
            p2_g = 0.5 * (p2s[k1] + p2s[k2])
            cp = cusp_point(prob, p1_idx, p2_idx, u_g; p=p, t=t,
                            p1_init=p1_g, p2_init=p2_g, tol=tol)
            cp.converged && push!(cusps, cp)
        end
    end

    return (p1=p1s, p2=p2s, u=us, converged=conv, quad_coeff=quad, cusps=cusps)
end

function fold_curve_2d(rhs::Function, u0::AbstractVector{<:Real},
                       tspan::Tuple{Real,Real}, p, p1_idx, p2_idx,
                       p2_range::AbstractVector{<:Real}; kwargs...)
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
function hopf_curve_2d(prob::ODEProblem, p1_idx, p2_idx, u0::AbstractVector{<:Real},
                       p2_range::AbstractVector{<:Real}; p=prob.p,
                       t=first(prob.tspan), p1_init=nothing, tol::Real=1e-10,
                       maxiters::Integer=50)
    length(u0) == 2 ||
        throw(ArgumentError("hopf_curve_2d requires a 2D ODE system, got $(length(u0))D"))
    isempty(p2_range) && throw(ArgumentError("p2_range must be non-empty"))
    p2s = collect(Float64, p2_range)
    m = length(p2s)

    p1s = fill(NaN, m)
    us = Vector{Vector{Float64}}(undef, m)
    conv = falses(m)
    is_hopf = falses(m)
    freq = fill(NaN, m)
    detJ = fill(NaN, m)

    p1_guess = p1_init === nothing ? _get_param(p, p1_idx) : Float64(p1_init)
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

        H = let prob = prob, p = p, p1_idx = p1_idx, p2_idx = p2_idx, p2v = p2v, t = t
            function (z)
                uv = z[1:2]
                p1v = z[3]
                pc = _set_param(_set_param(p, p1_idx, p1v), p2_idx, p2v)
                fv = _rhs_generic(prob, uv, pc, t)
                Jv = _jac_ad(prob, uv, pc, t)
                return [fv[1], fv[2], Jv[1, 1] + Jv[2, 2]]
            end
        end

        sol = _newton_system(H, z_start; tol=Float64(tol), maxiters=Int(maxiters))
        if !sol.converged && n_conv_run >= 2
            sol = _newton_system(H, z_prev; tol=Float64(tol), maxiters=Int(maxiters))
        end

        us[k] = sol.z[1:2]
        if sol.converged
            conv[k] = true
            p1s[k] = sol.z[3]
            pc = _set_param(_set_param(p, p1_idx, p1s[k]), p2_idx, p2v)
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

    return (p1=p1s, p2=p2s, u=us, converged=conv, is_hopf=is_hopf,
            frequency=freq, det_J=detJ)
end
