# Period maps of forced (seasonal) systems: their Jacobian, periodic orbits and Floquet multipliers.

# the state after integrating from u over (t0, t0 + T)
function flow(prob, u, T, t0, p, alg, solve_kwargs)
    pr = remake(prob; u0 = u, p = p, tspan = (t0, t0 + T))
    sol = SciMLBase.solve(pr, alg; save_everystep = false, save_start = false, solve_kwargs...)
    SciMLBase.successful_retcode(sol) ||
        throw(ErrorException("the integration over one period failed with retcode $(sol.retcode)"))
    return collect(sol.u[end])
end

"""
    period_map_jacobian(prob::ODEProblem, u0, T; alg, t0 = first(prob.tspan), p = prob.p,
                        method = :forwarddiff, h = 1e-6, nonnegative = false,
                        solve_kwargs...) -> DiscreteJacobian

The Jacobian of the period map `Φ_T: u ↦ u(t0 + T)` of `prob` started from `u0` at `t0`, as a
`DiscreteJacobian` (the monodromy matrix of the variational equation). At a point of a
`T`-periodic orbit its eigenvalues are the Floquet multipliers; the orbit is stable when all have
modulus below one, and ResilienceCore's `resilience` of the result is the return rate per
period, `−log ρ(Φ)`.

- `alg` is the ODE algorithm (required), e.g. `Tsit5()`; `solve_kwargs` (such as `abstol`,
  `reltol`) go to `solve`.
- `method = :forwarddiff` differentiates through the solver (forward-mode sensitivities of the
  integration). This is accurate to solver tolerance and works with the OrdinaryDiffEq solvers
  when `f` accepts dual numbers. `method = :finite_differences` uses central differences with step
  `h · max(|u_j|, 1)`; set `nonnegative = true` (or `method = :forward_differences`) when
  evaluating at extinction boundaries `u_j = 0` of clamped non-negative flows so one-sided
  `O(h²)` differences avoid the `0.5×` clamping bias.

This is [`map_jacobian`](@ref) applied to the period map. `u0` is stored as the operator's
state. It need not be periodic, but the multipliers mean Floquet multipliers only at a periodic
point; see [`periodic_orbit`](@ref) and [`autonomous_limit_cycle`](@ref).
"""
function period_map_jacobian(
        prob::ODEProblem, u0::AbstractVector, T::Real; alg, t0 = first(prob.tspan),
        p = prob.p, method::Symbol = :forwarddiff, h::Real = 1.0e-6,
        nonnegative::Bool = false, solve_kwargs...
    )
    return map_jacobian(
        x -> flow(prob, x, T, t0, p, alg, solve_kwargs), u0;
        method = method, h = h, nonnegative = nonnegative
    )
end

"""
    periodic_orbit(prob::ODEProblem, u0, T; alg, t0 = first(prob.tspan), p = prob.p,
                   method = :forwarddiff, h = 1e-6, tol = 1e-9, maxiters = 50,
                   nonnegative = false, solve_kwargs...)
        -> (u, multipliers, jacobian, converged, iterations)

A point `u` of a `T`-periodic orbit of `prob` (a fixed point of the period map, `Φ_T(u) = u`),
found by Newton shooting from `u0`: each step solves `(Φ'(u) − I) δ = −(Φ_T(u) − u)`, with `Φ'`
from [`period_map_jacobian`](@ref); this is [`fixed_point`](@ref) applied to the period map.
For a model with seasonal forcing of period `T` this is the seasonal attractor or saddle near
`u0`.

Returns the point, its Floquet multipliers (eigenvalues of `Φ'(u)`), the period-map Jacobian as a
`DiscreteJacobian`, and whether `‖Φ_T(u) − u‖∞ ≤ tol · max(1, ‖u‖∞)` was reached.
"""
function periodic_orbit(
        prob::ODEProblem, u0::AbstractVector, T::Real; alg, t0 = first(prob.tspan), p = prob.p,
        method::Symbol = :forwarddiff, h::Real = 1.0e-6, tol::Real = 1.0e-9, maxiters::Integer = 50,
        nonnegative::Bool = false, solve_kwargs...
    )
    return fixed_point(
        x -> flow(prob, x, T, t0, p, alg, solve_kwargs), u0; method = method, h = h, tol = tol,
        maxiters = maxiters, nonnegative = nonnegative
    )
end

"""
    autonomous_limit_cycle(prob::ODEProblem, u0, T0; alg, section_idx = nothing,
                           section_val = nothing, p = prob.p, t0 = first(prob.tspan),
                           method = :forwarddiff, h = 1e-6, tol = 1e-8, maxiters = 40,
                           nonnegative = false, solve_kwargs...)
        -> (u, period, multipliers, trivial_multiplier, nontrivial_multipliers,
            is_orbitally_stable, jacobian, converged, residual, iterations)

Locate an **autonomous limit cycle** `(u, T)` of `prob` (where the period `T > 0` is unknown)
by solving the `(n + 1)`-dimensional shooting system jointly for `(u, T)`:

```math
\\Phi_T(u) - u = 0, \\qquad \\psi(u) = 0,
```

where the Poincaré phase condition ``\\psi(u)`` is either a coordinate section
``u_k - c = 0`` (when `section_idx = k`, with `section_val` defaulting to `u0[k]`) or the
orthogonal phase condition ``f(u_0)^\\top (u - u_0) = 0`` (when `section_idx === nothing`).

At the converged periodic orbit, evaluates the monodromy matrix via
[`period_map_jacobian`](@ref), separates the trivial unit Floquet multiplier
(`trivial_multiplier`, closest to `1 + 0im`) from the `n - 1` `nontrivial_multipliers`, and
reports orbital asymptotic stability (`is_orbitally_stable`, all nontrivial multipliers strictly
inside the unit circle).
"""
function autonomous_limit_cycle(
        prob::ODEProblem, u0::AbstractVector{<:Real}, T0::Real;
        alg, section_idx::Union{Nothing, Integer} = nothing,
        section_val::Union{Nothing, Real} = nothing,
        p = prob.p, t0 = first(prob.tspan),
        method::Symbol = :forwarddiff, h::Real = 1.0e-6,
        tol::Real = 1.0e-8, maxiters::Integer = 40,
        nonnegative::Bool = false, solve_kwargs...
    )
    u_ref = collect(Float64, u0)
    n = length(u_ref)
    n >= 2 || throw(ArgumentError("autonomous_limit_cycle requires n >= 2, got $n"))
    T0 > 0 || throw(ArgumentError("initial period T0 must be positive, got $T0"))
    f0 = rhs(prob, u_ref, p, t0)
    if section_idx !== nothing
        1 <= section_idx <= n ||
            throw(ArgumentError("section_idx must lie in 1:$n, got $section_idx"))
    else
        norm(f0) > 1.0e-12 ||
            throw(ArgumentError("u0 appears to be an equilibrium (‖f(u0)‖ ≈ 0); supply a point on the orbit"))
    end
    c_sec = section_idx === nothing ? 0.0 :
        (section_val === nothing ? u_ref[section_idx] : Float64(section_val))

    function shoot_residual(z::AbstractVector)
        uv = z[1:n]
        Tv = z[n + 1]
        # Rescale time τ ∈ [0, 1] by Tv so ForwardDiff differentiates through period Tv cleanly
        pr_rescaled = if isinplace(prob)
            ODEProblem(
                (du, x, pp, τ) -> (prob.f(du, x, pp, t0 + τ * Tv); du .*= Tv; du),
                uv, (0.0, 1.0), p
            )
        else
            ODEProblem(
                (x, pp, τ) -> Tv .* prob.f(x, pp, t0 + τ * Tv),
                uv, (0.0, 1.0), p
            )
        end
        sol = SciMLBase.solve(pr_rescaled, alg; save_everystep = false, save_start = false, solve_kwargs...)
        SciMLBase.successful_retcode(sol) ||
            throw(ErrorException("autonomous_limit_cycle integration failed with retcode $(sol.retcode)"))
        u_end = collect(sol.u[end])
        phase = section_idx === nothing ? dot(f0, uv .- u_ref) : (uv[section_idx] - c_sec)
        return vcat(u_end .- uv, phase)
    end

    function shoot_jac(z::Vector{Float64})
        if method === :forwarddiff
            return Matrix{Float64}(ForwardDiff.jacobian(shoot_residual, z))
        end
        m = n + 1
        J = zeros(Float64, m, m)
        g0 = collect(Float64, shoot_residual(z))
        for j in 1:m
            d = Float64(h) * max(abs(z[j]), 1.0)
            if method === :forward_differences || (nonnegative && j <= n && z[j] - d < 0.0)
                z1 = copy(z); z1[j] += d
                z2 = copy(z); z2[j] += 2.0 * d
                J[:, j] = (-3.0 .* g0 .+ 4.0 .* collect(Float64, shoot_residual(z1)) .- collect(Float64, shoot_residual(z2))) ./ (2.0 * d)
            else
                zp = copy(z); zp[j] += d
                zm = copy(z); zm[j] -= d
                J[:, j] = (collect(Float64, shoot_residual(zp)) .- collect(Float64, shoot_residual(zm))) ./ (2.0 * d)
            end
        end
        return J
    end

    z = vcat(u_ref, Float64(T0))
    g = collect(Float64, shoot_residual(z))
    res = norm(g, Inf)
    converged = false
    iters = 0
    for k in 1:Int(maxiters)
        if res <= tol * max(1.0, norm(z, Inf))
            converged = true
            break
        end
        iters = k
        J = shoot_jac(z)
        δ = try
            J \ g
        catch
            break
        end
        all(isfinite, δ) || break
        λ = 1.0
        accepted = false
        for _ in 1:20
            cand = z .- λ .* δ
            cand[n + 1] > 1.0e-8 || (λ *= 0.5; continue)
            gc = try
                collect(Float64, shoot_residual(cand))
            catch
                λ *= 0.5
                continue
            end
            rc = norm(gc, Inf)
            if all(isfinite, gc) && (rc < res || rc <= tol * max(1.0, norm(cand, Inf)))
                z, g, res, accepted = cand, gc, rc, true
                break
            end
            λ *= 0.5
        end
        accepted || break
        if res <= tol * max(1.0, norm(z, Inf))
            converged = true
            break
        end
    end

    u_star = z[1:n]
    T_star = z[n + 1]
    jac = period_map_jacobian(
        prob, u_star, T_star; alg = alg, t0 = t0, p = p,
        method = method, h = h, nonnegative = nonnegative, solve_kwargs...
    )
    mults = eigvals(jac.J)
    triv_idx = argmin(abs.(mults .- 1.0))
    triv = mults[triv_idx]
    nontriv = [mults[i] for i in eachindex(mults) if i != triv_idx]
    orb_stable = converged && all(m -> abs(m) < 1.0 - 1.0e-6, nontriv)

    return (
        u = u_star,
        period = T_star,
        multipliers = mults,
        trivial_multiplier = triv,
        nontrivial_multipliers = nontriv,
        is_orbitally_stable = orb_stable,
        jacobian = jac,
        converged = converged,
        residual = res,
        iterations = iters,
    )
end
