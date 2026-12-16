# Modern coexistence diagnostics (invasion growth rates & Ellner et al. 2019 Chesson
# fluctuation partitioning) and Adaptive Dynamics (invasion fitness, selection gradients,
# pairwise invasibility plots, Geritz et al. 1998 singular-strategy classification, and
# Ferrière–Legendre evolutionary suicide / murder detection).

# ─── Coexistence: invasion growth rates & Chesson fluctuation partition ───────

"""
    invasion_growth_rates(prob::ODEProblem, resident_eq::AbstractVector;
                          species_idx = 1:length(resident_eq), alg = nothing,
                          T = 50.0, eps_inv = 1e-6, p = prob.p,
                          t0 = first(prob.tspan), solve_kwargs...)
        -> (species, rates, method, all_positive)

Compute the low-density **invasion growth rate** ``r_i`` for each species index `i` in
`species_idx` against a resident community state `resident_eq`:

- When `alg === nothing` (equilibrium mode), evaluates the exact per-capita invasion rate
  ``\\partial f_i / \\partial u_i`` at the boundary state with `u[i] = 0` via
  `ForwardDiff` (falling back to `(f_i(u_ε) / ε)` if needed).
- When an ODE algorithm `alg` is supplied (time-averaged / seasonal / limit-cycle mode),
  integrates from `resident_eq` with `u[i] = eps_inv` over `[t0, t0 + T]` and computes the
  Lyapunov exponent ``\\frac{1}{T} \\log(u_i(t_0 + T) / \\varepsilon)`` (or finite-difference
  renormalised tangent growth when `u_i` stays small).

Returns `(species, rates, method, all_positive)` where `all_positive = all(>(0), rates)`.
"""
function invasion_growth_rates(
        prob::ODEProblem, resident_eq::AbstractVector{<:Real};
        species_idx = 1:length(resident_eq), alg = nothing,
        T::Real = 50.0, eps_inv::Real = 1.0e-6, p = prob.p,
        t0 = first(prob.tspan), solve_kwargs...
    )
    u_res = collect(Float64, resident_eq)
    n = length(u_res)
    idxs = collect(Int, species_idx)
    !isempty(idxs) || throw(ArgumentError("species_idx must be non-empty"))
    all(i -> 1 <= i <= n, idxs) || throw(ArgumentError("species_idx out of bounds for length $n"))
    eps_f = Float64(eps_inv)
    eps_f > 0.0 || throw(ArgumentError("eps_inv must be positive, got $eps_inv"))

    rates = Vector{Float64}(undef, length(idxs))
    if alg === nothing
        for (k, i) in enumerate(idxs)
            u_bnd = copy(u_res)
            u_bnd[i] = 0.0
            # Exact ∂f_i/∂u_i at u_i = 0 equals per-capita invasion rate when f_i(0) = 0
            r_val = try
                Float64(
                    ForwardDiff.derivative(
                        x -> begin
                            v = convert(Vector{typeof(x)}, u_bnd)
                            v[i] = x
                            _rhs_generic(prob, v, p, t0)[i]
                        end,
                        0.0
                    )
                )
            catch
                u_eps = copy(u_bnd)
                u_eps[i] = eps_f
                Float64(rhs(prob, u_eps, p, t0)[i]) / eps_f
            end
            rates[k] = r_val
        end
        return (
            species = idxs,
            rates = rates,
            method = :instantaneous,
            all_positive = all(>(0.0), rates),
        )
    else
        Tf = Float64(T)
        Tf > 0.0 || throw(ArgumentError("T must be positive, got $T"))
        t0f = Float64(t0)
        for (k, i) in enumerate(idxs)
            u_init = copy(u_res)
            u_init[i] = eps_f
            pr = remake(prob; u0 = u_init, p = p, tspan = (t0f, t0f + Tf))
            sol = SciMLBase.solve(pr, alg; save_everystep = false, save_start = false, solve_kwargs...)
            SciMLBase.successful_retcode(sol) ||
                throw(ErrorException("invasion integration failed for species $i with retcode $(sol.retcode)"))
            u_end = Float64(sol.u[end][i])
            rates[k] = u_end > 0.0 ? log(u_end / eps_f) / Tf : -Inf
        end
        return (
            species = idxs,
            rates = rates,
            method = :trajectory,
            all_positive = all(>(0.0), rates),
        )
    end
end

"""
    chesson_fluctuation_partition(g_pc::Function, E::AbstractVector, C::AbstractVector;
                                  E_bar = mean(E), C_bar = mean(C))
        -> (r_bar, eps_0, eps_E, eps_C, eps_EC, residual)
    chesson_fluctuation_partition(g_inv::Function, g_res::Function,
                                  E_inv::AbstractVector, C_inv::AbstractVector,
                                  E_res::AbstractVector, C_res::AbstractVector; q = 1.0)
        -> (invader, resident, delta_0, delta_E, delta_C, delta_EC, r_bar_net)

Exact simulation-based Chesson modern coexistence decomposition (Ellner et al. 2019,
*Ecology Letters* 22:3–18) of a species' time-averaged per-capita growth rate
``\\bar{r} = \\overline{g(E_t, C_t)}`` into four additive components:

- `eps_0 = g(Ē, C̄)`: mean-field growth rate at average environment and competition;
- `eps_E = mean(g(E_t, C̄)) - eps_0`: main effect of environmental variation;
- `eps_C = mean(g(Ē, C_t)) - eps_0`: relative nonlinearity in competition;
- `eps_EC = r_bar - eps_0 - eps_E - eps_C`: non-additive ``E \\times C`` covariance /
  **temporal storage effect** (identically zero whenever `g(E, C)` is additive in `E` and `C`).

The 6-argument invader–resident form computes the scaling-factor-adjusted differences
``\\Delta_k = \\varepsilon_k^{\\mathrm{inv}} - q\\,\\varepsilon_k^{\\mathrm{res}}`` for
`k ∈ {0, E, C, EC}`.
"""
function chesson_fluctuation_partition(
        g_pc::Function, E::AbstractVector{<:Real}, C::AbstractVector{<:Real};
        E_bar::Real = mean(E), C_bar::Real = mean(C)
    )
    n = length(E)
    n >= 1 || throw(ArgumentError("E and C must be non-empty"))
    length(C) == n || throw(DimensionMismatch("E ($n) and C ($(length(C))) must have equal length"))
    Ef = Float64.(E)
    Cf = Float64.(C)
    Eb = Float64(E_bar)
    Cb = Float64(C_bar)

    r_bar = mean(Float64(g_pc(Ef[k], Cf[k])) for k in 1:n)
    eps_0 = Float64(g_pc(Eb, Cb))
    eps_E = mean(Float64(g_pc(Ef[k], Cb)) for k in 1:n) - eps_0
    eps_C = mean(Float64(g_pc(Eb, Cf[k])) for k in 1:n) - eps_0
    eps_EC = r_bar - eps_0 - eps_E - eps_C
    resid = r_bar - (eps_0 + eps_E + eps_C + eps_EC)
    return (
        r_bar = r_bar,
        eps_0 = eps_0,
        eps_E = eps_E,
        eps_C = eps_C,
        eps_EC = eps_EC,
        residual = resid,
    )
end

function chesson_fluctuation_partition(
        g_inv::Function, g_res::Function,
        E_inv::AbstractVector{<:Real}, C_inv::AbstractVector{<:Real},
        E_res::AbstractVector{<:Real}, C_res::AbstractVector{<:Real};
        q::Real = 1.0
    )
    inv_p = chesson_fluctuation_partition(g_inv, E_inv, C_inv)
    res_p = chesson_fluctuation_partition(g_res, E_res, C_res)
    qf = Float64(q)
    d0 = inv_p.eps_0 - qf * res_p.eps_0
    dE = inv_p.eps_E - qf * res_p.eps_E
    dC = inv_p.eps_C - qf * res_p.eps_C
    dEC = inv_p.eps_EC - qf * res_p.eps_EC
    return (
        invader = inv_p,
        resident = res_p,
        delta_0 = d0,
        delta_E = dE,
        delta_C = dC,
        delta_EC = dEC,
        r_bar_net = inv_p.r_bar - qf * res_p.r_bar,
    )
end

# ─── Adaptive Dynamics suite (Geritz et al. 1998; Ferrière & Legendre 2013) ──

"""
    invasion_fitness(s_fn::Function, z_mut::Real, z_res::Real) -> Float64
    invasion_fitness(per_capita_fn::Function, resident_env_fn::Function,
                     z_mut::Real, z_res::Real) -> Float64

Evaluate the Adaptive Dynamics invasion fitness ``s(z_{\\mathrm{mut}}, z_{\\mathrm{res}})``
of a rare mutant with trait `z_mut` invading a monomorphic resident population with trait
`z_res`. In the 4-argument form, `resident_env_fn(z_res)` computes the resident equilibrium
environment `env`, and returns `per_capita_fn(z_mut, env)`.
"""
invasion_fitness(s_fn::Function, z_mut::Real, z_res::Real) = Float64(s_fn(z_mut, z_res))

function invasion_fitness(
        per_capita_fn::Function, resident_env_fn::Function, z_mut::Real, z_res::Real
    )
    env = resident_env_fn(z_res)
    return Float64(per_capita_fn(z_mut, env))
end

"""
    selection_gradient(s_fn::Function, z_res::Real; h = 1e-6) -> Float64

Compute the Adaptive Dynamics **selection gradient**
``D(z) = \\left.\\frac{\\partial s(z', z)}{\\partial z'}\\right|_{z' = z}``
using `ForwardDiff.derivative` when `s_fn` accepts dual numbers, falling back to central
finite differences with step `h * max(|z_res|, 1)`.
"""
function selection_gradient(s_fn::Function, z_res::Real; h::Real = 1.0e-6)
    z = Float64(z_res)
    return try
        Float64(ForwardDiff.derivative(zm -> s_fn(zm, z), z))
    catch
        d = Float64(h) * max(abs(z), 1.0)
        (Float64(s_fn(z + d, z)) - Float64(s_fn(z - d, z))) / (2.0 * d)
    end
end

"""
    pairwise_invasibility_matrix(s_fn::Function, z_grid::AbstractVector)
        -> (z_grid, S, sign_matrix)

Evaluate the **Pairwise Invasibility Plot (PIP)** matrix ``S_{ij} = s(z_i, z_j)`` (rows:
mutant trait `z_i`; columns: resident trait `z_j`) across `z_grid`, along with its
`Int8` sign matrix (`+1`, `0`, `-1`).
"""
function pairwise_invasibility_matrix(s_fn::Function, z_grid::AbstractVector{<:Real})
    zs = collect(Float64, z_grid)
    m = length(zs)
    m >= 2 || throw(ArgumentError("z_grid must have at least 2 points"))
    S = Matrix{Float64}(undef, m, m)
    sgn = Matrix{Int8}(undef, m, m)
    for j in 1:m, i in 1:m
        val = Float64(s_fn(zs[i], zs[j]))
        S[i, j] = val
        sgn[i, j] = abs(val) <= 1.0e-12 ? Int8(0) : (val > 0.0 ? Int8(1) : Int8(-1))
    end
    return (z_grid = zs, S = S, sign_matrix = sgn)
end

function _bisect_scalar(f::Function, a::Float64, b::Float64, fa::Float64, tol::Float64)
    lo, hi, flo = a, b, fa
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        fm = Float64(f(mid))
        if abs(fm) <= tol || abs(hi - lo) <= tol * max(1.0, abs(mid))
            return mid
        end
        if (flo <= 0.0 && fm <= 0.0) || (flo >= 0.0 && fm >= 0.0)
            lo, flo = mid, fm
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

"""
    classify_singular_strategies(s_fn::Function, z_grid::AbstractVector;
                                 h = 1e-5, tol = 1e-8)
        -> Vector{NamedTuple}

Locate all **evolutionarily singular strategies** ``z^*`` on `z_grid` where
`selection_gradient(s_fn, z^*) == 0`, and classify each according to Geritz et al. (1998):

- `c11 = ∂²s/∂z'²`: ESS condition (`ess = c11 < 0`);
- `c22 = ∂²s/∂z²` and `c12 = ∂²s/∂z'∂z`: convergence stability (`dD_dz = c11 + c12`,
  `convergence_stable = dD_dz < 0`);
- `kind::Symbol`: `:css` (continuously stable strategy: ESS & convergence-stable),
  `:branching_point` (not ESS & convergence-stable), `:garden_of_eden` (ESS & repelling),
  or `:repellor` (not ESS & repelling).
"""
function classify_singular_strategies(
        s_fn::Function, z_grid::AbstractVector{<:Real};
        h::Real = 1.0e-5, tol::Real = 1.0e-8
    )
    zs = collect(Float64, z_grid)
    m = length(zs)
    m >= 3 || throw(ArgumentError("z_grid must have at least 3 points"))
    hf = Float64(h)
    tolf = Float64(tol)

    D_fn(z) = selection_gradient(s_fn, z; h = hf)
    Ds = [D_fn(z) for z in zs]

    roots = Float64[]
    dedup = 1.0e-5 * max(1.0, abs(zs[end] - zs[1]))
    for i in 1:(m - 1)
        d0, d1 = Ds[i], Ds[i + 1]
        if isfinite(d0) && abs(d0) <= tolf
            r = zs[i]
            (isempty(roots) || abs(r - roots[end]) > dedup) && push!(roots, r)
        elseif isfinite(d0) && isfinite(d1) && d0 * d1 < 0.0
            r = _bisect_scalar(D_fn, zs[i], zs[i + 1], d0, tolf)
            (isempty(roots) || abs(r - roots[end]) > dedup) && push!(roots, r)
        end
    end

    ResT = NamedTuple{
        (:z_star, :gradient, :c11, :c22, :c12, :dD_dz, :ess, :convergence_stable, :kind),
        Tuple{Float64, Float64, Float64, Float64, Float64, Float64, Bool, Bool, Symbol},
    }
    out = ResT[]
    for z in roots
        d = hf * max(abs(z), 1.0)
        s00 = Float64(s_fn(z, z))
        c11 = (Float64(s_fn(z + d, z)) - 2.0 * s00 + Float64(s_fn(z - d, z))) / (d * d)
        c22 = (Float64(s_fn(z, z + d)) - 2.0 * s00 + Float64(s_fn(z, z - d))) / (d * d)
        c12 = (
            Float64(s_fn(z + d, z + d)) - Float64(s_fn(z + d, z - d)) -
                Float64(s_fn(z - d, z + d)) + Float64(s_fn(z - d, z - d))
        ) / (4.0 * d * d)
        dD = (D_fn(z + d) - D_fn(z - d)) / (2.0 * d)
        is_ess = c11 < 0.0
        is_cs = dD < 0.0
        kind = if is_ess && is_cs
            :css
        elseif !is_ess && is_cs
            :branching_point
        elseif is_ess && !is_cs
            :garden_of_eden
        else
            :repellor
        end
        push!(
            out,
            (
                z_star = z, gradient = D_fn(z), c11 = c11, c22 = c22, c12 = c12,
                dD_dz = dD, ess = is_ess, convergence_stable = is_cs, kind = kind,
            )
        )
    end
    return out
end

"""
    detect_evolutionary_suicide(s_fn::Function, resident_abundance_fn::Function,
                                z_grid::AbstractVector;
                                other_abundance_fn = nothing,
                                extinction_tol = 1e-4, h = 1e-5)
        -> (has_suicide, suicide_boundaries, has_murder, murder_boundaries,
            z_grid, selection_gradients, resident_abundances, other_abundances)

Detect **Ferrière–Legendre evolutionary suicide** (where adaptive selection `D(z)` drives a
resident species across its own viability boundary `N_res(z) <= extinction_tol`) and, when
`other_abundance_fn` is provided, **evolutionary murder** (where selection on the focal
species drives a co-occurring native species across its extinction boundary
`N_other(z) <= extinction_tol`).

A boundary transition between adjacent grid points `(z[i], z[i+1])` is flagged as:
- **suicide** if the resident is viable on one side, extinct on the other, and `D(z)` on the
  viable side points strictly *toward* the extinct side;
- **murder** if the resident remains viable on both sides, the co-occurring species crosses
  from viable to extinct, and `D(z)` on the viable side points strictly toward the native's
  extinction side.
"""
function detect_evolutionary_suicide(
        s_fn::Function, resident_abundance_fn::Function, z_grid::AbstractVector{<:Real};
        other_abundance_fn::Union{Nothing, Function} = nothing,
        extinction_tol::Real = 1.0e-4, h::Real = 1.0e-5
    )
    zs = collect(Float64, z_grid)
    m = length(zs)
    m >= 3 || throw(ArgumentError("z_grid must have at least 3 points"))
    etol = Float64(extinction_tol)

    n_res = [Float64(resident_abundance_fn(z)) for z in zs]
    n_oth = other_abundance_fn === nothing ? fill(NaN, m) :
        [Float64(other_abundance_fn(z)) for z in zs]
    grads = [
        n_res[i] > etol ? selection_gradient(s_fn, zs[i]; h = h) : NaN
            for i in 1:m
    ]

    BndT = NamedTuple{
        (:z_viable, :z_extinct, :gradient_at_viable, :direction),
        Tuple{Float64, Float64, Float64, Int},
    }
    suicide_bnds = BndT[]
    murder_bnds = BndT[]

    for i in 1:(m - 1)
        v_left = n_res[i] > etol
        v_right = n_res[i + 1] > etol
        if v_left && !v_right && isfinite(grads[i]) && grads[i] > 0.0
            push!(suicide_bnds, (z_viable = zs[i], z_extinct = zs[i + 1], gradient_at_viable = grads[i], direction = 1))
        elseif !v_left && v_right && isfinite(grads[i + 1]) && grads[i + 1] < 0.0
            push!(suicide_bnds, (z_viable = zs[i + 1], z_extinct = zs[i], gradient_at_viable = grads[i + 1], direction = -1))
        end

        if other_abundance_fn !== nothing && v_left && v_right
            o_left = n_oth[i] > etol
            o_right = n_oth[i + 1] > etol
            if o_left && !o_right && isfinite(grads[i]) && grads[i] > 0.0
                push!(murder_bnds, (z_viable = zs[i], z_extinct = zs[i + 1], gradient_at_viable = grads[i], direction = 1))
            elseif !o_left && o_right && isfinite(grads[i + 1]) && grads[i + 1] < 0.0
                push!(murder_bnds, (z_viable = zs[i + 1], z_extinct = zs[i], gradient_at_viable = grads[i + 1], direction = -1))
            end
        end
    end

    return (
        has_suicide = !isempty(suicide_bnds),
        suicide_boundaries = suicide_bnds,
        has_murder = !isempty(murder_bnds),
        murder_boundaries = murder_bnds,
        z_grid = zs,
        selection_gradients = grads,
        resident_abundances = n_res,
        other_abundances = n_oth,
    )
end
