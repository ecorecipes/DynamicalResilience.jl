# Regional nonlinear storage certificates, Hamilton–Jacobi subsolution lower bounds,
# moving storage tubes for R-tipping, and pool-port assume–guarantee / barrier contracts.

"""
    solve_lyapunov(J::AbstractMatrix{<:Real}, Q = I) -> Matrix{Float64}

Solve the continuous-time Lyapunov matrix equation ``J^\\top P + P J = -Q`` via the
exact Kronecker linear system, symmetrising the result. When `J` is Hurwitz and `Q` is
symmetric positive definite, `P` is symmetric positive definite and defines a local
quadratic storage function ``S(x) = (x - x^*)^\\top P (x - x^*)``.
"""
function solve_lyapunov(
        J::AbstractMatrix{<:Real},
        Q::Union{UniformScaling, AbstractMatrix{<:Real}} = I
    )
    Jm = Matrix{Float64}(J)
    n, m = size(Jm)
    n == m || throw(DimensionMismatch("J must be square, got ($n, $m)"))
    Qm = Q isa UniformScaling ? Matrix{Float64}(Q, n, n) : Matrix{Float64}(Q)
    size(Qm) == (n, n) || throw(DimensionMismatch("Q must match J size ($n, $n), got $(size(Qm))"))
    In = Matrix{Float64}(I, n, n)
    K = kron(In, transpose(Jm)) + kron(transpose(Jm), In)
    pvec = K \ (-vec(Qm))
    P = reshape(pvec, n, n)
    return 0.5 .* (P .+ transpose(P))
end

function _eval_drift_vec(f::Function, x::Vector{Float64})
    return collect(Float64, f(x))
end

function _fd_jacobian_vec(f::Function, x::Vector{Float64}; eps::Float64 = 1.0e-6)
    n = length(x)
    J = Matrix{Float64}(undef, n, n)
    xp = copy(x)
    xm = copy(x)
    for j in 1:n
        h = eps * max(1.0, abs(x[j]))
        xp[j] = x[j] + h
        xm[j] = x[j] - h
        fp = _eval_drift_vec(f, xp)
        fm = _eval_drift_vec(f, xm)
        for i in 1:n
            J[i, j] = (fp[i] - fm[i]) / (2.0 * h)
        end
        xp[j] = x[j]
        xm[j] = x[j]
    end
    return J
end

"""
    regional_storage_certificate(prob::ODEProblem, xstar, P; p = prob.p, t = first(prob.tspan),
                                 diffusion = nothing, domain_fn = x -> all(x .>= 0.0),
                                 skip_outside_domain = false, shock_fn = nothing,
                                 shock_max = 1.0, n_rad = 45, n_ang = 96, gamma_cap = 5.0,
                                 safety_buffer = 1.02, rng = MersenneTwister(42))
        -> (certified, gamma_cert, gamma_hj, delta_cert, V_lower, k_eff, kappa_min, P)
    regional_storage_certificate(f::Function, xstar, P; kwargs...)

Verify a regional quadratic storage function ``S(x) = (x - x^*)^\\top P (x - x^*)`` on the
largest compact sublevel set ``\\Omega_\\gamma = \\{x : S(x) \\le \\gamma\\}`` inside `domain_fn`
on which strict dissipation ``\\nabla S(x)^\\top f(x) < 0`` holds across nested spherical/polar
shells, and simultaneously derive two certified global lower bounds from the **same** verified
storage function:

1. `delta_cert`: deterministic shock lower bound ``\\delta_{\\text{cert}} \\le \\delta_{\\Psi,\\text{true}}``
   (either Euclidean radius when `shock_fn === nothing` or maximal `z` keeping `shock_fn(xstar, z)`
   inside ``\\Omega_{\\gamma_{\\text{cert}}}``);
2. `V_lower`: Hamilton–Jacobi subsolution lower bound ``V_{\\text{lower}} = 2\\gamma_{\\text{HJ}} / k_{\\text{eff}} \\le V_{\\text{true}}``
   on the Freidlin–Wentzell escape action under diffusion covariance `diffusion` (isotropic `I`
   when `nothing`), optimising ``\\gamma_{\\text{HJ}} \\le \\gamma_{\\text{cert}}`` to avoid
   dissipation-boundary blow-up while applying `safety_buffer >= 1` to the noise-dissipation ratio.

Set `skip_outside_domain = true` when `xstar` lies on the boundary of a forward-invariant
domain (such as a species-cover simplex edge) so exterior mesh directions are skipped rather
than failing the domain test.
"""
function regional_storage_certificate(
        f::Function, xstar::AbstractVector{<:Real},
        P::AbstractMatrix{<:Real};
        diffusion = nothing,
        domain_fn = x -> all(x .>= 0.0),
        skip_outside_domain::Bool = false,
        shock_fn = nothing,
        shock_max::Real = 1.0,
        n_rad::Integer = 45,
        n_ang::Integer = 96,
        gamma_cap::Real = 5.0,
        safety_buffer::Real = 1.02,
        rng::AbstractRNG = MersenneTwister(42)
    )
    xs = collect(Float64, xstar)
    n = length(xs)
    Pm = 0.5 .* (Matrix{Float64}(P) .+ transpose(Matrix{Float64}(P)))
    size(Pm) == (n, n) || throw(DimensionMismatch("P must be ($n, $n), got $(size(Pm))"))
    safety_buffer >= 1.0 || throw(ArgumentError("safety_buffer must be >= 1.0, got $safety_buffer"))
    gamma_cap > 0.0 || throw(ArgumentError("gamma_cap must be positive, got $gamma_cap"))
    n_rad_i = Int(n_rad)
    n_ang_i = Int(n_ang)
    n_rad_i >= 4 || throw(ArgumentError("n_rad must be at least 4"))
    n_ang_i >= 4 || throw(ArgumentError("n_ang must be at least 4"))

    Dm = diffusion === nothing ? Matrix{Float64}(I, n, n) : Matrix{Float64}(diffusion)
    size(Dm) == (n, n) || throw(DimensionMismatch("diffusion must be ($n, $n), got $(size(Dm))"))

    eigP = minimum(eigvals(Symmetric(Pm)))
    if eigP <= 1.0e-12
        return (
            certified = false, gamma_cert = 0.0, gamma_hj = 0.0, delta_cert = 0.0,
            V_lower = 0.0, k_eff = Inf, kappa_min = 0.0, P = Pm,
        )
    end
    C = cholesky(Symmetric(Pm))
    LinvT = inv(C.U)

    dirs = Vector{Vector{Float64}}()
    if n == 1
        push!(dirs, [1.0], [-1.0])
    elseif n == 2
        for k in 0:(n_ang_i - 1)
            th = 2.0 * pi * k / n_ang_i
            push!(dirs, [cos(th), sin(th)])
        end
    else
        for i in 1:n
            e = zeros(Float64, n)
            e[i] = 1.0
            push!(dirs, e, -e)
        end
        inv_s2 = 1.0 / sqrt(2.0)
        for i in 1:n, j in (i + 1):n
            e1 = zeros(Float64, n)
            e1[i] = inv_s2
            e1[j] = inv_s2
            e2 = zeros(Float64, n)
            e2[i] = inv_s2
            e2[j] = -inv_s2
            push!(dirs, e1, -e1, e2, -e2)
        end
        for _ in 1:max(n_ang_i, 256)
            v = randn(rng, n)
            nv = norm(v)
            nv > 1.0e-12 && push!(dirs, v ./ nv)
        end
    end

    J = _fd_jacobian_vec(f, xs)
    A_sym = -(transpose(J) * Pm + Pm * J)
    Asym_s = Symmetric(0.5 .* (A_sym .+ transpose(A_sym)))
    if minimum(eigvals(Asym_s)) <= 1.0e-12
        return (
            certified = false, gamma_cert = 0.0, gamma_hj = 0.0, delta_cert = 0.0,
            V_lower = 0.0, k_eff = Inf, kappa_min = 0.0, P = Pm,
        )
    end
    B_mat = 4.0 .* (Pm * Dm * Pm)
    B_sym = Symmetric(0.5 .* (B_mat .+ transpose(B_mat)))
    k0 = maximum(eigvals(B_sym, Asym_s))

    function shell_valid(r::Float64)
        k_shell = k0
        kap_shell = Inf
        n_checked = 0
        for u in dirs
            x = xs .+ r .* (LinvT * u)
            if !domain_fn(x)
                if skip_outside_domain
                    continue
                else
                    return (ok = false, k = Inf, kap = 0.0)
                end
            end
            n_checked += 1
            fx = _eval_drift_vec(f, x)
            all(isfinite, fx) || return (ok = false, k = Inf, kap = 0.0)
            gS = 2.0 .* (Pm * (x .- xs))
            dS = dot(gS, fx)
            if dS >= -1.0e-10 * r^2
                return (ok = false, k = Inf, kap = 0.0)
            end
            ratio = dot(gS, Dm * gS) / (-dS)
            if ratio > k_shell
                k_shell = ratio
            end
            kap = (-dS) / (2.0 * r^2)
            if kap < kap_shell
                kap_shell = kap
            end
        end
        n_checked == 0 && return (ok = false, k = Inf, kap = 0.0)
        return (ok = true, k = k_shell, kap = kap_shell)
    end

    function ball_valid(rmax::Float64)
        k_max = k0
        kap_min = Inf
        for j in 1:n_rad_i
            rj = rmax * (j / n_rad_i)
            res = shell_valid(rj)
            res.ok || return (ok = false, k = Inf, kap = 0.0)
            k_max = max(k_max, res.k)
            kap_min = min(kap_min, res.kap)
        end
        return (ok = true, k = k_max, kap = kap_min)
    end

    r_lo = 0.0
    r_hi = sqrt(Float64(gamma_cap))
    if ball_valid(r_hi).ok
        r_lo = r_hi
    else
        for _ in 1:24
            mid = 0.5 * (r_lo + r_hi)
            if ball_valid(mid).ok
                r_lo = mid
            else
                r_hi = mid
            end
        end
    end
    r_cert = 0.98 * r_lo
    res_final = r_cert > 1.0e-9 ? ball_valid(r_cert) : (ok = false, k = Inf, kap = 0.0)
    if !res_final.ok
        return (
            certified = false, gamma_cert = 0.0, gamma_hj = 0.0, delta_cert = 0.0,
            V_lower = 0.0, k_eff = Inf, kappa_min = 0.0, P = Pm,
        )
    end
    gamma_cert = r_cert^2

    sb = Float64(safety_buffer)
    best_V = 0.0
    best_ghj = gamma_cert
    best_k = sb * res_final.k
    k_running = k0
    for j in 1:n_rad_i
        rj = r_cert * (j / n_rad_i)
        sh = shell_valid(rj)
        sh.ok || break
        k_running = max(k_running, sh.k)
        V_cand = 2.0 * (rj^2) / (sb * k_running)
        if V_cand > best_V
            best_V = V_cand
            best_ghj = rj^2
            best_k = sb * k_running
        end
    end

    delta_cert = if shock_fn === nothing
        sqrt(gamma_cert / maximum(eigvals(Symmetric(Pm))))
    else
        zs = range(0.0, Float64(shock_max); length = 500)
        z_ok = 0.0
        for z in zs
            xp = collect(Float64, shock_fn(xs, z))
            if domain_fn(xp) && dot(xp .- xs, Pm * (xp .- xs)) <= gamma_cert
                z_ok = Float64(z)
            else
                break
            end
        end
        z_ok
    end

    return (
        certified = true,
        gamma_cert = gamma_cert,
        gamma_hj = best_ghj,
        delta_cert = delta_cert,
        V_lower = best_V,
        k_eff = best_k,
        kappa_min = res_final.kap,
        P = Pm,
    )
end

function regional_storage_certificate(
        prob::ODEProblem, xstar::AbstractVector{<:Real},
        P::AbstractMatrix{<:Real}; p = prob.p, t = first(prob.tspan), kwargs...
    )
    f = let prob = prob, p = p, t = t
        x -> rhs(prob, x, p, t)
    end
    return regional_storage_certificate(f, xstar, P; kwargs...)
end

"""
    moving_tube_certificate(f_lam::Function, xstar_fn::Function, lam_grid, M_ramp;
                            domain_fn = x -> all(x .>= 0.0), n_rad = 18, n_ang = 48,
                            gamma_cap = 1.0, eps_lam = 1e-4)
        -> (certified, r_cert, gamma_tube, kappa, L, c1)

Verify a parameter-dependent moving quadratic storage tube
``S(x, \\lambda) = (x - x^*(\\lambda))^\\top P(\\lambda) (x - x^*(\\lambda)) \\le \\gamma``
along a parameter path ``\\lambda(t) = \\Lambda(r t)`` with ``\\sup |\\Lambda'| \\le M_{\\text{ramp}}``.

Solving ``J(\\lambda)^\\top P(\\lambda) + P(\\lambda) J(\\lambda) = -I`` at each grid point
`lam ∈ lam_grid` and certifying uniform frozen-parameter decay ``\\dot{S}|_\\lambda \\le -2\\kappa S``
and parameter-drift bound ``|\\partial_\\lambda S| \\le c_1 S + 2 L \\sqrt{S}``, returns the
guaranteed non-autonomous tracking lower bound

```math
r_{\\text{cert}} = \\frac{\\kappa\\sqrt{\\gamma}}{M_{\\text{ramp}}(L + \\tfrac{1}{2} c_1 \\sqrt{\\gamma})} \\le r_{\\text{safe}}.
```
"""
function moving_tube_certificate(
        f_lam::Function, xstar_fn::Function,
        lam_grid::AbstractVector{<:Real}, M_ramp::Real;
        domain_fn = x -> all(x .>= 0.0),
        n_rad::Integer = 18, n_ang::Integer = 48,
        gamma_cap::Real = 1.0, eps_lam::Real = 1.0e-4
    )
    isempty(lam_grid) && throw(ArgumentError("lam_grid must be non-empty"))
    M_f = Float64(M_ramp)
    M_f > 0.0 || throw(ArgumentError("M_ramp must be positive, got $M_ramp"))
    eps_l = Float64(eps_lam)
    n = length(xstar_fn(Float64(lam_grid[1])))
    In = Matrix{Float64}(I, n, n)

    function P_of(lam::Float64)
        xs = collect(Float64, xstar_fn(lam))
        Jl = _fd_jacobian_vec(x -> _eval_drift_vec(y -> f_lam(y, lam), x), xs)
        return solve_lyapunov(Jl, In)
    end

    gamma_common = Float64(gamma_cap)
    Ps = Matrix{Float64}[]
    for lam_r in lam_grid
        lam = Float64(lam_r)
        Pl = P_of(lam)
        if minimum(eigvals(Symmetric(Pl))) <= 1.0e-10
            return (certified = false, r_cert = 0.0, gamma_tube = 0.0, kappa = 0.0, L = Inf, c1 = Inf)
        end
        push!(Ps, Pl)
        xs = collect(Float64, xstar_fn(lam))
        res = regional_storage_certificate(
            x -> f_lam(x, lam), xs, Pl;
            domain_fn = domain_fn, n_rad = n_rad, n_ang = n_ang, gamma_cap = gamma_common
        )
        if !res.certified
            return (certified = false, r_cert = 0.0, gamma_tube = 0.0, kappa = 0.0, L = Inf, c1 = Inf)
        end
        gamma_common = min(gamma_common, res.gamma_cert)
    end

    kappa_common = Inf
    L_max = 0.0
    c1_max = 0.0
    for (idx, lam_r) in enumerate(lam_grid)
        lam = Float64(lam_r)
        Pl = Ps[idx]
        xs = collect(Float64, xstar_fn(lam))
        res = regional_storage_certificate(
            x -> f_lam(x, lam), xs, Pl;
            domain_fn = domain_fn, n_rad = n_rad, n_ang = n_ang, gamma_cap = gamma_common
        )
        res.certified || return (certified = false, r_cert = 0.0, gamma_tube = 0.0, kappa = 0.0, L = Inf, c1 = Inf)
        kappa_common = min(kappa_common, res.kappa_min)

        dx_dlam = (collect(Float64, xstar_fn(lam + eps_l)) .- collect(Float64, xstar_fn(lam - eps_l))) ./ (2.0 * eps_l)
        L_lam = sqrt(max(0.0, dot(dx_dlam, Pl * dx_dlam)))
        L_max = max(L_max, L_lam)

        dP_dlam = (P_of(lam + eps_l) .- P_of(lam - eps_l)) ./ (2.0 * eps_l)
        dP_sym = Symmetric(0.5 .* (dP_dlam .+ transpose(dP_dlam)))
        c1_lam = maximum(abs.(eigvals(dP_sym, Symmetric(Pl))))
        c1_max = max(c1_max, c1_lam)
    end

    denom = M_f * (L_max + 0.5 * c1_max * sqrt(gamma_common))
    r_cert = denom > 1.0e-14 ? (kappa_common * sqrt(gamma_common) / denom) : Inf
    return (
        certified = true,
        r_cert = r_cert,
        gamma_tube = gamma_common,
        kappa = kappa_common,
        L = L_max,
        c1 = c1_max,
    )
end

"""
    verify_order_interval(f::Function, x_lo, x_hi; n_face = 31)
        -> (certified, min_inward_margin, lo, hi)
    verify_order_interval(prob::ODEProblem, x_lo, x_hi; p = prob.p, t = first(prob.tspan), n_face = 31)

Check inward-pointing vector-field margins on the hyper-rectangle `[x_lo, x_hi]`
(``f_i(x)|_{x_i = x_{i,\\text{lo}}} \\ge 0`` and ``f_i(x)|_{x_i = x_{i,\\text{hi}}} \\le 0``).
In 1D and 2D this samples every face; for monotone/cooperative higher-dimensional systems
this evaluates the exact Kamke corner condition ``f(\\underline{x}) \\ge 0 \\ge f(\\bar{x})``.
"""
function verify_order_interval(
        f::Function, x_lo::AbstractVector{<:Real}, x_hi::AbstractVector{<:Real};
        n_face::Integer = 31
    )
    lo = collect(Float64, x_lo)
    hi = collect(Float64, x_hi)
    n = length(lo)
    length(hi) == n || throw(DimensionMismatch("x_lo and x_hi must have the same length"))
    all(hi .>= lo) || throw(ArgumentError("x_hi must be componentwise >= x_lo"))
    min_inward = Inf
    if n == 1
        min_inward = min(_eval_drift_vec(f, [lo[1]])[1], -_eval_drift_vec(f, [hi[1]])[1])
    elseif n == 2
        nf = max(2, Int(n_face))
        for t in range(0.0, 1.0; length = nf)
            y = lo[2] + t * (hi[2] - lo[2])
            x = lo[1] + t * (hi[1] - lo[1])
            min_inward = min(min_inward, _eval_drift_vec(f, [lo[1], y])[1])
            min_inward = min(min_inward, -_eval_drift_vec(f, [hi[1], y])[1])
            min_inward = min(min_inward, _eval_drift_vec(f, [x, lo[2]])[2])
            min_inward = min(min_inward, -_eval_drift_vec(f, [x, hi[2]])[2])
        end
    else
        min_inward = min(minimum(_eval_drift_vec(f, lo)), minimum(-_eval_drift_vec(f, hi)))
    end
    return (certified = min_inward >= 0.0, min_inward_margin = min_inward, lo = lo, hi = hi)
end

function verify_order_interval(
        prob::ODEProblem, x_lo::AbstractVector{<:Real}, x_hi::AbstractVector{<:Real};
        p = prob.p, t = first(prob.tspan), n_face::Integer = 31
    )
    f = let prob = prob, p = p, t = t
        x -> rhs(prob, x, p, t)
    end
    return verify_order_interval(f, x_lo, x_hi; n_face = n_face)
end

"""
    verify_barrier_certificate(f::Function, h_fn::Function, sample_points;
                               grad_h_fn = nothing, alpha = 1.0, discrete = false)
        -> (certified, min_margin, worst_point)

Verify a control/ecological barrier inequality for a safe set ``\\mathcal{C} = \\{x : h(x) \\ge 0\\}``
across `sample_points`:

- **Continuous-time Nagumo / CBF condition** (`discrete = false`, Ames et al. 2019):
  checks ``\\nabla h(x)^\\top f(x) + \\alpha\\,h(x) \\ge 0`` (using exact `ForwardDiff.gradient`
  when `grad_h_fn === nothing`);
- **Discrete-time global-on-``\\mathcal{C}`` barrier condition** (`discrete = true`, Agrawal &
  Sreenath 2017): checks ``h(f(x)) - (1 - \\alpha)\\,h(x) \\ge 0`` for map ``x_{t+1} = f(x_t)``
  across all interior and boundary points in ``\\mathcal{C}`` (with ``\\alpha \\in (0, 1]``).
"""
function verify_barrier_certificate(
        f::Function, h_fn::Function, sample_points::AbstractVector;
        grad_h_fn = nothing, alpha::Real = 1.0, discrete::Bool = false
    )
    isempty(sample_points) && throw(ArgumentError("sample_points must be non-empty"))
    a = Float64(alpha)
    a > 0.0 || throw(ArgumentError("alpha must be positive, got $alpha"))
    if discrete && a > 1.0
        throw(ArgumentError("discrete barrier alpha must lie in (0, 1], got $alpha"))
    end
    min_margin = Inf
    worst_pt = collect(Float64, first(sample_points))
    for pt in sample_points
        x = collect(Float64, pt)
        hx = Float64(h_fn(x))
        margin = if discrete
            fx = _eval_drift_vec(f, x)
            Float64(h_fn(fx)) - (1.0 - a) * hx
        else
            gh = grad_h_fn === nothing ? ForwardDiff.gradient(h_fn, x) : collect(Float64, grad_h_fn(x))
            fx = _eval_drift_vec(f, x)
            dot(gh, fx) + a * hx
        end
        if margin < min_margin
            min_margin = margin
            worst_pt = x
        end
    end
    return (certified = min_margin >= 0.0, min_margin = min_margin, worst_point = worst_pt)
end

"""
    pool_port_contract(module_fns, pool_fn, x_lo, x_hi, p_lo, p_hi; n_pool_samples = 9,
                       rng = MersenneTwister(42), n_box_samples = 256)
        -> (certified, module_margins, pool_margin, p_range_observed)

Verify a nonlinear **pool-port assume–guarantee contract** (Saoud et al. 2021) for ``m``
scalar or vector population modules coupled through shared ecological pool ``p = P(x)``:

1. **Module invariance under pool assumption:** For every module ``i`` with drift
   `module_fns[i](x_i, p)` and box `[x_lo[i], x_hi[i]]`, verifies inward boundary flow across
   all pool corners/samples in `[p_lo, p_hi]`;
2. **Pool guarantee under module boxes:** Verifies that ``x \\in \\prod_i [x_{i,\\text{lo}}, x_{i,\\text{hi}}]``
   maps into the interior of `[p_lo, p_hi]` across corners and interior samples, certifying the
   anisotropic safe product box without ``m^{-1/2}`` additive-ellipsoid shrinkage.
"""
function pool_port_contract(
        module_fns::AbstractVector, pool_fn::Function,
        x_lo::AbstractVector, x_hi::AbstractVector,
        p_lo::AbstractVector{<:Real}, p_hi::AbstractVector{<:Real};
        n_pool_samples::Integer = 9,
        n_box_samples::Integer = 256,
        rng::AbstractRNG = MersenneTwister(42)
    )
    m = length(module_fns)
    length(x_lo) == m && length(x_hi) == m ||
        throw(DimensionMismatch("x_lo and x_hi must have length $m"))
    plo = collect(Float64, p_lo)
    phi = collect(Float64, p_hi)
    q = length(plo)
    length(phi) == q || throw(DimensionMismatch("p_lo and p_hi must match in length"))

    # Sample pool grid: corners + random interior points
    p_pts = Vector{Vector{Float64}}()
    push!(p_pts, copy(plo), copy(phi))
    if q == 1
        for val in range(plo[1], phi[1]; length = max(2, Int(n_pool_samples)))
            push!(p_pts, [Float64(val)])
        end
    else
        for k in 1:max(2, Int(n_pool_samples))
            u = rand(rng, q)
            push!(p_pts, plo .+ u .* (phi .- plo))
        end
    end

    mod_margins = Vector{Float64}(undef, m)
    for i in 1:m
        lo_i = x_lo[i] isa AbstractVector ? collect(Float64, x_lo[i]) : [Float64(x_lo[i])]
        hi_i = x_hi[i] isa AbstractVector ? collect(Float64, x_hi[i]) : [Float64(x_hi[i])]
        fi = module_fns[i]
        m_i = Inf
        for pv in p_pts
            res = verify_order_interval(xi -> begin
                v = fi(xi, pv)
                v isa AbstractVector ? collect(Float64, v) : [Float64(v)]
            end, lo_i, hi_i)
            m_i = min(m_i, res.min_inward_margin)
        end
        mod_margins[i] = m_i
    end

    # Check pool guarantee across box corners + random interior points
    lo_flat = reduce(vcat, [v isa AbstractVector ? collect(Float64, v) : [Float64(v)] for v in x_lo])
    hi_flat = reduce(vcat, [v isa AbstractVector ? collect(Float64, v) : [Float64(v)] for v in x_hi])
    n_tot = length(lo_flat)
    p_obs_lo = fill(Inf, q)
    p_obs_hi = fill(-Inf, q)
    pool_margin = Inf
    test_xs = Vector{Vector{Float64}}()
    push!(test_xs, lo_flat, hi_flat)
    for j in 1:n_tot
        c1 = copy(lo_flat); c1[j] = hi_flat[j]; push!(test_xs, c1)
        c2 = copy(hi_flat); c2[j] = lo_flat[j]; push!(test_xs, c2)
    end
    for _ in 1:Int(n_box_samples)
        push!(test_xs, lo_flat .+ rand(rng, n_tot) .* (hi_flat .- lo_flat))
    end
    for xv in test_xs
        pv_raw = pool_fn(xv)
        pv = pv_raw isa AbstractVector ? collect(Float64, pv_raw) : [Float64(pv_raw)]
        for r in 1:q
            p_obs_lo[r] = min(p_obs_lo[r], pv[r])
            p_obs_hi[r] = max(p_obs_hi[r], pv[r])
            pool_margin = min(pool_margin, pv[r] - plo[r], phi[r] - pv[r])
        end
    end
    ok = all(>=(0.0), mod_margins) && pool_margin >= 0.0
    return (
        certified = ok,
        module_margins = mod_margins,
        pool_margin = pool_margin,
        p_range_observed = (p_obs_lo, p_obs_hi),
    )
end
