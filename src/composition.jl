# Static shared-pool Schur composition, boundary permanence verification,
# fold inversion-cone diagnostics, and certified intervention design selection.

"""
    schur_pool_fold(f_coupled::Function, pool_fn::Function, f_module_of_p::Function,
                    xstar, pstar; eps = 1e-6)
        -> (det_J, det_A, det_schur, det_consistency, rel_error, A_invertible, A, B, W)

Verify the exact static shared-pool Schur determinant factorisation for an ``n``-state
community coupled through ``q`` shared ecological pools ``p = P(x)``:

```math
\\det J = \\det(A)\\,\\det(I_q + W A^{-1} B) = (-1)^q \\det(A)\\,\\det(D_p F(p^*)),
```

where ``A = \\partial_x f_{\\text{mod}}(x^*, p^*)`` is the block-diagonal frozen-pool
self-regulation Jacobian, ``B = \\partial_p f_{\\text{mod}}(x^*, p^*)`` is pool sensitivity,
``W = \\partial_x P(x^*)`` is pool impact, and ``F(p) = P(\\chi(p)) - p`` is the reduced
``q``-dimensional pool-consistency map. Returns `A_invertible = abs(det_A) > 1e-12` and
relative discrepancy `rel_error` between ``\\det J`` and the Schur factorisation.
"""
function schur_pool_fold(
        f_coupled::Function, pool_fn::Function, f_module_of_p::Function,
        xstar::AbstractVector{<:Real}, pstar::AbstractVector{<:Real};
        eps::Real = 1.0e-6
    )
    xs = collect(Float64, xstar)
    ps = collect(Float64, pstar)
    n = length(xs)
    q = length(ps)
    eps_f = Float64(eps)

    J = _fd_jacobian_vec(f_coupled, xs; eps = eps_f)
    A = _fd_jacobian_vec(x -> f_module_of_p(x, ps), xs; eps = eps_f)

    # B = ∂f_mod / ∂p (n × q)
    B = Matrix{Float64}(undef, n, q)
    pp = copy(ps)
    pm = copy(ps)
    for j in 1:q
        h = eps_f * max(1.0, abs(ps[j]))
        pp[j] = ps[j] + h
        pm[j] = ps[j] - h
        fp = collect(Float64, f_module_of_p(xs, pp))
        fm = collect(Float64, f_module_of_p(xs, pm))
        for i in 1:n
            B[i, j] = (fp[i] - fm[i]) / (2.0 * h)
        end
        pp[j] = ps[j]
        pm[j] = ps[j]
    end

    # W = ∂P / ∂x (q × n)
    W = Matrix{Float64}(undef, q, n)
    xp = copy(xs)
    xm = copy(xs)
    for j in 1:n
        h = eps_f * max(1.0, abs(xs[j]))
        xp[j] = xs[j] + h
        xm[j] = xs[j] - h
        Pplus = pool_fn(xp)
        Pminus = pool_fn(xm)
        vp = Pplus isa AbstractVector ? collect(Float64, Pplus) : [Float64(Pplus)]
        vm = Pminus isa AbstractVector ? collect(Float64, Pminus) : [Float64(Pminus)]
        for i in 1:q
            W[i, j] = (vp[i] - vm[i]) / (2.0 * h)
        end
        xp[j] = xs[j]
        xm[j] = xs[j]
    end

    det_J = det(J)
    det_A = det(A)
    A_inv_ok = abs(det_A) > 1.0e-12
    Iq = Matrix{Float64}(I, q, q)
    if !A_inv_ok
        return (
            det_J = det_J, det_A = det_A, det_schur = NaN, det_consistency = NaN,
            rel_error = Inf, A_invertible = false, A = A, B = B, W = W,
        )
    end
    S_mat = Iq .+ W * (A \ B)
    det_schur = det_A * det(S_mat)
    # D_p F(p*) = W * (-A^{-1} B) - I_q = -(I_q + W A^{-1} B)
    DpF = -S_mat
    det_cons = ((-1)^q) * det_A * det(DpF)
    rel_err = abs(det_J - det_schur) / max(1.0e-15, abs(det_J))
    return (
        det_J = det_J,
        det_A = det_A,
        det_schur = det_schur,
        det_consistency = det_cons,
        rel_error = rel_err,
        A_invertible = true,
        A = A,
        B = B,
        W = W,
    )
end

"""
    boundary_permanence_check(invasion_matrix::AbstractMatrix{<:Real};
                              max_iter = 4000, eta = 0.05, tol = 1e-8)
        -> (permanent, weights, min_margin, attracting_boundaries)

Test Hofbauer & Schreiber's average-Lyapunov sufficient condition for community
**permanence** (uniform persistence) given an ``M \\times m`` matrix `invasion_matrix`
whose entry `(k, i)` is species ``i``'s invasion growth rate ``r_i(\\mu_k)`` at boundary
ergodic measure ``\\mu_k`` (with ``r_i(\\mu_k) = 0`` for resident species supported on
``\\mu_k``):

```math
\\exists\\, c \\in \\Delta_{m-1},\\; c_i > 0 \\quad\\text{such that}\\quad \\sum_{i=1}^m c_i r_i(\\mu_k) > 0 \\;\\;\\forall k = 1, \\dots, M.
```

Also flags `attracting_boundaries`—rows ``k`` where every non-zero entry is negative
(``\\max_{i} r_i(\\mu_k) \\le 0`` with at least one negative invasion rate), which certifies a
locally attracting boundary state that precludes permanence regardless of interior recovery.
"""
function boundary_permanence_check(
        invasion_matrix::AbstractMatrix{<:Real};
        max_iter::Integer = 4000, eta::Real = 0.05, tol::Real = 1.0e-8
    )
    R = Matrix{Float64}(invasion_matrix)
    M, m = size(R)
    M >= 1 && m >= 1 || throw(ArgumentError("invasion_matrix must be non-empty"))

    # Identify attracting boundary states (every absent species has r_i < 0)
    attracting = Int[]
    for k in 1:M
        row = view(R, k, :)
        if all(<=(tol), row) && any(<(-tol), row)
            push!(attracting, k)
        end
    end

    # Multiplicative-weights / exponential-gradient minimax solver for max_{c in Δ} min_k (R*c)_k
    # Zero external LP solver dependencies.
    scale = max(1.0, maximum(abs, R))
    Rn = R ./ scale
    c = fill(1.0 / m, m)
    best_c = copy(c)
    best_margin = minimum(R * c)
    if !isempty(attracting)
        return (
            permanent = false, weights = best_c, min_margin = best_margin,
            attracting_boundaries = attracting,
        )
    end

    beta_sm = 25.0
    step = Float64(eta)
    for t in 1:Int(max_iter)
        v = Rn * c
        vmin = minimum(v)
        # Soft-min weights over boundary rows
        w = exp.(-beta_sm .* (v .- vmin))
        w ./= sum(w)
        # Subgradient of soft-min w.r.t. c is R' * w
        g = transpose(Rn) * w
        lr = step / sqrt(1.0 + 0.005 * t)
        c .*= exp.(lr .* g)
        c .= max.(c, 1.0e-12)
        c ./= sum(c)
        cur_margin = minimum(R * c)
        if cur_margin > best_margin
            best_margin = cur_margin
            best_c .= c
        end
    end
    return (
        permanent = best_margin > Float64(tol) && all(>(0.0), best_c),
        weights = best_c,
        min_margin = best_margin,
        attracting_boundaries = attracting,
    )
end

"""
    fold_inversion_diagnostic(Delta_fn::Function, beta_fn::Function, u0::Real; du = 1e-5)
        -> (a, b, R, delta, V, dlogR, dlogdelta, dlogV, regime, in_inversion_cone, moving_away_inversion)

Evaluate the exact Theorem 2A saddle-node normal-form identities
(``R = 2\\sqrt{\\beta\\Delta}``, ``\\delta = 2\\sqrt{\\Delta/\\beta}``, ``V = \\tfrac{1}{3}R\\delta^2``)
and logarithmic sensitivities ``a = d\\log\\Delta/du`` and ``b = d\\log\\beta/du`` at
intervention value `u0`, classifying whether local recovery and global resilience co-improve
or strictly invert inside the open cone ``-b < a < b/3``:

- `:moving_away_inversion`: ``0 < a < b/3`` (distance to fold ``\\Delta`` and ``R`` both rise,
  yet ``\\delta`` and ``V`` strictly fall);
- `:approaching_inversion`: ``-b < a \\le 0`` (approaching the fold while feedback stiffening
  still raises ``R`` and masks AR(1) early warnings);
- `:co_improvement`: ``d\\log R > 0``, ``d\\log\\delta > 0``, ``d\\log V > 0``;
- `:co_degradation`: ``d\\log R < 0`` and ``d\\log V < 0``;
- `:mixed`: boundary or partial-tradeoff case (e.g. ``b/3 \\le a < b`` where ``V`` rises while
  ``\\delta`` falls).
"""
function fold_inversion_diagnostic(
        Delta_fn::Function, beta_fn::Function, u0::Real; du::Real = 1.0e-5
    )
    u = Float64(u0)
    h = Float64(du)
    h > 0.0 || throw(ArgumentError("du must be positive"))
    Δ0 = Float64(Delta_fn(u))
    β0 = Float64(beta_fn(u))
    (Δ0 > 0.0 && β0 > 0.0) || throw(ArgumentError("Delta(u0) and beta(u0) must be positive"))

    Δp = Float64(Delta_fn(u + h))
    Δm = Float64(Delta_fn(u - h))
    βp = Float64(beta_fn(u + h))
    βm = Float64(beta_fn(u - h))
    a = (log(Δp) - log(Δm)) / (2.0 * h)
    b = (log(βp) - log(βm)) / (2.0 * h)

    R = 2.0 * sqrt(β0 * Δ0)
    delta = 2.0 * sqrt(Δ0 / β0)
    V = (1.0 / 3.0) * R * delta^2

    dlogR = 0.5 * (a + b)
    dlogdelta = 0.5 * (a - b)
    dlogV = 1.5 * a - 0.5 * b

    in_cone = (-b < a) && (a < b / 3.0)
    moving_away = in_cone && (a > 0.0)
    regime = if moving_away
        :moving_away_inversion
    elseif in_cone
        :approaching_inversion
    elseif dlogR > 0.0 && dlogdelta > 0.0 && dlogV > 0.0
        :co_improvement
    elseif dlogR < 0.0 && dlogV < 0.0
        :co_degradation
    else
        :mixed
    end

    return (
        a = a, b = b, R = R, delta = delta, V = V,
        dlogR = dlogR, dlogdelta = dlogdelta, dlogV = dlogV,
        regime = regime, in_inversion_cone = in_cone,
        moving_away_inversion = moving_away,
    )
end

"""
    certified_design_select(candidates::AbstractVector, objective_fn::Function;
                            delta_fn = c -> Inf, V_lower_fn = c -> Inf, r_cert_fn = c -> Inf,
                            delta_min = 0.0, V_min = 0.0, r_min = 0.0)
        -> (local_opt, certified_opt, local_idx, certified_idx, feasible_indices,
            shadow_cost, relative_shadow_cost)

Select an optimal ecological intervention over a finite candidate set `candidates`
maximising `objective_fn(c)` subject to certified global safety lower-bound constraints
`delta_fn(c) >= delta_min`, `V_lower_fn(c) >= V_min`, and `r_cert_fn(c) >= r_min`
(Proposition 4). Returns both the unconstrained optimum (`local_opt`) and the certified
optimum (`certified_opt`, or `nothing` if infeasible) together with the absolute and relative
shadow cost of enforcing global safety guarantees.
"""
function certified_design_select(
        candidates::AbstractVector, objective_fn::Function;
        delta_fn::Function = c -> Inf,
        V_lower_fn::Function = c -> Inf,
        r_cert_fn::Function = c -> Inf,
        delta_min::Real = 0.0,
        V_min::Real = 0.0,
        r_min::Real = 0.0
    )
    isempty(candidates) && throw(ArgumentError("candidates must be non-empty"))
    objs = [Float64(objective_fn(c)) for c in candidates]
    loc_idx = argmax(objs)
    loc_opt = candidates[loc_idx]
    loc_val = objs[loc_idx]

    feas = Int[]
    for (i, c) in enumerate(candidates)
        if Float64(delta_fn(c)) >= Float64(delta_min) &&
                Float64(V_lower_fn(c)) >= Float64(V_min) &&
                Float64(r_cert_fn(c)) >= Float64(r_min)
            push!(feas, i)
        end
    end

    if isempty(feas)
        return (
            local_opt = loc_opt, certified_opt = nothing,
            local_idx = loc_idx, certified_idx = nothing,
            feasible_indices = feas, shadow_cost = NaN,
            relative_shadow_cost = NaN,
        )
    end
    cert_idx = feas[argmax(objs[feas])]
    cert_opt = candidates[cert_idx]
    cert_val = objs[cert_idx]
    sc = loc_val - cert_val
    rel_sc = abs(loc_val) > 1.0e-15 ? (sc / abs(loc_val)) : 0.0
    return (
        local_opt = loc_opt, certified_opt = cert_opt,
        local_idx = loc_idx, certified_idx = cert_idx,
        feasible_indices = feas, shadow_cost = sc,
        relative_shadow_cost = rel_sc,
    )
end
