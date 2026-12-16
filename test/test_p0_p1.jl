using DynamicalResilience
using LinearAlgebra
using OrdinaryDiffEqTsit5: Tsit5
using Random: Xoshiro
using SciMLBase: ODEProblem, SDEProblem, solve
using Statistics: mean
using Test

struct _TestStructParams{T1, T2}
    mu::T1
    nu::T2
end

@testset "Priority 0 fixes & Priority 1 upgrades" begin
    @testset "P0 Bug #1: Continuous oriented fold quad_coeff & custom struct parameter hooks" begin
        # 2D fold system: dx = -mu - x^2 + nu*y, dy = -y + 0.2*x (smooth fold curve)
        f2d(u, p, t) = [-p.mu - u[1]^2 + p.nu * u[2], -u[2] + 0.2 * u[1]]
        p0 = _TestStructParams(0.01, 0.5)
        prob = ODEProblem(f2d, [0.05, 0.01], (0.0, 10.0), p0)
        setter = (p, k, v) -> k === :mu ? _TestStructParams(v, p.nu) : _TestStructParams(p.mu, v)
        fc = fold_curve_2d(
            prob, :mu, :nu, [0.05, 0.01], collect(range(0.2, 1.0; length = 9));
            set_param = setter
        )
        @test all(fc.converged)
        # Exact fold: -mu - x^2 + 0.2*nu*x = 0 and -2x + 0.2*nu = 0 => x = 0.1*nu, mu = 0.01*nu^2
        for k in eachindex(fc.p2)
            @test fc.p1[k] ≈ 0.01 * fc.p2[k]^2 atol = 1.0e-7
        end
        # No spurious sign flips in quad_coeff along smooth fold branch!
        @test all(>(0.0), fc.quad_coeff) || all(<(0.0), fc.quad_coeff)
        @test isempty(fc.cusps)
    end

    @testset "P0 Bug #3: Boundary-safe nonnegative finite differences on clamped maps" begin
        # Clamped non-negative map F(u) = [exp(0.4) * max(u1, 0), 0.5 * max(u2, 0)]
        # At extinction boundary u = [0.0, 1.0], ∂F1/∂u1 = exp(0.4) ≈ 1.4918247
        F_clamped(u) = [exp(0.4) * max(u[1], 0.0), 0.5 * max(u[2], 0.0)]
        J_biased = map_jacobian(F_clamped, [0.0, 1.0]; method = :finite_differences, nonnegative = false)
        J_fixed = map_jacobian(F_clamped, [0.0, 1.0]; method = :finite_differences, nonnegative = true)
        J_fwd = map_jacobian(F_clamped, [0.0, 1.0]; method = :forward_differences)
        # Without nonnegative=true, central diff exhibits 0.5x bias; with nonnegative=true, exact!
        @test J_biased.J[1, 1] ≈ 0.5 * exp(0.4) atol = 1.0e-5
        @test J_fixed.J[1, 1] ≈ exp(0.4) atol = 1.0e-5
        @test J_fwd.J[1, 1] ≈ exp(0.4) atol = 1.0e-5
        @test J_fixed.J[2, 2] ≈ 0.5 atol = 1.0e-5
    end

    @testset "fold_normal_form & saddle_node_ghost" begin
        # Canonical 2D fold: dx = -mu - x^2, dy = -(y - x); fold at (0,0), mu=0; a = -1, b = -1 => C_theory = pi
        f_sn(u, p, t) = [-p.mu - u[1]^2, -(u[2] - u[1])]
        prob_sn = ODEProblem(f_sn, [0.0, 0.0], (0.0, 200.0), (mu = 0.0,))
        nf = DynamicalResilience.fold_normal_form(prob_sn, [0.0, 0.0], :mu)
        @test nf.nondegenerate
        @test abs(nf.a * nf.b) ≈ 1.0 atol = 1.0e-8
        @test nf.C_theory ≈ Float64(pi) atol = 1.0e-8
        @test nf.fold_direction == 1

        # Start slightly above fold (x=0.5) or at fold (x=0 -> -10 gives half-integral pi/2)
        deltas = [1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2]
        gh = saddle_node_ghost(
            prob_sn, [0.0, 0.0], :mu, deltas;
            alg = Tsit5(), collapse_pred = u -> u[1] < -5.0,
            tspan = (0.0, 200.0), abstol = 1.0e-9, reltol = 1.0e-9
        )
        @test all(isfinite, gh.ghost_times)
        @test gh.exponent ≈ -0.5 atol = 0.03
        @test gh.r2 > 0.999
    end

    @testset "hopf_curve_nd (3D Routh-Hurwitz & 4D bialternate product)" begin
        # 3D coupled Stuart-Landau + damped 3rd mode: Hopf at mu = 0 with frequency omega
        f3(u, p, t) = [
            p.mu * u[1] - p.omega * u[2] - u[1] * (u[1]^2 + u[2]^2),
            p.omega * u[1] + p.mu * u[2] - u[2] * (u[1]^2 + u[2]^2),
            -2.0 * u[3] + 0.5 * u[1],
        ]
        prob3 = ODEProblem(f3, [0.0, 0.0, 0.0], (0.0, 10.0), (mu = 0.05, omega = 1.0))
        hc3 = hopf_curve_nd(prob3, :mu, :omega, [0.0, 0.0, 0.0], [1.0, 1.5, 2.0])
        @test all(hc3.converged)
        @test all(hc3.is_hopf)
        @test all(abs.(hc3.p1) .< 1.0e-8)
        @test hc3.frequency ≈ [1.0, 1.5, 2.0] atol = 1.0e-6

        # 4D system (uses bialternate product 2 J ⊙ I)
        f4(u, p, t) = [
            p.mu * u[1] - p.omega * u[2] - u[1] * (u[1]^2 + u[2]^2),
            p.omega * u[1] + p.mu * u[2] - u[2] * (u[1]^2 + u[2]^2),
            -1.5 * u[3] + 0.2 * u[1],
            -2.5 * u[4] + 0.3 * u[2],
        ]
        prob4 = ODEProblem(f4, zeros(4), (0.0, 10.0), (mu = 0.05, omega = 1.2))
        hc4 = hopf_curve_nd(prob4, :mu, :omega, zeros(4), [1.2, 1.8])
        @test all(hc4.converged)
        @test all(hc4.is_hopf)
        @test all(abs.(hc4.p1) .< 1.0e-8)
        @test hc4.frequency ≈ [1.2, 1.8] atol = 1.0e-6
    end

    @testset "autonomous_limit_cycle (Stuart-Landau exact cycle)" begin
        # Stuart-Landau: exact limit cycle radius sqrt(mu) = 1, period T = 2*pi/omega = pi
        # Nontrivial Floquet multiplier = exp(-2*mu*T) = exp(-2*pi)
        f_sl(u, p, t) = [
            p.mu * u[1] - p.omega * u[2] - u[1] * (u[1]^2 + u[2]^2),
            p.omega * u[1] + p.mu * u[2] - u[2] * (u[1]^2 + u[2]^2),
        ]
        prob_sl = ODEProblem(f_sl, [0.9, 0.0], (0.0, 10.0), (mu = 1.0, omega = 2.0))
        lc = autonomous_limit_cycle(
            prob_sl, [0.9, 0.0], 3.0;
            alg = Tsit5(), section_idx = 2, section_val = 0.0,
            abstol = 1.0e-10, reltol = 1.0e-10
        )
        @test lc.converged
        @test lc.period ≈ Float64(pi) atol = 1.0e-5
        @test abs(lc.u[1]) ≈ 1.0 atol = 1.0e-5
        @test abs(lc.trivial_multiplier - 1.0) < 1.0e-4
        @test length(lc.nontrivial_multipliers) == 1
        @test abs(lc.nontrivial_multipliers[1]) ≈ exp(-2.0 * Float64(pi)) atol = 1.0e-4
        @test lc.is_orbitally_stable
    end

    @testset "langer_escape_time (matches 1D Kramers & 2D multidimensional)" begin
        # 1D exact identity with kramers_escape_time (V = 2 * barrier)
        barrier = 0.25
        fp_a, fp_s, σ = -2.0, 1.5, 0.3
        lt1 = langer_escape_time(2.0 * barrier, fill(fp_a, 1, 1), fill(fp_s, 1, 1), σ)
        @test lt1.escape_time ≈ kramers_escape_time(barrier, fp_a, fp_s, σ) atol = 1.0e-10

        # 2D system with decoupled stable transverse mode (-3.0)
        Ja = [-2.0 0.0; 0.0 -3.0]
        Js = [1.5 0.0; 0.0 -3.0]
        lt2 = langer_escape_time(2.0 * barrier, Ja, Js, σ)
        @test lt2.escape_time ≈ lt1.escape_time atol = 1.0e-10
        @test lt2.unstable_eigenvalue ≈ 1.5 atol = 1.0e-12
    end

    @testset "FixedStepEM zero-dependency SDE integrator" begin
        f_ou(u, p, t) = [-1.0 * u[1]]
        g_ou(u, p, t) = [1.0]
        sde = SDEProblem(f_ou, g_ou, [0.0], (0.0, 5.0), nothing)
        alg_em = FixedStepEM(; dt = 0.02, domain_proj = u -> max.(u, -10.0))
        sol = solve(sde, alg_em; seed = 42, saveat = 0.5)
        @test length(sol.t) == 11
        @test all(isfinite, sol.u[end])

        # Works inside noise_tipping_probability without StochasticDiffEq
        f_dw(u, p, t) = [u[1] - u[1]^3]
        g_dw(u, p, t) = [1.0]
        sde_dw = SDEProblem(f_dw, g_dw, [1.0], (0.0, 8.0), nothing)
        nt = noise_tipping_probability(
            sde_dw, [0.35, 0.65]; n_trials = 30, alg = FixedStepEM(; dt = 0.02),
            tipped_pred = u -> u[1] < 0.0, rng = Xoshiro(11)
        )
        @test nt.escape_probability[2] >= nt.escape_probability[1]
    end

    @testset "Coexistence & Adaptive Dynamics suite" begin
        # 2-species Lotka-Volterra mutual invasibility
        f_lv(u, p, t) = [u[1] * (1.0 - u[1] - 0.4 * u[2]), u[2] * (1.0 - u[2] - 0.5 * u[1])]
        prob_lv = ODEProblem(f_lv, [1.0, 0.0], (0.0, 20.0), nothing)
        inv_inst = invasion_growth_rates(prob_lv, [1.0, 0.0]; species_idx = [2])
        @test inv_inst.rates[1] ≈ 0.5 atol = 1.0e-10
        @test inv_inst.all_positive
        inv_traj = invasion_growth_rates(prob_lv, [1.0, 0.0]; species_idx = [2], alg = Tsit5(), T = 5.0, eps_inv = 1.0e-7)
        @test inv_traj.rates[1] ≈ 0.5 atol = 1.0e-3

        # Chesson partition: additive g(E, C) has EXACT zero storage effect eps_EC == 0
        E = [0.2, 0.8, 0.4, 1.0, 0.1, 0.9]
        C = [0.3, 0.9, 0.5, 1.1, 0.2, 0.8]
        part_add = chesson_fluctuation_partition((e, c) -> 1.5 * e - 0.8 * c, E, C)
        @test abs(part_add.eps_EC) < 1.0e-14
        @test abs(part_add.residual) < 1.0e-14
        # Non-additive g(E, C) = E * (1 - C) unlocks non-zero storage effect
        part_nonadd = chesson_fluctuation_partition((e, c) -> e * (1.0 - c), E, C)
        @test abs(part_nonadd.eps_EC) > 0.05

        # Adaptive dynamics: CSS at z* = 1.0 for s(zm, zr) = -(zm - 1)^2 + (zr - 1)^2
        s_css(zm, zr) = -(zm - 1.0)^2 + (zr - 1.0)^2
        @test invasion_fitness(s_css, 1.0, 0.5) ≈ 0.25 atol = 1.0e-12
        @test selection_gradient(s_css, 0.5) ≈ 1.0 atol = 1.0e-8
        pip = pairwise_invasibility_matrix(s_css, collect(range(0.0, 2.0; length = 11)))
        @test size(pip.S) == (11, 11)
        sings = classify_singular_strategies(s_css, collect(range(0.0, 2.0; length = 41)))
        @test length(sings) == 1
        @test sings[1].z_star ≈ 1.0 atol = 1.0e-6
        @test sings[1].kind === :css
        @test sings[1].ess && sings[1].convergence_stable

        # Branching point: s(zm, zr) = (zm - zr) * (0.5 - zr) + 0.5 * (zm - zr)^2
        # D(z) = 0.5 - z => z* = 0.5, dD/dz = -1 < 0 (CS), c11 = +1 > 0 (not ESS => branching!)
        s_br(zm, zr) = (zm - zr) * (0.5 - zr) + 0.5 * (zm - zr)^2
        sings_br = classify_singular_strategies(s_br, collect(range(0.0, 1.0; length = 41)))
        @test length(sings_br) == 1
        @test sings_br[1].kind === :branching_point

        # Evolutionary suicide & murder detection
        s_suic(zm, zr) = zm - zr # constant upward selection D(z) = +1
        n_res_suic(z) = z < 0.7 ? 1.0 : 0.0
        n_oth_murd(z) = z < 0.4 ? 0.8 : 0.0
        es = detect_evolutionary_suicide(
            s_suic, n_res_suic, collect(range(0.0, 1.0; length = 41));
            other_abundance_fn = n_oth_murd
        )
        @test es.has_suicide
        @test es.has_murder
        @test es.suicide_boundaries[1].z_viable < 0.7 <= es.suicide_boundaries[1].z_extinct
        @test es.murder_boundaries[1].z_viable < 0.4 <= es.murder_boundaries[1].z_extinct
    end

    @testset "EWS observability, multivariate/irregular debiased EWS, lag-ratio IV, IAAFT & ROC-AUC" begin
        # Focal-blind Jacobian: species 1 fast (-1.0), species 2 near fold (-0.02)
        J_blind = [-1.0 0.02; 0.0 -0.02]
        obs = ews_observability(J_blind)
        @test obs.eigenvector_loading_share[2] > 0.95
        @test obs.eigenvector_loading_share[1] < 0.05
        @test 1 in obs.blind_indices
        @test obs.variance_share[2] > 0.90
        @test norm(J_blind * obs.lyapunov_cov + obs.lyapunov_cov * J_blind' + I) < 1.0e-10

        # Lag-ratio IV unbiased under heavy white observation noise
        rng = Xoshiro(123)
        n = 4000
        x_lat = zeros(n)
        for t in 2:n
            x_lat[t] = 0.85 * x_lat[t - 1] + 0.5 * randn(rng)
        end
        y_noisy = x_lat .+ 1.2 .* randn(rng, n)
        lr = lag_ratio_ar1(y_noisy)
        @test abs(lr.phi_iv - 0.85) < 0.08
        @test lr.phi_raw < 0.65 # strongly attenuated by observation noise

        # Multivariate debiased EWS
        X = hcat(y_noisy[1:300], 0.5 .* y_noisy[1:300] .+ randn(rng, 300))
        mdeb = multivariate_debiased_ews(X, [1.44, 1.0]; window = 80)
        @test length(mdeb.t) == 221
        @test mean(mdeb.total_variance_debiased) < mean(mdeb.total_variance_raw)

        # Irregular debiased EWS (window in time units matching irregular_ews)
        t_ir = cumsum(0.5 .+ rand(rng, 120))
        y_ir = sin.(0.1 .* t_ir) .+ 0.3 .* randn(rng, 120)
        ideb = irregular_debiased_ews(t_ir, y_ir, 0.04; window = 30.0)
        @test length(ideb.t) >= 10
        @test all(i -> isnan(ideb.variance_debiased[i]) || ideb.variance_debiased[i] <= ideb.variance_raw[i] + 1.0e-12, eachindex(ideb.t))

        # IAAFT surrogate significance
        sig = ews_significance(y_ir[1:40], s -> lag_ratio_ar1(s).phi_raw; n_surrogates = 25, method = :iaaft, rng = Xoshiro(9))
        @test 0.0 < sig.p_value_upper <= 1.0
        @test 0.0 < sig.p_value_two_sided <= 1.0
        @test length(sig.surrogates) == 25

        # ROC-AUC & Brier skill
        sk_perf = ews_skill([0.1, 0.2, 0.8, 0.9], Bool[false, false, true, true])
        @test sk_perf.auc ≈ 1.0 atol = 1.0e-12
        @test sk_perf.youden_j ≈ 1.0 atol = 1.0e-12
        @test sk_perf.brier < 0.03
        sk_chance = ews_skill([0.5, 0.5, 0.5, 0.5], Bool[false, true, false, true])
        @test sk_chance.auc ≈ 0.5 atol = 1.0e-12
    end
end
