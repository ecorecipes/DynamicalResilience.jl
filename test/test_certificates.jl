@testset "Large-disturbance certificates, contracts, permanence, and diagnostics" begin
    @testset "Clopper–Pearson CI, directional shock witness, and 2D separatrix" begin
        cp0 = clopper_pearson_ci(0, 100)
        @test cp0.p == 0.0 && cp0.lower == 0.0 && 0.03 < cp0.upper < 0.04
        cp1 = clopper_pearson_ci(100, 100)
        @test cp1.p == 1.0 && 0.96 < cp1.lower < 0.97 && cp1.upper == 1.0
        cpm = clopper_pearson_ci(72, 100)
        @test cpm.p ≈ 0.72
        @test 0.62 < cpm.lower < 0.63 && 0.80 < cpm.upper < 0.81
        @test_throws ArgumentError clopper_pearson_ci(-1, 10)
        @test_throws ArgumentError clopper_pearson_ci(11, 10)

        # Directional shock bisection on 1D Allee system: dx = x(x - 0.3)(1 - x)
        # x* = 1, saddle = 0.3 => exact proportional mortality threshold z* = 0.7
        allee_prob = ODEProblem((u, p, t) -> [u[1] * (u[1] - 0.3) * (1.0 - u[1])], [1.0], (0.0, 60.0))
        dsh = directional_shock_threshold(
            allee_prob, [1.0], (xs, z) -> [(1.0 - z) * xs[1]], Tsit5();
            survived = u -> u[1] > 0.5, z_min = 0.0, z_max = 0.99, tol = 1.0e-4
        )
        @test dsh.converged
        @test abs(dsh.threshold - 0.7) < 1.0e-3

        # 2D separatrix on bistable gradient system: dx = x - x^3, dy = -y, saddle at (0, 0)
        prob_2d = ODEProblem((u, p, t) -> [u[1] - u[1]^3, -u[2]], [1.0, 0.0], (0.0, 10.0))
        sep = trace_separatrix_2d(
            prob_2d, [0.0, 0.0], Tsit5();
            eps = 1.0e-3, tmax = 2.0, domain_fn = x -> norm(x) <= 2.0
        )
        @test length(sep.branches) == 2
        @test sep.stable_eigval ≈ -1.0 atol = 1.0e-8
        # Stable manifold is the y-axis (x == 0)
        @test maximum(abs, sep.branches[1][1, :]) < 1.0e-6
        @test maximum(abs, sep.branches[2][1, :]) < 1.0e-6
    end

    @testset "Anisotropic gMAM, multistart gMAM, and action-sensitivity envelope" begin
        # 2D gradient double-well with anisotropic diffusion D = diag(d1, d2):
        # f = [x - x^3, -2y]; exact action along y=0 scales as V(D) = 0.5 / d1!
        f_dw(x) = [x[1] - x[1]^3, -2.0 * x[2]]
        D_aniso = [2.0 0.0; 0.0 0.5]
        res_a = minimum_action_path(f_dw, [-1.0, 0.0], [1.0, 0.0]; diffusion = D_aniso, n_points = 50)
        @test res_a.quasipotential ≈ 0.25 rtol = 5.0e-3

        res_ms = multistart_minimum_action_path(
            f_dw, [-1.0, 0.0], [1.0, 0.0];
            bows = (-0.2, 0.0, 0.2), n_points = 45
        )
        @test length(res_ms.all_quasipotentials) == 3
        @test res_ms.quasipotential ≈ 0.5 rtol = 5.0e-3

        # Action-sensitivity envelope theorem: f(x, u) = [(1 + u)*(x - x^3), -y]
        # Exact V(u) = 0.5 * (1 + u) => exact dV/du = 0.5!
        f_u(x, u) = [(1.0 + u) * (x[1] - x[1]^3), -x[2]]
        gm0 = minimum_action_path(x -> f_u(x, 0.0), [-1.0, 0.0], [1.0, 0.0]; n_points = 61, max_iter = 400)
        sens = action_sensitivity(f_u, gm0.path, 0.0)
        @test sens.dV_du ≈ 0.5 rtol = 0.03
        @test sens.diffusion_term == 0.0
    end

    @testset "R-tipping trajectory_pred for transient quasi-extinction" begin
        # Declining-habitat Rosenzweig–MacArthur (Vanselow et al. 2019):
        # Every frozen equilibrium is stable, trajectories eventually return to K_end,
        # so u_end does not tip — ONLY trajectory_pred catches transient u_min < 0.015!
        function rm_prob(r)
            K_start, K_end = 0.75, 0.26
            bh, dm, ev = 0.30, 0.45, 0.025
            u_s = dm * bh / (1.0 - dm)
            v_s = (1.0 - u_s / K_start) * (u_s + bh)
            T_ramp = (K_start - K_end) / r
            function f_rm(u, p, t)
                Kt = t < T_ramp ? (K_start - r * t) : K_end
                du = 2.0 * (u[1] * (1.0 - u[1] / Kt) - u[1] * u[2] / (u[1] + bh))
                dv = ev * u[2] * (u[1] / (u[1] + bh) - dm)
                return [du, dv]
            end
            return ODEProblem(f_rm, [u_s, v_s], (0.0, T_ramp + 60.0))
        end
        qe_pred(sol) = minimum(u[1] for u in sol.u) < 0.015
        scan = rate_tipping_scan(
            rm_prob, [0.0005, 0.005, 0.05]; alg = Tsit5(),
            tipped_pred = qe_pred, trajectory_pred = true,
            abstol = 1.0e-8, reltol = 1.0e-8
        )
        @test !scan.tipped[1]
        @test scan.tipped[end]
        @test scan.critical_rate_bracket !== nothing
        lo, hi = scan.critical_rate_bracket
        rc = critical_tipping_rate(
            rm_prob, lo, hi; alg = Tsit5(), tipped_pred = qe_pred,
            trajectory_pred = true, tol = 1.0e-3, abstol = 1.0e-8, reltol = 1.0e-8
        )
        @test rc.converged
        @test lo < rc.rate < hi
    end

    @testset "Regional storage certificate, HJ subsolution, and moving tracking tube" begin
        # 1D double-well dx = x - x^3 at x* = 1: exact delta = 1.0, exact V = 0.5
        J1 = [-2.0;;]
        P1 = solve_lyapunov(J1, [1.0;;])
        @test P1[1, 1] ≈ 0.25 atol = 1.0e-12
        cert1 = regional_storage_certificate(
            x -> [x[1] - x[1]^3], [1.0], P1;
            domain_fn = x -> x[1] >= -0.5, gamma_cap = 2.0
        )
        @test cert1.certified
        @test 0.9 < cert1.delta_cert <= 1.0
        @test 0.15 < cert1.V_lower <= 0.5

        # Moving tracking tube on nonnegative resource–consumer R-tipping model
        a, b, d = 0.5, 1.2, 0.45
        f_rc(x, lam) = [a * (lam - x[1]), b * x[2] * (x[1] - x[2]) * (d - (x[1] - x[2]))]
        xstar_rc(lam) = [lam, lam]
        lam_grid = collect(range(1.0, 2.2; length = 15))
        tube = moving_tube_certificate(f_rc, xstar_rc, lam_grid, 0.3; gamma_cap = 1.0)
        @test tube.certified
        @test 0.01 < tube.r_cert < 0.25
        @test tube.kappa > 0.0 && tube.L > 0.0
    end

    @testset "Order intervals, continuous/discrete barriers, and pool-port contracts" begin
        # Monotone box check on dx = -2(x - 1), dy = -3(y - 1)
        f_lin(x) = [-2.0 * (x[1] - 1.0), -3.0 * (x[2] - 1.0)]
        oi = verify_order_interval(f_lin, [0.5, 0.5], [1.5, 1.5])
        @test oi.certified && oi.min_inward_margin >= 1.0 - 1.0e-12

        # Continuous Nagumo barrier h(x) = 1 - ||x - [1,1]||^2 on unit disk around [1, 1]
        pts = [[1.0 + r * cos(th), 1.0 + r * sin(th)] for r in (0.2, 0.6, 1.0) for th in range(0, 2π; length = 17)[1:16]]
        bc_cont = verify_barrier_certificate(f_lin, x -> 1.0 - ((x[1] - 1.0)^2 + (x[2] - 1.0)^2), pts; alpha = 1.0)
        @test bc_cont.certified

        # Discrete global-on-C barrier for contractive map F(x) = 0.5 * x + 0.5
        bc_disc = verify_barrier_certificate(
            x -> [0.5 * x[1] + 0.5], x -> x[1] - 0.5, [[v] for v in range(0.5, 1.5; length = 21)];
            alpha = 0.5, discrete = true
        )
        @test bc_disc.certified

        # Pool-port contract on m = 4 bistable shared-pool species
        m = 4
        K, θ, c_pool = 1.0, 0.35, 0.25
        mod_fns = [(xi, pv) -> xi[1] * (xi[1] - (θ + c_pool * (K - pv[1]))) * (K - xi[1]) for _ in 1:m]
        pool_fn(x) = [sum(x) / m]
        d_box = 0.45  # strictly below d_sync_true = 0.65 / 1.25 = 0.52
        ppc = pool_port_contract(
            mod_fns, pool_fn,
            fill([K - d_box], m), fill([K], m),
            [K - d_box - 1.0e-3], [K + 1.0e-3]
        )
        @test ppc.certified
        @test all(>=(0.0), ppc.module_margins)
        @test ppc.pool_margin >= 0.0
    end

    @testset "Schur pool fold, boundary permanence, fold inversion cone, and certified design" begin
        # Theorem 1a: Exact Schur pool determinant factorization
        pool_fn(x) = [0.6 * x[1] + 0.4 * x[2]]
        f_mod(x, p) = [x[1] * (1.5 - x[1] - 0.5 * p[1] / (1.0 + p[1])),
                       x[2] * (1.8 - 1.2 * x[2] - 0.4 * p[1] / (1.0 + p[1]))]
        f_coup(x) = f_mod(x, pool_fn(x))
        ss = steady_state(ODEProblem((u, p, t) -> f_coup(u), [1.0, 1.0], (0.0, 1.0)), [1.0, 1.0])
        @test ss.converged
        sf = schur_pool_fold(f_coup, pool_fn, f_mod, ss.u, pool_fn(ss.u))
        @test sf.A_invertible
        @test sf.rel_error < 1.0e-8
        @test sf.det_schur ≈ sf.det_consistency rtol = 1.0e-10

        # Theorem 1c: Permanence check
        # Mutual invasion (permanent)
        R_perm = [0.0 0.5; 0.3 0.0]
        p_ok = boundary_permanence_check(R_perm)
        @test p_ok.permanent && isempty(p_ok.attracting_boundaries) && p_ok.min_margin > 0.0
        # Boundary attractor at row 1 (non-permanent, e.g., Mumby reef or Eq 1 for u > 2)
        R_nonperm = [0.0 -0.2; 0.4 0.0]
        p_bad = boundary_permanence_check(R_nonperm)
        @test !p_bad.permanent && p_bad.attracting_boundaries == [1]

        # Theorem 2A: Fold inversion diagnostic
        # Moving-away inversion: 0 < a = 0.5 < b/3 = 2.5/3
        diag_inv = fold_inversion_diagnostic(u -> 0.25 * exp(0.5 * u), u -> 0.5 * exp(2.5 * u), 0.2)
        @test diag_inv.in_inversion_cone && diag_inv.moving_away_inversion
        @test diag_inv.regime === :moving_away_inversion
        @test diag_inv.dlogR > 0.0 && diag_inv.dlogdelta < 0.0 && diag_inv.dlogV < 0.0
        # Safe co-improvement: a = 1.0, b = 0.0
        diag_safe = fold_inversion_diagnostic(u -> 0.25 * exp(u), u -> 0.5, 0.2)
        @test !diag_safe.in_inversion_cone && diag_safe.regime === :co_improvement

        # Proposition 4: Certified design selection
        cands = [(id = 1, R = 0.60, V = 0.002), (id = 2, R = 0.55, V = 0.005), (id = 3, R = 0.40, V = 0.009)]
        sel = certified_design_select(cands, c -> c.R; V_lower_fn = c -> c.V, V_min = 0.004)
        @test sel.local_opt.id == 1
        @test sel.certified_opt.id == 2
        @test sel.shadow_cost ≈ 0.05
        @test sel.relative_shadow_cost ≈ 0.05 / 0.60
    end
end
