@testset "Plain-closure overloads: exact parity with ODEProblem" begin
    @testset "potential_1d: 1D May grazing bistable potential & Kramers escape time" begin
        p_may = (r = 1.0, K = 10.0, c = 2.0, h = 1.0)
        f_may_vec(u, p, t) = [
            p.r * u[1] * (1.0 - u[1] / p.K) -
                p.c * u[1]^2 / (u[1]^2 + p.h^2),
        ]
        function f_may_ip!(du, u, p, t)
            du[1] = p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)
            return nothing
        end
        f_may_sca(x, p, t) = p.r * x * (1.0 - x / p.K) - p.c * x^2 / (x^2 + p.h^2)
        f_may_1d(x) = p_may.r * x * (1.0 - x / p_may.K) -
            p_may.c * x^2 / (x^2 + p_may.h^2)

        xrange = (0.01, 10.0)
        prob_may = ODEProblem(f_may_vec, [3.0], (0.0, 1.0), p_may)
        pot_ref = potential_1d(prob_may, xrange; n = 300, sigma = 0.25)

        @test length(pot_ref.attractors) == 2
        @test length(pot_ref.saddles) == 1
        @test length(pot_ref.barriers) == 2
        @test pot_ref.barrier > 0.0
        @test all(b -> isfinite(b.kramers_time) && b.kramers_time > 0.0, pot_ref.barriers)

        pots = (
            potential_1d(
                f_may_vec, [3.0], (0.0, 1.0), p_may, xrange; n = 300,
                sigma = 0.25
            ),
            potential_1d(
                f_may_ip!, [3.0], (0.0, 1.0), p_may, xrange; n = 300,
                sigma = 0.25
            ),
            potential_1d(f_may_sca, 3.0, (0.0, 1.0), p_may, xrange; n = 300, sigma = 0.25),
            potential_1d(f_may_1d, xrange; n = 300, sigma = 0.25),
            potential_1d(f_may_vec, xrange; p = p_may, n = 300, sigma = 0.25),
            potential_1d(f_may_sca, xrange; p = p_may, n = 300, sigma = 0.25),
            potential_1d(f_may_ip!, xrange; p = p_may, n = 300, sigma = 0.25),
        )

        for pot in pots
            @test maximum(abs, pot.x .- pot_ref.x) < 1.0e-12
            @test maximum(abs, pot.U .- pot_ref.U) < 1.0e-12
            @test maximum(abs, pot.f .- pot_ref.f) < 1.0e-12
            @test abs(pot.barrier - pot_ref.barrier) < 1.0e-12
            @test length(pot.attractors) == length(pot_ref.attractors)
            for (a, ar) in zip(pot.attractors, pot_ref.attractors)
                @test abs(a.x - ar.x) < 1.0e-12
                @test abs(a.U - ar.U) < 1.0e-12
                @test abs(a.fp - ar.fp) < 1.0e-12
            end
            @test length(pot.saddles) == length(pot_ref.saddles)
            for (s, sr) in zip(pot.saddles, pot_ref.saddles)
                @test abs(s.x - sr.x) < 1.0e-12
                @test abs(s.U - sr.U) < 1.0e-12
                @test abs(s.fp - sr.fp) < 1.0e-12
            end
            @test length(pot.barriers) == length(pot_ref.barriers)
            for (b, br) in zip(pot.barriers, pot_ref.barriers)
                @test abs(b.barrier - br.barrier) < 1.0e-12
                @test abs(b.quasipotential - br.quasipotential) < 1.0e-12
                @test abs(b.kramers_prefactor - br.kramers_prefactor) < 1.0e-12
                @test abs(b.kramers_time - br.kramers_time) <=
                    1.0e-12 * max(1.0, abs(br.kramers_time))
            end
        end

        # Double-well without parameters (1-arg and 3-arg) & explicit grid vector
        grid = collect(range(-1.8, 1.8; length = 151))
        prob_dw = ODEProblem((u, p, t) -> [u[1] - u[1]^3], [1.0], (0.0, 1.0))
        dw_ref = potential_1d(prob_dw, grid; sigma = 0.3)
        dw_1 = potential_1d(x -> x - x^3, grid; sigma = 0.3)
        dw_3 = potential_1d((u, p, t) -> [u[1] - u[1]^3], grid; sigma = 0.3)
        @test maximum(abs, dw_1.U .- dw_ref.U) < 1.0e-12
        @test maximum(abs, dw_3.U .- dw_ref.U) < 1.0e-12
        @test abs(dw_1.barrier - dw_ref.barrier) < 1.0e-12
        @test abs(dw_3.barrier - dw_ref.barrier) < 1.0e-12

        @test_throws ArgumentError potential_1d((x, p) -> x - p, (-1.0, 1.0))
    end

    @testset "steady_state: out-of-place, in-place, and default NullParameters" begin
        r = [1.0, 0.8]
        A = [-1.0 -0.5; -0.4 -1.0]
        lv_oop(u, p, t) = u .* (p[1] .+ p[2] * u)
        function lv_ip!(du, u, p, t)
            du .= u .* (p[1] .+ p[2] * u)
            return nothing
        end

        prob_oop = ODEProblem(lv_oop, [0.7, 0.45], (0.0, 1.0), (r, A))
        prob_ip = ODEProblem(lv_ip!, [0.3, 0.3], (0.0, 1.0), (r, A))

        ss_ref = steady_state(prob_oop)
        ss_oop = steady_state(lv_oop, [0.7, 0.45], (0.0, 1.0), (r, A))
        ss_ip = steady_state(lv_ip!, [0.7, 0.45], (0.0, 1.0), (r, A))
        @test ss_oop.converged == ss_ref.converged
        @test ss_ip.converged == ss_ref.converged
        @test norm(ss_oop.u .- ss_ref.u, Inf) < 1.0e-12
        @test norm(ss_ip.u .- ss_ref.u, Inf) < 1.0e-12
        @test abs(ss_oop.residual - ss_ref.residual) < 1.0e-12

        si_ref = steady_state(prob_ip; method = :integrate, alg = Tsit5(), tmax = 200.0)
        si_ip = steady_state(
            lv_ip!, [0.3, 0.3], (0.0, 1.0), (r, A);
            method = :integrate, alg = Tsit5(), tmax = 200.0
        )
        @test si_ip.converged == si_ref.converged
        @test norm(si_ip.u .- si_ref.u, Inf) < 1.0e-12

        # 3-arg default p = NullParameters()
        dw_f(u, p, t) = [u[1] - u[1]^3]
        ss_dw_ref = steady_state(ODEProblem(dw_f, [0.8], (0.0, 1.0)))
        ss_dw_cls = steady_state(dw_f, [0.8], (0.0, 1.0))
        @test ss_dw_cls.converged
        @test norm(ss_dw_cls.u .- ss_dw_ref.u, Inf) < 1.0e-12
    end

    @testset "resilience_along: saddle-node and Hopf parity" begin
        sn(u, μ, t) = [μ - u[1]^2]
        μs_sn = collect(1.0:-0.07:-0.2)
        p_sn_ref = resilience_along(
            ODEProblem(sn, [1.0], (0.0, 1.0), 1.0),
            (p, v) -> v, μs_sn
        )
        p_sn_cls = resilience_along(sn, [1.0], (0.0, 1.0), 1.0, (p, v) -> v, μs_sn)
        @test p_sn_cls.converged == p_sn_ref.converged
        @test p_sn_cls.stable == p_sn_ref.stable
        @test p_sn_cls.transition.kind === p_sn_ref.transition.kind
        @test abs(p_sn_cls.transition.estimate - p_sn_ref.transition.estimate) < 1.0e-12
        ok = p_sn_ref.converged
        @test maximum(
            abs,
            p_sn_cls.metrics.resilience[ok] .-
                p_sn_ref.metrics.resilience[ok]
        ) < 1.0e-12
        @test maximum(
            abs,
            p_sn_cls.metrics.reactivity[ok] .-
                p_sn_ref.metrics.reactivity[ok]
        ) < 1.0e-12
        @test maximum(abs, p_sn_cls.leading[ok] .- p_sn_ref.leading[ok]) < 1.0e-12

        function hopf_ip!(du, u, μ, t)
            r2 = u[1]^2 + u[2]^2
            du[1] = μ * u[1] - u[2] - u[1] * r2
            du[2] = u[1] + μ * u[2] - u[2] * r2
            return nothing
        end
        μs_h = collect(-1.0:0.15:0.5)
        p_h_ref = resilience_along(
            ODEProblem(hopf_ip!, [0.0, 0.0], (0.0, 1.0), -1.0),
            (p, v) -> v, μs_h
        )
        p_h_cls = resilience_along(
            hopf_ip!, [0.0, 0.0], (0.0, 1.0), -1.0,
            (p, v) -> v, μs_h
        )
        @test p_h_cls.converged == p_h_ref.converged
        @test p_h_cls.stable == p_h_ref.stable
        @test p_h_cls.transition.kind === p_h_ref.transition.kind
        @test abs(p_h_cls.transition.estimate - p_h_ref.transition.estimate) < 1.0e-12
        @test maximum(abs, p_h_cls.metrics.resilience .- p_h_ref.metrics.resilience) < 1.0e-12
    end

    @testset "basin_stability: exact seeded parity" begin
        dw_oop(u, p, t) = [u[1] - u[1]^3]
        function dw_ip!(du, u, p, t)
            du[1] = u[1] - u[1]^3
            return nothing
        end
        pert = (u, rng) -> u .+ (4.0 * rand(rng) - 3.0)
        ret = u -> abs(u[1] - 1.0) < 0.01

        bs_ref = basin_stability(
            ODEProblem(dw_oop, [1.0], (0.0, 30.0)), Tsit5();
            sample_perturbation = pert, returned = ret,
            trajectories = 200, seed = 11,
            ensemble = SciMLBase.EnsembleSerial()
        )
        bs_oop = basin_stability(
            dw_oop, [1.0], (0.0, 30.0), nothing, Tsit5();
            sample_perturbation = pert, returned = ret,
            trajectories = 200, seed = 11,
            ensemble = SciMLBase.EnsembleSerial()
        )
        bs_ip = basin_stability(
            dw_ip!, [1.0], (0.0, 30.0), nothing, Tsit5();
            sample_perturbation = pert, returned = ret,
            trajectories = 200, seed = 11,
            ensemble = SciMLBase.EnsembleSerial()
        )

        @test bs_oop.returned == bs_ref.returned
        @test bs_ip.returned == bs_ref.returned
        @test bs_oop.failed == bs_ref.failed == 0
        @test abs(bs_oop.fraction - bs_ref.fraction) < 1.0e-12
        @test abs(bs_ip.fraction - bs_ref.fraction) < 1.0e-12
        @test abs(bs_oop.se - bs_ref.se) < 1.0e-12
    end

    @testset "fold_curve_2d & cusp_point: May grazing and sign-change cusp parity" begin
        p_may = (r = 1.0, h = 1.0, c = 2.0, K = 10.0)
        f_may(u, p, t) = [
            p.r * u[1] * (1.0 - u[1] / p.K) -
                p.c * u[1]^2 / (u[1]^2 + p.h^2),
        ]
        function f_may_ip!(du, u, p, t)
            du[1] = p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)
            return nothing
        end
        prob_may = ODEProblem(f_may, [3.0], (0.0, 1.0), p_may)

        cp_ref = cusp_point(prob_may, :c, :K, [1.8]; p1_init = 1.5, p2_init = 5.5)
        cp_oop = cusp_point(
            f_may, [1.8], (0.0, 1.0), p_may, :c, :K;
            p1_init = 1.5, p2_init = 5.5
        )
        cp_ip = cusp_point(
            f_may_ip!, [1.8], (0.0, 1.0), p_may, :c, :K;
            p1_init = 1.5, p2_init = 5.5
        )
        for cp in (cp_oop, cp_ip)
            @test cp.converged == cp_ref.converged
            @test norm(cp.u .- cp_ref.u, Inf) < 1.0e-12
            @test abs(cp.p1 - cp_ref.p1) < 1.0e-12
            @test abs(cp.p2 - cp_ref.p2) < 1.0e-12
            @test abs(cp.residual - cp_ref.residual) < 1.0e-12
        end

        Ks = collect(10.0:-0.5:5.5)
        fc_ref = fold_curve_2d(prob_may, :c, :K, [4.5], Ks; p1_init = 2.6)
        fc_oop = fold_curve_2d(f_may, [4.5], (0.0, 1.0), p_may, :c, :K, Ks; p1_init = 2.6)
        fc_ip = fold_curve_2d(f_may_ip!, [4.5], (0.0, 1.0), p_may, :c, :K, Ks; p1_init = 2.6)
        for fc in (fc_oop, fc_ip)
            @test fc.converged == fc_ref.converged
            @test maximum(abs, fc.p1 .- fc_ref.p1) < 1.0e-12
            @test maximum(abs, fc.p2 .- fc_ref.p2) < 1.0e-12
            @test maximum(abs, fc.quad_coeff .- fc_ref.quad_coeff) < 1.0e-12
            for k in eachindex(Ks)
                @test norm(fc.u[k] .- fc_ref.u[k], Inf) < 1.0e-12
            end
        end

        # Sign-changing fold curve with automatic cusp detection
        f_sign(u, p, t) = [p.p1 - p.p2 * (u[1] - 1.0)^2 + (u[1] - 1.0)^3]
        p_s = (p1 = 0.0, p2 = 0.4)
        p2s = [0.4, 0.2, -0.2, -0.4]
        fcs_ref = fold_curve_2d(
            ODEProblem(f_sign, [1.3], (0.0, 1.0), p_s),
            :p1, :p2, [1.26], p2s; p1_init = 0.01
        )
        fcs_cls = fold_curve_2d(
            f_sign, [1.26], (0.0, 1.0), p_s, :p1, :p2, p2s;
            p1_init = 0.01
        )
        @test fcs_cls.converged == fcs_ref.converged
        @test maximum(abs, fcs_cls.p1 .- fcs_ref.p1) < 1.0e-12
        @test length(fcs_cls.cusps) == length(fcs_ref.cusps) == 1
        @test abs(fcs_cls.cusps[1].p1 - fcs_ref.cusps[1].p1) < 1.0e-12
        @test abs(fcs_cls.cusps[1].p2 - fcs_ref.cusps[1].p2) < 1.0e-12
        @test norm(fcs_cls.cusps[1].u .- fcs_ref.cusps[1].u, Inf) < 1.0e-12

        # Vector-parameter cusp normal form
        f_cusp_vec(u, p, t) = [p[1] + p[2] * u[1] - u[1]^3]
        cpv_ref = cusp_point(
            ODEProblem(f_cusp_vec, [1.0], (0.0, 1.0), [0.0, 1.0]),
            1, 2, [0.1]; p1_init = 0.05, p2_init = 0.1
        )
        cpv_cls = cusp_point(
            f_cusp_vec, [0.1], (0.0, 1.0), [0.0, 1.0], 1, 2;
            p1_init = 0.05, p2_init = 0.1
        )
        @test cpv_cls.converged == cpv_ref.converged
        @test norm(cpv_cls.u .- cpv_ref.u, Inf) < 1.0e-12
        @test abs(cpv_cls.p1 - cpv_ref.p1) < 1.0e-12
        @test abs(cpv_cls.p2 - cpv_ref.p2) < 1.0e-12
    end
end
