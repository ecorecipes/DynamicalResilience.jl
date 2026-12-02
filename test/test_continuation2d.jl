@testset "2D codimension-2 continuation (fold, cusp, Hopf)" begin
    @testset "May (1977) grazing model: exact 2D fold curve & cusp point" begin
        # dx/dt = r*x*(1 - x/K) - c*x²/(x² + h²), with r = 1, h = 1.
        # Exact cusp: K_c = 3√3, c_c = 8/(3√3), x_c = √3.
        f_may(u, p, t) = [p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)]
        prob = ODEProblem(f_may, [3.0], (0.0, 1.0), (r = 1.0, h = 1.0, c = 2.0, K = 10.0))

        # Direct cusp solver
        cp = cusp_point(prob, :c, :K, [1.8]; p1_init = 1.5, p2_init = 5.5)
        @test cp.converged
        @test cp.u[1] ≈ sqrt(3.0) atol = 1.0e-9
        @test cp.p1 ≈ 8.0 / (3.0 * sqrt(3.0)) atol = 1.0e-9
        @test cp.p2 ≈ 3.0 * sqrt(3.0) atol = 1.0e-9

        # Trace upper fold branch across K = 10 -> 5.5
        Ks = collect(10.0:-0.5:5.5)
        fc = fold_curve_2d(prob, :c, :K, [4.5], Ks; p1_init = 2.6)
        @test all(fc.converged)
        for (k, Kv) in enumerate(Ks)
            xk = fc.u[k][1]
            ck = fc.p1[k]
            # Exact fold polynomial: 2x³ - K x² + K h² = 0
            @test abs(2.0 * xk^3 - Kv * xk^2 + Kv) < 1.0e-9
            @test ck ≈ (1.0 - xk / Kv) * (xk^2 + 1.0) / xk atol = 1.0e-9
        end
        # Also test vector-parameter indexing on the cusp normal form dx/dt = μ₁ + μ₂ x - x³
        # Fold curve: μ₁ = ± (2/3√3) μ₂^(3/2); cusp at (x=0, μ₁=0, μ₂=0)
        f_cusp_vec(u, p, t) = [p[1] + p[2] * u[1] - u[1]^3]
        prob_v = ODEProblem(f_cusp_vec, [1.0], (0.0, 1.0), [0.0, 1.0])
        cp_v = cusp_point(prob_v, 1, 2, [0.1]; p1_init = 0.05, p2_init = 0.1)
        @test cp_v.converged
        @test abs(cp_v.u[1]) < 1.0e-9
        @test abs(cp_v.p1) < 1.0e-9
        @test abs(cp_v.p2) < 1.0e-9

        # Automatic cusp detection when quad_coeff changes sign along a fold curve:
        # f(x) = p1 + x² - p2*x³ + 0.05*x⁴ has a fold at x = 0 (p1 = 0) with f_xx(0) = 2? No:
        # f(x) = p1 + p2*(x - x³) - 0.1*x⁵ has fold at x = 0 with f_x = p2 -> fold along x > 0
        # where f_x = p2(1 - 3x²) - 0.5x⁴ = 0, and f_xx changes sign across p2 = 0 (at x = 0, p1 = 0, p2 = 0).
        # Cleanest non-degenerate sign-crossing cusp along a smooth fold curve:
        # f(x) = p1 + x³ - 3*p2*x² + 3*p2²*x? Better: shifted cusp f(x) = p1 + (p2 - 1)*x - p2*x³:
        # Wait: at x = 0, f_x = p2 - 1; for f(x) = p1 + 0.3*(x - p2)^2 - (x - p2)^3? No, f_xx = 0.6 - 6(x-p2).
        # Exact cusp on a smooth fold curve parameterized by p2:
        # f(x) = p1 - (x - 1)^2 * p2 + (x - 1)^3 -> f_x = -2*p2*(x-1) + 3*(x-1)^2 = 0 has branch x = 1 + (2/3)p2
        # along which f_xx = -2*p2 + 6*(2/3)p2 = +2*p2, changing sign CLEANLY at p2 = 0 (cusp at x=1, p1=0, p2=0)!
        f_sign(u, p, t) = [p.p1 - p.p2 * (u[1] - 1.0)^2 + (u[1] - 1.0)^3]
        prob_s = ODEProblem(f_sign, [1.3], (0.0, 1.0), (p1 = 0.0, p2 = 0.4))
        fc_s = fold_curve_2d(prob_s, :p1, :p2, [1.26], [0.4, 0.2, -0.2, -0.4]; p1_init = 0.01)
        @test all(fc_s.converged)
        @test !isempty(fc_s.cusps)
        @test abs(fc_s.cusps[1].u[1] - 1.0) < 1.0e-8
        @test abs(fc_s.cusps[1].p1) < 1.0e-8
        @test abs(fc_s.cusps[1].p2) < 1.0e-8
    end

    @testset "2D Rosenzweig–MacArthur predator–prey: exact Hopf curve" begin
        # dN/dt = r*N*(1 - N/K) - a*N*P/(1 + a*h*N)
        # dP/dt = e*a*N*P/(1 + a*h*N) - m*P
        # Exact analytical Hopf curve: N* = m / (a*(e - m*h)), K_Hopf(m) = 1/(a*h) + 2*N*
        function f_rm(u, p, t)
            N, P = u[1], u[2]
            fr = p.a * N / (1.0 + p.a * p.h * N)
            return [p.r * N * (1.0 - N / p.K) - fr * P, p.e * fr * P - p.m * P]
        end
        p0 = (r = 1.0, K = 3.0, a = 1.0, h = 0.5, e = 0.6, m = 0.25)
        N_init = p0.m / (p0.a * (p0.e - p0.m * p0.h))
        K_init = 1.0 / (p0.a * p0.h) + 2.0 * N_init
        P_init = p0.r * (1.0 - N_init / K_init) * (1.0 + p0.a * p0.h * N_init) / p0.a
        prob_rm = ODEProblem(f_rm, [N_init, P_init], (0.0, 1.0), p0)

        ms = collect(0.25:0.05:0.55)
        hc = hopf_curve_2d(prob_rm, :K, :m, [N_init, P_init], ms; p1_init = K_init)
        @test all(hc.converged)
        @test all(hc.is_hopf)
        @test all(>(0.0), hc.frequency)
        for (k, mv) in enumerate(ms)
            N_exact = mv / (p0.a * (p0.e - mv * p0.h))
            K_exact = 1.0 / (p0.a * p0.h) + 2.0 * N_exact
            @test hc.p1[k] ≈ K_exact atol = 1.0e-9
            @test hc.u[k][1] ≈ N_exact atol = 1.0e-9
        end

        @test_throws ArgumentError hopf_curve_2d(
            ODEProblem(
                (u, p, t) -> [u[1]], [1.0],
                (0.0, 1.0), (a = 1.0, b = 1.0)
            ),
            :a, :b, [1.0], [1.0]
        )
    end
end
