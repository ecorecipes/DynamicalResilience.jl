@testset "1D potentials and 2D Freidlin–Wentzell quasipotentials" begin
    @testset "potential_1d: double-well exact polynomial recovery & Kramers scaling" begin
        # f(x) = x - x³ = -U'(x) with U(x) = x⁴/4 - x²/2 + 1/4
        # Attractors at x = ±1 (U = 0, f' = -2); saddle at x = 0 (U = 1/4, f' = 1)
        prob = ODEProblem((u, p, t) -> [u[1] - u[1]^3], [1.0], (0.0, 1.0))
        pot = potential_1d(prob, (-1.8, 1.8); n = 200, sigma = 0.3)

        @test length(pot.attractors) == 2
        @test length(pot.saddles) == 1
        @test pot.attractors[1].x ≈ -1.0 atol = 1.0e-11
        @test pot.attractors[2].x ≈ 1.0 atol = 1.0e-11
        @test pot.saddles[1].x ≈ 0.0 atol = 1.0e-11
        @test pot.barrier ≈ 0.25 atol = 1.0e-11
        @test length(pot.barriers) == 2
        for b in pot.barriers
            @test b.barrier ≈ 0.25 atol = 1.0e-11
            @test b.quasipotential ≈ 0.5 atol = 1.0e-11
            @test b.kramers_prefactor ≈ 2π / sqrt(2.0) atol = 1.0e-10
            @test b.kramers_time ≈ kramers_escape_time(0.25, -2.0, 1.0, 0.3) atol = 1.0e-10
        end
        # Check exact U(x) profile on grid against analytical shifted potential
        U_exact = @. 0.25 * pot.x^4 - 0.5 * pot.x^2 + 0.25
        @test maximum(abs, pot.U .- U_exact) < 1.0e-10

        # Explicit grid vector & monostable system
        mono = ODEProblem((u, p, t) -> [-2.0 * u[1]], [0.0], (0.0, 1.0))
        pm = potential_1d(mono, collect(range(-2.0, 2.0; length = 101)))
        @test length(pm.attractors) == 1 && isempty(pm.saddles)
        @test isnan(pm.barrier)
        @test maximum(abs, pm.U .- pm.x .^ 2) < 1.0e-10

        # Error checks
        @test_throws ArgumentError potential_1d(prob, (1.0, -1.0))
        @test_throws ArgumentError potential_1d(prob, (-1.0, 1.0); n = 2)
        @test_throws ArgumentError kramers_escape_time(-0.1, -2.0, 1.0, 0.2)
        @test_throws ArgumentError kramers_escape_time(0.25, -2.0, 1.0, 0.0)
    end

    @testset "minimum_action_path (gMAM): 2D gradient & non-gradient systems" begin
        # 1. 2D gradient double-well: U(x, y) = (x² - 1)²/4 + y²/2
        # Exact barrier ΔU = 1/4, Freidlin–Wentzell quasipotential V = 2ΔU = 0.5
        f_grad(u, p, t) = [u[1] - u[1]^3, -u[2]]
        prob_g = ODEProblem(f_grad, [-1.0, 0.0], (0.0, 1.0))
        res_g = minimum_action_path(
            prob_g, [-1.0, 0.0], [1.0, 0.0]; n_points = 50,
            max_iter = 400
        )
        @test res_g.quasipotential ≈ 0.5 rtol = 2.0e-3
        @test res_g.action ≈ 0.25 rtol = 2.0e-3
        @test res_g.quasipotential ≈ 2.0 * res_g.action
        @test norm(res_g.saddle) < 1.0e-6
        @test size(res_g.path) == (2, 50)
        @test res_g.cumulative_action[1] == 0.0
        @test res_g.cumulative_action[end] ≈ res_g.quasipotential

        # Also test with an off-axis curved initial guess: gMAM relaxes back to the exact instanton
        init_p = hcat(
            [
                [(-1.0 + 2.0 * (k - 1) / 49), 0.6 * sin(π * (k - 1) / 49)]
                    for k in 1:50
            ]...
        )
        res_g2 = minimum_action_path(
            prob_g, [-1.0, 0.0], [1.0, 0.0];
            n_points = 50, max_iter = 400, init_path = init_p
        )
        @test res_g2.quasipotential ≈ 0.5 rtol = 3.0e-3
        @test maximum(abs, res_g2.path[2, :]) < 0.05

        # 2. 2D NON-GRADIENT spiraling double-well with exact orthogonal circulation:
        # f(x, y) = -∇U + f_circ,  f_circ = ω * [y, x - x³],  ⟨-∇U, f_circ⟩ ≡ 0
        # Curl(f) = -3ωx² ≠ 0 (non-gradient, spiraling equilibria & curved instanton!)
        # Yet exact Freidlin–Wentzell theorem gives V = 2ΔU = 0.5!
        ω = 0.8
        f_rot(u, p, t) = [(u[1] - u[1]^3) + ω * u[2], -u[2] + ω * (u[1] - u[1]^3)]
        prob_rot = ODEProblem(f_rot, [-1.0, 0.0], (0.0, 1.0))
        res_rot = minimum_action_path(
            prob_rot, [-1.0, 0.0], [1.0, 0.0];
            n_points = 55, max_iter = 600, tol = 1.0e-7
        )
        @test res_rot.quasipotential ≈ 0.5 rtol = 0.02
        @test norm(res_rot.saddle) < 1.0e-5
        # The optimal instanton MUST curve substantially away from the x-axis (y ≠ 0)
        @test maximum(abs, res_rot.path[2, :]) > 0.1

        # 3. 3D gradient double-well (verifies general n-D support)
        f_3d(u, p, t) = [u[1] - u[1]^3, -u[2], -2.0 * u[3]]
        prob_3d = ODEProblem(f_3d, [-1.0, 0.0, 0.0], (0.0, 1.0))
        res_3d = minimum_action_path(
            prob_3d, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0];
            n_points = 45
        )
        @test res_3d.quasipotential ≈ 0.5 rtol = 3.0e-3
        @test size(res_3d.path) == (3, 45)
    end

    @testset "quasipotential_2d: surface accuracy & gradient–circulatory orthogonality" begin
        # Pure gradient quadratic well: U(x, y) = (x² + 2y²)/2 => V(x, y) = x² + 2y²
        f_quad(u, p, t) = [-u[1], -2.0 * u[2]]
        prob_q = ODEProblem(f_quad, [0.0, 0.0], (0.0, 1.0))
        xs = range(-1.0, 1.0; length = 41)
        ys = range(-1.0, 1.0; length = 41)
        qp = quasipotential_2d(prob_q, [0.0, 0.0], xs, ys; radius = 2)
        V_exact = [x^2 + 2.0 * y^2 for x in xs, y in ys]
        @test qp.V[21, 21] < 1.0e-12
        @test maximum(abs, qp.V .- V_exact) < 0.04
        # For a pure gradient system, circulatory component is near zero in the interior
        interior = 4:38
        circ_mag = [
            hypot(qp.f_circ_x[i, j], qp.f_circ_y[i, j])
                for i in interior, j in interior
        ]
        grad_mag = [
            hypot(qp.f_grad_x[i, j], qp.f_grad_y[i, j])
                for i in interior, j in interior
        ]
        @test median(circ_mag) < 0.05 * median(grad_mag)

        # Non-gradient rotational harmonic oscillator: f(x, y) = [-x - ωy, -y + ωx]
        # Exact V(x, y) = x² + y², f_grad = [-x, -y], f_circ = [-ωy, ωx] (orthogonal!)
        ω = 1.0
        f_osc(u, p, t) = [-u[1] - ω * u[2], -u[2] + ω * u[1]]
        prob_o = ODEProblem(f_osc, [0.0, 0.0], (0.0, 1.0))
        qpo = quasipotential_2d(prob_o, [0.0, 0.0], xs, ys; radius = 3)
        V_osc_exact = [x^2 + y^2 for x in xs, y in ys]
        @test maximum(abs, qpo.V .- V_osc_exact) < 0.06
        # Check f = f_grad + f_circ identity and orthogonality ⟨f_grad, f_circ⟩ ≈ 0
        @test maximum(abs, (qpo.f_grad_x .+ qpo.f_circ_x) .- qpo.fx) < 1.0e-13
        @test maximum(abs, (qpo.f_grad_y .+ qpo.f_circ_y) .- qpo.fy) < 1.0e-13
        cos_angles = Float64[]
        for i in 5:37, j in 5:37
            gn = hypot(qpo.f_grad_x[i, j], qpo.f_grad_y[i, j])
            cn = hypot(qpo.f_circ_x[i, j], qpo.f_circ_y[i, j])
            if gn > 0.2 && cn > 0.2
                push!(
                    cos_angles,
                    abs(
                        qpo.f_grad_x[i, j] * qpo.f_circ_x[i, j] +
                            qpo.f_grad_y[i, j] * qpo.f_circ_y[i, j]
                    ) / (gn * cn)
                )
            end
        end
        @test median(cos_angles) < 0.08
    end
end
