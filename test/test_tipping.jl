using Random: Xoshiro
using StochasticDiffEq: EM
using SciMLBase: SDEProblem

@testset "Rate-induced (R-) and noise-induced (N-) tipping" begin
    @testset "R-tipping: exact analytical critical rate r_c = 1.0" begin
        # Non-autonomous moving saddle-node: dx/dt = (x + r*t)² - 1, x(0) = -1.
        # For every frozen parameter λ = -r*t, x*(λ) = λ - 1 is linearly stable (f' = -2).
        # Setting y = x + r*t gives dy/dt = y² - 1 + r:
        #   r < 1 -> tracks moving equilibrium y* = -√(1 - r)
        #   r > 1 -> finite-time escape to +∞ (R-tipping!), exact r_c = 1.0.
        prob_fn(r) = ODEProblem((u, p, t) -> [(u[1] + p * t)^2 - 1.0], [-1.0], (0.0, 25.0),
                                r)
        tipped_pred(u) = !isfinite(u[1]) || u[1] > 0.0

        scan = rate_tipping_scan(prob_fn, [0.2, 0.6, 0.9, 1.1, 1.5];
                                 alg=Tsit5(), tipped_pred=tipped_pred,
                                 abstol=1e-8, reltol=1e-8)
        @test scan.tipped == BitVector([false, false, false, true, true])
        @test scan.critical_rate_bracket == (0.9, 1.1)

        rc = critical_tipping_rate(prob_fn, 0.5, 1.5; alg=Tsit5(),
                                   tipped_pred=tipped_pred, tol=1e-3,
                                   abstol=1e-8, reltol=1e-8)
        @test rc.converged
        @test abs(rc.rate - 1.0) < 0.02
    end

    @testset "R-tipping: Ashwin et al. (2012) finite tanh shift" begin
        # Bounded shift λ(t) = -L * tanh(r * t / L) with L = 4.0:
        # every frozen equilibrium x*(λ) = λ - 1 is linearly stable,
        # slow rates track to x(∞) = -L - 1 = -5, fast rates escape!
        L = 4.0
        prob_fn(r) = ODEProblem((u, p, t) -> [(u[1] + L * tanh(p * t / L))^2 - 1.0],
                                [-1.0], (0.0, 40.0), r)
        tipped_pred(u) = !isfinite(u[1]) || u[1] > -1.0

        scan = rate_tipping_scan(prob_fn, [0.5, 1.0, 1.5, 2.5];
                                 alg=Tsit5(), tipped_pred=tipped_pred)
        @test !scan.tipped[1]
        @test scan.tipped[end]
        @test scan.critical_rate_bracket !== nothing
        lo, hi = scan.critical_rate_bracket
        rc = critical_tipping_rate(prob_fn, lo, hi; alg=Tsit5(),
                                   tipped_pred=tipped_pred, tol=1e-3)
        @test rc.converged
        @test 1.0 < rc.rate < 2.5

        # Unbracketed endpoints return converged = false
        bad = critical_tipping_rate(prob_fn, 0.1, 0.4; alg=Tsit5(), tipped_pred=tipped_pred)
        @test !bad.converged && isnan(bad.rate)
    end

    @testset "N-tipping: escape probability, MFPT & Kramers slope verification" begin
        # Double well dx = (x - x³) dt + σ dW starting at x = 1; barrier ΔU = 0.25, V = 2ΔU = 0.5.
        # Escape defined as crossing past the other well x < -0.5.
        sde = SDEProblem((u, p, t) -> [u[1] - u[1]^3], (u, p, t) -> [1.0], [1.0],
                         (0.0, 40.0))
        sigmas = [0.42, 0.50, 0.62, 0.78]
        res = noise_tipping_probability(sde, sigmas; n_trials=180, alg=EM(),
                                        tipped_pred=u -> u[1] < -0.5,
                                        check_dt=0.2, dt=0.02, adaptive=false,
                                        rng=Xoshiro(1234))

        @test length(res.escape_probability) == length(sigmas)
        @test all(0.0 .<= res.escape_probability .<= 1.0)
        # Higher noise -> strictly higher escape probability (end vs start) and shorter MFPT
        @test res.escape_probability[end] > res.escape_probability[1]
        @test res.mfpt_mle[1] > res.mfpt_mle[end]
        # Kramers slope of log(MFPT_mle) vs 1/σ² approximates V = 2ΔU = 0.5
        @test isfinite(res.kramers_slope)
        @test 0.25 < res.kramers_slope < 0.85
        @test res.kramers_r2 > 0.90

        # Error checks
        @test_throws ArgumentError noise_tipping_probability(sde, Float64[]; alg=EM(),
                                                             tipped_pred=u -> u[1] < 0)
        @test_throws ArgumentError noise_tipping_probability(sde, [-0.1]; alg=EM(),
                                                             tipped_pred=u -> u[1] < 0)
    end
end
