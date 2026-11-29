using EcologicalInterfaces
using Random: Xoshiro
using SciMLBase: SciMLBase, DiscreteProblem, EnsembleSerial, ODEProblem

@testset "EcologicalInterfaces bridge" begin
    @testset "steady_state mode: with_parameters, apply_action, simulate, outcome" begin
        f(u, p, t) = [p.r * u[1] * (1 - u[1] / p.K) - p.h * u[1]]
        base_prob = ODEProblem(f, [2.0], (0.0, 10.0), (r = 1.0, K = 10.0, h = 0.0))
        rdp = ResilienceDecisionProblem(base_prob; u0 = [5.0])

        # with_parameters must not mutate original problem
        p1 = EcologicalInterfaces.with_parameters(rdp, (r = 2.0, K = 8.0))
        @test rdp.prob.p == (r = 1.0, K = 10.0, h = 0.0)
        @test p1.prob.p == (r = 2.0, K = 8.0, h = 0.0)

        # apply_action: NoIntervention, nothing, NamedTuple, callable
        @test EcologicalInterfaces.apply_action(p1, no_intervention) === p1
        @test EcologicalInterfaces.apply_action(p1, nothing) === p1
        p_harvest = EcologicalInterfaces.apply_action(p1, (h = 0.5,))
        @test p1.prob.p.h == 0.0
        @test p_harvest.prob.p == (r = 2.0, K = 8.0, h = 0.5)
        p_fn = EcologicalInterfaces.apply_action(p1, pr -> SciMLBase.remake(pr; p = merge(pr.p, (h = 1.0,))))
        @test p_fn.prob.p.h == 1.0

        # simulate & outcome
        ev0 = EcologicalInterfaces.simulate(p1; rng = Xoshiro(1))
        o0 = EcologicalInterfaces.outcome(p1, ev0)
        @test o0 == EcologicalInterfaces.outcome(ev0)
        @test o0 == resilience_outcome(ev0)
        @test o0.converged == 1.0
        @test o0.stable == 1.0
        @test o0.resilience ≈ 2.0
        @test o0.reactivity ≈ -2.0
        @test o0.equilibrium_norm ≈ 8.0

        # harvesting lowers resilience from r to r - h
        ev_h = EcologicalInterfaces.simulate(p_harvest; rng = Xoshiro(1))
        o_h = EcologicalInterfaces.outcome(p_harvest, ev_h)
        @test o_h.resilience ≈ 1.5
        @test o_h.equilibrium_norm ≈ 8.0 * (1 - 0.5 / 2.0)

        # custom outcome_fn
        rdp_custom = ResilienceDecisionProblem(base_prob; u0 = [5.0],
                                               outcome_fn = (ev, prob) -> (res = ev.metrics.resilience,
                                                                           harvest = prob.prob.p.h))
        ev_c = EcologicalInterfaces.simulate(EcologicalInterfaces.apply_action(rdp_custom, (h = 0.2,));
                                             rng = Xoshiro(2))
        o_c = EcologicalInterfaces.outcome(EcologicalInterfaces.apply_action(rdp_custom, (h = 0.2,)), ev_c)
        @test o_c.res ≈ 0.8
        @test o_c.harvest == 0.2
    end

    @testset "reproduction_number mode" begin
        # SIR ODE: dS = -βSI, dI = βSI - γI
        sir(u, p, t) = [-p.β * u[1] * u[2], p.β * u[1] * u[2] - p.γ * u[2]]
        prob = ODEProblem(sir, [1.0, 0.0], (0.0, 10.0), (β = 0.6, γ = 0.2))
        rdp = ResilienceDecisionProblem(
            prob;
            mode = :reproduction_number,
            infected = [2],
            new_infections = (u, p, t) -> [p.β * u[1] * u[2]],
        )
        o_base = EcologicalInterfaces.outcome(rdp, EcologicalInterfaces.simulate(rdp; rng = Xoshiro(1)))
        @test o_base.R0 ≈ 3.0
        @test o_base.epidemic == 1.0

        # intervention reduces transmission β below threshold
        rdp_ctrl = EcologicalInterfaces.apply_action(rdp, (β = 0.1,))
        o_ctrl = EcologicalInterfaces.outcome(rdp_ctrl, EcologicalInterfaces.simulate(rdp_ctrl; rng = Xoshiro(1)))
        @test o_ctrl.R0 ≈ 0.5
        @test o_ctrl.epidemic == 0.0
    end

    @testset "recovery and basin_stability modes" begin
        f(u, p, t) = [-p.a * u[1]]
        prob = ODEProblem(f, [0.0], (0.0, 20.0), (a = 1.0,))
        rdp_rec = ResilienceDecisionProblem(
            prob;
            mode = :recovery,
            alg = Tsit5(),
            perturb = (u, rng) -> u .+ [0.05],
            interval = 0.1,
            horizon = 15.0,
            abstol = 1e-10,
            reltol = 1e-10,
        )
        rdp_rec2 = EcologicalInterfaces.with_parameters(rdp_rec, (a = 2.0,))
        o_rec = EcologicalInterfaces.outcome(rdp_rec2, EcologicalInterfaces.simulate(rdp_rec2; rng = Xoshiro(42)))
        @test o_rec.succeeded == 1.0
        @test o_rec.recovered == 1.0
        @test o_rec.return_rate ≈ 2.0 rtol = 1e-2

        prob_bs = ODEProblem((u, p, t) -> [p.a * u[1] - u[1]^3], [1.0], (0.0, 20.0), (a = 1.0,))
        rdp_bs = ResilienceDecisionProblem(
            prob_bs;
            mode = :basin_stability,
            alg = Tsit5(),
            sample_perturbation = (u, rng) -> u .+ (4rand(rng) - 3),
            returned = u -> abs(u[1] - 1) < 0.05,
            trajectories = 80,
            ensemble = EnsembleSerial(),
        )
        o_bs1 = EcologicalInterfaces.outcome(rdp_bs, EcologicalInterfaces.simulate(rdp_bs; rng = Xoshiro(7)))
        o_bs2 = EcologicalInterfaces.outcome(rdp_bs, EcologicalInterfaces.simulate(rdp_bs; rng = Xoshiro(7)))
        @test o_bs1 == o_bs2
        @test 0.0 <= o_bs1.basin_stability <= 1.0
        @test o_bs1.failed == 0.0
    end

    @testset "ResilienceDrawEnsemble and resilience_outcome" begin
        draws = [(r = r, K = 10.0) for r in (0.5, 1.0, 1.5, 2.0)]
        build(d) = ODEProblem((u, p, t) -> [p.r * u[1] * (1 - u[1] / p.K)], [8.0], (0.0, 1.0), d)
        res = metrics_over(build, draws)
        ens = ResilienceDrawEnsemble(res; draws = draws)

        pd = EcologicalInterfaces.parameter_draws(ens)
        w = EcologicalInterfaces.draw_weights(ens)
        @test pd.r == [0.5, 1.0, 1.5, 2.0]
        @test pd.resilience ≈ [0.5, 1.0, 1.5, 2.0]
        @test length(w) == 4 && all(x -> x ≈ 0.25, w) && sum(w) ≈ 1.0

        ens_w = ResilienceDrawEnsemble(res; draws = draws, weights = [1.0, 2.0, 3.0, 4.0])
        @test EcologicalInterfaces.draw_weights(ens_w) ≈ [0.1, 0.2, 0.3, 0.4]

        o_ens = EcologicalInterfaces.outcome(ens)
        @test o_ens == resilience_outcome(res)
        @test o_ens.mean_resilience ≈ 1.25
        @test o_ens.median_resilience ≈ 1.25
        @test o_ens.fraction_converged == 1.0
        @test o_ens.fraction_stable == 1.0
        @test o_ens.n == 4.0

        # resilience_outcome on Jacobian operator
        J = linearise(build(draws[2]), [10.0])
        o_J = resilience_outcome(J)
        @test o_J.resilience ≈ 1.0
        @test o_J.reactivity ≈ -1.0
        @test o_J.stable == 1.0

        # Invalid mode error
        @test_throws ArgumentError ResilienceDecisionProblem(build(draws[1]); mode = :bogus)
    end
end
