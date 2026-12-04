using DecisionAnalysis: DecisionAnalysis
using Random: Xoshiro

@testset "DecisionAnalysis extension: ews_blackwell_channel" begin
    rng = Xoshiro(202612)
    # Clean EWS indicator distributions: strong separation between safe vs near-tipping regimes
    safe_clean = 0.25 .+ 0.12 .* randn(rng, 400)
    tip_clean = 0.78 .+ 0.12 .* randn(rng, 400)

    # Heavy observation-noise EWS scores: attenuated separation
    safe_noisy = 0.25 .+ 0.45 .* randn(rng, 400)
    tip_noisy = 0.55 .+ 0.45 .* randn(rng, 400)

    ch_clean = ews_blackwell_channel(safe_clean, tip_clean; n_bins = 4, cost = 1.5)
    @test ch_clean.experiment isa DecisionAnalysis.Experiment
    @test ch_clean.experiment.states == [:safe, :near_tipping]
    @test ch_clean.experiment.signals == [:bin_1, :bin_2, :bin_3, :bin_4]
    @test ch_clean.experiment.cost == 1.5
    @test length(ch_clean.bin_edges) == 5
    @test ch_clean.bin_edges[1] == -Inf && ch_clean.bin_edges[end] == Inf
    @test issorted(ch_clean.bin_edges)
    @test size(ch_clean.counts) == (4, 2)
    @test sum(ch_clean.counts[:, 1]) == 400
    @test sum(ch_clean.counts[:, 2]) == 400
    @test sum(ch_clean.experiment.likelihood[:, 1]) ≈ 1.0 atol = 1.0e-12
    @test sum(ch_clean.experiment.likelihood[:, 2]) ≈ 1.0 atol = 1.0e-12
    @test ch_clean.deficiency === nothing
    @test ch_clean.is_garbling === nothing

    # Self-comparison yields zero deficiency and is_garbling == true
    ch_self = ews_blackwell_channel(
        safe_clean, tip_clean; n_bins = 4, ref_channel = ch_clean.experiment
    )
    @test ch_self.deficiency ≈ 0.0 atol = 1.0e-10
    @test ch_self.is_garbling

    # Noisy EWS channel vs clean reference: positive Blackwell deficiency & garbling!
    ch_noisy = ews_blackwell_channel(
        safe_noisy, tip_noisy; n_bins = 4, ref_channel = ch_clean
    )
    @test ch_noisy.experiment isa DecisionAnalysis.Experiment
    @test ch_noisy.deficiency > 0.1
    @test ch_noisy.is_garbling

    # Clean channel dominates noisy channel in EVSI on a tipping-management DecisionProblem
    payoffs = DecisionAnalysis.PayoffTable(
        [:business_as_usual, :precautionary_action],
        [:safe, :near_tipping],
        [10.0 -50.0; 4.0 -5.0]
    )
    dp = DecisionAnalysis.DecisionProblem(
        payoffs, DecisionAnalysis.FiniteBelief([:safe, :near_tipping], [0.7, 0.3])
    )
    evsi_clean = DecisionAnalysis.evsi(dp, ch_clean.experiment)
    evsi_noisy = DecisionAnalysis.evsi(dp, ch_noisy.experiment)
    @test evsi_clean > evsi_noisy >= 0.0

    # Custom states & pseudocount smoothing
    ch_smooth = ews_blackwell_channel(
        safe_clean, tip_clean; n_bins = 5, states = [:healthy, :critical],
        pseudocount = 0.5
    )
    @test ch_smooth.experiment.states == [:healthy, :critical]
    @test size(ch_smooth.experiment.likelihood) == (5, 2)
    @test all(>(0.0), ch_smooth.experiment.likelihood)

    # Validation guards
    @test_throws ArgumentError ews_blackwell_channel(Float64[], tip_clean)
    @test_throws ArgumentError ews_blackwell_channel(safe_clean, tip_clean; n_bins = 1)
    @test_throws ArgumentError ews_blackwell_channel(safe_clean, tip_clean; states = [:a, :a])
    @test_throws ArgumentError ews_blackwell_channel(safe_clean, tip_clean; pseudocount = -1.0)
    @test_throws ArgumentError ews_blackwell_channel(safe_clean, tip_clean; ref_channel = 42)
end
