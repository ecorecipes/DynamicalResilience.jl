using DynamicalResilience
using LinearAlgebra
using OrdinaryDiffEqTsit5: Tsit5
using SciMLBase: SciMLBase, ODEProblem
using Statistics: median
using Test

@testset "DynamicalResilience" begin
    include("test_steady.jl")
    include("test_reproduction.jl")
    include("test_periodic.jl")
    include("test_continuation.jl")
    include("test_continuation2d.jl")
    include("test_maps.jl")
    include("test_draws.jl")
    include("test_simulation.jl")
    include("test_quasipotential.jl")
    include("test_tipping.jl")
    include("test_certificates.jl")
    include("test_spatial_ews.jl")
    include("test_ews_noisy.jl")
    include("test_p0_p1.jl")
    include("test_decision_interface.jl")
    # Stub test BEFORE loading DecisionAnalysis weak dependency
    @testset "DecisionAnalysis extension stub before loading" begin
        @test_throws ArgumentError ews_blackwell_channel([0.1, 0.2], [0.8, 0.9])
    end
    include("test_decision_analysis_ext.jl")
    include("test_closures.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
