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
    include("test_spatial_ews.jl")
    include("test_decision_interface.jl")
    include("test_closures.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
