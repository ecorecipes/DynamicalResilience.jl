using DynamicalResilience
using LinearAlgebra
using OrdinaryDiffEqTsit5: Tsit5
using SciMLBase: ODEProblem
using Test

@testset "DynamicalResilience" begin
    include("test_steady.jl")
    include("test_reproduction.jl")
    include("test_periodic.jl")
    include("test_continuation.jl")
    include("test_maps.jl")
    include("test_draws.jl")
    include("test_simulation.jl")
    include("test_decision_interface.jl")
end
