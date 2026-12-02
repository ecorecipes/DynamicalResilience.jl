using Aqua

@testset "Aqua.jl quality checks" begin
    Aqua.test_all(DynamicalResilience; ambiguities = false)
    Aqua.test_ambiguities(DynamicalResilience)
end
