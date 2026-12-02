using JET
using DynamicalResilience
using Test

@testset "JET static analysis" begin
    JET.test_package(DynamicalResilience; target_modules = (DynamicalResilience,), toplevel_logger = nothing)
end
