"""
    DynamicalResilience

Resilience of dynamical systems written as SciML problems: steady states, the basic
reproduction number by the next-generation method, period maps and Floquet multipliers of
forced systems and of any map, 1D and 2D bifurcation continuation (fold, cusp and Hopf
curves), 1D potentials and Freidlin–Wentzell quasipotentials (gMAM and 2D ordered upwind),
rate-induced (R-) and noise-induced (N-) tipping, the distribution of resilience metrics over
parameter draws, and simulation-based, spatial, and multivariate early-warning indicators on
SciML's integrator interface.

Results are the operator types of [ResilienceCore.jl](https://github.com/ecorecipes/ResilienceCore.jl)
(`ContinuousJacobian`, `DiscreteJacobian`), so every ResilienceCore metric applies to them.
No ODE solver is a dependency: functions that integrate take the algorithm as `alg`.
"""
module DynamicalResilience

using EcologicalInterfaces: EcologicalInterfaces, NoIntervention, no_intervention
using ForwardDiff: ForwardDiff
using LinearAlgebra: I, Symmetric, UniformScaling, cholesky, det, dot, eigen, eigvals, inv, kron, norm, pinv, svd
using ResilienceCore: ResilienceCore, ContinuousJacobian, DiscreteJacobian, linearise, resilience, reactivity,
    isstable
using Random: Random, AbstractRNG, MersenneTwister
using SciMLBase: SciMLBase, ODEProblem, isinplace, remake
using Statistics: mean, median, quantile

export steady_state, reproduction_number, period_map_jacobian, periodic_orbit, resilience_along,
    leading_eigenvalue, map_jacobian, fixed_point, metrics_over
export recovery, basin_stability, clopper_pearson_ci, directional_shock_threshold,
    trace_separatrix_2d, early_warning, ramped_series
export potential_1d, kramers_escape_time, minimum_action_path,
    multistart_minimum_action_path, action_sensitivity, quasipotential_2d
export rate_tipping_scan, critical_tipping_rate, noise_tipping_probability
export solve_lyapunov, regional_storage_certificate, moving_tube_certificate,
    verify_order_interval, verify_barrier_certificate, pool_port_contract
export schur_pool_fold, boundary_permanence_check, fold_inversion_diagnostic,
    certified_design_select
export fold_curve_2d, cusp_point, hopf_curve_2d
export kendall_tau, spatial_ews, multivariate_ews
export IrregularEWSResult, irregular_ews, DebiasedEWSResult, debiased_ews,
    ews_blackwell_channel
export ResilienceDecisionProblem, ResilienceEvaluation, ResilienceDrawEnsemble, resilience_outcome
# re-exported from ResilienceCore, so that `using DynamicalResilience` is enough for the common case
export linearise, resilience, reactivity, isstable, ContinuousJacobian, DiscreteJacobian

include("rhs.jl")
include("maps.jl")
include("steady.jl")
include("reproduction.jl")
include("periodic.jl")
include("continuation.jl")
include("continuation2d.jl")
include("draws.jl")
include("simulation.jl")
include("quasipotential.jl")
include("tipping.jl")
include("certificates.jl")
include("composition.jl")
include("spatial_ews.jl")
include("ews_noisy.jl")
include("decision_interface.jl")

end
