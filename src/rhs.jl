# Evaluating and differentiating the right-hand side of a SciML problem, in place or not.

# f(u) of the problem at parameters p and time t, as a new vector
function rhs(prob, u::AbstractVector, p, t)
    if isinplace(prob)
        du = similar(u, promote_type(eltype(u), Float64))
        prob.f(du, u, p, t)
        return du
    end
    return collect(prob.f(u, p, t))
end

# Jacobian of f at u by automatic differentiation (analytic `jac` used when the problem has one)
function rhs_jacobian(prob, u::AbstractVector, p, t)
    jac = hasproperty(prob.f, :jac) ? getproperty(prob.f, :jac) : nothing
    if jac !== nothing
        if isinplace(prob)
            J = zeros(length(u), length(u))
            jac(J, u, p, t)
            return J
        end
        return Matrix{Float64}(jac(u, p, t))
    end
    return Matrix{Float64}(ForwardDiff.jacobian(x -> rhs(prob, x, p, t),
                                                Vector{Float64}(u)))
end

residual_norm(prob, u, p, t) = norm(rhs(prob, u, p, t), Inf)

# Construct a SciMLBase.ODEProblem from a plain Julia RHS closure (out-of-place `rhs(u, p, t)`
# or in-place `rhs!(du, u, p, t)`).
function _ode_from_closure(rhs, u0, tspan::Tuple{Real,Real},
                           p=SciMLBase.NullParameters())
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    return ODEProblem(rhs, u0, (t0, t1), p)
end
