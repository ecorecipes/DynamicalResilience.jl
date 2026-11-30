# Generate deterministic validation inputs for DynamicalResilience.jl cross-language tests.
# Run: julia --project=. validation/make_inputs.jl

using JSON
using Random

rng = MersenneTwister(20260401)

# 1. Univariate EWS series (approaching fold: AR(1) and variance increasing)
n_uni = 120
uni = Vector{Float64}(undef, n_uni)
uni[1] = 0.0
for t in 2:n_uni
    phi = 0.25 + 0.65 * (t - 1) / (n_uni - 1)
    sig = 0.10 + 0.25 * (t - 1) / (n_uni - 1)
    uni[t] = phi * uni[t - 1] + sig * randn(rng)
end

# 2. Kendall tau with ties
kx = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0]
ky = [1.5, 2.0, 3.0, 2.0, 4.5, 4.5, 6.0, 5.0, 7.5, 9.0]

# 3. Multivariate EWS series (100 x 3 coupled VAR(1) approaching instability)
T_multi = 100
n_sp = 3
X_multi = zeros(Float64, T_multi, n_sp)
A_base = [0.50 0.15 0.05;
          0.10 0.45 0.12;
          0.05 0.10 0.40]
for t in 2:T_multi
    scale = 0.65 + 0.55 * (t - 1) / (T_multi - 1)
    sig = 0.08 + 0.12 * (t - 1) / (T_multi - 1)
    X_multi[t, :] = (scale .* A_base) * X_multi[t - 1, :] .+ sig .* randn(rng, n_sp)
end

# 4. Spatial EWS snapshots (5 x 16 x 16 fields with increasing spatial correlation)
nr, nc = 16, 16
n_snaps = 5
snapshots = Vector{Vector{Vector{Float64}}}(undef, n_snaps)
for s in 1:n_snaps
    Z = randn(rng, nr, nc)
    # Apply s-1 diffusive smoothing passes to induce spatial correlation & reddening
    n_pass = (s - 1) * 3
    for _ in 1:n_pass
        Z_new = copy(Z)
        for j in 1:nc, i in 1:nr
            ip = i == nr ? 1 : i + 1
            im = i == 1 ? nr : i - 1
            jp = j == nc ? 1 : j + 1
            jm = j == 1 ? nc : j - 1
            Z_new[i, j] = 0.4 * Z[i, j] + 0.15 * (Z[ip, j] + Z[im, j] + Z[i, jp] + Z[i, jm])
        end
        Z = Z_new
    end
    # Amplify variance slightly across snapshots to mimic critical slowing down
    Z .*= (1.0 + 0.4 * (s - 1))
    snapshots[s] = [[Z[i, j] for j in 1:nc] for i in 1:nr]
end

payload = Dict("univariate_ews" => Dict("t" => collect(1:n_uni),
                                        "x" => uni,
                                        "window" => 60,
                                        "winsize_pct" => 50),
               "kendall_ties" => Dict("x" => kx,
                                      "y" => ky),
               "multivariate_ews" => Dict("t" => collect(1:T_multi),
                                          "X" => [[X_multi[t, j] for j in 1:n_sp] for t in 1:T_multi],
                                          "window" => 50,
                                          "winsize_pct" => 50),
               "spatial_ews" => Dict("nr" => nr,
                                     "nc" => nc,
                                     "low_freq_frac" => 0.25,
                                     "snapshots" => snapshots),
               "may_grazing" => Dict("r" => 1.0,
                                     "h" => 1.0,
                                     "K_potential" => 10.0,
                                     "c_potential" => 2.1,
                                     "K_fold_grid" => [6.0, 7.0, 8.0, 9.0, 10.0, 12.0]),
               "quasipotential" => Dict("rotational_omega" => 0.8,
                                        "nolting_abbott" => Dict("alpha" => 1.54,
                                                                 "beta" => 1.0143,
                                                                 "gamma" => 1.0,
                                                                 "kappa" => 1.0,
                                                                 "mu" => 0.19,
                                                                 "nu" => 0.03)))

out_dir = joinpath(@__DIR__, "..", "test", "fixtures", "validation")
mkpath(out_dir)
out_path = joinpath(out_dir, "shared_inputs.json")
open(out_path, "w") do io
    return JSON.print(io, payload, 2)
end
println("Wrote ", out_path)
