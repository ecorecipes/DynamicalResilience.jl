using JSON

@testset "Cross-language validation (R EWSmethods & Python SciPy)" begin
    fix_dir = joinpath(@__DIR__, "fixtures", "validation")
    inp = JSON.parsefile(joinpath(fix_dir, "shared_inputs.json"))
    rref = JSON.parsefile(joinpath(fix_dir, "r_ews_reference.json"))
    pref = JSON.parsefile(joinpath(fix_dir, "py_resilience_reference.json"))

    function _jmat_float(rows)
        nr, nc = length(rows), length(rows[1])
        M = Matrix{Float64}(undef, nr, nc)
        for i in 1:nr, j in 1:nc
            M[i, j] = Float64(rows[i][j])
        end
        return M
    end

    @testset "Fixture provenance" begin
        @test rref["provenance"]["EWSmethods"] == "1.3.4"
        @test pref["provenance"]["numpy"] == "2.0.2"
        @test pref["provenance"]["scipy"] == "1.13.1"
    end

    @testset "R stats::cor(..., method='kendall') with ties" begin
        kx = Float64.(inp["kendall_ties"]["x"])
        ky = Float64.(inp["kendall_ties"]["y"])
        @test kendall_tau(kx, ky) ≈ rref["kendall_ties"]["tau"] atol = 1.0e-12
    end

    @testset "R EWSmethods::uniEWS vs early_warning" begin
        x = Float64.(inp["univariate_ews"]["x"])
        t = Float64.(inp["univariate_ews"]["t"])
        w = Int(inp["univariate_ews"]["window"])
        ew = early_warning(x; t = t, window = w, detrend = :none)
        ru = rref["uniEWS"]

        @test ew.t ≈ Float64.(ru["time"]) atol = 1.0e-12
        @test ew.ac1 ≈ Float64.(ru["ar1"]) atol = 1.0e-10
        @test sqrt.(ew.variance) ≈ Float64.(ru["sd"]) atol = 1.0e-10
        @test ew.variance ≈ Float64.(ru["variance"]) atol = 1.0e-10
        @test ew.tau_ac1 ≈ Float64(ru["tau_ar1"]) atol = 1.0e-10
        @test ew.tau_variance ≈ Float64(ru["tau_variance"]) atol = 1.0e-10
    end

    @testset "R EWSmethods::multiEWS vs multivariate_ews" begin
        X = _jmat_float(inp["multivariate_ews"]["X"])
        t = Float64.(inp["multivariate_ews"]["t"])
        w = Int(inp["multivariate_ews"]["window"])
        me = multivariate_ews(X; t = t, window = w, detrend = :none)
        rm = rref["multiEWS"]

        @test me.t ≈ Float64.(rm["time"]) atol = 1.0e-12
        @test me.mean_ar1 ≈ Float64.(rm["mean_ar1"]) atol = 1.0e-10
        @test me.mean_sd ≈ Float64.(rm["mean_sd"]) atol = 1.0e-10
        @test me.max_cor_eig ≈ Float64.(rm["max_cor_eig"]) atol = 1.0e-10
        @test me.max_cov_eig ≈ Float64.(rm["max_cov_eig"]) atol = 1.0e-10
        @test me.total_variance ≈ Float64.(rm["total_variance"]) atol = 1.0e-10
        @test me.max_ar1_eig ≈ Float64.(rm["max_ar1_eig"]) atol = 1.0e-9
        @test me.tau_mean_ar1 ≈ Float64(rm["tau_mean_ar1"]) atol = 1.0e-10
        @test me.tau_mean_sd ≈ Float64(rm["tau_mean_sd"]) atol = 1.0e-10
        @test me.tau_max_cor_eig ≈ Float64(rm["tau_max_cor_eig"]) atol = 1.0e-10
        @test me.tau_max_cov_eig ≈ Float64(rm["tau_max_cov_eig"]) atol = 1.0e-10
        @test me.tau_max_ar1_eig ≈ Float64(rm["tau_max_ar1_eig"]) atol = 1.0e-9
        @test me.tau_total_variance ≈ Float64(rm["tau_total_variance"]) atol = 1.0e-10
    end

    @testset "Python SciPy: 1D May (1977) potential & Kramers barrier" begin
        mg = inp["may_grazing"]
        pm = pref["may_potential_1d"]
        f_may(u, p, t) = [p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)]
        prob = ODEProblem(
            f_may, [5.0], (0.0, 1.0),
            (
                r = Float64(mg["r"]), h = Float64(mg["h"]),
                K = Float64(mg["K_potential"]), c = Float64(mg["c_potential"]),
            )
        )
        pot = potential_1d(prob, (0.01, 10.0); n = 600, sigma = Float64(pm["sigma_ref"]))

        @test length(pot.attractors) == 2
        @test length(pot.saddles) == 1
        @test pot.attractors[1].x ≈ Float64(pm["x_low"]) atol = 1.0e-10
        @test pot.saddles[1].x ≈ Float64(pm["x_saddle"]) atol = 1.0e-10
        @test pot.attractors[2].x ≈ Float64(pm["x_high"]) atol = 1.0e-10
        b_low = first(filter(b -> b.direction === :right, pot.barriers))
        b_high = first(filter(b -> b.direction === :left, pot.barriers))
        @test b_low.barrier ≈ Float64(pm["barrier_low"]) atol = 1.0e-8
        @test b_high.barrier ≈ Float64(pm["barrier_high"]) atol = 1.0e-8
        @test b_high.quasipotential ≈ Float64(pm["quasipotential_high"]) atol = 1.0e-8
        @test b_high.kramers_prefactor ≈ Float64(pm["kramers_prefactor_high"]) atol = 1.0e-8
        @test b_high.kramers_time ≈ Float64(pm["kramers_time_high"]) rtol = 1.0e-6
    end

    @testset "Python SciPy: May (1977) 2D fold curves & exact cusp" begin
        mg = inp["may_grazing"]
        pf = pref["may_fold_2d"]
        f_may(u, p, t) = [p.r * u[1] * (1.0 - u[1] / p.K) - p.c * u[1]^2 / (u[1]^2 + p.h^2)]
        prob = ODEProblem(
            f_may, [3.0], (0.0, 1.0),
            (r = Float64(mg["r"]), h = Float64(mg["h"]), c = 2.0, K = 6.0)
        )
        K_grid = Float64.(pf["K_grid"])

        fc_hi = fold_curve_2d(
            prob, :c, :K, [Float64(pf["upper_fold_x"][1]) + 0.1], K_grid;
            p1_init = Float64(pf["upper_fold_c"][1])
        )
        fc_lo = fold_curve_2d(
            prob, :c, :K, [Float64(pf["lower_fold_x"][1]) - 0.05], K_grid;
            p1_init = Float64(pf["lower_fold_c"][1])
        )
        @test all(fc_hi.converged) && all(fc_lo.converged)
        @test fc_hi.p1 ≈ Float64.(pf["upper_fold_c"]) atol = 1.0e-9
        @test [u[1] for u in fc_hi.u] ≈ Float64.(pf["upper_fold_x"]) atol = 1.0e-9
        @test fc_lo.p1 ≈ Float64.(pf["lower_fold_c"]) atol = 1.0e-9
        @test [u[1] for u in fc_lo.u] ≈ Float64.(pf["lower_fold_x"]) atol = 1.0e-9

        cp = cusp_point(prob, :c, :K, [1.8]; p1_init = 1.5, p2_init = 5.5)
        @test cp.converged
        @test cp.p2 ≈ Float64(pf["cusp_K"]) atol = 1.0e-9
        @test cp.p1 ≈ Float64(pf["cusp_c"]) atol = 1.0e-9
        @test cp.u[1] ≈ Float64(pf["cusp_x"]) atol = 1.0e-9
    end

    @testset "Python SciPy: 2D gradient & non-gradient gMAM quasipotentials" begin
        pq = pref["quasipotential_2d"]
        # Gradient double well
        prob_g = ODEProblem((u, p, t) -> [u[1] - u[1]^3, -u[2]], [-1.0, 0.0], (0.0, 1.0))
        res_g = minimum_action_path(prob_g, [-1.0, 0.0], [1.0, 0.0]; n_points = 50)
        @test res_g.quasipotential ≈ Float64(pq["gradient_double_well_V"]) rtol = 2.0e-3

        # Rotational non-gradient double well (exact analytical V = 0.5)
        ω = Float64(pq["rotational_double_well_omega"])
        prob_r = ODEProblem(
            (u, p, t) -> [
                (u[1] - u[1]^3) + ω * u[2],
                -u[2] + ω * (u[1] - u[1]^3),
            ],
            [-1.0, 0.0], (0.0, 1.0)
        )
        res_r = minimum_action_path(
            prob_r, [-1.0, 0.0], [1.0, 0.0]; n_points = 55,
            max_iter = 600
        )
        @test res_r.quasipotential ≈ Float64(pq["rotational_double_well_V"]) rtol = 0.02

        # Asymmetric non-gradient bistable 2D competition vs independent SciPy BFGS gMAM
        f_na(u, p, t) = [
            u[1] * (1.0 - u[1] - 1.8 * u[2]) + 0.02,
            u[2] * (1.0 - u[2] - 1.6 * u[1]) + 0.03,
        ]
        prob_na = ODEProblem(f_na, [1.0, 0.02], (0.0, 1.0))
        eq1 = Float64.(pq["asymmetric_nongrad_eq1"])
        eq2 = Float64.(pq["asymmetric_nongrad_eq2"])
        res_12 = minimum_action_path(prob_na, eq1, eq2; n_points = 50, max_iter = 500)
        res_21 = minimum_action_path(prob_na, eq2, eq1; n_points = 50, max_iter = 500)
        @test res_12.quasipotential ≈ Float64(pq["asymmetric_nongrad_V_12"]) rtol = 0.02
        @test res_21.quasipotential ≈ Float64(pq["asymmetric_nongrad_V_21"]) rtol = 0.02
        # Asymmetric barriers (non-gradient system has unequal forward vs backward transition barriers!)
        @test abs(res_12.quasipotential - res_21.quasipotential) > 1.0e-3
    end

    @testset "Python SciPy: spatial_ews (variance, skewness, Moran's I, 2D FFT, Kendall τ)" begin
        snaps = [_jmat_float(s) for s in inp["spatial_ews"]["snapshots"]]
        lff = Float64(inp["spatial_ews"]["low_freq_frac"])
        ps = pref["spatial_ews"]

        sp_open = spatial_ews(snaps; periodic = false, low_freq_frac = lff)
        sp_per = spatial_ews(snaps; periodic = true, low_freq_frac = lff)

        @test sp_open.variance ≈ Float64.(ps["variance"]) atol = 1.0e-11
        @test sp_open.skewness ≈ Float64.(ps["skewness"]) atol = 1.0e-11
        @test sp_open.moran_i ≈ Float64.(ps["moran_i_open"]) atol = 1.0e-11
        @test sp_per.moran_i ≈ Float64.(ps["moran_i_periodic"]) atol = 1.0e-11
        @test sp_open.dft_low_freq_ratio ≈ Float64.(ps["dft_low_freq_ratio"]) atol = 1.0e-11
        @test sp_open.tau_variance ≈ Float64(ps["tau_variance"]) atol = 1.0e-12
        @test sp_open.tau_skewness ≈ Float64(ps["tau_skewness"]) atol = 1.0e-12
        @test sp_open.tau_moran_i ≈ Float64(ps["tau_moran_i_open"]) atol = 1.0e-12
        @test sp_per.tau_moran_i ≈ Float64(ps["tau_moran_i_periodic"]) atol = 1.0e-12
        @test sp_open.tau_dft_ratio ≈ Float64(ps["tau_dft_ratio"]) atol = 1.0e-12
    end
end
