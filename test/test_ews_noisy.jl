using Random: Xoshiro
using Statistics: mean

@testset "Irregular-sampling & observation-noise debiased EWS" begin
    # 1. Exact Python scipy.optimize.minimize_scalar parity on deterministic irregular fixture
    times_fix = [0.0, 0.3, 0.8, 1.0, 1.7, 2.2, 2.5, 3.3, 3.8, 4.1, 4.9, 5.4]
    vals_fix = [1.2, 0.9, 0.5, 0.6, 0.1, -0.3, -0.5, -0.7, -0.4, -0.2, 0.2, 0.6]
    ir_fix = irregular_ews(times_fix, vals_fix; window = 5.4, step = 1.0, min_points = 8)
    @test ir_fix isa IrregularEWSResult
    @test length(ir_fix.t) == 1
    @test ir_fix.dt_ref ≈ 0.5 atol = 1.0e-12
    @test ir_fix.ac1_ou[1] ≈ 0.706032429167365 atol = 1.0e-12
    @test ir_fix.recovery_rate[1] ≈ 0.6961882177579811 atol = 1.0e-12
    @test ir_fix.variance[1] ≈ 0.360606060606061 atol = 1.0e-12
    @test ir_fix.skewness[1] ≈ 0.182895837633553 atol = 1.0e-12
    @test ir_fix.n_points[1] == 12
    @test -1.0 <= ir_fix.ac1_kernel[1] <= 1.0

    # 2. Regular grid reduces OU NLLS estimator to exact AR(1) OLS estimate
    rng = Xoshiro(202604)
    n_reg = 400
    phi_true = 0.82
    x_reg = zeros(n_reg)
    for i in 2:n_reg
        x_reg[i] = phi_true * x_reg[i - 1] + 0.3 * randn(rng)
    end
    t_reg = collect(1.0:1.0:n_reg)
    ir_reg = irregular_ews(t_reg, x_reg; window = 399.0, step = 10.0, min_points = 10)
    c_reg = x_reg .- mean(x_reg)
    phi_ols = sum(c_reg[i] * c_reg[i + 1] for i in 1:(n_reg - 1)) /
        sum(c_reg[i]^2 for i in 1:(n_reg - 1))
    @test ir_reg.ac1_ou[1] ≈ clamp(phi_ols, 0.0, 1.0) atol = 1.0e-10
    @test abs(ir_reg.ac1_ou[1] - phi_true) < 0.06
    @test abs(ir_reg.recovery_rate[1] - (-log(phi_true))) < 0.08

    # 3. Irregularly sampled OU process approaching critical slowing down (lambda: 1.5 -> 0.08)
    rng_csd = Xoshiro(7412)
    t_irr = Float64[0.0]
    while t_irr[end] < 180.0
        # Jittered irregular intervals (Exp-like mixture in [0.05, 0.9])
        dt_i = 0.08 + 0.35 * (-log(1.0 - 0.9 * rand(rng_csd)))
        push!(t_irr, t_irr[end] + dt_i)
    end
    x_irr = zeros(length(t_irr))
    sigma_proc = 0.5
    for i in 2:length(t_irr)
        dt_i = t_irr[i] - t_irr[i - 1]
        frac = t_irr[i] / t_irr[end]
        lam_t = 1.5 * (1.0 - frac) + 0.08 * frac
        phi_i = exp(-lam_t * dt_i)
        sd_i = sqrt((sigma_proc^2 / (2.0 * lam_t)) * (1.0 - phi_i^2))
        x_irr[i] = phi_i * x_irr[i - 1] + sd_i * randn(rng_csd)
    end
    ir_csd = irregular_ews(t_irr, x_irr; window = 45.0, step = 3.0, min_points = 15)
    @test length(ir_csd.t) >= 30
    @test all(x -> x >= 15, ir_csd.n_points)
    @test ir_csd.tau_variance > 0.5
    @test ir_csd.tau_ac1_ou > 0.5
    @test ir_csd.tau_recovery_rate < -0.5
    @test ir_csd.tau_ac1_kernel > 0.3
    # Detrending modes work cleanly
    ir_lin = irregular_ews(
        t_irr, x_irr .+ 0.05 .* t_irr; window = 45.0, step = 10.0,
        min_points = 15, detrend = :linear
    )
    ir_gau = irregular_ews(
        t_irr, x_irr .+ 0.5 .* sin.(0.05 .* t_irr); window = 45.0, step = 10.0,
        min_points = 15, detrend = :gaussian, bandwidth = 0.15
    )
    @test ir_lin.tau_ac1_ou > 0.3
    @test ir_gau.tau_ac1_ou > 0.2

    # Validation guards for irregular_ews
    @test_throws ArgumentError irregular_ews([0.0, 2.0, 1.0, 3.0, 4.0], zeros(5); window = 2.0, min_points = 4)
    @test_throws ArgumentError irregular_ews(times_fix, vals_fix[1:5]; window = 2.0)
    @test_throws ArgumentError irregular_ews(times_fix, vals_fix; window = 0.0)
    @test_throws ArgumentError irregular_ews(times_fix, vals_fix; window = 2.0, min_points = 2)
    @test_throws ArgumentError irregular_ews(times_fix, vals_fix; window = 2.0, detrend = :bad)

    # 4. Observation-noise debiased EWS: exact zero-noise equivalence with early_warning
    ew0 = early_warning(x_reg; window = 30, detrend = :none)
    deb0 = debiased_ews(x_reg, 0.0; window = 30, step = 1, detrend = :none)
    @test deb0 isa DebiasedEWSResult
    @test deb0.variance_raw ≈ ew0.variance atol = 1.0e-12
    @test deb0.variance_debiased ≈ ew0.variance atol = 1.0e-12
    @test deb0.ac1_raw ≈ ew0.ac1 atol = 1.0e-12
    @test deb0.ac1_debiased ≈ ew0.ac1 atol = 1.0e-12
    @test deb0.tau_variance_debiased ≈ ew0.tau_variance atol = 1.0e-12
    @test deb0.tau_ac1_debiased ≈ ew0.tau_ac1 atol = 1.0e-12
    @test all(x -> isapprox(x, 1.0; atol = 1.0e-12), deb0.attenuation_factor)

    # 5. Debiased EWS recovers true variance and AC(1) under strong additive white observation noise
    rng_n = Xoshiro(918273)
    n_long = 2000
    phi_ar = 0.85
    sigma_eta = 0.4
    var_x_true = sigma_eta^2 / (1.0 - phi_ar^2)
    x_clean = zeros(n_long)
    for i in 2:n_long
        x_clean[i] = phi_ar * x_clean[i - 1] + sigma_eta * randn(rng_n)
    end
    obs_var = 0.75 * var_x_true
    y_noisy = x_clean .+ sqrt(obs_var) .* randn(rng_n, n_long)
    deb_stat = debiased_ews(y_noisy, obs_var; window = 400, step = 50)
    # Raw AC(1) is severely attenuated (~ phi / 1.75 ≈ 0.486); debiased AC(1) recovers ~ 0.85!
    @test mean(deb_stat.ac1_raw) < 0.6
    @test abs(mean(deb_stat.ac1_debiased) - phi_ar) < 0.08
    @test mean(deb_stat.ac1_debiased) > mean(deb_stat.ac1_raw) + 0.2
    @test abs(mean(deb_stat.variance_debiased) - var_x_true) < 0.25 * var_x_true

    # Ramped CSD under observation noise: debiased AC(1) removes noise attenuation & preserves CSD
    rng_r = Xoshiro(554433)
    n_ramp = 800
    x_ramp = zeros(n_ramp)
    for i in 2:n_ramp
        phi_t = 0.3 + 0.62 * (i / n_ramp)
        x_ramp[i] = phi_t * x_ramp[i - 1] + 0.35 * randn(rng_r)
    end
    sig_obs2 = 0.25
    y_ramp = x_ramp .+ sqrt(sig_obs2) .* randn(rng_r, n_ramp)
    deb_ramp = debiased_ews(y_ramp, sig_obs2; window = 80, step = 5)
    @test deb_ramp.tau_variance_debiased > 0.5
    @test deb_ramp.tau_ac1_debiased > 0.5
    @test mean(deb_ramp.ac1_debiased) > mean(deb_ramp.ac1_raw) + 0.1
    @test all(x -> x >= 0.0, deb_ramp.variance_debiased)
    @test all(x -> isnan(x) || (-1.0 <= x <= 1.0), deb_ramp.ac1_debiased)

    # Pure observation noise (var_obs < obs_noise_var in some windows) clamps var_true to 0 safely
    deb_over = debiased_ews(y_ramp, 100.0; window = 40, step = 10)
    @test all(==(0.0), deb_over.variance_debiased)
    @test all(isnan, deb_over.ac1_debiased)

    # Validation guards for debiased_ews
    @test_throws ArgumentError debiased_ews(x_reg, -0.1; window = 20)
    @test_throws ArgumentError debiased_ews(x_reg, 0.1; window = 2)
    @test_throws ArgumentError debiased_ews(x_reg, 0.1; window = 20, step = 0)
    @test_throws ArgumentError debiased_ews(x_reg, 0.1; window = 20, t = 1:5)
end
