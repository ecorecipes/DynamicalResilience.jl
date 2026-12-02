using Random: Xoshiro

@testset "Spatial and multivariate early-warning signals" begin
    @testset "kendall_tau exported & handles ties" begin
        @test kendall_tau(1:10, 1:10) ≈ 1.0
        @test kendall_tau(1:10, 10:-1:1) ≈ -1.0
        @test kendall_tau([1.0, 2.0, 3.0, 4.0]) ≈ 1.0
        @test kendall_tau([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 4.0]) > 0.7
        @test isnan(kendall_tau([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    end

    @testset "spatial_ews: Moran's I, variance, skewness, DFT reddening" begin
        # Checkerboard grid has exact rook Moran's I = -1.0 (periodic on even grid)
        cb = [isodd(i + j) ? 1.0 : -1.0 for i in 1:8, j in 1:8]
        # Smooth fundamental cosine wave has high positive Moran's I and 100% low-freq DFT power
        wave = [cos(2π * i / 8) + cos(2π * j / 8) for i in 1:8, j in 1:8]
        res = spatial_ews([cb, wave]; periodic = true)
        @test res.moran_i[1] ≈ -1.0 atol = 1.0e-12
        @test res.moran_i[2] > 0.6
        @test res.dft_low_freq_ratio[1] < 1.0e-12  # checkerboard power is purely at Nyquist!
        @test res.dft_low_freq_ratio[2] ≈ 1.0 atol = 1.0e-12
        @test res.tau_moran_i ≈ 1.0
        @test res.tau_dft_ratio ≈ 1.0

        # Sequence with increasing spatial smoothing + amplitude yields positive Kendall τ
        rng = Xoshiro(77)
        snaps = Matrix{Float64}[]
        for s in 1:6
            Z = randn(rng, 16, 16)
            for _ in 1:(3 * (s - 1))
                Zn = copy(Z)
                for j in 1:16, i in 1:16
                    ip, im = (i == 16 ? 1 : i + 1), (i == 1 ? 16 : i - 1)
                    jp, jm = (j == 16 ? 1 : j + 1), (j == 1 ? 16 : j - 1)
                    Zn[i, j] = 0.4 * Z[i, j] +
                        0.15 * (Z[ip, j] + Z[im, j] + Z[i, jp] + Z[i, jm])
                end
                Z = Zn
            end
            Z ./= sqrt(sum(abs2, Z .- sum(Z) / length(Z)) / (length(Z) - 1))
            push!(snaps, (1.0 + 0.3 * (s - 1)) .* Z)
        end
        sp = spatial_ews(snaps; periodic = false)
        @test sp.tau_moran_i > 0.7
        @test sp.tau_dft_ratio > 0.7
        @test sp.variance[end] > sp.variance[1]
        @test all(isfinite, sp.skewness)
        @test_throws ArgumentError spatial_ews(Matrix{Float64}[])
        @test_throws ArgumentError spatial_ews([cb]; low_freq_frac = 0.0)
    end

    @testset "multivariate_ews: covariance, VAR(1) spectral radius, detrending" begin
        rng = Xoshiro(99)
        T = 160
        X = zeros(Float64, T, 3)
        A0 = [0.45 0.12 0.0; 0.08 0.4 0.1; 0.0 0.08 0.35]
        for t in 2:T
            sc = 0.5 + 0.85 * (t - 1) / (T - 1)
            sig = 0.05 + 0.15 * (t - 1) / (T - 1)
            X[t, :] = (sc .* A0) * X[t - 1, :] .+ sig .* randn(rng, 3)
        end
        me = multivariate_ews(X; window = 60, detrend = :none)
        @test length(me.t) == T - 60 + 1
        @test me.t[1] == 60.0 && me.t[end] == Float64(T)
        @test me.tau_max_cov_eig > 0.6
        @test me.tau_total_variance > 0.6
        @test me.tau_mean_sd > 0.6
        @test me.tau_mean_ar1 > 0.4
        @test me.tau_max_ar1_eig > 0.4
        @test all(me.max_cov_eig .<= me.total_variance .+ 1.0e-12)

        # Detrending options work cleanly
        X_trend = X .+ (0.2 .* (1:T)) .* [1.0 -0.5 0.3]
        me_lin = multivariate_ews(X_trend; window = 60, detrend = :linear)
        me_gau = multivariate_ews(X_trend; window = 60, detrend = :gaussian, bandwidth = 0.15)
        @test me_lin.tau_max_cov_eig > 0.5
        @test all(isfinite, me_gau.max_cov_eig)
        @test_throws ArgumentError multivariate_ews(zeros(20, 1); window = 10)
        @test_throws ArgumentError multivariate_ews(X; window = 2)
        @test_throws ArgumentError multivariate_ews(X; detrend = :bogus)
    end
end
