# Spatial and multivariate early-warning signals of critical transitions
# (Dakos et al. 2010, 2011; Kéfi et al. 2014; Weinans et al. 2021).

"""
    kendall_tau(x, y) -> Float64
    kendall_tau(y) -> Float64

Kendall's rank correlation coefficient ``\\tau_b`` (tie-adjusted, matching R's
`stats::cor(x, y, method = "kendall")`). With a single argument `y`, correlates `1:length(y)`
against `y`.
"""
kendall_tau(y::AbstractVector{<:Real}) = kendall_tau(1:length(y), y)

# Compute rook (4-neighbor, lag-1) Moran's I on a 2D spatial matrix.
function _moran_i_2d(Z::AbstractMatrix{Float64}; periodic::Bool = false)
    nr, nc = size(Z)
    n = nr * nc
    n >= 2 || return NaN
    μ = mean(Z)
    denom = 0.0
    for j in 1:nc, i in 1:nr
        d = Z[i, j] - μ
        denom += d * d
    end
    denom == 0.0 && return NaN

    # Sum over ordered neighbor pairs (each undirected edge counted twice).
    num = 0.0
    W = 0
    for j in 1:nc, i in 1:nr
        zi = Z[i, j] - μ
        # Right neighbor
        if j < nc
            num += 2.0 * zi * (Z[i, j + 1] - μ)
            W += 2
        elseif periodic && nc > 1
            num += 2.0 * zi * (Z[i, 1] - μ)
            W += 2
        end
        # Down neighbor
        if i < nr
            num += 2.0 * zi * (Z[i + 1, j] - μ)
            W += 2
        elseif periodic && nr > 1
            num += 2.0 * zi * (Z[1, j] - μ)
            W += 2
        end
    end
    W == 0 && return NaN
    return (n / W) * (num / denom)
end

# Separable 1D DFT matrix of size N × N (pure Julia, exact for arbitrary N).
function _dft_matrix(N::Int)
    F = Matrix{ComplexF64}(undef, N, N)
    ω = -2.0 * Float64(pi) / N
    for k in 0:(N - 1), n in 0:(N - 1)
        F[k + 1, n + 1] = cis(ω * k * n)
    end
    return F
end

# Low-frequency radial 2D DFT power-spectrum ratio (spatial reddening, Kéfi et al. 2014).
function _dft_low_freq_ratio(
        Z::AbstractMatrix{Float64}, Fr::Matrix{ComplexF64},
        FcT::Matrix{ComplexF64}, low_freq_frac::Float64
    )
    nr, nc = size(Z)
    μ = mean(Z)
    Zc = ComplexF64.(Z .- μ)
    Zhat = Fr * Zc * FcT
    half_r = nr / 2.0
    half_c = nc / 2.0
    r_max = sqrt(2.0)
    cutoff = low_freq_frac * r_max

    low_pow = 0.0
    tot_pow = 0.0
    for k2 in 0:(nc - 1), k1 in 0:(nr - 1)
        (k1 == 0 && k2 == 0) && continue
        p = abs2(Zhat[k1 + 1, k2 + 1])
        tot_pow += p
        f1 = min(k1, nr - k1) / half_r
        f2 = min(k2, nc - k2) / half_c
        r = hypot(f1, f2)
        if r <= cutoff + 1.0e-12
            low_pow += p
        end
    end
    return tot_pow > 0.0 ? low_pow / tot_pow : NaN
end

"""
    spatial_ews(snapshots::AbstractVector{<:AbstractMatrix}; t = 1:length(snapshots),
                periodic = false, low_freq_frac = 0.25)
        -> (t, variance, skewness, moran_i, dft_low_freq_ratio,
            tau_variance, tau_skewness, tau_moran_i, tau_dft_ratio)

Spatial early-warning indicators across a sequence of 2D lattice snapshots (Dakos et al.
2010, 2011; Kéfi et al. 2014):

- `variance`: sample spatial variance across cells;
- `skewness`: spatial skewness ``m_3 / m_2^{3/2}``;
- `moran_i`: lag-1 (rook, 4-neighbour) Moran's ``I`` spatial autocorrelation (with toroidal
  wrapping when `periodic = true`);
- `dft_low_freq_ratio`: fraction of non-DC 2D DFT power at normalized radial frequency
  ``r / \\sqrt{2} \\le \\text{low\\_freq\\_frac}`` (spatial spectral reddening);
- `tau_variance`, `tau_skewness`, `tau_moran_i`, `tau_dft_ratio`: Kendall's ``\\tau_b``
  trends of each spatial indicator against `t`.
"""
function spatial_ews(
        snapshots::AbstractVector{<:AbstractMatrix{<:Real}};
        t = 1:length(snapshots), periodic::Bool = false,
        low_freq_frac::Real = 0.25
    )
    ns = length(snapshots)
    ns >= 1 || throw(ArgumentError("snapshots must be non-empty"))
    length(t) == ns || throw(ArgumentError("t and snapshots must have the same length"))
    0 < low_freq_frac <= 1 || throw(ArgumentError("low_freq_frac must lie in (0, 1]"))
    lff = Float64(low_freq_frac)

    variance = Vector{Float64}(undef, ns)
    skewness = Vector{Float64}(undef, ns)
    moran_i = Vector{Float64}(undef, ns)
    dft_ratio = Vector{Float64}(undef, ns)

    # Cache separable DFT matrices when all snapshots share the same grid dimensions.
    dft_cache = Dict{Tuple{Int, Int}, Tuple{Matrix{ComplexF64}, Matrix{ComplexF64}}}()

    for (idx, snap) in enumerate(snapshots)
        Z = Matrix{Float64}(snap)
        nr, nc = size(Z)
        n = nr * nc
        n >= 2 || throw(ArgumentError("each snapshot must have at least 2 cells"))
        μ = mean(Z)
        m2_sum = 0.0
        m3_sum = 0.0
        for x in Z
            d = x - μ
            d2 = d * d
            m2_sum += d2
            m3_sum += d2 * d
        end
        variance[idx] = m2_sum / (n - 1)
        m2 = m2_sum / n
        skewness[idx] = m2 > 0.0 ? (m3_sum / n) / (m2^1.5) : NaN
        moran_i[idx] = _moran_i_2d(Z; periodic = periodic)

        Fr, FcT = get!(dft_cache, (nr, nc)) do
            return (_dft_matrix(nr), transpose(_dft_matrix(nc)))
        end
        dft_ratio[idx] = _dft_low_freq_ratio(Z, Fr, FcT, lff)
    end

    tv = collect(Float64, t)
    return (
        t = tv, variance = variance, skewness = skewness, moran_i = moran_i,
        dft_low_freq_ratio = dft_ratio,
        tau_variance = kendall_tau(tv, variance),
        tau_skewness = kendall_tau(tv, skewness),
        tau_moran_i = kendall_tau(tv, moran_i),
        tau_dft_ratio = kendall_tau(tv, dft_ratio),
    )
end

"""
    multivariate_ews(X::AbstractMatrix; t = 1:size(X, 1), window = 0.5, detrend = :none,
                     bandwidth = 0.1)
        -> (t, max_cov_eig, max_cor_eig, max_ar1_eig, mean_ar1, mean_sd, total_variance,
            tau_max_cov_eig, tau_max_cor_eig, tau_max_ar1_eig, tau_mean_ar1, tau_mean_sd,
            tau_total_variance, residuals)

Sliding-window multivariate early-warning indicators on a `T × n` community time series `X`
(rows are time steps, columns are species / state variables).

Each column is optionally detrended (`detrend` in `:none`, `:linear`, `:gaussian` with
`bandwidth`, matching [`early_warning`](@ref)). For each window of length `w` (a fraction of
`T` if `< 1`, otherwise in samples) ending at `t[k + w - 1]`, computes:

- `max_cov_eig`: dominant eigenvalue of the sample covariance matrix ``\\Sigma``;
- `max_cor_eig`: dominant eigenvalue of the sample correlation matrix ``R`` (matching
  `EWSmethods::multiEWS` `eigenCOV`);
- `max_ar1_eig`: spectral radius ``\\max_j |\\lambda_j(\\hat{A})|`` of the OLS lag-1 VAR(1)
  transition matrix ``\\hat{A}`` on the centred window;
- `mean_ar1`: mean univariate lag-1 autocorrelation across species (matching `meanAR`);
- `mean_sd`: mean univariate sample standard deviation across species (matching `meanSD`);
- `total_variance`: trace of the sample covariance matrix ``\\operatorname{tr}(\\Sigma)``;
- Kendall's ``\\tau_b`` trend of each indicator against `t`.
"""
function multivariate_ews(
        X::AbstractMatrix{<:Real}; t = 1:size(X, 1), window::Real = 0.5,
        detrend::Symbol = :none, bandwidth::Real = 0.1
    )
    T, n = size(X)
    n >= 2 || throw(ArgumentError("multivariate_ews requires at least 2 columns, got $n"))
    length(t) == T || throw(ArgumentError("t must have length $T, got $(length(t))"))
    w = window < 1 ? max(3, round(Int, window * T)) : Int(window)
    3 <= w <= T || throw(ArgumentError("window must lie between 3 and $T, got $w"))

    tv = collect(Float64, t)
    R = Matrix{Float64}(undef, T, n)
    for j in 1:n
        R[:, j] .= residuals(Float64.(view(X, :, j)), tv, detrend, bandwidth)
    end

    m = T - w + 1
    max_cov_eig = Vector{Float64}(undef, m)
    max_cor_eig = Vector{Float64}(undef, m)
    max_ar1_eig = Vector{Float64}(undef, m)
    mean_ar1 = Vector{Float64}(undef, m)
    mean_sd = Vector{Float64}(undef, m)
    total_var = Vector{Float64}(undef, m)

    C = Matrix{Float64}(undef, w, n)
    for k in 1:m
        W = view(R, k:(k + w - 1), :)
        for j in 1:n
            μ = mean(view(W, :, j))
            for i in 1:w
                C[i, j] = W[i, j] - μ
            end
        end

        Σ = (C' * C) ./ (w - 1)
        Σ_sym = Symmetric(0.5 .* (Σ .+ Σ'))
        max_cov_eig[k] = maximum(eigvals(Σ_sym))
        total_var[k] = sum(Σ[j, j] for j in 1:n)

        sds = [sqrt(max(0.0, Σ[j, j])) for j in 1:n]
        mean_sd[k] = mean(sds)

        if all(>(0.0), sds)
            inv_sd = 1.0 ./ sds
            Cor = Σ .* (inv_sd * inv_sd')
            Cor_sym = Symmetric(0.5 .* (Cor .+ Cor'))
            max_cor_eig[k] = maximum(eigvals(Cor_sym))
        else
            max_cor_eig[k] = NaN
        end

        # Mean univariate lag-1 autocorrelation (same estimator as early_warning / EWSmethods).
        ar_sum = 0.0
        for j in 1:n
            s2 = 0.0
            s12 = 0.0
            for i in 1:w
                c_ij = C[i, j]
                s2 += c_ij * c_ij
                if i < w
                    s12 += c_ij * C[i + 1, j]
                end
            end
            ar_sum += s2 > 0.0 ? s12 / s2 : NaN
        end
        mean_ar1[k] = ar_sum / n

        # Lag-1 VAR(1) matrix A_hat: C[2:w, :] ≈ C[1:w-1, :] * A_hat'
        C0 = view(C, 1:(w - 1), :)
        C1 = view(C, 2:w, :)
        G0 = C0' * C0
        Ahat = try
            Matrix((G0 \ (C0' * C1))')
        catch
            Matrix((pinv(G0) * (C0' * C1))')
        end
        max_ar1_eig[k] = maximum(abs, eigvals(Ahat))
    end

    te = tv[w:T]
    return (
        t = te, max_cov_eig = max_cov_eig, max_cor_eig = max_cor_eig,
        max_ar1_eig = max_ar1_eig, mean_ar1 = mean_ar1, mean_sd = mean_sd,
        total_variance = total_var,
        tau_max_cov_eig = kendall_tau(te, max_cov_eig),
        tau_max_cor_eig = kendall_tau(te, max_cor_eig),
        tau_max_ar1_eig = kendall_tau(te, max_ar1_eig),
        tau_mean_ar1 = kendall_tau(te, mean_ar1),
        tau_mean_sd = kendall_tau(te, mean_sd),
        tau_total_variance = kendall_tau(te, total_var),
        residuals = R,
    )
end
