#!/usr/bin/env Rscript
# Cross-language R reference for DynamicalResilience.jl using EWSmethods and base stats.
# Run: Rscript validation/r_ews_reference.R

suppressPackageStartupMessages({
  library(EWSmethods)
  library(jsonlite)
})

fix_dir <- file.path("test", "fixtures", "validation")
inp <- fromJSON(file.path(fix_dir, "shared_inputs.json"), simplifyVector = TRUE)

# 1. Kendall's tau-b with ties
kt_ties <- cor(inp$kendall_ties$x, inp$kendall_ties$y, method = "kendall")

# 2. Univariate rolling EWS via EWSmethods::uniEWS
df_uni <- data.frame(time = inp$univariate_ews$t, x = inp$univariate_ews$x)
res_uni <- uniEWS(
  data = df_uni,
  metrics = c("ar1", "SD"),
  method = "rolling",
  winsize = inp$univariate_ews$winsize_pct
)
uni_raw <- res_uni$EWS$raw
uni_cor <- res_uni$EWS$cor

# 3. Multivariate rolling EWS via EWSmethods::multiEWS + exact covariance/VAR(1) eigenvalues
X_mat <- as.matrix(inp$multivariate_ews$X)
df_multi <- data.frame(time = inp$multivariate_ews$t, X_mat)
res_multi <- multiEWS(
  data = df_multi,
  metrics = c("meanAR", "meanSD", "eigenCOV"),
  method = "rolling",
  winsize = inp$multivariate_ews$winsize_pct
)
m_raw <- res_multi$EWS$raw
m_cor <- res_multi$EWS$cor

# Also compute unstandardized max_cov_eig and VAR(1) spectral radius in base R
w <- inp$multivariate_ews$window
T_len <- nrow(X_mat)
nwin <- T_len - w + 1
max_cov_eig <- numeric(nwin)
total_var <- numeric(nwin)
max_ar1_eig <- numeric(nwin)
for (k in seq_len(nwin)) {
  W <- X_mat[k:(k + w - 1), , drop = FALSE]
  C <- scale(W, center = TRUE, scale = FALSE)
  S <- cov(W)
  max_cov_eig[k] <- max(eigen(S, symmetric = TRUE, only.values = TRUE)$values)
  total_var[k] <- sum(diag(S))
  C0 <- C[1:(w - 1), , drop = FALSE]
  C1 <- C[2:w, , drop = FALSE]
  Ahat <- t(solve(crossprod(C0), crossprod(C0, C1)))
  max_ar1_eig[k] <- max(Mod(eigen(Ahat, only.values = TRUE)$values))
}
t_multi_end <- inp$multivariate_ews$t[w:T_len]

out <- list(
  provenance = list(
    R = unbox(R.version.string),
    EWSmethods = unbox(as.character(packageVersion("EWSmethods"))),
    jsonlite = unbox(as.character(packageVersion("jsonlite")))
  ),
  kendall_ties = list(
    tau = unbox(kt_ties)
  ),
  uniEWS = list(
    time = uni_raw$time,
    ar1 = uni_raw$ar1,
    sd = uni_raw$SD,
    variance = uni_raw$SD^2,
    tau_ar1 = unbox(as.numeric(uni_cor$ar1)),
    tau_sd = unbox(as.numeric(uni_cor$SD)),
    tau_variance = unbox(cor(uni_raw$time, uni_raw$SD^2, method = "kendall"))
  ),
  multiEWS = list(
    time = m_raw$time,
    mean_ar1 = m_raw$meanAR,
    mean_sd = m_raw$meanSD,
    max_cor_eig = m_raw$eigenCOV,
    max_cov_eig = max_cov_eig,
    total_variance = total_var,
    max_ar1_eig = max_ar1_eig,
    tau_mean_ar1 = unbox(as.numeric(m_cor$meanAR)),
    tau_mean_sd = unbox(as.numeric(m_cor$meanSD)),
    tau_max_cor_eig = unbox(as.numeric(m_cor$eigenCOV)),
    tau_max_cov_eig = unbox(cor(t_multi_end, max_cov_eig, method = "kendall")),
    tau_max_ar1_eig = unbox(cor(t_multi_end, max_ar1_eig, method = "kendall")),
    tau_total_variance = unbox(cor(t_multi_end, total_var, method = "kendall"))
  )
)

out_path <- file.path(fix_dir, "r_ews_reference.json")
write_json(out, out_path, pretty = TRUE, digits = 12, auto_unbox = FALSE)
cat("Wrote", out_path, "\n")
