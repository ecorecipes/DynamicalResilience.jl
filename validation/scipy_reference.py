#!/usr/bin/env python3
"""Cross-language Python/SciPy reference for DynamicalResilience.jl.

Validates:
- 1D potential landscapes & Kramers barrier heights (scipy.integrate.quad + scipy.optimize.brentq)
- 2D gradient & non-gradient Freidlin-Wentzell gMAM quasipotentials (scipy.optimize.minimize)
- 2D May (1977) grazing fold curve & exact cusp point (scipy.optimize.root + closed-form)
- 2D spatial EWS: variance, skewness, rook Moran's I, 2D FFT low-frequency power ratio, Kendall tau
"""

import json
import math
from pathlib import Path
import numpy as np
import scipy
from scipy import integrate, optimize, stats

FIX_DIR = Path("test/fixtures/validation")
with open(FIX_DIR / "shared_inputs.json") as f:
    inp = json.load(f)


# ─── 1. 1D Potential & May (1977) Grazing Barrier ────────────────────────────

mg = inp["may_grazing"]
r_mg, h_mg, K_pot, c_pot = mg["r"], mg["h"], mg["K_potential"], mg["c_potential"]


def f_may(x, c=c_pot, K=K_pot):
    return r_mg * x * (1.0 - x / K) - c * (x * x) / (x * x + h_mg * h_mg)


def fp_may(x, c=c_pot, K=K_pot):
    return r_mg * (1.0 - 2.0 * x / K) - 2.0 * c * x * (h_mg * h_mg) / ((x * x + h_mg * h_mg) ** 2)


# Find positive roots of May grazing at K=10, c=2.1 (low attractor, saddle, high attractor)
xs_scan = np.linspace(0.01, K_pot, 2000)
fs_scan = np.array([f_may(x) for x in xs_scan])
roots = []
for i in range(len(xs_scan) - 1):
    if fs_scan[i] * fs_scan[i + 1] < 0:
        roots.append(optimize.brentq(f_may, xs_scan[i], xs_scan[i + 1], xtol=1e-13))

x_low, x_sad, x_high = roots[0], roots[1], roots[2]
barrier_low, _ = integrate.quad(lambda u: -f_may(u), x_low, x_sad, epsabs=1e-13, epsrel=1e-13)
barrier_high, _ = integrate.quad(lambda u: -f_may(u), x_high, x_sad, epsabs=1e-13, epsrel=1e-13)
kramers_pref_high = 2.0 * math.pi / math.sqrt(abs(fp_may(x_high)) * abs(fp_may(x_sad)))
sigma_ref = 0.25
kramers_time_high = kramers_pref_high * math.exp(2.0 * barrier_high / (sigma_ref ** 2))


# ─── 2. May (1977) 2D Fold Curve & Exact Cusp ────────────────────────────────

# Exact cusp: K_c = 3*sqrt(3)*h, x_c = sqrt(3)*h, c_c = 8/(3*sqrt(3)) * r * h
K_cusp = 3.0 * math.sqrt(3.0) * h_mg
x_cusp = math.sqrt(3.0) * h_mg
c_cusp = (8.0 / (3.0 * math.sqrt(3.0))) * r_mg * h_mg

K_grid = mg["K_fold_grid"]
upper_fold_c = []
upper_fold_x = []
lower_fold_c = []
lower_fold_x = []
for Kval in K_grid:
    # Solve f(x, c, K) = 0 and f_x(x, c, K) = 0 -> 2x^3 - K x^2 + K h^2 = 0
    poly_roots = np.roots([2.0, -Kval, 0.0, Kval * h_mg * h_mg])
    pos_real = sorted([float(z.real) for z in poly_roots if abs(z.imag) < 1e-10 and z.real > 0])
    # pos_real[0] is lower fold (small x), pos_real[1] is upper fold (large x)
    xl, xu = pos_real[0], pos_real[1]
    cl = r_mg * (1.0 - xl / Kval) * (xl * xl + h_mg * h_mg) / xl
    cu = r_mg * (1.0 - xu / Kval) * (xu * xu + h_mg * h_mg) / xu
    lower_fold_x.append(xl)
    lower_fold_c.append(cl)
    upper_fold_x.append(xu)
    upper_fold_c.append(cu)


# ─── 3. 2D Quasipotentials: Exact Gradient & Non-Gradient (gMAM via SciPy) ───

omega_rot = inp["quasipotential"]["rotational_omega"]
na = inp["quasipotential"]["nolting_abbott"]


def f_na(u):
    # Asymmetric non-gradient bistable 2D competition with small immigration:
    # Two strictly stable attractors near (1, 0) and (0, 1) with unequal barriers V_12 != V_21.
    x, y = u[0], u[1]
    return np.array([
        x * (1.0 - x - 1.8 * y) + 0.02,
        y * (1.0 - y - 1.6 * x) + 0.03,
    ])


def jac_na(u):
    x, y = u[0], u[1]
    return np.array([
        [1.0 - 2.0 * x - 1.8 * y, -1.8 * x],
        [-1.6 * y, 1.0 - 2.0 * y - 1.6 * x],
    ])


# Find the two stable equilibria and saddle of asymmetric non-gradient 2D bistable competition
eq1 = optimize.root(f_na, [1.0, 0.02], tol=1e-13).x
eq2 = optimize.root(f_na, [0.02, 1.0], tol=1e-13).x
eq_sad = optimize.root(f_na, [0.4, 0.4], tol=1e-13).x


def scipy_gmam(f_vec, jac_vec, x_start, x_end, n_pts=50):
    d = len(x_start)
    phi0 = np.linspace(x_start, x_end, n_pts)
    eps2 = 1e-20

    def action_and_grad(z):
        phi = np.vstack([x_start, z.reshape(n_pts - 2, d), x_end])
        diffs = phi[1:] - phi[:-1]
        mids = 0.5 * (phi[1:] + phi[:-1])
        val = 0.0
        g_phi = np.zeros_like(phi)
        for k in range(n_pts - 1):
            dk = diffs[k]
            fk = f_vec(mids[k])
            Jk = jac_vec(mids[k])
            dn = math.sqrt(float(np.dot(dk, dk)) + eps2)
            fn = math.sqrt(float(np.dot(fk, fk)) + eps2)
            val += dn * fn - float(np.dot(dk, fk))
            # d/d(dk) = (fn/dn)*dk - fk
            g_diff = (fn / dn) * dk - fk
            # d/d(mk) = Jk^T * ((dn/fn)*fk - dk)
            g_mid = Jk.T @ ((dn / fn) * fk - dk)
            g_phi[k] += -g_diff + 0.5 * g_mid
            g_phi[k + 1] += g_diff + 0.5 * g_mid
        return val, g_phi[1:-1].ravel()

    def reparam(phi):
        seg = np.linalg.norm(phi[1:] - phi[:-1], axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        s_new = np.linspace(0.0, cum[-1], len(phi))
        out = np.empty_like(phi)
        for j in range(d):
            out[:, j] = np.interp(s_new, cum, phi[:, j])
        return out

    phi = phi0.copy()
    for _ in range(30):
        res = optimize.minimize(
            action_and_grad,
            phi[1:-1].ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 60, "ftol": 1e-14, "gtol": 1e-10},
        )
        phi = np.vstack([x_start, res.x.reshape(n_pts - 2, d), x_end])
        phi = reparam(phi)
    final_V, _ = action_and_grad(phi[1:-1].ravel())
    return final_V, phi


V_nongrad_12, _ = scipy_gmam(f_na, jac_na, eq1, eq2, n_pts=120)
V_nongrad_21, _ = scipy_gmam(f_na, jac_na, eq2, eq1, n_pts=120)


# ─── 4. Spatial EWS (variance, skewness, rook Moran's I, 2D FFT low-freq ratio) ─

snaps = [np.array(s, dtype=float) for s in inp["spatial_ews"]["snapshots"]]
lff = inp["spatial_ews"]["low_freq_frac"]


def moran_i(Z, periodic=False):
    nr, nc = Z.shape
    n = nr * nc
    Zc = Z - np.mean(Z)
    denom = float(np.sum(Zc * Zc))
    num = 0.0
    W = 0
    for i in range(nr):
        for j in range(nc):
            if j + 1 < nc:
                num += 2.0 * Zc[i, j] * Zc[i, j + 1]
                W += 2
            elif periodic and nc > 1:
                num += 2.0 * Zc[i, j] * Zc[i, 0]
                W += 2
            if i + 1 < nr:
                num += 2.0 * Zc[i, j] * Zc[i + 1, j]
                W += 2
            elif periodic and nr > 1:
                num += 2.0 * Zc[i, j] * Zc[0, j]
                W += 2
    return (n / W) * (num / denom)


def dft_low_freq_ratio(Z, frac):
    nr, nc = Z.shape
    Zc = Z - np.mean(Z)
    P = np.abs(np.fft.fft2(Zc)) ** 2
    P[0, 0] = 0.0
    k1 = np.arange(nr)
    k2 = np.arange(nc)
    f1 = np.minimum(k1, nr - k1) / (nr / 2.0)
    f2 = np.minimum(k2, nc - k2) / (nc / 2.0)
    F1, F2 = np.meshgrid(f1, f2, indexing="ij")
    R = np.hypot(F1, F2)
    mask = (R > 0.0) & (R <= frac * math.sqrt(2.0) + 1e-12)
    return float(np.sum(P[mask]) / np.sum(P))


sp_var = [float(np.var(Z, ddof=1)) for Z in snaps]
sp_skew = [float(stats.skew(Z.ravel(), bias=True)) for Z in snaps]
sp_moran_open = [float(moran_i(Z, periodic=False)) for Z in snaps]
sp_moran_per = [float(moran_i(Z, periodic=True)) for Z in snaps]
sp_dft = [float(dft_low_freq_ratio(Z, lff)) for Z in snaps]
t_sp = np.arange(1, len(snaps) + 1, dtype=float)

out = {
    "provenance": {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    },
    "may_potential_1d": {
        "x_low": x_low,
        "x_saddle": x_sad,
        "x_high": x_high,
        "barrier_low": barrier_low,
        "barrier_high": barrier_high,
        "quasipotential_high": 2.0 * barrier_high,
        "kramers_prefactor_high": kramers_pref_high,
        "sigma_ref": sigma_ref,
        "kramers_time_high": kramers_time_high,
    },
    "may_fold_2d": {
        "K_grid": K_grid,
        "lower_fold_x": lower_fold_x,
        "lower_fold_c": lower_fold_c,
        "upper_fold_x": upper_fold_x,
        "upper_fold_c": upper_fold_c,
        "cusp_K": K_cusp,
        "cusp_x": x_cusp,
        "cusp_c": c_cusp,
    },
    "quasipotential_2d": {
        "gradient_double_well_V": 0.5,
        "rotational_double_well_omega": omega_rot,
        "rotational_double_well_V": 0.5,
        "asymmetric_nongrad_eq1": eq1.tolist(),
        "asymmetric_nongrad_eq2": eq2.tolist(),
        "asymmetric_nongrad_saddle": eq_sad.tolist(),
        "asymmetric_nongrad_V_12": V_nongrad_12,
        "asymmetric_nongrad_V_21": V_nongrad_21,
    },
    "spatial_ews": {
        "variance": sp_var,
        "skewness": sp_skew,
        "moran_i_open": sp_moran_open,
        "moran_i_periodic": sp_moran_per,
        "dft_low_freq_ratio": sp_dft,
        "tau_variance": float(stats.kendalltau(t_sp, sp_var).statistic),
        "tau_skewness": float(stats.kendalltau(t_sp, sp_skew).statistic),
        "tau_moran_i_open": float(stats.kendalltau(t_sp, sp_moran_open).statistic),
        "tau_moran_i_periodic": float(stats.kendalltau(t_sp, sp_moran_per).statistic),
        "tau_dft_ratio": float(stats.kendalltau(t_sp, sp_dft).statistic),
    },
}

out_path = FIX_DIR / "py_resilience_reference.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print("Wrote", out_path)
