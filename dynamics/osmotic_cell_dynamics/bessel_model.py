from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy import special

from .parameters import Params


@lru_cache(maxsize=32)
def _legendre_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _integrate_0_r(func, r: float, order: int = 96) -> float:
    if r <= 0.0 or not np.isfinite(r):
        return 0.0
    x, w = _legendre_nodes(order)
    rp = 0.5 * r * (x + 1.0)
    vals = func(rp)
    vals = np.asarray(vals, dtype=float)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return float(0.5 * r * np.dot(w, vals))


def _k_on_2d(params: Params) -> float:
    k_on_val = getattr(params, "k_on_3D", params.k_on)
    k_on_vol = (k_on_val / 6.022e23) * 1e-3
    h_val = getattr(params, "h0", 1e-8)
    return k_on_vol / h_val


def _lambda_b(params: Params) -> float:
    rho_calc = params.rho_bound if params.rho_bound is not None else params.rho_0
    numerator = params.E_SF * params.h_SF
    denominator = params.k * rho_calc * (1.0 - params.nu_SF**2)
    if denominator < 1e-30:
        return math.inf
    return math.sqrt(numerator / denominator)


def active_strain(v_edge: float, params: Params, *, dynamic: bool = True) -> float:
    """Active stress-fiber strain used by the Bessel mechanics.

    ``lambda_sf`` sets the baseline active strain through ``lambda_sf - 1``.
    ``active_strain_scale`` is a dimensionless analysis knob used for
    sensitivity tests without changing the manuscript parameter itself.
    """

    eps0_max = (params.lambda_value - 1.0) * params.active_strain_scale
    mode = params.active_strain_mode.lower()
    if mode == "off":
        return 0.0
    if not dynamic or mode == "constant":
        return eps0_max
    if mode != "dynamic":
        raise ValueError(f"Unknown active_strain_mode: {params.active_strain_mode!r}")
    if params.v_max > 0.0:
        return eps0_max * (1.0 - math.tanh(v_edge / params.v_max))
    return eps0_max


def _local_mechanics(
    rp: np.ndarray,
    r: float,
    v_edge: float,
    params: Params,
    dynamic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kBT = params.k_B * params.T
    k_on_2d = _k_on_2d(params)
    rho_R_total = params.rho_0
    rho_L_total = getattr(params, "rho_L", params.rho_0)
    lambda_B = _lambda_b(params)
    if not np.isfinite(lambda_B) or lambda_B <= 0.0:
        z = np.zeros_like(rp, dtype=float)
        return z, z, z, z, z

    nu = params.nu_SF
    eps0 = active_strain(v_edge, params, dynamic=dynamic)
    xi = r / lambda_B
    I0_xi_scaled = special.ive(0, xi)
    I1_xi_scaled = special.ive(1, xi)
    denominator_scaled = xi * I0_xi_scaled - (1.0 - nu) * I1_xi_scaled
    if abs(denominator_scaled) < 1e-12:
        B_star = 0.0
    else:
        B_star = (eps0 * (1.0 + nu) * r) / denominator_scaled

    xi_p = rp / lambda_B
    decay_factor = np.exp(np.clip(xi_p - xi, -745.0, 0.0))
    I0_p_scaled = special.ive(0, xi_p)
    I1_p_scaled = special.ive(1, xi_p)

    u = B_star * I1_p_scaled * decay_factor
    term2 = np.zeros_like(rp, dtype=float)
    mask = rp > 1e-15
    term2[mask] = (B_star / rp[mask]) * I1_p_scaled[mask] * decay_factor[mask]

    eps_r_e = (B_star / lambda_B) * I0_p_scaled * decay_factor - term2 - eps0
    eps_theta_e = term2 - eps0

    u_pull = -u
    F = params.k * u_pull
    exp_A = np.clip(-F * params.x_c / kBT, -745.0, 700.0)
    exp_B = np.clip(F * params.x_s / kBT, -745.0, 700.0)
    k_off = params.k1_0 * np.exp(exp_A) + params.k2_0 * np.exp(exp_B)

    KD = k_off / k_on_2d
    b_term = rho_R_total + rho_L_total + KD
    c_term = rho_R_total * rho_L_total
    delta = np.maximum(b_term * b_term - 4.0 * c_term, 0.0)
    rho_bound = (b_term - np.sqrt(delta)) / 2.0

    rho_L_free = np.maximum(rho_L_total - rho_bound, 1e-5)
    k_on_effective = k_on_2d * rho_L_free
    Eb = kBT * np.log(np.maximum(k_off / k_on_effective, 1e-300))

    rho_bound = np.nan_to_num(rho_bound, nan=0.0, posinf=rho_R_total, neginf=0.0)
    Eb = np.nan_to_num(Eb, nan=0.0, posinf=0.0, neginf=0.0)
    return u, eps_r_e, eps_theta_e, rho_bound, Eb


def calculate_energies_2d_bessel(
    r: float,
    params: Params,
    order: int | None = None,
) -> tuple[float, float, float]:
    return calculate_energies_2d_bessel_dynamic(r, 0.0, params, order=order, dynamic=False)


def calculate_energies_2d_bessel_dynamic(
    r: float,
    v_edge: float,
    params: Params,
    order: int | None = None,
    dynamic: bool = True,
) -> tuple[float, float, float]:
    if r < 1e-15 or not np.isfinite(r):
        return 0.0, 0.0, 0.0

    if order is None:
        order = int(getattr(params, "energy_quadrature_order", 48))
    order = max(8, int(order))
    nu = params.nu_SF

    x, w = _legendre_nodes(order)
    rp = 0.5 * r * (x + 1.0)
    u, eps_r, eps_theta, rho_bound, Eb = _local_mechanics(
        rp, r, v_edge, params, dynamic
    )
    shell = 2.0 * np.pi * rp
    w_sf = (params.E_SF / (2.0 * (1.0 - nu**2))) * (
        eps_r**2 + eps_theta**2 + 2.0 * nu * eps_r * eps_theta
    )
    integrand_u_sf = w_sf * params.h_SF * shell
    integrand_phi_k = 0.5 * params.k * rho_bound * u**2 * shell
    integrand_phi_gamma = rho_bound * Eb * shell
    vals = np.vstack([integrand_u_sf, integrand_phi_k, integrand_phi_gamma])
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    U_SF, phi_k, phi_gamma = 0.5 * r * (vals @ w)
    return U_SF, phi_k, phi_gamma


def get_local_properties_bessel_dynamic(
    rp_vec: np.ndarray,
    r: float,
    v_edge: float,
    params: Params,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rp = np.asarray(rp_vec, dtype=float)
    if r < 1e-15:
        z = np.zeros_like(rp)
        return z, z, z
    u, _, _, rho, _ = _local_mechanics(rp, r, v_edge, params, dynamic=True)
    T = rho * params.k * u
    return u, rho, T
