from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from .bessel_model import calculate_energies_2d_bessel_dynamic
from .energies import calculate_macro_energies, objective_unified_sigma
from .geometry import contact_radius, get_geom_from_sigma_t
from .parameters import Params


@dataclass
class SolveResult:
    value: float
    exitflag: int
    profile_data: dict[str, object]


def _work_of_adhesion_reference(params: Params) -> tuple[float, float]:
    kBT = params.k_B * params.T
    N_A = 6.022e23
    k_on_vol = (params.k_on / N_A) * 1e-3
    h_val = getattr(params, "h0", 1e-8)
    rho_L_total = getattr(params, "rho_L", params.rho_0)
    rho_R_total = getattr(params, "rho_R", params.rho_0)
    k_off_ref = params.k_off_0
    k_on_2d = k_on_vol / h_val
    KD = k_off_ref / k_on_2d

    b_term = rho_R_total + rho_L_total + KD
    c_term = rho_R_total * rho_L_total
    delta = max(b_term * b_term - 4.0 * c_term, 0.0)
    rho_bound_ref = (b_term - math.sqrt(delta)) / 2.0

    rho_L_free = max(rho_L_total - rho_bound_ref, 1e-5)
    k_on_eff_ref = k_on_2d * rho_L_free
    ratio = k_on_eff_ref / k_off_ref
    W_ref = 0.0 if ratio < 1e-10 else rho_bound_ref * kBT * math.log(ratio)
    if W_ref < 0.0:
        W_ref = 1e-20
    return W_ref, rho_bound_ref


def solve_reference_state(params: Params) -> tuple[float, int, dict[str, object]]:
    W_ref, rho_bound_ref = _work_of_adhesion_reference(params)
    if W_ref <= 1e-30:
        W_ref = 1e-20

    Pi_elastic = (
        2.0
        * (1.0 - params.mu)
        * params.d0
        * params.sigma_c**2
        / (params.Em * W_ref)
    )

    def obj_fun(sigma_t: float) -> float:
        Rt, ht = get_geom_from_sigma_t(float(sigma_t), params)
        if not math.isfinite(Rt):
            return 1e10
        term_elastic_nd = Pi_elastic * Rt * (Rt + ht) * sigma_t**2
        term_adhesion_nd = Rt**2 - ht**2
        return term_elastic_nd - term_adhesion_nd

    res = optimize.minimize_scalar(
        obj_fun,
        bounds=(1.0, 1.8),
        method="bounded",
        options={"xatol": 1e-9, "maxiter": 500},
    )
    if res.success and np.isfinite(res.x):
        sigma_t_ref = float(res.x)
        sigma_vec = np.linspace(1.0, 1.8, 200)
        F_vec = np.array([obj_fun(x) for x in sigma_vec])
        profile_data = {
            "sigma_t_vec": sigma_vec,
            "F_vec": F_vec,
            "f_opt": float(res.fun),
            "W_ref": float(W_ref),
            "rho_bound": float(rho_bound_ref),
        }
        return sigma_t_ref, 1, profile_data
    return math.nan, -2, {}


def solve_stable_state(
    params: Params,
    sigma_t_guess: float,
) -> tuple[float, int, dict[str, float], dict[str, object]]:
    if params.W_ref is None:
        raise ValueError("params.W_ref must be set before solve_stable_state")
    nd_params = {"Energy_Scale": params.W_ref * math.pi * params.R0**2}

    def obj_fun(sigma_t: float) -> float:
        value = objective_unified_sigma(float(sigma_t), params, nd_params, "stable")
        return float(value)

    lower = sigma_t_guess - 1.0
    upper = sigma_t_guess + 0.2
    res = optimize.minimize_scalar(
        obj_fun,
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1e-9, "maxiter": 500},
    )
    if not (res.success and np.isfinite(res.x)):
        return math.nan, -3, {}, {}

    sigma_t_stable = float(res.x)
    components = objective_unified_sigma(sigma_t_stable, params, nd_params, "components")
    assert isinstance(components, dict)
    components["total"] = float(res.fun)

    sigma_vec = np.linspace(lower, upper, 200)
    profile_data: dict[str, object] = {
        "sigma_t_vec": sigma_vec,
        "F_vec": np.array([obj_fun(x) for x in sigma_vec]),
        "f_opt": float(res.fun),
    }
    names = ["adhesion_gamma", "elastic", "adhesion_spring", "stress_fiber", "bending"]
    for name in names:
        vals = []
        for sigma in sigma_vec:
            comp = objective_unified_sigma(float(sigma), params, nd_params, "components")
            vals.append(float(comp.get(name, np.nan)) if isinstance(comp, dict) else np.nan)
        profile_data[f"{name}_vec"] = np.array(vals)
    return sigma_t_stable, 1, components, profile_data


def solve_next_step_robust_dynamic_1eqn(
    params: Params,
    Y_prev: np.ndarray,
    n_current: float,
    pai_out_current: float,
    dt: float,
    time_current: float,
) -> tuple[float, float, bool]:
    max_retries = 3
    for retry_count in range(max_retries + 1):
        num_sub_steps = 2**retry_count
        dt_sub = dt / num_sub_steps
        sub_success = True
        Y_temp = Y_prev.copy()
        for _ in range(num_sub_steps):
            xi0 = float(Y_temp[0] + Y_temp[1])

            def f(xi: float) -> float:
                return system_of_1_equation_dynamic(
                    xi, params, Y_temp, n_current, pai_out_current, dt_sub
                )[0]

            bracket = _find_root_bracket(f, xi0)
            try:
                if bracket is None:
                    root = _solve_without_sign_change(f, xi0)
                elif bracket[0] == bracket[1]:
                    root = bracket[0]
                else:
                    root = optimize.brentq(f, bracket[0], bracket[1], xtol=1e-12, maxiter=80)
                F_scaled, R, h, sigma, Pi_current = system_of_1_equation_dynamic(
                    root, params, Y_temp, n_current, pai_out_current, dt_sub
                )
                if not all(np.isfinite([F_scaled, R, h, sigma, Pi_current])):
                    raise RuntimeError("non-finite state")
                Y_temp[0] = R
                Y_temp[1] = h
                Y_temp[2] = sigma
                Y_temp[4] = Pi_current
            except Exception:
                sub_success = False
                break
        if sub_success:
            return float(Y_temp[0]), float(Y_temp[1]), True

    print(
        f"WARNING: solver failed at t={time_current:.4f}s after dt/{2**max_retries:.0f}"
    )
    return float(Y_prev[0]), float(Y_prev[1]), False


def _find_root_bracket(func, xi0: float) -> tuple[float, float] | None:
    lo = xi0 * 0.95
    hi = xi0 * 1.05
    xs = np.linspace(lo, hi, 101)
    try:
        fs = np.array([func(float(x)) for x in xs], dtype=float)
    except Exception:
        return None
    finite = np.isfinite(fs)
    if not np.any(finite):
        return None
    for a, b, fa, fb in zip(xs[:-1], xs[1:], fs[:-1], fs[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa == 0.0:
            return float(a), float(a)
        if fa * fb < 0.0:
            return float(a), float(b)
    return None


def _solve_without_sign_change(func, xi0: float) -> float:
    """Fallback for fzero-style scalar guesses when no bracket is found."""

    lower = xi0 * 0.90
    upper = xi0 * 1.10

    def objective(x: float) -> float:
        y = func(float(x))
        if not np.isfinite(y):
            return 1e20
        return abs(float(y))

    res = optimize.minimize_scalar(
        objective,
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 100},
    )
    if res.success and np.isfinite(res.x) and res.fun < 1e-6:
        return float(res.x)

    # Last resort: secant Newton.  This mirrors MATLAB fzero's scalar-guess
    # behavior better than failing immediately, but it is only accepted if the
    # residual is finite and small.
    root = optimize.newton(func, xi0, x1=xi0 * 1.001, tol=1e-12, maxiter=50)
    if np.isfinite(root) and objective(root) < 1e-5:
        return float(root)
    raise RuntimeError("no scalar root found")


def system_of_1_equation_dynamic(
    xi: float,
    params: Params,
    Y_prev: np.ndarray,
    n_current: float,
    pai_out_current: float,
    dt: float,
) -> tuple[float, float, float, float, float]:
    R0 = params.R0
    E_ref = params.Em * params.A0 * params.d0
    S_ref_Ene = max(abs(E_ref), 1e-18)
    w_Ene = getattr(params, "w", [1.0, 1.0])[1] if hasattr(params, "w") else 1.0

    def smooth_sqrt(x_in: float) -> float:
        return math.sqrt(max(x_in, 0.0) + 1e-25)

    R_prev = max(float(Y_prev[0]), 1e-9)
    h_prev = float(Y_prev[1])
    V_prev = (math.pi / 3.0) * (R_prev + h_prev) ** 2 * (2.0 * R_prev - h_prev)
    A_prev = 2.0 * math.pi * R_prev * (R_prev + h_prev)
    Pi_prev = float(Y_prev[4])
    r_prev = smooth_sqrt(R_prev * R_prev - h_prev * h_prev)

    V_prev_safe = max(V_prev, 1e-30)
    pai_in_current = n_current * params.R_k * params.T / V_prev_safe
    delta_pi_current = pai_in_current - pai_out_current

    C1 = params.Em / (2.0 * (1.0 - params.mu))
    K_sigma = (2.0 * math.pi * C1 * xi) / params.A0
    C_sigma = -C1 - params.sigma_a

    delta_P_coeff = 2.0 * params.d0 / R_prev
    K_deltaP = delta_P_coeff * K_sigma
    C_deltaP = delta_P_coeff * C_sigma

    K_J = -params.alpha * K_deltaP
    C_J = -params.alpha * (C_deltaP - delta_pi_current)

    K_Vcurr = math.pi * xi**2
    C_Vcurr = -(math.pi / 3.0) * xi**3

    A_quad = -dt * K_J * math.pi * xi
    B_quad = K_Vcurr - dt * (K_J * A_prev / 2.0 + C_J * math.pi * xi)
    C_quad = C_Vcurr - dt * (C_J * A_prev / 2.0) - V_prev

    discriminant = B_quad * B_quad - 4.0 * A_quad * C_quad
    if discriminant < 0.0 or not np.isfinite(discriminant):
        penalty = 1e5 * (1.0 + abs(xi - (R_prev + h_prev)))
        return penalty, math.nan, math.nan, math.nan, math.nan

    if abs(A_quad) < 1e-15:
        R = R_prev if abs(B_quad) < 1e-15 else -C_quad / B_quad
    else:
        sqrt_disc = math.sqrt(discriminant)
        R_plus = (-B_quad + sqrt_disc) / (2.0 * A_quad)
        R_minus = (-B_quad - sqrt_disc) / (2.0 * A_quad)
        R = R_plus if abs(R_plus - R_prev) < abs(R_minus - R_prev) else R_minus

    h = xi - R
    if not np.isfinite(R):
        penalty = 1e5 * (1.0 + abs(xi - (R_prev + h_prev)))
        return penalty, R, h, math.nan, math.nan

    r_current = smooth_sqrt(R * R - h * h)
    v_edge_current = (r_current - r_prev) / dt

    U_SF, phi_k, phi_gamma = calculate_energies_2d_bessel_dynamic(
        r_current, v_edge_current, params
    )
    phi_m, _ = calculate_macro_energies(R, h, params)
    Pi_current = U_SF + phi_k + phi_gamma + phi_m
    delta_G = Pi_current - Pi_prev

    A_current = 2.0 * math.pi * R * xi
    sigma = params.K * (A_current / params.A0 - 1.0) - params.sigma_a
    V_current = (math.pi / 3.0) * xi**2 * (3.0 * R - xi)
    delta_V_consistent = V_current - V_prev
    P_dV_work = (2.0 * sigma * params.d0 / R) * delta_V_consistent
    F_raw_2 = delta_G - P_dV_work

    F_scaled = w_Ene * (F_raw_2 / S_ref_Ene)
    if not np.isfinite(F_scaled):
        F_scaled = 1e5 * (1.0 + abs(xi - (R_prev + h_prev)))
        return F_scaled, math.nan, math.nan, math.nan, math.nan
    return float(F_scaled), float(R), float(h), float(sigma), float(Pi_current)
