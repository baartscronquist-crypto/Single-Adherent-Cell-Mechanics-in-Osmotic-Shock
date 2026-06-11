from __future__ import annotations

import math

from .geometry import get_geom_from_sigma_t
from .parameters import Params


def calculate_macro_energies(R: float, h: float, params: Params) -> tuple[float, float]:
    if R < h or R <= 0.0:
        return math.inf, math.inf
    area = 2.0 * math.pi * R * (R + h)
    sigma = params.K * (area / params.A0 - 1.0) - params.sigma_a
    phi_m = (
        2.0
        * math.pi
        * (1.0 - params.mu)
        * (R * (R + h) * params.d0 * sigma * sigma)
        / params.Em
    )
    return phi_m, 0.0


def objective_unified_sigma(
    sigma_t: float,
    params: Params,
    nd_params: dict[str, float],
    mode: str,
) -> float | dict[str, float]:
    from .bessel_model import calculate_energies_2d_bessel

    Rt, ht = get_geom_from_sigma_t(sigma_t, params)
    if not math.isfinite(Rt):
        return {} if mode.lower() == "components" else 1e10

    R = Rt * params.R0
    h = ht * params.R0
    r = math.sqrt(max(0.0, R * R - h * h))

    energy_scale = nd_params["Energy_Scale"]
    Pi_elastic = (
        2.0
        * (1.0 - params.mu)
        * params.d0
        * params.sigma_c**2
        / (params.Em * energy_scale / (math.pi * params.R0**2))
    )
    G_elastic_nd = Pi_elastic * Rt * (Rt + ht) * sigma_t**2
    G_bending_nd = 0.0

    U_SF, phi_k, phi_gamma = calculate_energies_2d_bessel(r, params)
    G_sf_nd = U_SF / energy_scale
    G_k_nd = phi_k / energy_scale
    G_gamma_nd = phi_gamma / energy_scale

    mode_l = mode.lower()
    if mode_l == "reference":
        return G_k_nd + G_gamma_nd + G_elastic_nd + G_bending_nd
    if mode_l == "stable":
        return G_sf_nd + G_k_nd + G_gamma_nd + G_elastic_nd + G_bending_nd
    if mode_l == "components":
        return {
            "elastic": G_elastic_nd,
            "bending": G_bending_nd,
            "stress_fiber": G_sf_nd,
            "adhesion_spring": G_k_nd,
            "adhesion_gamma": G_gamma_nd,
        }
    raise ValueError(f"Unknown mode: {mode}")
