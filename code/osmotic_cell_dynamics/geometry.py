from __future__ import annotations

import math

from .parameters import Params


def spherical_cap_area(R: float, h: float) -> float:
    return 2.0 * math.pi * R * (R + h)


def spherical_cap_volume(R: float, h: float) -> float:
    return (math.pi / 3.0) * (R + h) ** 2 * (2.0 * R - h)


def contact_radius(R: float, h: float) -> float:
    return math.sqrt(max(0.0, R * R - h * h))


def sigma_from_geometry(R: float, h: float, params: Params) -> float:
    area = spherical_cap_area(R, h)
    return params.K * (area / params.A0 - 1.0) - params.sigma_a


def get_geom_from_sigma_t(sigma_t: float, params: Params) -> tuple[float, float]:
    """Port of get_geom_from_sigma_t.m.

    Returns dimensionless (Rt, ht). Invalid geometries are returned as NaN,
    matching the MATLAB code's penalty workflow.
    """

    Rt = math.nan
    ht = math.nan

    Em_tilde = params.Em / params.sigma_c
    sigma_a_tilde = params.sigma_a / params.sigma_c
    Pi1 = (2.0 * params.sigma_c * params.d0) / (params.R0 * params.delta_pai_c)
    Pi2 = (params.beta * params.sigma_c) / params.gamma

    Rt_calc = Pi1 * sigma_t * (Pi2 * (sigma_t - 1.0) - 1.0)
    A_coeff = Em_tilde / (2.0 * (1.0 - params.mu))
    B_coeff = sigma_a_tilde

    if abs(Rt_calc) < 1e-9:
        return Rt, ht

    term1 = (sigma_t + B_coeff) / A_coeff + 1.0
    ht_calc = (2.0 / Rt_calc) * term1 - Rt_calc

    if Rt_calc > 0.0 and ht_calc < Rt_calc:
        Rt = Rt_calc
        ht = ht_calc

    return Rt, ht
