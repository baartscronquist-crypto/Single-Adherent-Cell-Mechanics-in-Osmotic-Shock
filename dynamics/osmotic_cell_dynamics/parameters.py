from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Params:
    """MATLAB-style parameter container with attribute access."""

    d0: float = 0.5e-6
    Em: float = 4000.0
    sigma_a: float = -100.0
    sigma_s: float = 3000.0
    sigma_c: float = 1000.0
    delta_pai_c: float = 3e10
    R0: float = 8e-6
    gamma: float = 10e-17
    beta: float = 5e-11
    mu: float = 0.5
    kb_bend: float = 2e-19
    k_on: float = 20e4
    k_B: float = 1.38e-23
    T: float = 310.0
    h_SF: float = 1e-6
    nu_SF: float = 0.3
    E: float = 1000.0
    Rc: float = 7e-9
    kb: float = 1e-4
    k1_0: float = 3.0
    k2_0: float = 0.01
    x_c: float = 8e-10
    x_s: float = 4e-10
    pai_out0: float = 5e5
    R_k: float = 8.314
    dt: float = 0.02
    time_total: float = 250.0
    alpha: float = 25e-11
    rho_0: float = 2e16
    E_SF: float = 1e4
    lambda_sf: float = 0.95
    K: float = 0.0
    rho: float = 2e16
    lambda_: float = 0.95
    v_max: float = 500e-9
    enable_live_plot: bool = True
    plot_update_skip: int = 10
    kD: float = 3e4
    energy_quadrature_order: int = 48
    A0: float = 0.0
    k: float = 0.0
    k_off_0: float = 0.0
    hypotonic: dict[str, float] = field(default_factory=dict)
    hypertonic: dict[str, float] = field(default_factory=dict)

    # Fields filled during the run.
    W_ref: float | None = None
    rho_bound: float | None = None
    r0: float | None = None
    n0: float | None = None
    sigma0: float | None = None

    @property
    def lambda_sf_alias(self) -> float:
        return self.lambda_sf

    @property
    def lambda_value(self) -> float:
        """Avoid using the Python keyword `lambda` as an attribute name."""

        return self.lambda_

    def to_dict(self) -> dict[str, Any]:
        out = {}
        for key, value in self.__dict__.items():
            if isinstance(value, np.generic):
                out[key] = value.item()
            else:
                out[key] = value
        out["lambda"] = self.lambda_
        return out


def setup_parameters_2d(
    rho_initial: float = 2e16,
    E_SF_fixed: float = 1e4,
    lambda_sf_fixed: float = 0.95,
    Em_fixed: float = 1230.0,
) -> Params:
    """Port of setup_parameters_2D.m using the BM run parameters."""

    params = Params()
    params.A0 = 4.0 * np.pi * params.R0**2

    ks = 4.0 * np.pi * params.Rc * params.E / (
        7.0 * (1.0 + params.mu) * (1.0 - params.mu)
    )
    params.k = (params.kb * ks) / (params.kb + ks)
    params.k_off_0 = params.k1_0 + params.k2_0

    params.rho_0 = float(rho_initial)
    params.E_SF = float(E_SF_fixed)
    params.lambda_sf = float(lambda_sf_fixed)
    params.lambda_ = float(lambda_sf_fixed)
    params.Em = float(Em_fixed)
    params.K = params.Em / (2.0 * (1.0 - params.mu))
    params.rho = params.rho_0

    params.hypotonic = {
        "pai_final": params.pai_out0 * 0.33,
        "k": 0.07,
        "t0": 0.0,
    }
    params.hypertonic = {
        "pai_final": params.pai_out0 * 1.2,
        "k": 0.08,
        "t0": 50.0,
    }
    return params
