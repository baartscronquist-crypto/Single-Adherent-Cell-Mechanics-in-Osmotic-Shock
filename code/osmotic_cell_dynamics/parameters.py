from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ModelParameterSet:
    """Named scientific parameter set used to reproduce a manuscript scenario."""

    name: str
    rho_0: float = 2e16
    E_SF: float = 1e4
    lambda_sf: float = 0.95
    Em: float = 1230.0
    v_max: float = 500e-9
    active_strain_scale: float = 1.0
    active_strain_mode: str = "dynamic"
    mu: float = 0.5
    hypotonic_final_fraction: float = 0.33
    hypotonic_k: float = 0.07
    hypotonic_t0: float = 0.0
    hypertonic_final_fraction: float = 1.2
    hypertonic_k: float = 0.08
    hypertonic_t0: float = 50.0


MODEL_PARAMETER_SETS: dict[str, ModelParameterSet] = {
    "bm": ModelParameterSet(name="bm"),
    # Historical MATLAB recovery scripts used this set. Keep it named so new
    # scripts do not need loose constants at the top of the file.
    "em_recovery_matlab": ModelParameterSet(
        name="em_recovery_matlab",
        rho_0=3e15,
        lambda_sf=0.96,
    ),
}


@dataclass
class Params:
    """MATLAB-style parameter container with attribute access."""

    parameter_set_name: str = "bm"
    d0: float = 0.5e-6
    Em: float = 1230.0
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
    active_strain_scale: float = 1.0
    active_strain_mode: str = "dynamic"
    enable_live_plot: bool = True
    plot_update_skip: int = 10
    kD: float = 3e4
    energy_quadrature_order: int = 48
    A0: float = 0.0
    k: float = 0.0
    k_off_0: float = 0.0
    hypotonic_final_fraction: float = 0.33
    hypotonic_k: float = 0.07
    hypotonic_t0: float = 0.0
    hypertonic_final_fraction: float = 1.2
    hypertonic_k: float = 0.08
    hypertonic_t0: float = 50.0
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


PARAMETER_ALIASES = {
    "rho_initial": "rho_0",
    "rho": "rho_0",
    "E_SF_fixed": "E_SF",
    "lambda_sf_fixed": "lambda_sf",
    "lambda": "lambda_sf",
    "Em_fixed": "Em",
    "hypotonic_rate": "hypotonic_k",
    "hypertonic_rate": "hypertonic_k",
}


def get_parameter_set(parameter_set: str | ModelParameterSet) -> ModelParameterSet:
    if isinstance(parameter_set, ModelParameterSet):
        return parameter_set
    try:
        return MODEL_PARAMETER_SETS[parameter_set]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_PARAMETER_SETS))
        raise KeyError(f"Unknown parameter set {parameter_set!r}. Valid sets: {valid}") from exc


def apply_parameter_overrides(params: Params, overrides: Mapping[str, Any] | None) -> Params:
    """Apply named overrides before derived parameters are finalized."""

    if not overrides:
        return params
    valid_fields = {field_info.name for field_info in fields(Params)}
    for raw_key, value in overrides.items():
        key = PARAMETER_ALIASES.get(raw_key, raw_key)
        if key not in valid_fields:
            raise KeyError(f"Unknown model parameter override: {raw_key!r}")
        if key in {"parameter_set_name", "active_strain_mode"}:
            setattr(params, key, str(value))
        else:
            setattr(params, key, float(value))
    return params


def finalize_parameters(params: Params) -> Params:
    """Refresh derived parameters and osmotic protocols after any override."""

    params.A0 = 4.0 * np.pi * params.R0**2

    ks = 4.0 * np.pi * params.Rc * params.E / (
        7.0 * (1.0 + params.mu) * (1.0 - params.mu)
    )
    params.k = (params.kb * ks) / (params.kb + ks)
    params.k_off_0 = params.k1_0 + params.k2_0

    params.lambda_ = float(params.lambda_sf)
    params.K = params.Em / (2.0 * (1.0 - params.mu))
    params.rho = params.rho_0

    params.hypotonic = {
        "pai_final": params.pai_out0 * params.hypotonic_final_fraction,
        "k": params.hypotonic_k,
        "t0": params.hypotonic_t0,
    }
    params.hypertonic = {
        "pai_final": params.pai_out0 * params.hypertonic_final_fraction,
        "k": params.hypertonic_k,
        "t0": params.hypertonic_t0,
    }
    return params


def _apply_model_parameter_set(params: Params, parameter_set: ModelParameterSet) -> Params:
    params.parameter_set_name = parameter_set.name
    for field_info in fields(ModelParameterSet):
        if field_info.name == "name":
            continue
        setattr(params, field_info.name, getattr(parameter_set, field_info.name))
    return params


def setup_parameters_2d(
    rho_initial: float | None = None,
    E_SF_fixed: float | None = None,
    lambda_sf_fixed: float | None = None,
    Em_fixed: float | None = None,
    *,
    parameter_set: str | ModelParameterSet = "bm",
    overrides: Mapping[str, Any] | None = None,
) -> Params:
    """Port of setup_parameters_2D.m using the BM run parameters."""

    params = Params()
    _apply_model_parameter_set(params, get_parameter_set(parameter_set))

    legacy_overrides = {
        key: value
        for key, value in {
            "rho_initial": rho_initial,
            "E_SF_fixed": E_SF_fixed,
            "lambda_sf_fixed": lambda_sf_fixed,
            "Em_fixed": Em_fixed,
        }.items()
        if value is not None
    }
    apply_parameter_overrides(params, legacy_overrides)
    apply_parameter_overrides(params, overrides)
    return finalize_parameters(params)
