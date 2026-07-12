from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.io import savemat

from .bessel_model import calculate_energies_2d_bessel_dynamic
from .energies import calculate_macro_energies
from .geometry import contact_radius, get_geom_from_sigma_t, sigma_from_geometry, spherical_cap_area, spherical_cap_volume
from .parameters import Params, setup_parameters_2d
from .solvers import solve_next_step_robust_dynamic_1eqn, solve_reference_state, solve_stable_state
from .stimulus import generate_smooth_pai


@dataclass
class InitialConditions:
    R: float
    h: float
    sigma: float
    pai_in: float
    n: float


@dataclass
class RunArtifacts:
    t: np.ndarray
    results_storage: dict[str, dict[str, np.ndarray]]
    params: Params
    initial_conditions: InitialConditions
    output_dir: Path | None


def calculate_ion_increment(Y_prev: np.ndarray, pai_out_current: float, params: Params) -> float:
    R_prev = float(Y_prev[0])
    h_prev = float(Y_prev[1])
    sigma_prev = float(Y_prev[2])
    n_prev = float(Y_prev[3])

    V_prev = spherical_cap_volume(R_prev, h_prev)
    A_prev = spherical_cap_area(R_prev, h_prev)
    pai_in_prev = n_prev * params.R_k * params.T / V_prev
    delta_pi_prev = pai_in_prev - pai_out_current

    if sigma_prev <= params.sigma_c:
        J1 = 0.0
    elif sigma_prev >= params.sigma_s:
        J1 = -params.beta * (params.sigma_s - params.sigma_c) * delta_pi_prev
    else:
        J1 = -params.beta * (sigma_prev - params.sigma_c) * delta_pi_prev
    J2 = params.gamma * (params.delta_pai_c - delta_pi_prev)
    return params.dt * (J1 + J2) * A_prev


def build_initial_conditions(params: Params, sigma_t_init: float) -> InitialConditions:
    Rt_init, ht_init = get_geom_from_sigma_t(sigma_t_init, params)
    if not math.isfinite(Rt_init):
        raise RuntimeError("Invalid initial geometry from sigma_t_init")
    R = Rt_init * params.R0
    h = ht_init * params.R0
    sigma = sigma_from_geometry(R, h, params)
    V = spherical_cap_volume(R, h)
    pai_in = params.pai_out0 + 2.0 * params.d0 * sigma / R
    n = pai_in * V / (params.R_k * params.T)
    return InitialConditions(R=R, h=h, sigma=sigma, pai_in=pai_in, n=n)


def prepare_default_run_parameters(
    *,
    parameter_set: str = "bm",
    parameter_overrides: Mapping[str, Any] | None = None,
    time_total: float | None = None,
    dt: float | None = None,
    quadrature_order: int | None = None,
) -> tuple[Params, InitialConditions, dict[str, object]]:
    params = setup_parameters_2d(
        parameter_set=parameter_set,
        overrides=parameter_overrides,
    )
    if time_total is not None:
        params.time_total = float(time_total)
    if dt is not None:
        params.dt = float(dt)
    if quadrature_order is not None:
        params.energy_quadrature_order = int(quadrature_order)

    sigma_t_ref, exitflag_ref, profile_data_ref = solve_reference_state(params)
    if exitflag_ref <= 0:
        raise RuntimeError("Reference-state solve failed")
    params.W_ref = float(profile_data_ref["W_ref"])
    params.rho_bound = float(profile_data_ref["rho_bound"])

    Rt_ref, ht_ref = get_geom_from_sigma_t(sigma_t_ref, params)
    if not math.isfinite(Rt_ref):
        raise RuntimeError("Invalid reference geometry")
    R_ref = Rt_ref * params.R0
    h_ref = ht_ref * params.R0
    params.r0 = contact_radius(R_ref, h_ref)

    sigma_t_init, exitflag_init, stable_components, stable_profile = solve_stable_state(
        params, sigma_t_ref
    )
    if exitflag_init <= 0:
        raise RuntimeError("Initial stable-state solve failed")

    initial_conditions = build_initial_conditions(params, sigma_t_init)
    params.n0 = initial_conditions.n
    params.sigma0 = initial_conditions.sigma

    diagnostics = {
        "sigma_t_ref": sigma_t_ref,
        "reference_profile": profile_data_ref,
        "sigma_t_init": sigma_t_init,
        "stable_components": stable_components,
        "stable_profile": stable_profile,
    }
    return params, initial_conditions, diagnostics


def solve_dynamics_1eqn_nodraw(
    params: Params,
    model_type: str,
    initial_conditions: InitialConditions,
    *,
    progress: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    num_steps = int(math.ceil(params.time_total / params.dt))
    t = np.arange(num_steps, dtype=float) * params.dt
    Y_solution = np.zeros((num_steps, 9), dtype=float)

    R_init = initial_conditions.R
    h_init = initial_conditions.h
    sigma_init = initial_conditions.sigma
    n_init = initial_conditions.n

    Y_solution[0, 0] = R_init
    Y_solution[0, 1] = h_init
    Y_solution[0, 2] = sigma_init
    Y_solution[0, 3] = n_init

    r_init = contact_radius(R_init, h_init)
    U_SF_init, phi_k_init, phi_gamma_init = calculate_energies_2d_bessel_dynamic(
        r_init, 0.0, params
    )
    phi_m_init, _ = calculate_macro_energies(R_init, h_init, params)
    Pi_init = U_SF_init + phi_k_init + phi_gamma_init + phi_m_init
    Y_solution[0, 4:] = [Pi_init, U_SF_init, phi_k_init, phi_gamma_init, phi_m_init]

    progress_stride = max(1, round(num_steps / 20))
    actual_steps = num_steps
    for i in range(1, num_steps):
        time_current = float(t[i])
        Y_prev = Y_solution[i - 1, :]
        n_prev = float(Y_prev[3])
        pai_out_current = float(
            generate_smooth_pai(model_type, time_current, params.pai_out0, params)
        )
        n_current = n_prev + calculate_ion_increment(Y_prev, pai_out_current, params)
        R_new, h_new, success = solve_next_step_robust_dynamic_1eqn(
            params, Y_prev, n_current, pai_out_current, params.dt, time_current
        )
        if not success:
            actual_steps = i
            break

        sigma_new = sigma_from_geometry(R_new, h_new, params)
        Y_solution[i, 0] = R_new
        Y_solution[i, 1] = h_new
        Y_solution[i, 2] = sigma_new
        Y_solution[i, 3] = n_current

        r_prev = contact_radius(float(Y_prev[0]), float(Y_prev[1]))
        r_current = contact_radius(R_new, h_new)
        v_edge_current = (r_current - r_prev) / params.dt
        U_SF_new, phi_k_new, phi_gamma_new = calculate_energies_2d_bessel_dynamic(
            r_current, v_edge_current, params
        )
        phi_m_new, _ = calculate_macro_energies(R_new, h_new, params)
        Pi_new = U_SF_new + phi_k_new + phi_gamma_new + phi_m_new
        Y_solution[i, 4:] = [Pi_new, U_SF_new, phi_k_new, phi_gamma_new, phi_m_new]

        if progress and i % progress_stride == 0:
            print(f"...{(i / num_steps) * 100:.1f}% (t={time_current:.4f} s)")

    if actual_steps < num_steps:
        t = t[:actual_steps]
        Y_solution = Y_solution[:actual_steps, :]

    results: dict[str, np.ndarray] = {
        "t": t.copy(),
        "R": Y_solution[:, 0].copy(),
        "h": Y_solution[:, 1].copy(),
        "sigma": Y_solution[:, 2].copy(),
        "n": Y_solution[:, 3].copy(),
        "Pi_total": Y_solution[:, 4].copy(),
        "U_SF": Y_solution[:, 5].copy(),
        "phi_k": Y_solution[:, 6].copy(),
        "phi_gamma": Y_solution[:, 7].copy(),
        "phi_m": Y_solution[:, 8].copy(),
    }
    results["r"] = np.sqrt(np.maximum(0.0, results["R"] ** 2 - results["h"] ** 2))
    results["r0_ref"] = np.ones_like(t) * float(params.r0 or np.nan)
    results["volume"] = (np.pi / 3.0) * (results["R"] + results["h"]) ** 2 * (
        2.0 * results["R"] - results["h"]
    )
    results["area"] = 2.0 * np.pi * results["R"] * (results["R"] + results["h"])
    results["pai_in"] = results["n"] * params.R_k * params.T / results["volume"]
    results["pai_out"] = generate_smooth_pai(model_type, t, params.pai_out0, params)
    results["delta_pai"] = results["pai_in"] - results["pai_out"]
    results["delta_dP"] = 2.0 * results["sigma"] * params.d0 / results["R"]
    return t, results


def run_dynamics_simulation(
    *,
    cases: tuple[str, ...] = ("hypotonic",),
    output_dir: str | Path | None = None,
    parameter_set: str = "bm",
    parameter_overrides: Mapping[str, Any] | None = None,
    time_total: float | None = None,
    dt: float | None = None,
    quadrature_order: int | None = None,
    progress: bool = True,
) -> RunArtifacts:
    print("--- Starting osmotic dynamics simulation ---")
    params, initial_conditions, diagnostics = prepare_default_run_parameters(
        parameter_set=parameter_set,
        parameter_overrides=parameter_overrides,
        time_total=time_total,
        dt=dt,
        quadrature_order=quadrature_order,
    )
    print(
        "Initial state: "
        f"R={initial_conditions.R:.6e}, h={initial_conditions.h:.6e}, "
        f"sigma={initial_conditions.sigma:.6e}, n={initial_conditions.n:.6e}"
    )

    results_storage: dict[str, dict[str, np.ndarray]] = {}
    t_last: np.ndarray | None = None
    for case in cases:
        print(f"--- Running case: {case} ---")
        t, results = solve_dynamics_1eqn_nodraw(
            params, case, initial_conditions, progress=progress
        )
        results_storage[case] = results
        t_last = t
    assert t_last is not None

    out_path = Path(output_dir) if output_dir is not None else None
    artifacts = RunArtifacts(
        t=t_last,
        results_storage=results_storage,
        params=params,
        initial_conditions=initial_conditions,
        output_dir=out_path,
    )
    if out_path is not None:
        save_run_artifacts(artifacts, diagnostics)
    return artifacts


def save_run_artifacts(artifacts: RunArtifacts, diagnostics: dict[str, object] | None = None) -> None:
    from .plotting import plot_hypo_hype_comparison_normalized

    if artifacts.output_dir is None:
        return
    out = artifacts.output_dir
    out.mkdir(parents=True, exist_ok=True)

    mat_results = {
        case: {key: np.asarray(value) for key, value in result.items()}
        for case, result in artifacts.results_storage.items()
    }
    savemat(
        out / "dynamic_data.mat",
        {
            "t": artifacts.t,
            "results_storage": mat_results,
            "params": artifacts.params.to_dict(),
            "initial_conditions": asdict(artifacts.initial_conditions),
        },
        do_compression=True,
    )
    np.savez_compressed(
        out / "dynamic_data.npz",
        t=artifacts.t,
        **{
            f"{case}_{key}": np.asarray(value)
            for case, result in artifacts.results_storage.items()
            for key, value in result.items()
        },
    )
    (out / "params.json").write_text(
        json.dumps(artifacts.params.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "initial_conditions.json").write_text(
        json.dumps(asdict(artifacts.initial_conditions), indent=2), encoding="utf-8"
    )
    if diagnostics is not None:
        serializable = _jsonify_diagnostics(diagnostics)
        (out / "solve_diagnostics.json").write_text(
            json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    for case, result in artifacts.results_storage.items():
        keys = [
            "t",
            "R",
            "h",
            "r",
            "sigma",
            "n",
            "volume",
            "pai_in",
            "pai_out",
            "delta_pai",
            "delta_dP",
            "Pi_total",
            "U_SF",
            "phi_k",
            "phi_gamma",
            "phi_m",
        ]
        arr = np.column_stack([np.asarray(result[k]) for k in keys])
        header = ",".join(keys)
        np.savetxt(out / f"{case}_timeseries.csv", arr, delimiter=",", header=header, comments="")

    fig = plot_hypo_hype_comparison_normalized(
        artifacts.t,
        artifacts.results_storage,
        artifacts.params,
    )
    fig.savefig(out / "dynamics_comparison_plot.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "dynamics_comparison_plot_HQ.png", dpi=300, bbox_inches="tight")


def _jsonify_diagnostics(value):
    if isinstance(value, dict):
        return {k: _jsonify_diagnostics(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
