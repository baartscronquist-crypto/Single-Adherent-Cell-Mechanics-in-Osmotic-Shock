from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bessel_model import active_strain, get_local_properties_bessel_dynamic
from .parameters import Params


@dataclass(frozen=True)
class RunSummary:
    final_volume_norm: float
    peak_volume_norm: float
    final_radius_norm: float
    peak_radius_norm: float
    min_edge_traction_norm: float
    early_min_edge_traction_norm: float
    early_drop_fraction: float
    time_to_min_edge_traction_s: float
    max_edge_traction_norm: float
    peak_edge_velocity_um_s: float
    min_active_strain: float
    max_active_strain: float

    def to_dict(self) -> dict[str, float]:
        return {
            "final_volume_norm": self.final_volume_norm,
            "peak_volume_norm": self.peak_volume_norm,
            "final_radius_norm": self.final_radius_norm,
            "peak_radius_norm": self.peak_radius_norm,
            "min_edge_traction_norm": self.min_edge_traction_norm,
            "early_min_edge_traction_norm": self.early_min_edge_traction_norm,
            "early_drop_fraction": self.early_drop_fraction,
            "time_to_min_edge_traction_s": self.time_to_min_edge_traction_s,
            "max_edge_traction_norm": self.max_edge_traction_norm,
            "peak_edge_velocity_um_s": self.peak_edge_velocity_um_s,
            "min_active_strain": self.min_active_strain,
            "max_active_strain": self.max_active_strain,
        }


def normalize_to_initial(
    values: np.ndarray,
    *,
    min_relative_scale: float = 1e-8,
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    scale = float(arr[0])
    max_abs = float(np.nanmax(np.abs(arr))) if np.any(np.isfinite(arr)) else 0.0
    min_scale = max(1e-30, max_abs * min_relative_scale)
    if not np.isfinite(scale) or abs(scale) < min_scale:
        return np.full_like(arr, np.nan, dtype=float)
    return arr / scale


def edge_velocity(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    r_arr = np.asarray(r, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    if r_arr.size <= 1:
        return np.zeros_like(r_arr)
    return np.gradient(r_arr, t_arr)


def edge_traction_timeseries(
    r: np.ndarray,
    v_edge: np.ndarray,
    params: Params,
) -> np.ndarray:
    r_arr = np.asarray(r, dtype=float)
    v_arr = np.asarray(v_edge, dtype=float)
    traction = np.zeros_like(r_arr, dtype=float)
    for i, (r_val, v_val) in enumerate(zip(r_arr, v_arr)):
        if not np.isfinite(r_val) or r_val <= 0.0:
            traction[i] = 0.0
            continue
        u_vec, rho_vec, _ = get_local_properties_bessel_dynamic(
            np.asarray([r_val], dtype=float),
            float(r_val),
            float(v_val),
            params,
        )
        if u_vec.size == 0:
            traction[i] = 0.0
            continue
        traction[i] = float(rho_vec[0] * params.k * (-float(u_vec[0])))
    return traction


def active_strain_timeseries(v_edge: np.ndarray, params: Params) -> np.ndarray:
    return np.asarray([active_strain(float(v), params) for v in v_edge], dtype=float)


def enrich_results_for_analysis(
    t: np.ndarray,
    result: dict[str, np.ndarray],
    params: Params,
) -> dict[str, np.ndarray]:
    enriched = {key: np.asarray(value).copy() for key, value in result.items()}
    enriched["t"] = np.asarray(t, dtype=float).copy()
    v_edge = edge_velocity(enriched["r"], t)
    traction = edge_traction_timeseries(enriched["r"], v_edge, params)
    eps_active = active_strain_timeseries(v_edge, params)
    enriched["edge_velocity"] = v_edge
    enriched["edge_traction"] = traction
    enriched["edge_traction_norm"] = normalize_to_initial(
        traction,
        min_relative_scale=1e-4,
    )
    enriched["active_strain"] = eps_active
    enriched["volume_norm"] = normalize_to_initial(enriched["volume"])
    enriched["radius_norm"] = normalize_to_initial(enriched["r"])
    return enriched


def summarize_enriched_result(enriched: dict[str, np.ndarray]) -> RunSummary:
    t = np.asarray(enriched["t"], dtype=float)
    traction_norm = np.asarray(enriched["edge_traction_norm"], dtype=float)
    finite_traction = np.isfinite(traction_norm)
    if t.size == 0:
        early_mask = np.asarray([], dtype=bool)
        time_to_min = float("nan")
    elif not np.any(finite_traction):
        early_mask = t <= min(float(t[-1]), 50.0)
        time_to_min = float("nan")
    else:
        early_limit = min(float(t[-1]), 50.0)
        early_mask = t <= early_limit
        time_to_min = float(t[int(np.nanargmin(traction_norm))])
    early_min = (
        float(np.nanmin(traction_norm[early_mask]))
        if np.any(early_mask) and np.any(np.isfinite(traction_norm[early_mask]))
        else float("nan")
    )
    return RunSummary(
        final_volume_norm=float(enriched["volume_norm"][-1]),
        peak_volume_norm=float(np.nanmax(enriched["volume_norm"])),
        final_radius_norm=float(enriched["radius_norm"][-1]),
        peak_radius_norm=float(np.nanmax(enriched["radius_norm"])),
        min_edge_traction_norm=(
            float(np.nanmin(traction_norm)) if np.any(finite_traction) else float("nan")
        ),
        early_min_edge_traction_norm=early_min,
        early_drop_fraction=float(1.0 - early_min),
        time_to_min_edge_traction_s=time_to_min,
        max_edge_traction_norm=(
            float(np.nanmax(traction_norm)) if np.any(finite_traction) else float("nan")
        ),
        peak_edge_velocity_um_s=float(np.nanmax(np.abs(enriched["edge_velocity"])) * 1e6),
        min_active_strain=float(np.nanmin(enriched["active_strain"])),
        max_active_strain=float(np.nanmax(enriched["active_strain"])),
    )
