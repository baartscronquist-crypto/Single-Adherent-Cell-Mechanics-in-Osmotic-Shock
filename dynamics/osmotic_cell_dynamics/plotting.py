from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .parameters import Params


def _normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    first = arr[0]
    scale = first if np.isfinite(first) and abs(first) > 1e-30 else 1.0
    return arr / scale


def plot_hypo_hype_comparison_normalized(
    t: np.ndarray,
    results_storage: dict[str, dict[str, np.ndarray]],
    params: Params,
):
    """Readable Python replacement for plot_hypo_hype_comparison_normalized.m.

    The MATLAB plotting script is mainly a reporting layer.  This figure keeps
    the same intent: compare normalized geometry, osmotic pressure, cortical
    tension and energy components for each simulated osmotic condition.
    """

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2), constrained_layout=True)
    axes = axes.ravel()

    for case, result in results_storage.items():
        tt = np.asarray(result["t"], dtype=float)
        label = case
        axes[0].plot(tt, _normalize(result["R"]), label=f"{label} R/R0")
        axes[0].plot(tt, _normalize(result["h"]), linestyle="--", label=f"{label} h/h0")
        axes[1].plot(tt, _normalize(result["r"]), label=label)
        axes[2].plot(tt, result["pai_out"] / params.pai_out0, label=f"{label} outside")
        axes[2].plot(tt, result["pai_in"] / params.pai_out0, linestyle="--", label=f"{label} inside")
        axes[3].plot(tt, result["sigma"], label=label)
        axes[4].plot(tt, _normalize(result["volume"]), label=label)
        axes[5].plot(tt, _normalize(result["Pi_total"]), label=f"{label} total")
        axes[5].plot(tt, _normalize(result["U_SF"]), linestyle="--", label=f"{label} SF")
        axes[5].plot(tt, _normalize(result["phi_m"]), linestyle=":", label=f"{label} membrane")

    axes[0].set_title("Cap Geometry")
    axes[0].set_ylabel("Normalized length")
    axes[1].set_title("Adhesion Radius")
    axes[1].set_ylabel("r / r(0)")
    axes[2].set_title("Osmotic Pressure")
    axes[2].set_ylabel("Pi / Pi_out(0)")
    axes[3].set_title("Cortical Tension")
    axes[3].set_ylabel("sigma [Pa]")
    axes[4].set_title("Volume")
    axes[4].set_ylabel("V / V(0)")
    axes[5].set_title("Energy Terms")
    axes[5].set_ylabel("Normalized energy")

    for ax in axes:
        ax.set_xlabel("Time [s]")
        ax.grid(True, linewidth=0.4, alpha=0.35)
        ax.legend(fontsize=7)

    fig.suptitle("Osmotic Cell Dynamics", fontsize=14)
    return fig
