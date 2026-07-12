#!/usr/bin/env python3
"""Em=1230 vs Em=600 at dt=0.01s, 250s — with edge traction computation.

Uses dt=0.01 (the converged, MATLAB-compatible time step) instead of the
previous dt=0.05.  Also computes edge traction T_edge(t) via the Bessel-based
local mechanics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "dynamics"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from osmotic_cell_dynamics.dynamics import (
    build_initial_conditions,
    solve_dynamics_1eqn_nodraw,
)
from osmotic_cell_dynamics.geometry import contact_radius, get_geom_from_sigma_t
from osmotic_cell_dynamics.parameters import setup_parameters_2d
from osmotic_cell_dynamics.solvers import solve_reference_state, solve_stable_state


def edge_velocity(r: np.ndarray, dt: float) -> np.ndarray:
    v = np.zeros_like(r)
    if r.size < 2:
        return v
    v[0] = (r[1] - r[0]) / dt
    v[1:-1] = (r[2:] - r[:-2]) / (2.0 * dt)
    v[-1] = (r[-1] - r[-2]) / dt
    return v


def traction_timeseries(r: np.ndarray, v_edge: np.ndarray,
                        params) -> np.ndarray:
    from osmotic_cell_dynamics.bessel_model import get_local_properties_bessel_dynamic

    T = np.zeros_like(r) * np.nan
    for i in range(r.size):
        ri = float(r[i])
        vi = float(v_edge[i])
        if not np.isfinite(ri) or ri <= 0.0:
            T[i] = 0.0
            continue
        u_vec, rho_vec, _ = get_local_properties_bessel_dynamic(
            np.asarray([ri], dtype=float), ri, vi, params
        )
        if u_vec.size == 0:
            T[i] = 0.0
        else:
            T[i] = float(rho_vec[0] * params.k * (-float(u_vec[0])))
    return T


def run_em(Em: float, label: str, T_total: float, dt: float, q: int,
           out_dir: Path):
    print(f"\n{'='*60}")
    print(f"  Em = {Em}  ({label})  —  {T_total}s, dt={dt}, q={q}")
    print(f"{'='*60}", flush=True)

    params = setup_parameters_2d(2e16, 1e4, 0.95, Em)
    params.time_total = T_total
    params.dt = dt
    params.energy_quadrature_order = q

    sr, ef, prof = solve_reference_state(params)
    params.W_ref = float(prof["W_ref"])
    params.rho_bound = float(prof["rho_bound"])
    Rt, ht = get_geom_from_sigma_t(sr, params)
    params.r0 = contact_radius(Rt * params.R0, ht * params.R0)

    si, ef2, _, _ = solve_stable_state(params, sr)
    ic = build_initial_conditions(params, si)
    params.n0 = ic.n
    params.sigma0 = ic.sigma

    print(f"  R0={ic.R*1e6:.3f}um  h0={ic.h*1e6:.3f}um  "
          f"sigma0={ic.sigma:.1f}Pa  r0={params.r0*1e6:.3f}um", flush=True)

    t, res = solve_dynamics_1eqn_nodraw(params, "hypotonic", ic, progress=True)
    rr = res["R"] / ic.R

    # traction
    v_edge = edge_velocity(res["r"], dt)
    T_edge = traction_timeseries(res["r"], v_edge, params)
    res["v_edge"] = v_edge
    res["T_edge"] = T_edge

    print(f"  Final: R={res['R'][-1]*1e6:.3f}um  R/R0={rr[-1]:.4f}  "
          f"r={res['r'][-1]*1e6:.3f}um  sigma={res['sigma'][-1]:.1f}Pa  "
          f"T_edge={T_edge[-1]:.4e}", flush=True)

    # save CSV
    csv_path = out_dir / f"em_{Em}_dt001_250s.csv"
    fields = ["t", "R", "R_over_R0", "h", "r", "sigma",
              "volume", "pai_in", "pai_out", "delta_pai",
              "Pi_total", "U_SF", "phi_k", "phi_gamma", "phi_m",
              "v_edge", "T_edge"]
    arr = np.column_stack([
        t, res["R"], rr, res["h"], res["r"], res["sigma"],
        res["volume"], res["pai_in"], res["pai_out"], res["delta_pai"],
        res["Pi_total"], res["U_SF"], res["phi_k"], res["phi_gamma"], res["phi_m"],
        v_edge, T_edge,
    ])
    np.savetxt(csv_path, arr, delimiter=",", header=",".join(fields), comments="")
    print(f"  Saved -> {csv_path.name}", flush=True)
    return t, res, params, ic


def make_plots(t1, res1, Em1, t2, res2, Em2, out_dir: Path):
    # Panel 1: R/R0 and traction overlay
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    # top-left: R/R0
    ax = axes[0, 0]
    ax.plot(t1, res1["R"] / res1["R"][0], "C0", lw=1.5, label=f"Em={Em1}")
    ax.plot(t2, res2["R"] / res2["R"][0], "C3", lw=1.5, label=f"Em={Em2}")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("R / R0")
    ax.set_title("Normalized Radius"); ax.legend(); ax.grid(alpha=0.3)

    # top-right: r_adh
    ax = axes[0, 1]
    ax.plot(t1, res1["r"] * 1e6, "C0", lw=1.5, label=f"Em={Em1}")
    ax.plot(t2, res2["r"] * 1e6, "C3", lw=1.5, label=f"Em={Em2}")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Adhesion radius (um)")
    ax.set_title("Adhesion Radius"); ax.legend(); ax.grid(alpha=0.3)

    # bottom-left: traction (absolute, pN)
    ax = axes[1, 0]
    ax.plot(t1, res1["T_edge"] * 1e12, "C0", lw=1.5, label=f"Em={Em1}")
    ax.plot(t2, res2["T_edge"] * 1e12, "C3", lw=1.5, label=f"Em={Em2}")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("T_edge (pN)")
    ax.set_title("Edge Traction Force"); ax.legend(); ax.grid(alpha=0.3)

    # bottom-right: sigma
    ax = axes[1, 1]
    ax.plot(t1, res1["sigma"] * 1e-3, "C0", lw=1.5, label=f"Em={Em1}")
    ax.plot(t2, res2["sigma"] * 1e-3, "C3", lw=1.5, label=f"Em={Em2}")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Cortical tension (kPa)")
    ax.set_title("Cortical Tension"); ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(f"Em={Em1} vs {Em2} — hypotonic 250s, dt=0.01s", fontsize=13,
                 fontweight="bold")
    fig.savefig(out_dir / "em_250s_dt001_comparison.png", dpi=150)
    plt.close()

    # Panel 2: normalized traction overlay
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    T1n = res1["T_edge"] / res1["T_edge"][0]
    T2n = res2["T_edge"] / res2["T_edge"][0]
    ax2.plot(t1, T1n, "C0", lw=1.5, label=f"Em={Em1}")
    ax2.plot(t2, T2n, "C3", lw=1.5, label=f"Em={Em2}")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("T / T(0)")
    ax2.set_title(f"Normalized Edge Traction (dt=0.01s)")
    ax2.legend(); ax2.grid(alpha=0.3)
    fig2.savefig(out_dir / "em_250s_dt001_traction.png", dpi=150)
    plt.close()

    print(f"\n  Figures saved to {out_dir}")


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--time-total", type=float, default=250.0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--quadrature-order", type=int, default=12)
    p.add_argument("--output-dir", type=Path,
                   default=Path("tools/em_250s_R_comparison"))
    args = p.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    t1, res1, p1, ic1 = run_em(1230, "baseline", args.time_total, args.dt,
                                 args.quadrature_order, out)
    t2, res2, p2, ic2 = run_em(600, "soft", args.time_total, args.dt,
                                 args.quadrature_order, out)

    make_plots(t1, res1, 1230, t2, res2, 600, out)

    # summary
    print(f"\n{'='*60}")
    print(f"  Summary (dt={args.dt}s)")
    print(f"{'='*60}")
    print(f"{'':>12s}  {'Em=1230':>16s}  {'Em=600':>16s}")
    print(f"  {'R0 (um)':>10s}  {ic1.R*1e6:16.3f}  {ic2.R*1e6:16.3f}")
    print(f"  {'h0 (um)':>10s}  {ic1.h*1e6:16.3f}  {ic2.h*1e6:16.3f}")
    print(f"  {'R_f (um)':>10s}  {res1['R'][-1]*1e6:16.3f}  {res2['R'][-1]*1e6:16.3f}")
    print(f"  {'R/R0':>10s}  {res1['R'][-1]/ic1.R:16.4f}  {res2['R'][-1]/ic2.R:16.4f}")
    print(f"  {'r_f (um)':>10s}  {res1['r'][-1]*1e6:16.3f}  {res2['r'][-1]*1e6:16.3f}")
    print(f"  {'sigma_f':>10s}  {res1['sigma'][-1]:16.1f}  {res2['sigma'][-1]:16.1f}")
    print(f"  {'T_edge':>10s}  {res1['T_edge'][-1]:16.4e}  {res2['T_edge'][-1]:16.4e}")
    print(f"\nAll outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
