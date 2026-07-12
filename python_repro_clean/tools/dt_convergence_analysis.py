#!/usr/bin/env python3
"""dt convergence analysis -- small-dt focus (0.10 -> 0.001 s).

Saves intermediate CSVs per dt so no data is lost if a later dt stalls.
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
from osmotic_cell_dynamics.analysis import enrich_results_for_analysis
from osmotic_cell_dynamics.geometry import contact_radius, get_geom_from_sigma_t
from osmotic_cell_dynamics.parameters import setup_parameters_2d
from osmotic_cell_dynamics.solvers import solve_reference_state, solve_stable_state

DT_VALUES = [0.10, 0.05, 0.02, 0.01, 0.005]
EM = 1230.0


def run_one_dt(dt: float, time_total: float, quad_order: int,
               out_dir: Path) -> tuple[np.ndarray, np.ndarray, float] | None:
    steps_est = int(time_total / dt)
    print(f"\n{'='*50}")
    print(f"  dt = {dt:.3f} s  (~{steps_est} steps)")
    print(f"{'='*50}", flush=True)

    params = setup_parameters_2d(2e16, 1e4, 0.95, EM)
    params.time_total = time_total
    params.dt = dt
    params.energy_quadrature_order = quad_order

    sigma_t_ref, eflag, prof = solve_reference_state(params)
    if eflag <= 0:
        print(f"  FAILED: reference solve", flush=True)
        return None
    params.W_ref = float(prof["W_ref"])
    params.rho_bound = float(prof["rho_bound"])
    Rt_ref, ht_ref = get_geom_from_sigma_t(sigma_t_ref, params)
    params.r0 = contact_radius(Rt_ref * params.R0, ht_ref * params.R0)

    sigma_t_init, eflag2, _, _ = solve_stable_state(params, sigma_t_ref)
    if eflag2 <= 0:
        print(f"  FAILED: stable solve", flush=True)
        return None
    ic = build_initial_conditions(params, sigma_t_init)
    params.n0 = ic.n
    params.sigma0 = ic.sigma

    t, res = solve_dynamics_1eqn_nodraw(params, "hypotonic", ic, progress=True)
    enriched = enrich_results_for_analysis(t, res, params)
    R_over_R0 = res["R"] / ic.R

    # save immediately
    csv_path = out_dir / f"dt_{dt:.3f}.csv"
    header = (
        "t,R,R_over_R0,h,r,sigma,volume,pai_in,pai_out,delta_pai,"
        "edge_velocity,edge_traction_norm,active_strain"
    )
    arr = np.column_stack([
        t, res["R"], R_over_R0, res["h"], res["r"], res["sigma"],
        res["volume"], res["pai_in"], res["pai_out"], res["delta_pai"],
        enriched["edge_velocity"], enriched["edge_traction_norm"],
        enriched["active_strain"],
    ])
    np.savetxt(csv_path, arr, delimiter=",", header=header, comments="")
    print(f"  steps={len(t)}  R/R0_final={R_over_R0[-1]:.8f}  "
          f"r_final={res['r'][-1]*1e6:.3f} um  saved -> {csv_path.name}",
          flush=True)
    return t, R_over_R0, ic.R


def main():
    import argparse
    p = argparse.ArgumentParser(description="dt convergence — small dt focus")
    p.add_argument("--time-total", type=float, default=20.0,
                   help="Simulation duration per dt (s). Default 20.")
    p.add_argument("--quadrature-order", type=int, default=12,
                   help="Gauss-Legendre order. Default 12.")
    p.add_argument("--output-dir", type=Path,
                   default=Path("tools/dt_convergence"))
    args = p.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- run all dt values, save as we go ----------------------------------
    results: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    R0 = None
    for dt in DT_VALUES:
        ret = run_one_dt(dt, args.time_total, args.quadrature_order, out)
        if ret is None:
            continue
        t, R_norm, r0_val = ret
        if R0 is None:
            R0 = r0_val
        results[dt] = (t, R_norm)

    if len(results) < 2:
        print("ERROR: need at least 2 successful dt runs for convergence analysis")
        return

    # ---- error vs finest completed dt --------------------------------------
    dt_done = sorted(results.keys(), reverse=True)
    dt_finest = min(dt_done)
    t_ref, R_ref = results[dt_finest]
    ref_excursion = float(np.nanmax(R_ref) - np.nanmin(R_ref))
    if ref_excursion <= 0:
        ref_excursion = 1.0

    dt_list, rmse_list, max_err_list = [], [], []
    rel_rmse_list, rel_max_err_list = [], []

    print(f"\n{'='*70}")
    print(f"  Convergence summary  (ref = dt={dt_finest:.3f}, {len(t_ref)} steps)")
    print(f"  Em={EM}, time_total={args.time_total}s, q={args.quadrature_order}")
    print(f"{'='*70}")
    print(f"{'dt (s)':>10s}  {'steps':>8s}  {'RMSE':>12s}  {'max|err|':>12s}  "
          f"{'rel_RMSE':>12s}  {'rel_max':>12s}  {'R/R0_final':>14s}")
    print("-" * 70)

    for dt in [d for d in dt_done if d != dt_finest]:
        t_c, R_c = results[dt]
        R_interp = np.interp(t_ref, t_c, R_c)
        error = R_interp - R_ref
        rmse = np.sqrt(np.nanmean(error**2))
        max_err = np.nanmax(np.abs(error))
        rel_rmse = rmse / ref_excursion
        rel_max_err = max_err / ref_excursion
        dt_list.append(dt)
        rmse_list.append(rmse)
        max_err_list.append(max_err)
        rel_rmse_list.append(rel_rmse)
        rel_max_err_list.append(rel_max_err)
        print(f"{dt:10.3f}  {len(t_c):8d}  {rmse:12.8f}  {max_err:12.8f}  "
              f"{rel_rmse:12.6f}  {rel_max_err:12.6f}  "
              f"{R_c[-1]:14.8f}")

    print(f"{dt_finest:10.3f}  {len(t_ref):8d}  {'(ref)':>12s}  {'(ref)':>12s}  "
          f"{R_ref[-1]:14.8f}")

    # ---- convergence order estimate ----------------------------------------
    dt_arr = np.array(dt_list, dtype=float)
    rmse_arr = np.array(rmse_list, dtype=float)
    max_err_arr = np.array(max_err_list, dtype=float)
    log_dt = np.log(dt_arr)
    log_rmse = np.log(np.maximum(rmse_arr, 1e-16))
    slope, intercept = np.polyfit(log_dt, log_rmse, 1)

    print(f"\n  Estimated convergence order:  O(dt^{slope:.2f})")
    if slope < 0.3:
        print("  WARNING: very low order — solver may be near instability for coarse dt")
    elif slope < 0.7:
        print("  NOTE: sub-linear convergence, consistent with mixed implicit-explicit scheme")
    else:
        print("  Near-linear convergence as expected for backward-Euler + explicit ion")

    # ---- save summary CSV --------------------------------------------------
    summary_path = out / "convergence_summary.csv"
    with open(summary_path, "w") as fh:
        fh.write("dt,steps,R_R0_final,RMSE_vs_ref,max_err_vs_ref,"
                 "rel_RMSE_vs_ref_excursion,rel_max_err_vs_ref_excursion,"
                 "convergence_order\n")
        for dt in dt_done:
            tvals, Rvals = results[dt]
            if dt == dt_finest:
                fh.write(f"{dt},{len(tvals)},{Rvals[-1]:.8f},ref,ref,ref,ref,{slope:.2f}\n")
            else:
                idx = dt_list.index(dt)
                fh.write(f"{dt},{len(tvals)},{Rvals[-1]:.8f},"
                         f"{rmse_list[idx]:.8f},{max_err_list[idx]:.8f},"
                         f"{rel_rmse_list[idx]:.8f},{rel_max_err_list[idx]:.8f},"
                         f"{slope:.2f}\n")
    print(f"\n  Summary CSV -> {summary_path}")

    # ---- plots -------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5),
                                         constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(dt_done)))

    for dt, color in zip(dt_done, colors):
        t, R = results[dt]
        label = f"dt={dt:.3f}s"
        ax1.plot(t, R, color=color, linewidth=1.3, label=label)
    ax1.set_xlabel("Time (s)", fontsize=11)
    ax1.set_ylabel("R / R0", fontsize=11)
    ax1.set_title(f"Em={EM} hypotonic — dt convergence", fontsize=12)
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(True, alpha=0.3)

    # zoom first 5 s
    for dt, color in zip(dt_done, colors):
        t, R = results[dt]
        mask = t <= min(5.0, args.time_total)
        ax2.plot(t[mask], R[mask], color=color, linewidth=1.5)
    ax2.set_xlabel("Time (s)", fontsize=11)
    ax2.set_ylabel("R / R0", fontsize=11)
    ax2.set_title("Zoom: first 5 s", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # log-log error
    ax3.loglog(dt_arr, rmse_arr, "o-", label="RMSE", markersize=8, linewidth=1.5)
    ax3.loglog(dt_arr, max_err_arr, "s--", label="max|err|", markersize=8, linewidth=1.5)
    ax3.loglog(dt_arr, np.exp(intercept) * dt_arr**slope, ":",
               color="gray", linewidth=1.5,
               label=f"O(dt$^{{{slope:.2f}}}$)")
    ax3.set_xlabel("dt (s)", fontsize=11)
    ax3.set_ylabel("Error in R/R0", fontsize=11)
    ax3.set_title(f"Convergence order ~ {slope:.2f}", fontsize=12)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3, which="both")
    ax3.invert_xaxis()

    fig.savefig(out / "dt_convergence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure -> {out / 'dt_convergence.png'}")

    # ---- final bar chart of R/R0 -------------------------------------------
    fig2, ax = plt.subplots(figsize=(7, 4))
    dts_label = [f"{d:.3f}" for d in dt_done]
    finals = [results[d][1][-1] for d in dt_done]
    bars = ax.bar(dts_label, finals, color=colors, edgecolor="k", linewidth=0.5)
    ax.set_ylabel("R/R0 at t = final", fontsize=11)
    ax.set_xlabel("dt (s)", fontsize=11)
    ax.set_title(f"Final R/R0 vs dt (Em={EM}, {args.time_total}s)", fontsize=12)
    for bar, val in zip(bars, finals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005,
                f"{val:.4f}", ha="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig2.tight_layout()
    fig2.savefig(out / "dt_convergence_bar.png", dpi=150)
    plt.close()
    print(f"  Figure -> {out / 'dt_convergence_bar.png'}")

    print(f"\nAll outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
