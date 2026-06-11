#!/usr/bin/env python3
"""1:1 LINE-BY-LINE port of plot_phase_diagram_BWR.m

Every function translated directly from the MATLAB standalone versions in
  渗透压理论论文/牵引力原理/
No reuse of the Python dynamics module — absolute fidelity.
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.special import ive
from scipy.io import loadmat

_EPS0_MODE = "linear"  # global, set from CLI


# ═══════════════════════════════════════════════════════════════════════════
#  1:1 translation of setup_parameters_2D.m  (traction-folder version)
# ═══════════════════════════════════════════════════════════════════════════

def setup_params(rho_initial, E_SF_fixed, lambda_sf_fixed, Em_fixed):
    """Exact MATLAB setup_parameters_2D.m port."""
    p = {}
    p["d0"] = 0.5e-6;         p["sigma_a"] = -100.0;      p["sigma_s"] = 3000.0
    p["sigma_c"] = 1000.0;    p["delta_pai_c"] = 3e10;    p["R0"] = 8e-6
    p["gamma"] = 10e-17;      p["beta"] = 5e-11;          p["mu"] = 0.5
    p["A0"] = 4*np.pi*p["R0"]**2;  p["kb_bend"] = 2e-19
    p["k_on"] = 20e4;         p["k_B"] = 1.38e-23;        p["T"] = 310.0
    p["h_SF"] = 1e-6;         p["nu_SF"] = 0.3
    p["E"] = 1000.0;          p["Rc"] = 7e-9;             p["kb"] = 1e-4
    ks = 4*np.pi*p["Rc"]*p["E"]/(7*(1+p["mu"])*(1-p["mu"]))
    p["k"] = (p["kb"]*ks)/(p["kb"]+ks)
    p["k1_0"] = 3.0;          p["k2_0"] = 0.01
    p["x_c"] = 8e-10;         p["x_s"] = 4e-10
    p["k_off_0"] = p["k1_0"] + p["k2_0"]
    p["pai_out0"] = 5e5;      p["R_k"] = 8.314
    p["dt"] = 0.01;           p["time_total"] = 500.0
    p["alpha"] = 25e-11
    p["rho_0"] = rho_initial
    p["E_SF"] = E_SF_fixed
    p["lambda_sf"] = lambda_sf_fixed
    p["lambda"] = lambda_sf_fixed   # enables velocity-dependent eps0
    p["Em"] = Em_fixed
    p["K"] = p["Em"]/(2*(1-p["mu"]))
    p["rho"] = p["rho_0"]
    p["v_max"] = 500e-9
    p["h0"] = 1e-8
    p["rho_L"] = p["rho_0"]
    p["rho_R"] = p["rho_0"]
    return p


# ═══════════════════════════════════════════════════════════════════════════
#  1:1 translation of get_local_properties_Bessel_dynamic.m  (standalone)
# ═══════════════════════════════════════════════════════════════════════════

def get_local_properties_Bessel_dynamic(rp_vec, r, v_edge, p):
    """Exact MATLAB standalone version — with F_limit=200pN clamp."""
    rp = np.atleast_1d(np.asarray(rp_vec, dtype=float))
    n = len(rp)
    u_vec = np.zeros(n)
    rho_vec = np.zeros(n)
    T_vec = np.zeros(n)

    if r < 1e-15:
        return u_vec, rho_vec, T_vec

    kBT = p["k_B"] * p["T"]
    N_A = 6.022e23

    # k_on_2D
    k_on_val = p.get("k_on_3D", p["k_on"])
    k_on_vol = (k_on_val / N_A) * 1e-3
    h_val = p.get("h0", 1e-8)
    k_on_2D = k_on_vol / h_val

    rho_R_total = p["rho_0"]
    rho_L_total = p.get("rho_L", p["rho_0"])

    # lambda_B — computed in-place
    rho_calc = p.get("rho_bound", p["rho_0"])
    num = p["E_SF"] * p["h_SF"]
    den = p["k"] * rho_calc * (1.0 - p["nu_SF"]**2)
    lam_B = math.sqrt(num / den) if den > 1e-30 else float("inf")

    # eps0 — velocity-dependent (tanh or linear)
    if "lambda" in p and p.get("v_max", 0.0) > 0.0:
        eps0_max = p["lambda"] - 1.0
        if _EPS0_MODE == "tanh":
            v_ratio = math.tanh(v_edge / p["v_max"])
        else:
            v_ratio = max(-1.0, min(1.0, v_edge / p["v_max"]))
        eps0 = eps0_max * (1.0 - v_ratio)
    elif "lambda" in p:
        eps0 = p["lambda"] - 1.0
    else:
        eps0 = -0.05

    # B_star via scaled Bessel
    nu = p["nu_SF"]
    xi = r / lam_B
    I0_s = ive(0, xi)
    I1_s = ive(1, xi)
    denom_s = xi * I0_s - (1.0 - nu) * I1_s
    if abs(denom_s) < 1e-12:
        B_star = 0.0
    else:
        B_star = (eps0 * (1.0 + nu) * r) / denom_s

    # vectorised local properties
    xi_p = rp / lam_B
    decay = np.exp(np.clip(xi_p - xi, -745.0, 0.0))  # exp(xi_p - xi), clamped
    I1_p = ive(1, xi_p)

    u_vec = B_star * I1_p * decay
    u_pull = -u_vec
    F_vec = p["k"] * u_pull

    # ---- MATLAB force clamping ----
    F_limit = 200e-12
    F_vec = np.clip(F_vec, -F_limit, F_limit)

    # chemical kinetics
    exp_A = -F_vec * p["x_c"] / kBT
    exp_B =  F_vec * p["x_s"] / kBT
    k_off_vec = p["k1_0"] * np.exp(exp_A) + p["k2_0"] * np.exp(exp_B)

    KD_vec = k_off_vec / k_on_2D
    b_term = rho_R_total + rho_L_total + KD_vec
    c_term = rho_R_total * rho_L_total
    disc = b_term**2 - 4.0 * c_term
    disc = np.maximum(disc, 0.0)
    rho_vec = (b_term - np.sqrt(disc)) / 2.0

    rho_vec = np.nan_to_num(rho_vec, nan=0.0, posinf=rho_R_total, neginf=0.0)

    # T = rho * k * u  (original u, not reclamped F)
    T_vec = rho_vec * p["k"] * u_vec
    return u_vec, rho_vec, T_vec


# ═══════════════════════════════════════════════════════════════════════════
#  get_single_traction — inline from the BWR script
# ═══════════════════════════════════════════════════════════════════════════

def get_single_traction(r_in, v_in, p):
    u_vec, rho_vec, _ = get_local_properties_Bessel_dynamic(
        np.array([r_in]), r_in, v_in, p)
    if len(u_vec) == 0:
        return 0.0
    u_edge = float(u_vec[0])
    rho_edge = float(rho_vec[0])
    u_pull = -u_edge
    F_bond = p["k"] * u_pull
    # MATLAB: if F_bond > 200e-12, F_bond = 200e-12  — COMMENTED OUT
    # MATLAB: if F_bond < -200e-12, F_bond = -200e-12 — COMMENTED OUT
    return float(rho_edge * F_bond)


# ═══════════════════════════════════════════════════════════════════════════
#  Main — exact replica of plot_phase_diagram_BWR.m
# ═══════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--em", type=float, default=1230.0)
    ap.add_argument("--n-points", type=int, default=80)
    ap.add_argument("--dt", type=float, default=0.10)
    ap.add_argument("--eps0-mode", type=str, default="linear",
                    choices=["tanh", "linear"],
                    help="Velocity-dependence for eps0")
    ap.add_argument("--output-dir", type=Path, default=Path("phase_diagrams/output"))
    args = ap.parse_args()
    global _EPS0_MODE; _EPS0_MODE = args.eps0_mode
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)

    # --- 1. params ---
    rho_initial = 2e16; E_SF_fixed = 10e3; lam_sf_fixed = 0.95; Em_fixed = args.em
    p = setup_params(rho_initial, E_SF_fixed, lam_sf_fixed, Em_fixed)

    # --- 2. lambda_B ---
    k_on_vol = (p["k_on"] / 6.022e23) * 1e-3
    k_on_2D_val = k_on_vol / p["h0"]
    KD_0 = (p["k1_0"] + p["k2_0"]) / k_on_2D_val
    b_t = p["rho_0"] + p["rho_L"] + KD_0
    rho_eq = (b_t - math.sqrt(max(b_t**2 - 4*p["rho_0"]*p["rho_L"], 0))) / 2.0
    p["rho_bound"] = rho_eq
    num = p["E_SF"] * p["h_SF"]
    den = p["k"] * rho_eq * (1.0 - p["nu_SF"]**2)
    lam_B_ref = math.sqrt(num / den)
    print(f"lambda_B = {lam_B_ref*1e6:.2f} um", flush=True)

    # --- 3. grid ---
    N = args.n_points
    dt = args.dt
    eta_v = np.linspace(0, 2, N)
    vs_v  = np.linspace(-0.1, 0.1, N)
    ETA, VS = np.meshgrid(eta_v, vs_v, indexing="ij")  # MATLAB-style meshgrid

    dT_rel = np.zeros((N, N))
    total = N * N; cnt = 0
    for i in range(N):
        for j in range(N):
            eta_val = float(ETA[i, j])
            vs_val  = float(VS[i, j])
            r_curr = eta_val * lam_B_ref
            v_curr = vs_val * p["v_max"]

            T_now = get_single_traction(r_curr, 0.0, p)  # ← MATLAB: v=0

            dr = v_curr * dt
            if abs(v_curr) < 1e-9:
                dT_rel[i, j] = 0.0
            else:
                T_next = get_single_traction(r_curr + dr, v_curr, p)
                if abs(T_now) < 1e-13:
                    dT_rel[i, j] = 0.0
                else:
                    dT_rel[i, j] = (T_next - T_now) / T_now
            cnt += 1
        if (i+1) % max(1, N//10) == 0:
            print(f"  {(i+1)*100//N}%", flush=True)

    print(f"  dT_rel range: [{np.min(dT_rel):.4f}, {np.max(dT_rel):.4f}]", flush=True)

    # --- 5. gamma correction ---
    gamma_val = 0.35
    dT_plot = np.sign(dT_rel) * (np.abs(dT_rel) ** gamma_val)
    c_min = float(np.min(dT_plot))
    c_max = float(np.max(dT_plot))
    if c_min > 0: c_min = -0.01 * c_max
    if c_max < 0: c_max = -0.01 * c_min

    # --- 6. plot (pcolor style) ---
    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)
    pc = ax.pcolormesh(ETA, VS, dT_plot, shading="gouraud",
                       vmin=c_min, vmax=c_max)
    ax.contour(ETA, VS, dT_rel, levels=[0], colors="k", linewidths=2)

    # dynamic BWR colormap
    zero_loc = abs(c_min) / (abs(c_min) + c_max) if (c_min+c_max) != 0 else 0.5
    n_neg = round(zero_loc * 256)
    n_pos = 256 - n_neg
    if n_neg > 0:
        x_neg = np.linspace(0, 1, n_neg)
        cmap_neg = np.column_stack([x_neg, x_neg, np.ones(n_neg)])
    else:
        cmap_neg = np.empty((0, 3))
    if n_pos > 0:
        x_pos = np.linspace(0, 1, n_pos)
        cmap_pos = np.column_stack([np.ones(n_pos), 1-x_pos, 1-x_pos])
    else:
        cmap_pos = np.empty((0, 3))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "BWR", np.vstack([cmap_neg, cmap_pos]))
    pc.set_cmap(cmap)

    cb = fig.colorbar(pc, ax=ax, shrink=0.8)
    cb.set_label(r"$\mathrm{sign}\cdot|\Delta T_{\mathrm{rel}}|^{0.35}$")

    ax.set_xlabel(r"$\eta = r / \lambda_B$", fontsize=14)
    ax.set_ylabel(r"$v^* = v / v_{\mathrm{max}}$", fontsize=14)
    ax.set_title(f"BWR Phase Diagram  (dt={dt}s, Em={Em_fixed} Pa, $\\gamma$={gamma_val}, $\\eta$∈[0,2])", fontsize=13)
    ax.set_xlim(0, 2); ax.set_ylim(-0.1, 0.1)

    # trajectory overlay (commented out in MATLAB but available)
    traj = Path(__file__).resolve().parents[1] / "渗透压理论论文/牵引力原理/trajectory_data.mat"
    if traj.exists():
        td = loadmat(traj)
        if "rc_norm_sub" in td:
            xi_t = np.asarray(td["rc_norm_sub"]).ravel()
            v_t  = np.asarray(td["v_sub"]).ravel() / p["v_max"]
            mask = (xi_t>=0) & (xi_t<=2.5) & (v_t>=-0.12) & (v_t<=0.12)
            if mask.sum() > 1:
                ax.plot(xi_t[mask], v_t[mask], "w--", lw=2, label="Traj")
                ax.plot(xi_t[mask][0], v_t[mask][0], "go", ms=6)
                ax.plot(xi_t[mask][-1], v_t[mask][-1], "ro", ms=6)

    fname = out / f"PhaseDiagram_BWR_Gamma{gamma_val}_dt{dt:.2f}_eta2.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname.name}")

    # diagnostic test point
    r_test = 0.05 * lam_B_ref; v_test = 0.05 * p["v_max"]
    T0 = get_single_traction(r_test, 0.0, p)
    T1 = get_single_traction(r_test + v_test*dt, v_test, p)
    print(f"\nDiagnostic: r={r_test*1e6:.4f}um v={v_test*1e9:.1f}nm/s")
    print(f"  T(r,0)    = {T0:.6e}")
    print(f"  T(r+dr,v) = {T1:.6e}")
    print(f"  dT_rel    = {(T1-T0)/T0 if abs(T0)>1e-13 else 0:.6f}")
    print(f"Done.")


if __name__ == "__main__":
    main()
