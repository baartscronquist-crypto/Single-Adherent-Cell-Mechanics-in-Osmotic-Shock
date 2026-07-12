#!/usr/bin/env python3
"""Final convergence analysis combining all dt values."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

out = Path("tools/dt_convergence")
dts_all = [0.005, 0.010, 0.020, 0.050, 0.100]
results = {}

for dt in dts_all:
    candidates = [
        out / f"dt_{dt:.4f}.csv",
        out / f"dt_{dt:.3f}.csv",
    ]
    f = next((c for c in candidates if c.exists()), None)
    if f is None:
        print(f"SKIP dt={dt}: file not found")
        continue
    d = np.loadtxt(f, delimiter=",", skiprows=1)
    t = d[:, 0]
    R = d[:, 2]
    T = d[:, 11] if d.shape[1] > 11 else np.full_like(R, np.nan)
    results[dt] = (t, R, T)
    print(f"dt={dt:.3f}: steps={len(t)}, R/R0@t=10s={np.interp(10,t,R):.8f}")

dt_ref = min(results)
t_ref, R_ref, T_ref = results[dt_ref]
ref_excursion = float(np.nanmax(R_ref) - np.nanmin(R_ref))
if ref_excursion <= 0:
    ref_excursion = 1.0


def fluctuation_index(t, y, window=1.0, max_time=10.0):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(t) & np.isfinite(y) & (t <= max_time)
    if mask.sum() < 5:
        return float("nan")
    t = t[mask]
    y = y[mask]
    # Remove slow trend by subtracting a moving average over a fixed physical window.
    dt_med = float(np.nanmedian(np.diff(t)))
    half = max(2, int(round(window / max(dt_med, 1e-12) / 2.0)))
    kernel = np.ones(2 * half + 1, dtype=float)
    kernel /= kernel.sum()
    y_pad = np.pad(y, (half, half), mode="edge")
    smooth = np.convolve(y_pad, kernel, mode="valid")
    residual = y - smooth
    signal = max(float(np.nanmax(y) - np.nanmin(y)), 1e-12)
    return float(np.sqrt(np.nanmean(residual**2)) / signal)

print(f"\n--- Convergence (ref=dt={dt_ref:.3f}, {len(t_ref)} steps) ---")
header = f"{'dt':>10s}  {'steps':>8s}  {'RMSE':>12s}  {'max_err':>12s}  {'rel_RMSE':>12s}  {'rel_max':>12s}  {'R/R0@10s':>14s}"
print(header)
print("-" * len(header))

all_rmse = {}
all_max = {}
traction_rmse = {}
traction_fluct = {}
for dt in dts_all:
    t, R, T = results[dt]
    Ri = np.interp(t_ref, t, R)
    e = Ri - R_ref
    rmse = np.sqrt(np.nanmean(e**2))
    mx = np.nanmax(np.abs(e))
    all_rmse[dt] = rmse
    all_max[dt] = mx
    Ti = np.interp(t_ref, t, T) if np.any(np.isfinite(T)) else np.full_like(t_ref, np.nan)
    te = Ti - T_ref
    traction_rmse[dt] = float(np.sqrt(np.nanmean(te**2))) if np.any(np.isfinite(te)) else float("nan")
    traction_fluct[dt] = fluctuation_index(t, T)
    tag = "(ref)" if dt == dt_ref else ""
    print(f"{dt:10.3f}  {len(t):8d}  {rmse:12.8f}  {mx:12.8f}  "
          f"{rmse/ref_excursion:12.6f}  {mx/ref_excursion:12.6f}  "
          f"{np.interp(10,t,R):14.8f} {tag}")

# convergence order over the displayed non-reference fine/coarse steps
dts_conv = [d for d in dts_all if d != dt_ref and d <= 0.050]
ra = np.array([all_rmse[d] for d in dts_conv])
da = np.array(dts_conv)
slope = np.polyfit(np.log(da), np.log(np.maximum(ra, 1e-16)), 1)[0]
print(f"\nConvergence order (displayed non-reference steps): O(dt^{slope:.2f})")

# save summary
with open(out / "convergence_summary_full.csv", "w") as fh:
    fh.write("dt,steps,R_R0_at_10s,RMSE_vs_ref,max_err_vs_ref,"
             "rel_RMSE_vs_ref_excursion,rel_max_err_vs_ref_excursion,"
             f"traction_RMSE_vs_dt{dt_ref:.3f},traction_fluctuation_index,"
             "convergence_order\n")
    for dt in dts_all:
        t, R, T = results[dt]
        Ri = np.interp(t_ref, t, R)
        e = Ri - R_ref
        rmse = np.sqrt(np.nanmean(e**2))
        mx = np.nanmax(np.abs(e))
        if dt == dt_ref:
            tag = "ref,ref,ref,ref"
        else:
            tag = f"{rmse:.8f},{mx:.8f},{rmse/ref_excursion:.8f},{mx/ref_excursion:.8f}"
        fh.write(
            f"{dt},{len(t)},{np.interp(10,t,R):.8f},{tag},"
            f"{traction_rmse[dt]:.8f},{traction_fluct[dt]:.8f},{slope:.2f}\n"
        )

# plot
fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
ax1, ax2, ax3, ax4 = axes.ravel()
colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(dts_all)))

for dt, c in zip(dts_all, colors):
    t, R, T = results[dt]
    ax1.plot(t, R, color=c, lw=1.5, label=f"dt={dt:.3f}s")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("R/R0")
ax1.legend(fontsize=7, loc="best")
ax1.grid(alpha=0.3)
ax1.set_title("Volume/radius convergence")
ax1.set_xlim(0, 10)

for dt, c in zip(dts_all, colors):
    t, R, T = results[dt]
    m = t <= 10
    ax2.plot(t[m], T[m], color=c, lw=1.5, label=f"dt={dt:.3f}s")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("T/T(0)")
ax2.grid(alpha=0.3)
ax2.set_title("Traction traces: 0-10 s")

ax3.loglog(da, ra, "o-", ms=8, label="RMSE (converged)")
ax3.loglog(da, np.exp(np.log(ra[0]) - slope * np.log(da[0])) * da**slope,
           ":", color="gray", lw=1.5, label=f"O(dt$^{{{slope:.2f}}}$)")
ax3.set_xlabel("dt (s)")
ax3.set_ylabel("Error in R/R0")
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3, which="both")
ax3.invert_xaxis()
ax3.set_title(f"R/R0 error vs dt={dt_ref:.3f}")

dt_plot = np.array(dts_all, dtype=float)
fluct_plot = np.array([traction_fluct[d] for d in dts_all], dtype=float)
ax4.semilogx(dt_plot, fluct_plot, "o-", color="#D55E00", ms=7)
ax4.axvline(0.01, color="black", ls="--", lw=1.2, label="used dt=0.01 s")
ax4.set_xlabel("dt (s)")
ax4.set_ylabel("traction fluctuation index")
ax4.set_title("High-frequency traction fluctuation")
ax4.grid(alpha=0.3, which="both")
ax4.invert_xaxis()
ax4.legend(fontsize=8, frameon=False)

fig.savefig(out / "dt_convergence_full.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure -> {out / 'dt_convergence_full.png'}")
print(f"Summary -> {out / 'convergence_summary_full.csv'}")
print("Done.")
