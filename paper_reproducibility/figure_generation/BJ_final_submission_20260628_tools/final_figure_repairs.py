from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "axes.unicode_minus": False,
})


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
PYROOT = ROOT.parent / "python_repro_clean"


def read_csv(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches=None, pad_inches=0.03)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches=None, pad_inches=0.03)
    plt.close(fig)


def moving_average(y: np.ndarray, window: int = 31) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=float) / window
    pad = window // 2
    padded = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", width=0.8, length=3.0)
    ax.grid(False)


def plot_fig7_panel(
    stem: str,
    curves_csv: str,
    exp_csv: str,
    xlim: tuple[float, float],
    xticks: list[float],
    exp_label: str,
    dynamic_label: str,
    no_dynamic_col: str,
) -> None:
    curves = read_csv(FIG / curves_csv)
    exp = read_csv(FIG / exp_csv)

    fig, ax = plt.subplots(figsize=(3.75, 2.70))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.23, top=0.95)

    ax.plot(
        curves["time_s"],
        curves[no_dynamic_col],
        color="#3E6EA8",
        lw=1.0,
        ls=(0, (4, 3)),
        solid_capstyle="round",
        dash_capstyle="round",
        label="constant-active-strain model",
    )
    ax.plot(
        curves["time_s"],
        curves["dynamic_model_norm"],
        color="#D55E00",
        lw=1.0,
        solid_capstyle="round",
        label=dynamic_label,
    )
    ax.plot(
        exp["time_s"],
        exp["traction_norm_percent"] / 100.0,
        linestyle="None",
        marker="s",
        markersize=1.8,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.45,
        label=exp_label,
        zorder=3,
    )
    ax.axvline(0, color="0.50", lw=0.75, ls=(0, (1.2, 2.4)))
    ax.annotate(
        r"$t = 0$ s",
        xy=(0.0, 1.25),
        xytext=(18.0, 1.33),
        textcoords="data",
        fontsize=7.2,
        color="0.35",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="0.35", lw=0.65, shrinkA=1.0, shrinkB=1.0),
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(0.6, 1.4)
    ax.set_xticks(xticks)
    ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_xlabel("Time relative to onset (s)", fontsize=8, labelpad=4)
    ax.set_ylabel(r"$\overline{T}$", fontsize=8, labelpad=5)
    ax.tick_params(labelsize=7, pad=2)
    style_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 1, 0]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        frameon=False,
        fontsize=6.8,
        loc="upper right",
        ncol=1,
        handlelength=1.35,
        handletextpad=0.45,
        labelspacing=0.28,
        borderaxespad=0.20,
        markerscale=0.95,
    )
    save(fig, stem)


def plot_s8_sensitivity() -> None:
    labels = [
        r"$\tau$",
        r"$\overline{\Pi}_{\mathrm{target}}$",
        r"$\varepsilon_a(0)$",
        r"$v_p$",
        r"$\rho_0$",
    ]
    early_drop = [3.3, 2.8, 1.9, 1.45, 0.55]
    min_t = [0.185, 0.157, 0.111, 0.083, 0.027]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.22, top=0.86, wspace=0.46)
    for ax, title, vals, xmax, xticks in [
        (axes[0], "Early traction drop", early_drop, 3.6, [0, 1.2, 2.4, 3.6]),
        (axes[1], r"Minimum $\overline{T}$", min_t, 0.22, [0, 0.073, 0.15, 0.22]),
    ]:
        y = np.arange(len(labels))
        ax.barh(y, vals, color="#4E83B1", height=0.64)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_xticks(xticks)
        ax.set_xlabel("Relative span")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", color="0.88", lw=0.8)
        ax.tick_params(labelsize=10)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
    save(fig, "sensitivity_metrics")


def plot_uncertainty(stem: str, csv_path: Path, title: str, ylim: tuple[float, float], loc: str) -> None:
    data = read_csv(csv_path)
    rows = data[data["series"] == "edge_traction_norm"]
    keep = rows["t"] <= 10.0
    t = rows["t"][keep]
    q05 = rows["q05"][keep]
    q50 = rows["q50"][keep]
    q95 = rows["q95"][keep]

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.18, top=0.86)
    ax.fill_between(t, q05, q95, color="#9ecae1", alpha=0.45, label="5-95%")
    ax.plot(t, q50, color="#08519c", lw=1.2, label="median")
    ax.axhline(1.0, color="black", lw=0.9, ls="--")
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\overline{T}$")
    ax.set_title(title)
    ax.grid(color="0.87", lw=0.7, alpha=0.8)
    ax.legend(frameon=False, loc=loc, fontsize=8)
    save(fig, stem)


def plot_damage_factor() -> None:
    data = read_csv(PYROOT / "data" / "si_controls" / "damage_factor_traction_control.csv")
    colors = {
        0.00: "#1F77B4",
        0.13: "#2CA02C",
        0.26: "#FF7F0E",
        0.78: "#B03A2E",
    }
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.20, top=0.96)
    for dmax, color in colors.items():
        rows = data[np.isclose(data["final_damage_Dmax"], dmax)]
        if rows.size == 0:
            continue
        ax.plot(
            rows["time_s"],
            rows["traction_T_over_T0_percent"] / 100.0,
            color=color,
            lw=0.75,
            solid_capstyle="round",
            label=rf"$D_{{\max}}={dmax:g}$",
        )
    ax.set_xlim(0, 250)
    ax.set_ylim(0.2, 1.2)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax.set_xlabel("Time after hypotonic shock onset (s)", fontsize=8)
    ax.set_ylabel(r"Normalized edge traction force $\overline{T}$", fontsize=8)
    ax.tick_params(labelsize=7)
    style_axis(ax)
    ax.legend(
        frameon=False,
        fontsize=6.3,
        loc="center right",
        bbox_to_anchor=(1.0, 0.40),
        handlelength=1.8,
        labelspacing=0.22,
        borderaxespad=0.2,
    )
    save(fig, "damage_factor_traction_control")


def plot_poisson() -> None:
    data = read_csv(PYROOT / "data" / "si_controls" / "poisson_ratio_traction_control.csv")
    cortex_colors = {0.30: "#6A3D9A", 0.45: "#1B9E77", 0.50: "#D95F02"}
    sf_colors = {0.20: "#7570B3", 0.30: "#1B9E77", 0.45: "#D95F02"}
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.1))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.11, top=0.93, wspace=0.34, hspace=0.48)
    panels = [
        (
            "Cortex: radius",
            "nu_m",
            "radius_R_over_R0",
            cortex_colors,
            r"$\overline{R}$",
            (0.95, 1.45),
            [1.0, 1.15, 1.30, 1.45],
        ),
        (
            "Cortex: stress",
            "nu_m",
            "cortical_stress_sigma_over_sigma0",
            cortex_colors,
            r"$\overline{\sigma}$",
            (0.70, 1.60),
            [0.8, 1.0, 1.2, 1.4, 1.6],
        ),
        (
            r"Stress fiber: traction",
            "nu_SF",
            "traction_T_over_T0",
            sf_colors,
            r"$\overline{T}$",
            (0.75, 1.15),
            [0.8, 0.9, 1.0, 1.1],
        ),
        (
            r"Stress fiber: active strain",
            "nu_SF",
            "active_strain_epsilon_a",
            sf_colors,
            r"$\varepsilon_a$",
            (-0.10, 0.02),
            [-0.10, -0.075, -0.05, -0.025, 0.0],
        ),
    ]
    control = data["control_type"].astype(str)
    for ax, (title, control_type, col, colors, ylabel, ylim, yticks) in zip(axes.ravel(), panels):
        subset = data[control == control_type]
        for value, color in colors.items():
            rows = subset[np.isclose(subset["poisson_ratio"], value)]
            if rows.size == 0:
                continue
            y = rows[col]
            if control_type == "nu_SF":
                label = rf"$\nu_{{\mathrm{{SF}}}}={value:.2f}$"
            else:
                label = rf"$\nu_m={value:.2f}$"
            ax.plot(rows["time_s"], y, color=color, lw=0.9, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 120)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_yticks(yticks)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.grid(color="0.88", lw=0.7)
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        ax.legend(frameon=False, fontsize=7.0, loc="best", handlelength=1.7)
    save(fig, "poisson_ratio_traction_control")


def plot_dt_convergence() -> None:
    dt_dir = PYROOT / "tools" / "dt_convergence"
    dts = [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100]
    results = {}
    for dt in dts:
        results[dt] = read_csv(dt_dir / f"dt_{dt:.3f}.csv")
    ref = results[0.001]
    t_ref = ref["t"]
    r_ref = ref["R_over_R0"]
    t10 = t_ref[t_ref <= 10.0]
    r10 = r_ref[t_ref <= 10.0]
    excursion = max(float(np.nanmax(r10) - np.nanmin(r10)), 1e-12)

    err_dts = [0.002, 0.005, 0.010, 0.020, 0.050, 0.100]
    r_err = []
    for dt in err_dts:
        rows = results[dt]
        ri = np.interp(t10, rows["t"], rows["R_over_R0"])
        r_err.append(np.sqrt(np.nanmean((ri - r10) ** 2)) / excursion)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.86, wspace=0.36)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(dts)))
    for dt, c in zip(dts, colors):
        rows = results[dt]
        m = rows["t"] <= 10.0
        axes[0].plot(rows["t"][m], rows["R_over_R0"][m], color=c, lw=0.85, label=f"{dt:g} s")
    axes[0].set_title("Radius convergence")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel(r"$R/R_0$")
    axes[0].legend(fontsize=6.5, frameon=False, ncol=2)
    axes[1].loglog(err_dts, r_err, "o-", lw=0.9, ms=3.5, color="#2F6C9E")
    axes[1].invert_xaxis()
    axes[1].set_title(r"Geometric error vs. $dt=0.001$ s")
    axes[1].set_xlabel(r"$dt$ (s)")
    axes[1].set_ylabel(r"Relative RMSE of $R/R_0$")
    panel_labels = ["a", "c"]
    for label, ax in zip(panel_labels, axes):
        ax.text(-0.18, 1.06, label, transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.grid(color="0.88", lw=0.7)
        ax.tick_params(labelsize=8)
    save(fig, "dt_convergence_full")


def main() -> None:
    plot_fig7_panel(
        "edge_traction_liu_revised",
        "fig7b_solver_curves.csv",
        "fig7b_exp.csv",
        (-30.0, 130.0),
        [-25, 0, 50, 100, 125],
        "Liu et al.",
        "Dynamic model",
        "no_dynamic_vp_inf_norm",
    )
    plot_fig7_panel(
        "edge_traction_mcf10a_revised",
        "fig7c_solver_curves.csv",
        "fig7c_exp.csv",
        (-30.0, 300.0),
        [-30, 0, 100, 200, 300],
        "Experiment",
        "Dynamic model",
        "no_dynamic_vp_inf_norm",
    )
    plot_s8_sensitivity()
    plot_uncertainty(
        "uncertainty_edge_traction_focused",
        PYROOT / "dynamics" / "uncertainty_output" / "uncertainty_bands.csv",
        "Focused uncertainty: early hypotonic traction drop",
        (0.76, 1.01),
        "lower left",
    )
    plot_uncertainty(
        "uncertainty_edge_traction_hypertonic",
        PYROOT / "dynamics" / "uncertainty_hypertonic_output" / "uncertainty_bands.csv",
        "Focused uncertainty: early hypertonic traction rise",
        (0.98, 1.13),
        "upper right",
    )
    plot_damage_factor()
    plot_poisson()
    plot_dt_convergence()


if __name__ == "__main__":
    main()
