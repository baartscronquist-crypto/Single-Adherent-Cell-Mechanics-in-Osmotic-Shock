from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed_simulation" / "poisson_ratio_traction_control.csv"
OUT = ROOT / "outputs" / "figures" / "si_poisson_ratio_control.pdf"

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
    }
)


def _plot_group(ax: plt.Axes, df: pd.DataFrame, column: str, ylabel: str, title: str) -> None:
    for value, sub in df.groupby("poisson_ratio"):
        ax.plot(sub["time_s"], sub[column], linewidth=1.7, label=rf"$\nu={value:g}$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(direction="out", width=0.8, length=3)
    ax.legend(frameon=False, handlelength=1.6)


def main() -> None:
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.7), constrained_layout=True)
    nu_m = df[df["control_type"] == "nu_m"]
    nu_sf = df[df["control_type"] == "nu_SF"]
    _plot_group(axes[0, 0], nu_m, "radius_R_over_R0", r"$\overline{R}$", r"Cortical $\nu_m$")
    _plot_group(axes[0, 1], nu_m, "cortical_stress_sigma_over_sigma0", r"$\overline{\sigma}$", r"Cortical $\nu_m$")
    _plot_group(axes[1, 0], nu_sf, "traction_T_over_T0", r"$\overline{T}$", r"Stress-fiber $\nu_{\mathrm{SF}}$")
    _plot_group(axes[1, 1], nu_sf, "active_strain_epsilon_a", r"$\varepsilon_a$", r"Stress-fiber $\nu_{\mathrm{SF}}$")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
