from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figures"


STYLE = {
    "font.family": "Times New Roman",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 8,
}


def _apply_style(ax: plt.Axes) -> None:
    ax.tick_params(direction="out", width=0.9, length=3.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)
    ax.set_ylim(0.6, 1.4)
    ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_ylabel(r"$\overline{T}$")
    ax.set_xlabel("Time (s)")


def _panel(
    *,
    exp_path: Path,
    model_path: Path,
    exp_label: str,
    xlim: tuple[float, float],
    xticks: list[float],
    output: Path,
) -> None:
    exp = pd.read_csv(exp_path)
    model = pd.read_csv(model_path)
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(3.2, 2.45))

    ax.plot(
        model["time_s"],
        model["dynamic_model_norm"],
        color="#0072B2",
        linewidth=2.5,
        label="Dynamic model",
        zorder=3,
    )
    const_line, = ax.plot(
        model["time_s"],
        model["no_dynamic_vp_inf_norm"],
        color="#D55E00",
        linewidth=2.5,
        linestyle="--",
        label="constant-active-strain model",
        zorder=2,
    )
    const_line.set_dashes([4, 3])
    ax.plot(
        exp["time_s"],
        exp["traction_norm_percent"] / 100.0,
        linestyle="none",
        marker="s",
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.8,
        label=exp_label,
        zorder=4,
    )
    ax.axvline(0.0, color="0.25", linewidth=1.0, linestyle=":")
    ax.annotate(
        "t = 0 s",
        xy=(0.0, 1.31),
        xytext=(18.0, 1.35),
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "0.25"},
        fontsize=9,
        ha="left",
        va="center",
    )
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    _apply_style(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [2, 0, 1]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper right",
        frameon=False,
        handlelength=1.8,
        handletextpad=0.45,
        labelspacing=0.35,
    )
    fig.tight_layout(pad=0.35)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    _panel(
        exp_path=ROOT / "data" / "processed_experimental" / "fig7b_liu_digitized.csv",
        model_path=ROOT / "data" / "processed_simulation" / "fig7b_solver_curves.csv",
        exp_label="Liu et al.",
        xlim=(-30.0, 130.0),
        xticks=[-25, 0, 25, 50, 75, 100, 125],
        output=OUT / "fig7b_edge_traction_liu.pdf",
    )
    _panel(
        exp_path=ROOT / "data" / "processed_experimental" / "fig7c_mcf10a_experiment.csv",
        model_path=ROOT / "data" / "processed_simulation" / "fig7c_solver_curves.csv",
        exp_label="Experiment",
        xlim=(-30.0, 300.0),
        xticks=[-30, 0, 100, 200, 300],
        output=OUT / "fig7c_edge_traction_mcf10a.pdf",
    )


if __name__ == "__main__":
    main()
