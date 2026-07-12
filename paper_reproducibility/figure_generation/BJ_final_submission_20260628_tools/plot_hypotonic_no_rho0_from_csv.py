from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BJ_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BJ_DIR.parent

SENSITIVITY_DIR = (
    PROJECT_DIR
    / "temp_sensitivity_uncertainty_bj5_no_reject"
    / "outputs_no_rho0_display"
    / "hypotonic"
    / "sensitivity"
)
UNCERTAINTY_DIR = (
    PROJECT_DIR
    / "temp_sensitivity_uncertainty_bj5_no_reject"
    / "outputs_no_rho0_uncertainty"
    / "hypotonic"
    / "uncertainty"
)
DEFAULT_OUT_DIR = BJ_DIR / "figure" / "postprocess_panels"


# Edit this block first when tuning panel appearance.
STYLE = {
    "font_family": "Times New Roman",
    "axis_label_size": 10,
    "tick_label_size": 9,
    "title_size": 10,
    "panel_label_size": 11,
    "legend_size": 8,
    "spine_width": 0.8,
    "tick_width": 0.8,
    "tick_length": 3.0,
    "bar_color": "#4E83B1",
    "bar_edge_color": "black",
    "bar_line_width": 0.4,
    "band_color": "#9ECAE1",
    "median_color": "#08519C",
    "sample_color": "#6BAED6",
    "reference_color": "black",
    "hist_color": "#9ECAE1",
    "quantile_color": "#D55E00",
    "dpi": 300,
}


# Sensitivity panels read sensitivity_rank_no_rho0_display.csv.
SENSITIVITY_PANELS = [
    {
        "panel": "a",
        "metric": "early_drop_fraction",
        "title": "Traction drop",
        "xlabel": "Relative span",
        "xlim": None,
    },
    {
        "panel": "b",
        "metric": "min_edge_traction_norm",
        "title": r"Minimum $\overline{T}$",
        "xlabel": "Relative span",
        "xlim": None,
    },
]


# Distribution panels read uncertainty_samples.csv.
DISTRIBUTION_PANELS = [
    {
        "panel": "a",
        "metric": "early_drop_fraction",
        "title": "Drop fraction",
        "xlabel": r"$1-\min(\overline{T})$",
        "xlim": None,
    },
    {
        "panel": "b",
        "metric": "min_edge_traction_norm",
        "title": r"Minimum $\overline{T}$",
        "xlabel": r"$\min(\overline{T})$",
        "xlim": None,
    },
    {
        "panel": "c",
        "metric": "final_edge_traction_norm",
        "title": r"Final $\overline{T}$",
        "xlabel": r"$\overline{T}_{final}$",
        "xlim": None,
    },
]


# The trajectory panel reads uncertainty_bands.csv and optionally uncertainty_timeseries.csv.
TRAJECTORY_PANEL = {
    "panel": "c",
    "series": "edge_traction_norm",
    "xlabel": "Time (s)",
    "ylabel": r"$\overline{T}$",
    "xlim": None,
    "ylim": None,
    "show_reference": True,
}


def apply_style(ax: plt.Axes) -> None:
    ax.tick_params(
        direction="out",
        width=STYLE["tick_width"],
        length=STYLE["tick_length"],
        labelsize=STYLE["tick_label_size"],
    )
    for spine in ax.spines.values():
        spine.set_linewidth(STYLE["spine_width"])
    ax.grid(False)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.18,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=STYLE["panel_label_size"],
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_dir / f"{stem}.png", dpi=STYLE["dpi"], bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_sensitivity(out_dir: Path) -> None:
    rank_path = SENSITIVITY_DIR / "sensitivity_rank_no_rho0_display.csv"
    rank = pd.read_csv(rank_path)
    n = len(SENSITIVITY_PANELS)
    fig, axes = plt.subplots(1, n, figsize=(3.45 * n, 2.85), squeeze=False)
    for ax, spec in zip(axes.ravel(), SENSITIVITY_PANELS):
        rows = rank[rank["metric"] == spec["metric"]].copy()
        rows = rows.sort_values("rank", ascending=True)
        labels = rows["scientific_label"].fillna(rows["parameter"]).tolist()[::-1]
        labels = [lab.replace("$\\tau$ / transition rate", "$\\tau$") for lab in labels]
        values = rows["relative_span"].astype(float).to_numpy()[::-1]
        y = np.arange(len(labels))
        ax.barh(
            y,
            values,
            color=STYLE["bar_color"],
            edgecolor=STYLE["bar_edge_color"],
            linewidth=STYLE["bar_line_width"],
            height=0.62,
        )
        ax.set_yticks(y, labels)
        ax.set_xlabel(spec["xlabel"], fontsize=STYLE["axis_label_size"])
        ax.set_title(spec["title"], fontsize=STYLE["title_size"], fontweight="bold")
        if spec["xlim"] is not None:
            ax.set_xlim(*spec["xlim"])
        ax.grid(axis="x", color="0.88", linewidth=0.7)
        apply_style(ax)
        add_panel_label(ax, spec["panel"])
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.22, top=0.84, wspace=0.42)
    save_figure(fig, out_dir, "hypotonic_no_rho0_sensitivity_from_csv")


def plot_uncertainty_trajectory(out_dir: Path, show_samples: bool, sample_limit: int) -> None:
    bands = pd.read_csv(UNCERTAINTY_DIR / "uncertainty_bands.csv")
    rows = bands[bands["series"] == TRAJECTORY_PANEL["series"]].copy()
    rows = rows.sort_values("t")

    fig, ax = plt.subplots(figsize=(4.9, 3.25))
    if show_samples:
        ts = pd.read_csv(UNCERTAINTY_DIR / "uncertainty_timeseries.csv")
        ts = ts[ts["series"].isna()] if "series" in ts.columns else ts
        sample_ids = sorted(ts["sample"].dropna().astype(int).unique())[:sample_limit]
        for sample in sample_ids:
            sub = ts[ts["sample"].astype(int) == sample].sort_values("t")
            ax.plot(
                sub["t"],
                sub["edge_traction_norm"],
                color=STYLE["sample_color"],
                alpha=0.10,
                linewidth=0.5,
                zorder=1,
            )

    ax.fill_between(
        rows["t"].to_numpy(dtype=float),
        rows["q05"].to_numpy(dtype=float),
        rows["q95"].to_numpy(dtype=float),
        color=STYLE["band_color"],
        alpha=0.45,
        label="5-95%",
        zorder=2,
    )
    ax.plot(
        rows["t"],
        rows["q50"],
        color=STYLE["median_color"],
        linewidth=1.8,
        label="median",
        zorder=3,
    )
    if TRAJECTORY_PANEL["show_reference"]:
        ax.axhline(1.0, color=STYLE["reference_color"], linestyle="--", linewidth=0.9, zorder=0)
    ax.set_xlabel(TRAJECTORY_PANEL["xlabel"], fontsize=STYLE["axis_label_size"])
    ax.set_ylabel(TRAJECTORY_PANEL["ylabel"], fontsize=STYLE["axis_label_size"])
    if TRAJECTORY_PANEL["xlim"] is not None:
        ax.set_xlim(*TRAJECTORY_PANEL["xlim"])
    if TRAJECTORY_PANEL["ylim"] is not None:
        ax.set_ylim(*TRAJECTORY_PANEL["ylim"])
    ax.legend(frameon=False, fontsize=STYLE["legend_size"], loc="best")
    apply_style(ax)
    add_panel_label(ax, TRAJECTORY_PANEL["panel"])
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.18, top=0.84)
    save_figure(fig, out_dir, "hypotonic_no_rho0_uncertainty_trajectory_from_csv")


def plot_uncertainty_distributions(out_dir: Path) -> None:
    samples = pd.read_csv(UNCERTAINTY_DIR / "uncertainty_samples.csv")
    samples = samples[samples["status"] == "ok"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, spec in zip(axes.ravel(), DISTRIBUTION_PANELS):
        vals = samples[spec["metric"]].astype(float).to_numpy()
        vals = vals[np.isfinite(vals)]
        q05, q50, q95 = np.nanquantile(vals, [0.05, 0.50, 0.95])
        bins = min(26, max(8, int(np.sqrt(vals.size))))
        ax.hist(vals, bins=bins, density=True, color=STYLE["hist_color"], edgecolor="white")
        ax.axvline(q50, color=STYLE["median_color"], linewidth=1.8, label="median")
        ax.axvline(q05, color=STYLE["quantile_color"], linestyle="--", linewidth=1.2, label="5/95%")
        ax.axvline(q95, color=STYLE["quantile_color"], linestyle="--", linewidth=1.2)
        ax.set_xlabel(spec["xlabel"], fontsize=STYLE["axis_label_size"])
        ax.set_ylabel("Density", fontsize=STYLE["axis_label_size"])
        ax.set_title(spec["title"], fontsize=STYLE["title_size"], fontweight="bold")
        if spec["xlim"] is not None:
            ax.set_xlim(*spec["xlim"])
        ax.grid(axis="y", color="0.90", linewidth=0.7)
        ax.legend(frameon=False, fontsize=STYLE["legend_size"], loc="best")
        apply_style(ax)
        add_panel_label(ax, spec["panel"])
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.88, wspace=0.35)
    save_figure(fig, out_dir, "hypotonic_no_rho0_uncertainty_distributions_from_csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replot hypotonic no-rho0 sensitivity/uncertainty panels from CSV only.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--show-samples", action="store_true", help="Overlay individual uncertainty trajectories.")
    parser.add_argument("--sample-limit", type=int, default=80)
    args = parser.parse_args()

    plt.rcParams.update(
        {
            "font.family": STYLE["font_family"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    plot_sensitivity(args.out_dir)
    plot_uncertainty_trajectory(args.out_dir, args.show_samples, args.sample_limit)
    plot_uncertainty_distributions(args.out_dir)
    print(args.out_dir.resolve())


if __name__ == "__main__":
    main()
