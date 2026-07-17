from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "sensitivity_uncertainty"
OUT = ROOT / "outputs" / "figures"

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

LABELS = {
    "hypotonic_k": r"$\tau$",
    "v_max": r"$v_p$",
    "lambda_sf": r"$\varepsilon_a(0)$",
    "hypotonic_final_fraction": r"$\overline{\Pi}_{\mathrm{target}}$",
}


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_sensitivity() -> None:
    rank = pd.read_csv(DATA / "sensitivity_rank.csv")
    metrics = [
        ("early_drop_fraction", "Traction drop"),
        ("min_edge_traction_norm", r"Minimum $\overline{T}$"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics):
        sub = rank[rank["metric"] == metric].copy()
        sub = sub.sort_values("relative_span", ascending=True)
        labels = [LABELS.get(x, x) for x in sub["parameter"]]
        ax.barh(labels, sub["relative_span"], color="#4E83B1", edgecolor="black", linewidth=0.4)
        ax.set_title(title)
        ax.set_xlabel("Relative span")
        ax.tick_params(direction="out", width=0.8, length=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
    _save(fig, "si_sensitivity_rank.pdf")


def plot_uncertainty_trajectory() -> None:
    bands = pd.read_csv(DATA / "uncertainty_bands.csv")
    if "series" in bands.columns:
        bands = bands[bands["series"] == "edge_traction_norm"].copy()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    t = bands["t"].to_numpy()
    ax.fill_between(
        t,
        bands["q05"],
        bands["q95"],
        color="#9ECAE1",
        alpha=0.65,
        linewidth=0,
        label="5th-95th percentile",
    )
    ax.plot(t, bands["q50"], color="#08519C", linewidth=2.0, label="Median")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\overline{T}$")
    ax.legend(frameon=False)
    ax.tick_params(direction="out", width=0.8, length=3)
    _save(fig, "si_uncertainty_trajectory.pdf")


def plot_uncertainty_distributions() -> None:
    samples = pd.read_csv(DATA / "uncertainty_samples.csv")
    panels = [
        ("early_drop_fraction", r"$1-\min(\overline{T})$"),
        ("min_edge_traction_norm", r"$\min(\overline{T})$"),
        ("final_edge_traction_norm", r"$\overline{T}_{final}$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15), constrained_layout=True)
    for ax, (metric, xlabel) in zip(axes, panels):
        vals = samples[metric].dropna().to_numpy()
        ax.hist(vals, bins=min(8, max(3, len(vals))), color="#9ECAE1", edgecolor="black", linewidth=0.5)
        if len(vals):
            ax.axvline(np.median(vals), color="#D55E00", linewidth=1.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.tick_params(direction="out", width=0.8, length=3)
    _save(fig, "si_uncertainty_distributions.pdf")


def plot_osmotic_protocol() -> None:
    bands = pd.read_csv(DATA / "osmotic_protocol_bands.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    t = bands["t"].to_numpy()
    ax.fill_between(t, bands["q05"], bands["q95"], color="#9ECAE1", alpha=0.65, linewidth=0)
    ax.plot(t, bands["q50"], color="#08519C", linewidth=2.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\overline{\Pi}_{out}$")
    ax.tick_params(direction="out", width=0.8, length=3)
    _save(fig, "si_uncertainty_osmotic_protocol.pdf")


def main() -> None:
    plot_sensitivity()
    plot_uncertainty_trajectory()
    plot_uncertainty_distributions()
    plot_osmotic_protocol()


if __name__ == "__main__":
    main()
