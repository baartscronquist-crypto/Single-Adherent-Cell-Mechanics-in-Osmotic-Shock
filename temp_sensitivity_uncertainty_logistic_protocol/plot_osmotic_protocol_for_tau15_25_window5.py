from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "temp_sensitivity_uncertainty_logistic_protocol"
    / "outputs"
    / "hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2"
)
UNC_DIR = BASE / "uncertainty"
PANEL_DIR = (
    ROOT
    / "temp_sensitivity_uncertainty_logistic_protocol"
    / "panels_from_csv_tau15_25_window5_no_rho0_dt001_n10_sens3_run2"
)

STYLE = {
    "font_family": "Times New Roman",
    "axis_label_size": 10,
    "tick_label_size": 9,
    "title_size": 10,
    "legend_size": 8,
    "spine_width": 0.8,
    "tick_width": 0.8,
    "tick_length": 3.0,
    "band_color": "#9ECAE1",
    "median_color": "#08519C",
    "sample_color": "#6BAED6",
    "reference_color": "black",
    "dpi": 300,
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


def logistic_protocol(t: np.ndarray, tau: float, pi_target: float) -> np.ndarray:
    transition = 1.0 / (1.0 + np.exp(-(12.0 / tau) * (t - tau / 2.0)))
    return 1.0 + (pi_target - 1.0) * transition


def main() -> None:
    samples = pd.read_csv(UNC_DIR / "uncertainty_samples.csv")
    ok = samples[samples["status"] == "ok"].copy()
    if ok.empty:
        raise RuntimeError("No ok uncertainty samples found.")

    # Match the uncertainty trajectory window for this run.
    t = np.arange(0.0, 5.0 + 0.01 / 2.0, 0.01)
    rows = []
    matrix = []
    for _, row in ok.iterrows():
        sample = int(row["sample"])
        tau = float(row["param_hypotonic_k"])
        pi_target = float(row["param_hypotonic_final_fraction"])
        pi_t = logistic_protocol(t, tau=tau, pi_target=pi_target)
        matrix.append(pi_t)
        for ti, val in zip(t, pi_t):
            rows.append(
                {
                    "sample": sample,
                    "t": ti,
                    "tau_s": tau,
                    "Pi_target": pi_target,
                    "Pi_norm": val,
                }
            )

    arr = np.vstack(matrix)
    bands = pd.DataFrame(
        {
            "t": t,
            "q05": np.quantile(arr, 0.05, axis=0),
            "q50": np.quantile(arr, 0.50, axis=0),
            "q95": np.quantile(arr, 0.95, axis=0),
        }
    )
    timeseries = pd.DataFrame(rows)

    UNC_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    bands.to_csv(UNC_DIR / "uncertainty_osmotic_protocol_bands.csv", index=False)
    timeseries.to_csv(UNC_DIR / "uncertainty_osmotic_protocol_timeseries.csv", index=False)

    plt.rcParams["font.family"] = STYLE["font_family"]
    fig, ax = plt.subplots(figsize=(4.9, 3.25))
    ax.fill_between(
        bands["t"].to_numpy(dtype=float),
        bands["q05"].to_numpy(dtype=float),
        bands["q95"].to_numpy(dtype=float),
        color=STYLE["band_color"],
        alpha=0.45,
        label="5-95%",
        zorder=2,
    )
    ax.plot(
        bands["t"],
        bands["q50"],
        color=STYLE["median_color"],
        linewidth=1.8,
        label="median",
        zorder=3,
    )
    ax.axhline(1.0, color=STYLE["reference_color"], linestyle="--", linewidth=0.9, zorder=0)
    ax.set_xlabel("Time (s)", fontsize=STYLE["axis_label_size"])
    ax.set_ylabel(r"$\overline{\Pi}_{\mathrm{out}}$", fontsize=STYLE["axis_label_size"])
    ax.set_title("Osmotic protocol", fontsize=STYLE["title_size"], fontweight="bold")
    ax.set_xlim(0, 5)
    ax.set_ylim(0.25, 1.05)
    ax.legend(frameon=False, fontsize=STYLE["legend_size"], loc="best", handlelength=1.8)
    apply_style(ax)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.18, top=0.84)

    for out_dir, stem in [
        (UNC_DIR, "FigS_uncertainty_osmotic_protocol_preview"),
        (PANEL_DIR, "hypotonic_no_rho0_uncertainty_osmotic_protocol_from_csv"),
    ]:
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(out_dir / f"{stem}.png", dpi=STYLE["dpi"], bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print(f"samples={len(ok)}")
    print(UNC_DIR / "uncertainty_osmotic_protocol_bands.csv")
    print(UNC_DIR / "FigS_uncertainty_osmotic_protocol_preview.pdf")
    print(PANEL_DIR / "hypotonic_no_rho0_uncertainty_osmotic_protocol_from_csv.pdf")


if __name__ == "__main__":
    main()
