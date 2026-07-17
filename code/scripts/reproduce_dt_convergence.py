from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed_simulation" / "dt_convergence_summary.csv"
OUT = ROOT / "outputs" / "figures" / "si_dt_convergence.pdf"

plt.rcParams.update({"font.family": "Times New Roman", "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column].replace("ref", 0), errors="coerce")


def main() -> None:
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), constrained_layout=True)
    axes[0].plot(df["dt"], df["R_R0_at_10s"], marker="o", color="#0072B2", linewidth=1.7)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"$\Delta t$ (s)")
    axes[0].set_ylabel(r"$R/R_0$ at 10 s")
    traction = _numeric(df, "traction_RMSE_vs_dt0.005")
    axes[1].plot(df["dt"], traction, marker="o", color="#D55E00", linewidth=1.7)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$\Delta t$ (s)")
    axes[1].set_ylabel(r"RMSE of $\overline{T}$")
    for ax in axes:
        ax.tick_params(direction="out", width=0.8, length=3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
