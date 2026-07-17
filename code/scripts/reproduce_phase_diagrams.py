from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "data" / "processed_simulation" / "phase_diagram_grids" / "phase_dT_relative_grid.csv"
OUT = ROOT / "outputs" / "figures" / "phase_dT_relative_grid.pdf"

plt.rcParams.update({"font.family": "Times New Roman", "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8})


def main() -> None:
    grid = pd.read_csv(GRID, header=None)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(grid.to_numpy(dtype=float), origin="lower", aspect="auto", cmap="viridis")
    ax.set_xlabel("Grid index")
    ax.set_ylabel("Grid index")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"Relative $\Delta T$")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
