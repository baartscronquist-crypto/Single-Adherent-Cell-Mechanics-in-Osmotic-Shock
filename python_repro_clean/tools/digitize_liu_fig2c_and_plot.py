from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np


_SCRIPT = Path(__file__).resolve()
if (_SCRIPT.parents[1] / "dynamics" / "osmotic_cell_dynamics").exists():
    PYTHON_ROOT = _SCRIPT.parents[1]
    ROOT = PYTHON_ROOT.parent
else:
    ROOT = _SCRIPT.parents[2]
    PYTHON_ROOT = ROOT / "python"
DYNAMICS_ROOT = PYTHON_ROOT / "dynamics"
OUT_DIR = PYTHON_ROOT / "data" / "fig7b" if (PYTHON_ROOT / "data").exists() else ROOT / ".codex_tmp" / "liu_fig2_extract"


def _add_local_packages() -> None:
    """Use the local venv packages when the script is run from Codex."""
    site_packages = PYTHON_ROOT / ".venv" / "Lib" / "site-packages"
    if site_packages.exists():
        import site

        site.addsitedir(str(site_packages))
    sys.path.insert(0, str(DYNAMICS_ROOT))


def digitized_liu_fig2c() -> dict[str, np.ndarray]:
    # Digitized from Liu et al. Fig. 2c in s41378-023-00603-2.pdf.
    # The original x-axis is Liu's absolute imaging time. The model curve used
    # for Fig. 7 was generated with the corrected xlabel in dynamic_data_inf.mat,
    # where the hypotonic response onset corresponds to approximately 120 s on
    # Liu's original axis. We therefore report t = original_time - 120 s.
    shock_onset_original_s = 120.0

    stress_original_s = np.array(
        [
            93.2,
            123.2,
            129.2,
            132.2,
            135.5,
            138.7,
            140.3,
            144.2,
            147.4,
            150.8,
            154.5,
            156.1,
            158.0,
            163.2,
            166.3,
            168.2,
            172.6,
            175.8,
            183.0,
            213.0,
            243.0,
        ],
        dtype=float,
    )
    mean_traction_stress_pa = np.array(
        [
            143.3,
            142.4,
            141.8,
            123.2,
            117.9,
            117.7,
            116.5,
            114.3,
            111.5,
            111.5,
            111.6,
            113.0,
            115.2,
            119.2,
            122.3,
            120.8,
            122.1,
            122.5,
            119.9,
            109.1,
            102.2,
        ],
        dtype=float,
    )

    area_original_s = np.array(
        [
            90.0,
            119.5,
            124.0,
            127.0,
            130.0,
            134.0,
            138.0,
            142.0,
            146.0,
            149.0,
            152.0,
            155.0,
            159.0,
            163.0,
            167.0,
            171.0,
            176.0,
            180.0,
            184.0,
            213.0,
            243.0,
        ],
        dtype=float,
    )
    normalized_cell_area = np.array(
        [
            0.995,
            1.000,
            1.000,
            1.050,
            1.210,
            1.450,
            1.550,
            1.680,
            1.730,
            1.840,
            1.850,
            1.820,
            1.690,
            1.550,
            1.490,
            1.450,
            1.360,
            1.320,
            1.250,
            1.270,
            1.270,
        ],
        dtype=float,
    )

    baseline = float(mean_traction_stress_pa[np.argmin(np.abs(stress_original_s - shock_onset_original_s))])
    return {
        "shock_onset_original_s": np.array([shock_onset_original_s], dtype=float),
        "t_original_s": stress_original_s,
        "t_s": stress_original_s - shock_onset_original_s,
        "mean_traction_stress_pa": mean_traction_stress_pa,
        "mean_traction_stress_norm": mean_traction_stress_pa / baseline,
        "area_t_original_s": area_original_s,
        "area_t_s": area_original_s - shock_onset_original_s,
        "normalized_cell_area": normalized_cell_area,
    }


def load_model_curve() -> tuple[np.ndarray, np.ndarray]:
    # dynamic_data_inf.mat is the intended source for this curve, but OneDrive
    # can leave it as an online-only reparse file. These anchors are recovered
    # from the already-generated MATLAB panel that used dynamic_data_inf.mat's
    # corrected xlabel. They preserve the aligned model timing while keeping the
    # plotting script reproducible when the .mat cannot be hydrated.
    t_original_s = np.array(
        [
            110.3,
            112.8,
            115.3,
            117.7,
            120.2,
            122.8,
            125.3,
            127.8,
            130.2,
            132.7,
            135.3,
            137.8,
            140.3,
            142.7,
            145.2,
            147.6,
            150.3,
            153.7,
            156.2,
            159.2,
            161.8,
            164.3,
            166.7,
            169.2,
        ],
        dtype=float,
    )
    traction_norm = np.array(
        [
            1.001,
            1.001,
            1.001,
            1.001,
            0.999,
            0.969,
            0.930,
            0.897,
            0.862,
            0.837,
            0.821,
            0.801,
            0.790,
            0.780,
            0.778,
            0.780,
            0.781,
            0.790,
            0.802,
            0.820,
            0.847,
            0.871,
            0.909,
            0.950,
        ],
        dtype=float,
    )
    t_shifted = t_original_s - 120.0
    t_shifted = np.r_[[-35.0], t_shifted]
    traction_norm = np.r_[[1.0], traction_norm]
    return t_shifted, traction_norm


def write_digitized_csv(data: dict[str, np.ndarray], path: Path) -> None:
    stress_rows = list(
        zip(
            data["t_original_s"],
            data["t_s"],
            data["mean_traction_stress_pa"],
            data["mean_traction_stress_norm"],
        )
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t_original_s",
                "t_since_area_onset_s",
                "mean_traction_stress_pa",
                "mean_traction_stress_norm",
            ]
        )
        writer.writerows(stress_rows)


def main() -> None:
    _add_local_packages()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.io import savemat

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = digitized_liu_fig2c()
    write_digitized_csv(data, OUT_DIR / "liu_fig2c_hypotonic_digitized.csv")
    savemat(OUT_DIR / "dynamic_data_liu.mat", data, do_compression=True)

    t_model, traction_model = load_model_curve()
    t_exp = data["t_s"]
    y_exp = data["mean_traction_stress_norm"]
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.4,
        }
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.55), constrained_layout=True)
    ax.plot([-35, 130], [1, 1], color="#3D5A80", lw=1.4, ls=(0, (4, 4)), label="No dynamic effect")
    ax.plot(t_model, traction_model, color="#D55E00", lw=1.8, label="Model, Em=1230 Pa")
    ax.scatter(
        t_exp,
        y_exp,
        s=32,
        marker="s",
        facecolor="white",
        edgecolor="#C00000",
        linewidth=1.2,
        label="Liu et al. (full)",
        zorder=4,
    )
    ax.axvline(0, color="0.25", lw=1.0, ls="--")
    ax.annotate(
        "t = 0 s\narea onset",
        xy=(0, 1.0),
        xytext=(13, 1.105),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="0.25"),
        fontsize=7,
        color="0.2",
    )
    ax.set_xlim(-35, 130)
    ax.set_ylim(0.68, 1.16)
    ax.set_xlabel("Time after hypotonic shock onset (s)")
    ax.set_ylabel("Normalized traction")
    ax.tick_params(direction="out", width=1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", handlelength=1.8)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"edge_traction_1230_Liu_Compare_full.{suffix}", dpi=300, bbox_inches="tight")
    # Name used by main Fig. 7 panel b.
    fig.savefig(OUT_DIR / "edge_traction_1230_Liu_Compare.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "edge_traction_1230_Liu_Compare.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
