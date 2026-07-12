from __future__ import annotations

import argparse
import csv
import sys
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np


_SCRIPT = Path(__file__).resolve()
if (_SCRIPT.parents[1] / "dynamics" / "osmotic_cell_dynamics").exists():
    PYTHON_ROOT = _SCRIPT.parents[1]
    ROOT = PYTHON_ROOT.parent
else:
    ROOT = _SCRIPT.parents[2]
    PYTHON_ROOT = ROOT / "python"
DYNAMICS_ROOT = PYTHON_ROOT / "dynamics"
if (PYTHON_ROOT / "data" / "fig7c" / "dynamic_data_1230.mat").exists():
    DEFAULT_INPUT_DIR = PYTHON_ROOT / "data" / "fig7c"
else:
    DEFAULT_INPUT_DIR = ROOT / ".codex_tmp" / "fig7c_work"
DEFAULT_OUTPUT_DIR = DEFAULT_INPUT_DIR
PAPER_FIGURES_DIR = ROOT / "PAPER_REVISED_20260616_CLEAN" / "figures"


def _add_local_packages() -> None:
    site_packages = PYTHON_ROOT / ".venv" / "Lib" / "site-packages"
    if site_packages.exists():
        import site

        site.addsitedir(str(site_packages))
    sys.path.insert(0, str(DYNAMICS_ROOT))


def _xlsx_first_sheet_two_numeric_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        shared_strings: list[str] = []
        try:
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        except KeyError:
            root = None
        if root is not None:
            for si in root.findall("a:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    times: list[float] = []
    values: list[float] = []
    for row in sheet.findall(".//a:sheetData/a:row", ns):
        row_values: list[Any] = []
        for cell in row.findall("a:c", ns):
            value_node = cell.find("a:v", ns)
            value = None if value_node is None else value_node.text
            if cell.get("t") == "s" and value is not None:
                value = shared_strings[int(value)]
            row_values.append(value)
        if len(row_values) < 2:
            continue
        try:
            times.append(float(row_values[0]))
            values.append(float(row_values[1]))
        except (TypeError, ValueError):
            continue

    if not times:
        raise ValueError(f"No numeric two-column data found in {path}")
    return np.asarray(times, dtype=float), np.asarray(values, dtype=float)


def _scalar_from_mat(value: Any) -> float | None:
    arr = np.asarray(value)
    if arr.size != 1:
        return None
    try:
        scalar = float(arr.reshape(-1)[0])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(scalar):
        return None
    return scalar


def _params_from_mat(mat_params: Any):
    from osmotic_cell_dynamics.parameters import Params, finalize_parameters, setup_parameters_2d

    params = setup_parameters_2d(parameter_set="bm")
    valid_fields = {field_info.name for field_info in fields(Params)}
    for name in sorted(valid_fields):
        if not hasattr(mat_params, name):
            continue
        value = _scalar_from_mat(getattr(mat_params, name))
        if value is not None:
            setattr(params, name, value)
    if hasattr(mat_params, "lambda"):
        value = _scalar_from_mat(getattr(mat_params, "lambda"))
        if value is not None:
            params.lambda_ = value
            params.lambda_sf = value
    finalize_parameters(params)
    # MATLAB already stores these derived values; keep them where available so
    # traction post-processing uses the same mechanical constants as the source run.
    for name in ("k", "rho_bound", "r0", "n0", "sigma0"):
        if hasattr(mat_params, name):
            value = _scalar_from_mat(getattr(mat_params, name))
            if value is not None:
                setattr(params, name, value)
    return params


def _load_model_curve(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import scipy.io as sio

    from osmotic_cell_dynamics.analysis import edge_traction_timeseries, edge_velocity

    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    hypotonic = mat["results_storage"].hypotonic
    t = np.asarray(getattr(hypotonic, "t", mat["t"]), dtype=float).reshape(-1)
    r = np.asarray(hypotonic.r, dtype=float).reshape(-1)
    params = _params_from_mat(mat["params"])
    v_edge = edge_velocity(r, t)
    traction = edge_traction_timeseries(r, v_edge, params)
    traction_norm = traction / traction[0]
    return t, traction_norm


def _with_preshock(t: np.ndarray, y: np.ndarray, pre_start: float = -30.0) -> tuple[np.ndarray, np.ndarray]:
    pre_t = np.asarray([pre_start, 0.0], dtype=float)
    pre_y = np.ones_like(pre_t)
    keep = t > 0.0
    return np.concatenate([pre_t, t[keep]]), np.concatenate([pre_y, y[keep]])


def plot_fig7c(input_dir: Path, output_dir: Path, copy_to_paper: bool = True) -> dict[str, Path]:
    _add_local_packages()
    import matplotlib.pyplot as plt

    mat_path = input_dir / "dynamic_data_1230.mat"
    exp_path = input_dir / "Em=1500,100osm.xlsx"

    t_model, model_norm = _load_model_curve(mat_path)
    t_model_plot, model_norm_plot = _with_preshock(t_model, model_norm)
    t_exp, exp_norm = _xlsx_first_sheet_two_numeric_columns(exp_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "fig7c_model_experiment_timeseries.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "model_traction_norm"])
        for t_val, y_val in zip(t_model_plot, model_norm_plot):
            writer.writerow([f"{t_val:.8g}", f"{y_val:.8g}"])

    fig, ax = plt.subplots(figsize=(3.45, 2.65), dpi=300)
    ax.plot([-30.0, 300.0], [1.0, 1.0], color="#3E6EA8", linewidth=1.6, linestyle="--", label="No dynamic effect")
    ax.plot(t_model_plot, model_norm_plot, color="#D55E00", linewidth=1.8, label="Model, $E_m$ = 1230 Pa")
    ax.plot(
        t_exp,
        exp_norm / exp_norm[0],
        marker="s",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.85,
        markersize=3.6,
        label="Experiment",
    )
    ax.axvline(0.0, color="0.35", linewidth=0.9, linestyle=":")
    ax.text(2.5, 1.335, "t = 0 s", color="0.25", fontsize=7.5, va="top")

    ax.set_xlim(-35.0, 300.0)
    ax.set_ylim(0.6, 1.4)
    ax.set_xlabel("Time after hypotonic shock onset (s)")
    ax.set_ylabel("Normalized traction")
    ax.tick_params(direction="out", length=3.0, width=0.8, labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right", handlelength=2.3)
    fig.tight_layout(pad=0.3)

    png_path = output_dir / "edge_traction_compare_HighVis.png"
    pdf_path = output_dir / "edge_traction_compare_HighVis.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)

    outputs = {"png": png_path, "pdf": pdf_path, "csv": csv_path}
    if copy_to_paper:
        PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for key in ("png", "pdf"):
            target = PAPER_FIGURES_DIR / outputs[key].name
            target.write_bytes(outputs[key].read_bytes())
            outputs[f"paper_{key}"] = target
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate revised Fig. 7c from MATLAB data.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-paper-copy", action="store_true")
    args = parser.parse_args()
    outputs = plot_fig7c(args.input_dir, args.output_dir, copy_to_paper=not args.no_paper_copy)
    for key, path in outputs.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
