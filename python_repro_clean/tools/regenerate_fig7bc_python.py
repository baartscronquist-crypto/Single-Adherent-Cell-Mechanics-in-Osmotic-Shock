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


PYTHON_ROOT = Path(__file__).resolve().parents[1]
ROOT = PYTHON_ROOT.parent
DYNAMICS_ROOT = PYTHON_ROOT / "dynamics"
DATA_ROOT = PYTHON_ROOT / "data"
PAPER_FIGURES_DIR = ROOT / "PAPER_REVISED_20260616_CLEAN" / "figures"


def _add_local_packages() -> None:
    site_packages = PYTHON_ROOT / ".venv" / "Lib" / "site-packages"
    if site_packages.exists():
        import site

        site.addsitedir(str(site_packages))
    sys.path.insert(0, str(DYNAMICS_ROOT))


def _scalar_from_mat(value: Any) -> float | None:
    arr = np.asarray(value)
    if arr.size != 1 or arr.dtype.kind not in "biufc":
        return None
    scalar = float(arr.reshape(-1)[0])
    return scalar if np.isfinite(scalar) else None


def _parameter_overrides_from_mat(mat_path: Path) -> dict[str, float]:
    import scipy.io as sio

    from osmotic_cell_dynamics.parameters import Params

    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    mat_params = mat["params"]
    valid_fields = {field_info.name for field_info in fields(Params)}
    derived_fields = {
        "A0",
        "k",
        "K",
        "rho",
        "k_off_0",
        "hypotonic",
        "hypertonic",
        "parameter_set_name",
    }
    state_fields = {"W_ref", "rho_bound", "r0", "n0", "sigma0"}
    overrides: dict[str, float] = {}
    for name in sorted(valid_fields - derived_fields - state_fields):
        if not hasattr(mat_params, name):
            continue
        value = _scalar_from_mat(getattr(mat_params, name))
        if value is not None:
            overrides[name] = value
    if hasattr(mat_params, "lambda"):
        value = _scalar_from_mat(getattr(mat_params, "lambda"))
        if value is not None:
            overrides["lambda_sf"] = value
    if hasattr(mat_params, "hypotonic"):
        hyp = mat_params.hypotonic
        pai_final = _scalar_from_mat(getattr(hyp, "pai_final", np.nan))
        k_val = _scalar_from_mat(getattr(hyp, "k", np.nan))
        t0 = _scalar_from_mat(getattr(hyp, "t0", np.nan))
        if pai_final is not None:
            pai_out0 = overrides.get("pai_out0", 5.0e5)
            overrides["hypotonic_final_fraction"] = pai_final / pai_out0
        if k_val is not None:
            overrides["hypotonic_k"] = k_val
        if t0 is not None:
            overrides["hypotonic_t0"] = t0
    if hasattr(mat_params, "hypertonic"):
        hyp = mat_params.hypertonic
        pai_final = _scalar_from_mat(getattr(hyp, "pai_final", np.nan))
        k_val = _scalar_from_mat(getattr(hyp, "k", np.nan))
        t0 = _scalar_from_mat(getattr(hyp, "t0", np.nan))
        if pai_final is not None:
            pai_out0 = overrides.get("pai_out0", 5.0e5)
            overrides["hypertonic_final_fraction"] = pai_final / pai_out0
        if k_val is not None:
            overrides["hypertonic_k"] = k_val
        if t0 is not None:
            overrides["hypertonic_t0"] = t0
    return overrides


def _decimate_curve(
    t: np.ndarray,
    *ys: np.ndarray,
    stride_s: float,
) -> tuple[np.ndarray, ...]:
    if t.size <= 2:
        return (t, *ys)
    dt = float(np.nanmedian(np.diff(t)))
    stride = max(1, int(round(stride_s / dt)))
    idx = np.arange(0, t.size, stride)
    if idx[-1] != t.size - 1:
        idx = np.r_[idx, t.size - 1]
    return (t[idx], *(y[idx] for y in ys))


def _solver_curve(
    *,
    time_total: float,
    dt: float,
    quadrature_order: int,
    parameter_overrides: dict[str, float],
    time_shift_s: float,
    no_dynamic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from osmotic_cell_dynamics.analysis import enrich_results_for_analysis
    from osmotic_cell_dynamics.dynamics import run_dynamics_simulation

    overrides = dict(parameter_overrides)
    if no_dynamic:
        # This is the model-side no-dynamic-effect control: the velocity scale is
        # infinite, so the active strain remains at its constant baseline value.
        overrides["v_max"] = 1.0e99
    artifacts = run_dynamics_simulation(
        cases=("hypotonic",),
        output_dir=None,
        parameter_set="bm",
        parameter_overrides=overrides,
        time_total=time_total,
        dt=dt,
        quadrature_order=quadrature_order,
        progress=False,
    )
    enriched = enrich_results_for_analysis(
        artifacts.t,
        artifacts.results_storage["hypotonic"],
        artifacts.params,
    )
    y = np.asarray(enriched["edge_traction_norm"], dtype=float)
    return np.asarray(artifacts.t, dtype=float) - time_shift_s, y


def _calculate_solver_traction(
    *,
    cache_path: Path,
    time_total: float,
    dt: float,
    quadrature_order: int,
    parameter_overrides: dict[str, float],
    time_shift_s: float,
    plot_stride_s: float = 1.0,
    force: bool = False,
) -> dict[str, np.ndarray]:
    if cache_path.exists() and not force:
        data = np.genfromtxt(cache_path, delimiter=",", names=True)
        no_dynamic_column = (
            "no_dynamic_vp_inf_norm"
            if "no_dynamic_vp_inf_norm" in data.dtype.names
            else "no_dynamic_vmax_inf_norm"
        )
        return {
            "t_s": np.asarray(data["time_s"], dtype=float),
            "dynamic": np.asarray(data["dynamic_model_norm"], dtype=float),
            "no_dynamic": np.asarray(data[no_dynamic_column], dtype=float),
        }

    t_dynamic, y_dynamic = _solver_curve(
        time_total=time_total,
        dt=dt,
        quadrature_order=quadrature_order,
        parameter_overrides=parameter_overrides,
        time_shift_s=time_shift_s,
        no_dynamic=False,
    )
    t_no_dynamic, y_no_dynamic = _solver_curve(
        time_total=time_total,
        dt=dt,
        quadrature_order=quadrature_order,
        parameter_overrides=parameter_overrides,
        time_shift_s=time_shift_s,
        no_dynamic=True,
    )
    y_no_dynamic = np.interp(t_dynamic, t_no_dynamic, y_no_dynamic)
    curves = {"t_s": t_dynamic, "dynamic": y_dynamic, "no_dynamic": y_no_dynamic}
    t_plot, dynamic_plot, no_dynamic_plot = _decimate_curve(
        curves["t_s"],
        curves["dynamic"],
        curves["no_dynamic"],
        stride_s=plot_stride_s,
    )
    plot_curves = {"t_s": t_plot, "dynamic": dynamic_plot, "no_dynamic": no_dynamic_plot}
    _write_curve_csv(cache_path, plot_curves)
    return plot_curves


def _prepend_preshock(curves: dict[str, np.ndarray], pre_start_s: float = -30.0) -> dict[str, np.ndarray]:
    keep = curves["t_s"] > 0.0
    out = {"t_s": np.concatenate([np.asarray([pre_start_s, 0.0]), curves["t_s"][keep]])}
    for key in ("dynamic", "no_dynamic"):
        out[key] = np.concatenate([np.ones(2), curves[key][keep]])
    return out


def _read_numeric_xlsx_first_two_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        try:
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        except KeyError:
            root = None
        if root is not None:
            for si in root.findall("a:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    x_vals: list[float] = []
    y_vals: list[float] = []
    for row in sheet.findall(".//a:sheetData/a:row", ns):
        values: list[Any] = []
        for cell in row.findall("a:c", ns):
            node = cell.find("a:v", ns)
            value = None if node is None else node.text
            if cell.get("t") == "s" and value is not None:
                value = shared[int(value)]
            values.append(value)
        if len(values) < 2:
            continue
        try:
            x_vals.append(float(values[0]))
            y_vals.append(float(values[1]))
        except (TypeError, ValueError):
            continue
    return np.asarray(x_vals, dtype=float), np.asarray(y_vals, dtype=float)


def _read_liu_digitized_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t_vals: list[float] = []
    y_vals: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            t_vals.append(float(row["t_since_area_onset_s"]))
            y_vals.append(float(row["mean_traction_stress_norm"]))
    return np.asarray(t_vals, dtype=float), np.asarray(y_vals, dtype=float)


def _write_curve_csv(path: Path, curves: dict[str, np.ndarray]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "dynamic_model_norm", "no_dynamic_vp_inf_norm"])
        for row in zip(curves["t_s"], curves["dynamic"], curves["no_dynamic"]):
            writer.writerow([f"{row[0]:.8g}", f"{row[1]:.8g}", f"{row[2]:.8g}"])


def _plot_panel(
    *,
    output_stem: Path,
    curves: dict[str, np.ndarray],
    exp_t: np.ndarray,
    exp_y: np.ndarray,
    xlim: tuple[float, float],
    experiment_label: str,
    x_ticks: list[float],
    add_no_dynamic_inset: bool = False,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.65), dpi=300)
    percent = 100.0

    exp_y_norm = exp_y / exp_y[0]
    ax.plot(
        exp_t,
        exp_y_norm * percent,
        marker="s",
        linestyle="none",
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=0.85,
        markersize=3.6,
        label=experiment_label,
        zorder=2,
    )
    ax.plot(
        curves["t_s"],
        curves["no_dynamic"] * percent,
        color="#3E6EA8",
        linewidth=1.45,
        linestyle=(0, (9, 10)),
        label=r"No dynamic effect ($v_p=\infty$)",
        zorder=4,
    )
    ax.plot(
        curves["t_s"],
        curves["dynamic"] * percent,
        color="#D55E00",
        linewidth=1.9,
        label="Dynamic model, $E_m$ = 1230 Pa",
        zorder=5,
    )
    ax.axvline(0.0, color="0.35", linewidth=0.9, linestyle=":", zorder=3)
    ax.text(2.5, 133.5, "t = 0 s", color="0.25", fontsize=7.5, va="top", zorder=6)

    ax.set_xlim(*xlim)
    ax.set_ylim(60, 140)
    ax.set_xticks(x_ticks)
    ax.set_yticks([60, 80, 100, 120, 140])
    ax.set_xlabel("Time after hypotonic shock onset (s)")
    ax.set_ylabel("Normalized traction (%)")
    ax.tick_params(direction="out", length=3.0, width=0.8, labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    if add_no_dynamic_inset:
        inset = ax.inset_axes([0.58, 0.66, 0.34, 0.24])
        mask = (curves["t_s"] >= 0.0) & (curves["t_s"] <= xlim[1])
        tx = curves["t_s"][mask]
        yn = curves["no_dynamic"][mask] * percent
        inset.axhline(100.0, color="0.75", linewidth=0.7, zorder=1)
        inset.plot(
            tx,
            yn,
            color="#3E6EA8",
            linewidth=1.0,
            linestyle=(0, (5, 5)),
            zorder=2,
        )
        y_mid = 100.0
        y_span = max(0.35, float(np.nanmax(np.abs(yn - y_mid))) * 1.2)
        inset.set_xlim(0.0, xlim[1])
        inset.set_ylim(y_mid - y_span, y_mid + y_span)
        inset.set_xticks([0, int(xlim[1] / 2), int(xlim[1])])
        inset.set_yticks([round(y_mid - y_span, 1), y_mid, round(y_mid + y_span, 1)])
        inset.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        inset.tick_params(direction="out", length=2.0, width=0.6, labelsize=5.8, pad=1)
        inset.set_title(r"$v_p=\infty$", fontsize=6.5, pad=1.5)
        for spine in inset.spines.values():
            spine.set_linewidth(0.6)
    ax.legend(frameon=False, fontsize=6.7, loc="lower right", handlelength=2.2)
    fig.tight_layout(pad=0.3)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600)
    fig.savefig(output_stem.with_suffix(".pdf"))
    plt.close(fig)


def regenerate(copy_to_paper: bool = True, force: bool = False) -> dict[str, Path]:
    _add_local_packages()
    outputs: dict[str, Path] = {}

    fig7b_dir = DATA_ROOT / "fig7b"
    liu_overrides = _parameter_overrides_from_mat(fig7b_dir / "dynamic_data_liu.mat")
    liu_curves = _calculate_solver_traction(
        cache_path=fig7b_dir / "fig7b_matparams_python_solver_curves_matdt.csv",
        time_total=liu_overrides.get("time_total", 250.0),
        dt=liu_overrides.get("dt", 0.02),
        quadrature_order=12,
        parameter_overrides=liu_overrides,
        time_shift_s=liu_overrides.get("hypotonic_t0", 120.0),
        plot_stride_s=1.0,
        force=force,
    )
    liu_exp_t, liu_exp_y = _read_liu_digitized_csv(fig7b_dir / "liu_fig2c_hypotonic_digitized.csv")
    fig7b_stem = fig7b_dir / "edge_traction_1230_Liu_Compare_python"
    _plot_panel(
        output_stem=fig7b_stem,
        curves=liu_curves,
        exp_t=liu_exp_t,
        exp_y=liu_exp_y,
        xlim=(-35.0, 130.0),
        experiment_label="Liu et al.",
        x_ticks=[-25, 0, 50, 100, 125],
        add_no_dynamic_inset=True,
    )

    fig7c_dir = DATA_ROOT / "fig7c"
    ours_overrides = _parameter_overrides_from_mat(fig7c_dir / "dynamic_data_1230.mat")
    # The manuscript panel ends at 300 s; using the .mat time step keeps the
    # Python recomputation tied to the source parameter set without simulating
    # unused late-time output.
    ours_curves = _calculate_solver_traction(
        cache_path=fig7c_dir / "fig7c_matparams_python_solver_curves_dt001.csv",
        time_total=300.0,
        dt=0.01,
        quadrature_order=12,
        parameter_overrides=ours_overrides,
        time_shift_s=0.0,
        plot_stride_s=1.0,
        force=force,
    )
    ours_curves = _prepend_preshock(ours_curves)
    ours_exp_t, ours_exp_y = _read_numeric_xlsx_first_two_columns(fig7c_dir / "Em=1500,100osm.xlsx")
    _write_curve_csv(fig7c_dir / "fig7c_python_solver_curves_with_preshock.csv", ours_curves)
    fig7c_stem = fig7c_dir / "edge_traction_compare_HighVis_python"
    _plot_panel(
        output_stem=fig7c_stem,
        curves=ours_curves,
        exp_t=ours_exp_t,
        exp_y=ours_exp_y,
        xlim=(-35.0, 300.0),
        experiment_label="Experiment",
        x_ticks=[-30, 0, 100, 200, 300],
        add_no_dynamic_inset=True,
    )

    for stem in (fig7b_stem, fig7c_stem):
        for suffix in (".png", ".pdf"):
            path = stem.with_suffix(suffix)
            outputs[path.name] = path
            if copy_to_paper:
                PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
                target = PAPER_FIGURES_DIR / path.name
                target.write_bytes(path.read_bytes())
                outputs[f"paper_{path.name}"] = target
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Fig. 7b/c with Python-computed traction curves.")
    parser.add_argument("--no-paper-copy", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run the Python dynamics solver even when cached curves exist.")
    args = parser.parse_args()
    outputs = regenerate(copy_to_paper=not args.no_paper_copy, force=args.force)
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
