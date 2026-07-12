#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DYNAMICS_ROOT = Path(__file__).resolve().parents[1]
if str(DYNAMICS_ROOT) not in sys.path:
    sys.path.insert(0, str(DYNAMICS_ROOT))

from osmotic_cell_dynamics import MODEL_PARAMETER_SETS, run_dynamics_simulation, setup_parameters_2d
from osmotic_cell_dynamics.analysis import enrich_results_for_analysis, summarize_enriched_result


METRICS = (
    "final_volume_norm",
    "peak_volume_norm",
    "final_radius_norm",
    "peak_radius_norm",
    "min_edge_traction_norm",
    "early_min_edge_traction_norm",
    "early_drop_fraction",
    "time_to_min_edge_traction_s",
    "max_edge_traction_norm",
    "peak_edge_velocity_um_s",
    "min_active_strain",
    "max_active_strain",
)


PARAMETER_SWEEPS: dict[str, dict[str, Any]] = {
    "v_max": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "active_strain_scale": {"mode": "absolute", "levels": (0.5, 1.0, 1.5)},
    "lambda_sf": {"mode": "absolute", "levels": (0.93, 0.95, 0.97)},
    "Em": {"mode": "relative", "levels": (0.6, 1.0, 1.4)},
    "rho_0": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "alpha": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "beta": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "gamma": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "hypotonic_k": {"mode": "relative", "levels": (0.5, 1.0, 2.0)},
    "hypotonic_final_fraction": {"mode": "absolute", "levels": (0.25, 0.33, 0.45)},
    "mu": {"mode": "absolute", "levels": (0.45, 0.49, 0.50)},
}

DEFAULT_SWEEP_PARAMETERS = (
    "v_max",
    "active_strain_scale",
    "lambda_sf",
    "rho_0",
    "alpha",
    "beta",
    "gamma",
    "hypotonic_k",
    "hypotonic_final_fraction",
    "mu",
)


def _parameter_values(
    parameter: str,
    baseline_value: float,
    n_levels: int,
) -> np.ndarray:
    spec = PARAMETER_SWEEPS[parameter]
    levels = np.asarray(spec["levels"], dtype=float)
    if n_levels != len(levels):
        levels = np.linspace(float(levels[0]), float(levels[-1]), n_levels)
    if spec["mode"] == "relative":
        values = baseline_value * levels
    else:
        values = levels
    return np.unique(values.astype(float))


def _run_one(
    *,
    parameter_set: str,
    overrides: dict[str, Any],
    time_total: float,
    dt: float,
    quadrature_order: int,
    case: str,
    quiet: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    stdout = io.StringIO()
    stream = stdout if quiet else None
    manager = contextlib.redirect_stdout(stream) if stream is not None else contextlib.nullcontext()
    with manager:
        artifacts = run_dynamics_simulation(
            cases=(case,),
            output_dir=None,
            parameter_set=parameter_set,
            parameter_overrides=overrides,
            time_total=time_total,
            dt=dt,
            quadrature_order=quadrature_order,
            progress=False,
    )
    result = artifacts.results_storage[case]
    enriched = enrich_results_for_analysis(artifacts.t, result, artifacts.params)
    return artifacts.t, enriched, summarize_enriched_result(enriched).to_dict()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rank_sensitivity(rows: list[dict[str, Any]], baseline_metrics: dict[str, float]) -> list[dict[str, Any]]:
    ranks: list[dict[str, Any]] = []
    parameters = sorted({row["parameter"] for row in rows if row["parameter"] != "baseline"})
    for parameter in parameters:
        group = [row for row in rows if row["parameter"] == parameter and row["status"] == "ok"]
        if len(group) < 2:
            continue
        for metric in METRICS:
            vals = np.asarray([float(row[metric]) for row in group], dtype=float)
            base = float(baseline_metrics[metric])
            denom = max(abs(base), 1e-12)
            ranks.append(
                {
                    "parameter": parameter,
                    "metric": metric,
                    "metric_span": float(np.nanmax(vals) - np.nanmin(vals)),
                    "relative_span": float((np.nanmax(vals) - np.nanmin(vals)) / denom),
                }
            )
    ranks.sort(key=lambda row: abs(float(row["relative_span"])), reverse=True)
    return ranks


def _plot_ranks(rank_rows: list[dict[str, Any]], output_path: Path) -> None:
    plot_metrics = (
        "early_drop_fraction",
        "early_min_edge_traction_norm",
        "peak_volume_norm",
        "peak_edge_velocity_um_s",
    )
    fig, axes = plt.subplots(1, len(plot_metrics), figsize=(14, 4.5), constrained_layout=True)
    if len(plot_metrics) == 1:
        axes = [axes]
    for ax, metric in zip(axes, plot_metrics):
        metric_rows = [row for row in rank_rows if row["metric"] == metric]
        metric_rows = metric_rows[:8]
        if not metric_rows:
            ax.set_axis_off()
            continue
        labels = [row["parameter"] for row in metric_rows][::-1]
        values = [float(row["relative_span"]) for row in metric_rows][::-1]
        ax.barh(labels, values, color="#4C78A8")
        ax.set_title(metric)
        ax.set_xlabel("relative span")
        ax.grid(True, axis="x", alpha=0.25)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _series_rows(
    label: str,
    parameter: str,
    value: float,
    t: np.ndarray,
    enriched: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    return [
        {
            "label": label,
            "parameter": parameter,
            "value": value,
            "t": float(t_i),
            "edge_traction_norm": float(tn_i),
            "edge_velocity_um_s": float(v_i * 1e6),
            "active_strain": float(eps_i),
            "volume_norm": float(vol_i),
            "radius_norm": float(rad_i),
        }
        for t_i, tn_i, v_i, eps_i, vol_i, rad_i in zip(
            t,
            enriched["edge_traction_norm"],
            enriched["edge_velocity"],
            enriched["active_strain"],
            enriched["volume_norm"],
            enriched["radius_norm"],
        )
    ]


def _plot_traction_overlays(
    series_by_parameter: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> None:
    parameters = [key for key in series_by_parameter if key != "baseline"]
    if not parameters:
        return
    ncols = 2
    nrows = int(np.ceil(len(parameters) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12.0, 3.8 * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    baseline_runs = series_by_parameter.get("baseline", [])
    for ax, parameter in zip(axes.ravel(), parameters):
        if baseline_runs:
            base = baseline_runs[0]
            ax.plot(
                base["t"],
                base["edge_traction_norm"],
                color="black",
                linewidth=2.2,
                linestyle="--",
                label="baseline",
            )
        for run in series_by_parameter[parameter]:
            ax.plot(
                run["t"],
                run["edge_traction_norm"],
                linewidth=1.8,
                label=f"{parameter}={run['value']:.4g}",
            )
        ax.axhline(1.0, color="0.65", linewidth=1.0)
        ax.set_title(parameter)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(r"$T_{\mathrm{edge}}/T_{\mathrm{edge}}(0)$")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel()[len(parameters):]:
        ax.set_axis_off()
    fig.savefig(output_path, dpi=250)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-at-a-time sensitivity analysis for osmotic dynamics."
    )
    parser.add_argument(
        "--parameter-set",
        choices=sorted(MODEL_PARAMETER_SETS),
        default="bm",
        help="Named parameter set to use as baseline.",
    )
    parser.add_argument("--case", choices=["hypotonic", "hypertonic"], default="hypotonic")
    parser.add_argument("--time-total", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--quadrature-order", type=int, default=12)
    parser.add_argument("--n-levels", type=int, default=3)
    parser.add_argument(
        "--parameter",
        action="append",
        dest="parameters",
        choices=sorted(PARAMETER_SWEEPS),
        help="Parameter to scan. Repeat to restrict the default set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DYNAMICS_ROOT / "sensitivity_output",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    baseline_params = setup_parameters_2d(parameter_set=args.parameter_set)
    selected_parameters = tuple(args.parameters or DEFAULT_SWEEP_PARAMETERS)
    rows: list[dict[str, Any]] = []

    print("Running baseline")
    t_base, enriched_base, baseline_metrics = _run_one(
        parameter_set=args.parameter_set,
        overrides={},
        time_total=args.time_total,
        dt=args.dt,
        quadrature_order=args.quadrature_order,
        case=args.case,
        quiet=args.quiet,
    )
    series_rows = _series_rows(
        "baseline",
        "baseline",
        float("nan"),
        t_base,
        enriched_base,
    )
    series_by_parameter: dict[str, list[dict[str, Any]]] = {
        "baseline": [
            {
                "value": float("nan"),
                "t": t_base,
                "edge_traction_norm": enriched_base["edge_traction_norm"],
            }
        ]
    }
    rows.append(
        {
            "parameter": "baseline",
            "value": np.nan,
            "baseline_value": np.nan,
            "relative_to_baseline": np.nan,
            "status": "ok",
            **baseline_metrics,
        }
    )

    for parameter in selected_parameters:
        baseline_value = float(getattr(baseline_params, parameter))
        values = _parameter_values(parameter, baseline_value, args.n_levels)
        for value in values:
            relative = value / baseline_value if abs(baseline_value) > 1e-30 else np.nan
            print(f"Running {parameter}={value:.6g}")
            row: dict[str, Any] = {
                "parameter": parameter,
                "value": float(value),
                "baseline_value": baseline_value,
                "relative_to_baseline": float(relative),
            }
            try:
                t_run, enriched_run, metrics = _run_one(
                    parameter_set=args.parameter_set,
                    overrides={parameter: float(value)},
                    time_total=args.time_total,
                    dt=args.dt,
                    quadrature_order=args.quadrature_order,
                    case=args.case,
                    quiet=args.quiet,
                )
                label = f"{parameter}={value:.6g}"
                series_rows.extend(
                    _series_rows(label, parameter, float(value), t_run, enriched_run)
                )
                series_by_parameter.setdefault(parameter, []).append(
                    {
                        "value": float(value),
                        "t": t_run,
                        "edge_traction_norm": enriched_run["edge_traction_norm"],
                    }
                )
                row.update({"status": "ok", **metrics})
            except Exception as exc:
                row.update({"status": "failed", "error": str(exc)})
            rows.append(row)

    _write_csv(out / "sensitivity_summary.csv", rows)
    _write_csv(out / "sensitivity_timeseries.csv", series_rows)
    rank_rows = _rank_sensitivity(rows, baseline_metrics)
    _write_csv(out / "sensitivity_rank.csv", rank_rows)
    _plot_ranks(rank_rows, out / "sensitivity_metrics.png")
    _plot_traction_overlays(
        series_by_parameter,
        out / "sensitivity_traction_overlay.png",
    )
    (out / "sensitivity_config.json").write_text(
        json.dumps(
            {
                "parameter_set": args.parameter_set,
                "case": args.case,
                "time_total": args.time_total,
                "dt": args.dt,
                "quadrature_order": args.quadrature_order,
                "n_levels": args.n_levels,
                "parameters": list(selected_parameters),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done. Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
