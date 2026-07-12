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

SERIES_KEYS = (
    "volume_norm",
    "radius_norm",
    "edge_traction_norm",
    "active_strain",
    "edge_velocity",
)

UNCERTAINTY_RANGES: dict[str, dict[str, Any]] = {
    "v_max": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "active_strain_scale": {"mode": "uniform_absolute", "low": 0.6, "high": 1.4},
    "lambda_sf": {"mode": "uniform_absolute", "low": 0.93, "high": 0.97},
    "rho_0": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "alpha": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "beta": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "gamma": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "hypotonic_k": {"mode": "log_relative", "low": 0.5, "high": 2.0},
    "hypotonic_final_fraction": {"mode": "uniform_absolute", "low": 0.25, "high": 0.45},
    "mu": {"mode": "uniform_absolute", "low": 0.45, "high": 0.50},
}


def _uncertainty_ranges_for_case(case: str) -> dict[str, dict[str, Any]]:
    ranges = {key: dict(value) for key, value in UNCERTAINTY_RANGES.items()}
    if case == "hypertonic":
        ranges.pop("hypotonic_k", None)
        ranges.pop("hypotonic_final_fraction", None)
        ranges["hypertonic_k"] = {"mode": "log_relative", "low": 0.5, "high": 2.0}
        ranges["hypertonic_t0"] = {"mode": "uniform_absolute", "low": 0.0, "high": 0.0}
        ranges["hypertonic_final_fraction"] = {
            "mode": "uniform_absolute",
            "low": 1.10,
            "high": 1.35,
        }
    return ranges


def _sample_value(
    rng: np.random.Generator,
    baseline_value: float,
    spec: dict[str, Any],
) -> float:
    mode = spec["mode"]
    low = float(spec["low"])
    high = float(spec["high"])
    if mode == "log_relative":
        factor = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        return baseline_value * factor
    if mode == "uniform_relative":
        return baseline_value * float(rng.uniform(low, high))
    if mode == "uniform_absolute":
        return float(rng.uniform(low, high))
    raise ValueError(f"Unknown uncertainty mode: {mode}")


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


def _run_one(
    *,
    parameter_set: str,
    overrides: dict[str, float],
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
    metrics = summarize_enriched_result(enriched).to_dict()
    return artifacts.t, enriched, metrics


def _metric_quantiles(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    ok_rows = [row for row in rows if row["status"] == "ok"]
    for metric in METRICS:
        vals = np.asarray([float(row[metric]) for row in ok_rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            out.append(
                {
                    "metric": metric,
                    "n": 0,
                    "mean": float("nan"),
                    "std": float("nan"),
                    "q05": float("nan"),
                    "q50": float("nan"),
                    "q95": float("nan"),
                }
            )
            continue
        out.append(
            {
                "metric": metric,
                "n": int(vals.size),
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals, ddof=1)) if vals.size > 1 else 0.0,
                "q05": float(np.nanquantile(vals, 0.05)),
                "q50": float(np.nanquantile(vals, 0.50)),
                "q95": float(np.nanquantile(vals, 0.95)),
            }
        )
    return out


def _reliability_summary(rows: list[dict[str, Any]], case: str) -> list[dict[str, Any]]:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    attempted = len(rows)
    failed = sum(1 for row in rows if row["status"] == "failed")
    rejected = sum(1 for row in rows if str(row["status"]).startswith("rejected"))
    successful_model_runs = attempted - failed
    if case == "hypertonic":
        response = np.asarray(
            [float(row["max_edge_traction_norm"]) - 1.0 for row in ok_rows],
            dtype=float,
        )
        extrema = np.asarray([float(row["max_edge_traction_norm"]) for row in ok_rows], dtype=float)
        response_name = "rise"
        rejected_name = "rejected_no_early_rise"
        rejected_description = (
            "successful model runs rejected because they did not preserve a hypertonic traction increase"
        )
        statistic_rows = [
            {
                "quantity": "mean_early_rise_fraction",
                "value": lambda values, _: float(np.nanmean(values)),
                "description": "mean value of max(T_edge/T_edge(0)) - 1 in the early window",
            },
            {
                "quantity": "median_early_rise_fraction",
                "value": lambda values, _: float(np.nanmedian(values)),
                "description": "median early normalized traction rise",
            },
            {
                "quantity": "q05_max_edge_traction_norm",
                "value": lambda _, ex: float(np.nanquantile(ex, 0.05)),
                "description": "5th percentile of the maximum normalized traction",
            },
            {
                "quantity": "q95_max_edge_traction_norm",
                "value": lambda _, ex: float(np.nanquantile(ex, 0.95)),
                "description": "95th percentile of the maximum normalized traction",
            },
        ]
    else:
        response = np.asarray([float(row["early_drop_fraction"]) for row in ok_rows], dtype=float)
        extrema = np.asarray(
            [float(row["early_min_edge_traction_norm"]) for row in ok_rows],
            dtype=float,
        )
        response_name = "drop"
        rejected_name = "rejected_no_early_drop"
        rejected_description = (
            "successful model runs rejected because they did not preserve an early hypotonic traction decrease"
        )
        statistic_rows = [
            {
                "quantity": "mean_early_drop_fraction",
                "value": lambda values, _: float(np.nanmean(values)),
                "description": "mean value of 1 - min(T_edge/T_edge(0)) in the early window",
            },
            {
                "quantity": "median_early_drop_fraction",
                "value": lambda values, _: float(np.nanmedian(values)),
                "description": "median early normalized traction drop",
            },
            {
                "quantity": "q05_early_min_edge_traction_norm",
                "value": lambda _, ex: float(np.nanquantile(ex, 0.05)),
                "description": "5th percentile of the early minimum normalized traction",
            },
            {
                "quantity": "q95_early_min_edge_traction_norm",
                "value": lambda _, ex: float(np.nanquantile(ex, 0.95)),
                "description": "95th percentile of the early minimum normalized traction",
            },
        ]
    finite = np.isfinite(response) & np.isfinite(extrema)
    response = response[finite]
    extrema = extrema[finite]
    if response.size == 0:
        return []
    thresholds = (0.0, 0.03, 0.05, 0.10, 0.15)
    summary: list[dict[str, Any]] = [
        {
            "quantity": "attempted_samples",
            "value": int(attempted),
            "description": "number of random parameter draws attempted",
        },
        {
            "quantity": "failed_runs",
            "value": int(failed),
            "description": "model runs that failed numerically before branch filtering",
        },
        {
            "quantity": rejected_name,
            "value": int(rejected),
            "description": rejected_description,
        },
        {
            "quantity": "rejection_fraction_of_successful_runs",
            "value": float(rejected / successful_model_runs) if successful_model_runs else float("nan"),
            "description": f"{rejected_name} divided by successful model runs",
        },
        {
            "quantity": "successful_samples",
            "value": int(response.size),
            "description": "number of model runs included in uncertainty statistics",
        },
    ]
    for row in statistic_rows:
        summary.append(
            {
                "quantity": row["quantity"],
                "value": row["value"](response, extrema),
                "description": row["description"],
            }
        )
    for threshold in thresholds:
        summary.append(
            {
                "quantity": f"p_{response_name}_gt_{threshold:.2f}",
                "value": float(np.nanmean(response > threshold)),
                "description": f"fraction of samples with early {response_name} fraction > {threshold:.2f}",
            }
        )
    return summary


def _plot_response_histogram(rows: list[dict[str, Any]], output_path: Path, case: str) -> None:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    if case == "hypertonic":
        response = np.asarray([float(row["max_edge_traction_norm"]) - 1.0 for row in ok_rows], dtype=float)
        xlabel = "Early traction rise (%)"
        title = "Uncertainty Distribution of Early Traction Rise"
        reference = 5.0
        reference_label = "5% rise"
    else:
        response = np.asarray([float(row["early_drop_fraction"]) for row in ok_rows], dtype=float)
        xlabel = "Early traction drop (%)"
        title = "Uncertainty Distribution of Early Traction Drop"
        reference = 5.0
        reference_label = "5% drop"
    if response.size == 0:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    ax.hist(response * 100.0, bins=min(10, max(3, response.size)), color="#4C78A8", edgecolor="white")
    ax.axvline(np.nanmedian(response) * 100.0, color="#D55E00", linewidth=2.0, label="median")
    ax.axvline(reference, color="black", linestyle="--", linewidth=1.4, label=reference_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Sample count")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=250)
    plt.close(fig)


def _series_bands(
    t_ref: np.ndarray,
    series_by_key: dict[str, list[np.ndarray]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, series_list in series_by_key.items():
        if not series_list:
            continue
        arr = np.vstack(series_list)
        q05 = np.nanquantile(arr, 0.05, axis=0)
        q50 = np.nanquantile(arr, 0.50, axis=0)
        q95 = np.nanquantile(arr, 0.95, axis=0)
        for i, time_value in enumerate(t_ref):
            rows.append(
                {
                    "series": key,
                    "t": float(time_value),
                    "q05": float(q05[i]),
                    "q50": float(q50[i]),
                    "q95": float(q95[i]),
                }
            )
    return rows


def _plot_bands(band_rows: list[dict[str, Any]], output_path: Path) -> None:
    plot_keys = ("volume_norm", "edge_traction_norm", "active_strain")
    fig, axes = plt.subplots(1, len(plot_keys), figsize=(14, 4.5), constrained_layout=True)
    if len(plot_keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, plot_keys):
        rows = [row for row in band_rows if row["series"] == key]
        if not rows:
            ax.set_axis_off()
            continue
        t = np.asarray([row["t"] for row in rows], dtype=float)
        q05 = np.asarray([row["q05"] for row in rows], dtype=float)
        q50 = np.asarray([row["q50"] for row in rows], dtype=float)
        q95 = np.asarray([row["q95"] for row in rows], dtype=float)
        ax.fill_between(t, q05, q95, color="#9ecae1", alpha=0.45, label="5-95%")
        ax.plot(t, q50, color="#08519c", linewidth=2.0, label="median")
        ax.set_title(key)
        ax.set_xlabel("Time (s)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_edge_traction_focused(band_rows: list[dict[str, Any]], output_path: Path, case: str) -> None:
    rows = [row for row in band_rows if row["series"] == "edge_traction_norm"]
    if not rows:
        return
    t = np.asarray([row["t"] for row in rows], dtype=float)
    q05 = np.asarray([row["q05"] for row in rows], dtype=float)
    q50 = np.asarray([row["q50"] for row in rows], dtype=float)
    q95 = np.asarray([row["q95"] for row in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    if case == "hypertonic":
        lower = q05
        upper = q95
        y_min = max(0.95, float(np.nanmin(lower)) - 0.02)
        y_max = max(1.08, float(np.nanmax(upper)) + 0.02)
        title = "Focused Uncertainty View of Early Hypertonic Traction Rise"
    else:
        lower = q05
        upper = np.minimum(q95, 1.0)
        y_min = max(0.65, float(np.nanmin(lower)) - 0.02)
        y_max = 1.01
        title = "Focused Uncertainty View of Early Hypotonic Traction Drop"
    ax.fill_between(t, lower, upper, color="#9ecae1", alpha=0.45, label="5-95%")
    ax.plot(t, q50, color="#08519c", linewidth=2.2, label="median")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$T_{\mathrm{edge}}/T_{\mathrm{edge}}(0)$")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output_path, dpi=250)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Random multi-parameter uncertainty analysis for osmotic dynamics."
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
    parser.add_argument("--n-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DYNAMICS_ROOT / "uncertainty_output",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    baseline_params = setup_parameters_2d(parameter_set=args.parameter_set)
    ranges = _uncertainty_ranges_for_case(args.case)
    sample_rows: list[dict[str, Any]] = []
    series_by_key: dict[str, list[np.ndarray]] = {key: [] for key in SERIES_KEYS}
    t_ref: np.ndarray | None = None

    for sample_index in range(args.n_samples):
        overrides = {
            name: _sample_value(rng, float(getattr(baseline_params, name)), spec)
            for name, spec in ranges.items()
        }
        print(f"Running uncertainty sample {sample_index + 1}/{args.n_samples}")
        row: dict[str, Any] = {
            "sample": sample_index,
            "status": "ok",
            **{f"param_{key}": value for key, value in overrides.items()},
        }
        try:
            t, enriched, metrics = _run_one(
                parameter_set=args.parameter_set,
                overrides=overrides,
                time_total=args.time_total,
                dt=args.dt,
                quadrature_order=args.quadrature_order,
                case=args.case,
                quiet=args.quiet,
            )
            row.update(metrics)
            early_drop = float(metrics.get("early_drop_fraction", float("nan")))
            early_min = float(metrics.get("early_min_edge_traction_norm", float("nan")))
            max_traction = float(metrics.get("max_edge_traction_norm", float("nan")))
            if args.case == "hypertonic":
                if not np.isfinite(max_traction) or max_traction <= 1.0 or early_min < 0.98:
                    row["status"] = "rejected_no_early_rise"
                    row["rejection_reason"] = (
                        "hypertonic branch did not preserve a non-decreasing early traction response"
                    )
                    sample_rows.append(row)
                    continue
            else:
                if not np.isfinite(early_drop) or early_drop <= 0.0 or early_min >= 1.0:
                    row["status"] = "rejected_no_early_drop"
                    row["rejection_reason"] = "early hypotonic branch did not produce T_edge/T_edge(0) < 1"
                    sample_rows.append(row)
                    continue
            if t_ref is None:
                t_ref = t
            if t_ref.shape == t.shape and np.allclose(t_ref, t):
                for key in SERIES_KEYS:
                    series_by_key[key].append(np.asarray(enriched[key], dtype=float))
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
        sample_rows.append(row)

    ok_count = sum(1 for row in sample_rows if row["status"] == "ok")
    if ok_count == 0 or t_ref is None:
        _write_csv(out / "uncertainty_samples.csv", sample_rows)
        raise SystemExit("No successful uncertainty samples.")

    quantile_rows = _metric_quantiles(sample_rows)
    reliability_rows = _reliability_summary(sample_rows, args.case)
    band_rows = _series_bands(t_ref, series_by_key)
    _write_csv(out / "uncertainty_samples.csv", sample_rows)
    _write_csv(out / "uncertainty_metric_quantiles.csv", quantile_rows)
    _write_csv(out / "uncertainty_reliability_summary.csv", reliability_rows)
    _write_csv(out / "uncertainty_bands.csv", band_rows)
    _plot_bands(band_rows, out / "uncertainty_bands.png")
    _plot_edge_traction_focused(
        band_rows,
        out / "uncertainty_edge_traction_focused.png",
        args.case,
    )
    _plot_response_histogram(sample_rows, out / "uncertainty_drop_histogram.png", args.case)
    (out / "uncertainty_config.json").write_text(
        json.dumps(
            {
                "parameter_set": args.parameter_set,
                "case": args.case,
                "time_total": args.time_total,
                "dt": args.dt,
                "quadrature_order": args.quadrature_order,
                "n_samples": args.n_samples,
                "seed": args.seed,
                "ranges": ranges,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done. {ok_count}/{args.n_samples} samples succeeded. Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
