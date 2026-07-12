from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("bj5_hypotonic_config.json")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _add_dynamics_path(config: dict[str, Any]) -> None:
    path = ROOT / config["real_model_package_root"]
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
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


def _append_progress(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{timestamp}\t{message}\n")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return str(obj)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _run_one(
    *,
    parameter_set: str,
    overrides: dict[str, float],
    time_total: float,
    dt: float,
    quadrature_order: int,
    case: str,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    from osmotic_cell_dynamics import run_dynamics_simulation
    from osmotic_cell_dynamics.analysis import enrich_results_for_analysis, summarize_enriched_result

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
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
    enriched = enrich_results_for_analysis(
        artifacts.t,
        artifacts.results_storage[case],
        artifacts.params,
    )
    metrics = summarize_enriched_result(enriched).to_dict()
    metrics["final_edge_traction_norm"] = float(enriched["edge_traction_norm"][-1])
    return artifacts.t, enriched, metrics


def _series_rows(
    *,
    label: str,
    parameter: str,
    value: str | float,
    sample: int | str,
    t: np.ndarray,
    enriched: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows = []
    for i, tv in enumerate(t):
        rows.append(
            {
                "label": label,
                "parameter": parameter,
                "value": value,
                "sample": sample,
                "t": float(tv),
                "edge_traction_norm": float(enriched["edge_traction_norm"][i]),
                "edge_velocity": float(enriched["edge_velocity"][i]),
                "edge_velocity_um_s": float(enriched["edge_velocity"][i] * 1e6),
                "active_strain": float(enriched["active_strain"][i]),
                "volume_norm": float(enriched["volume_norm"][i]),
                "radius_norm": float(enriched["radius_norm"][i]),
            }
        )
    return rows


def _sampled_values(param: dict[str, Any], reference: float) -> list[float]:
    mode = param["scan_mode"]
    if mode == "relative":
        return [float(reference * level) for level in param["levels"]]
    if mode == "relative_bounded":
        lo, hi = param["bounds"]
        return [float(min(max(reference * level, lo), hi)) for level in param["levels"]]
    if mode == "absolute":
        return [float(level) for level in param["levels"]]
    raise ValueError(f"Unknown scan mode: {mode}")


def _sample_uncertainty_value(rng: np.random.Generator, param: dict[str, Any], reference: float) -> float:
    dist = param["uncertainty_distribution"]
    low, high = [float(x) for x in param["uncertainty_range"]]
    if dist == "uniform_relative":
        return float(reference * rng.uniform(low, high))
    if dist == "uniform_relative_bounded":
        bounds = param.get("bounds", [float("-inf"), float("inf")])
        return float(min(max(reference * rng.uniform(low, high), bounds[0]), bounds[1]))
    if dist == "uniform_absolute":
        return float(rng.uniform(low, high))
    raise ValueError(f"Unknown uncertainty distribution: {dist}")


def _display_value(param: dict[str, Any], value: float) -> float:
    if param.get("display_transform") == "epsilon_from_lambda_sf":
        return float(1.0 - value)
    return float(value)


def _display_uncertainty_range(param: dict[str, Any]) -> str:
    low, high = [float(x) for x in param["uncertainty_range"]]
    if param.get("display_transform") == "epsilon_from_lambda_sf":
        vals = [1.0 - low, 1.0 - high]
        return f"[{min(vals):.8g}, {max(vals):.8g}]"
    return str(param["uncertainty_range"])


def _rank_sensitivity(rows: list[dict[str, Any]], baseline: dict[str, float], metrics: list[str]) -> list[dict[str, Any]]:
    out = []
    parameters = [p for p in sorted({r["parameter"] for r in rows}) if p != "baseline"]
    for metric in metrics:
        metric_rows = []
        for parameter in parameters:
            values = [
                float(r[metric])
                for r in rows
                if r["parameter"] == parameter and r["status"] == "ok" and metric in r and np.isfinite(float(r[metric]))
            ]
            if len(values) < 2:
                continue
            vals = np.asarray(values, dtype=float)
            ref = float(baseline[metric])
            rel = float((np.nanmax(vals) - np.nanmin(vals)) / max(abs(ref), 1e-12))
            metric_rows.append(
                {
                    "parameter": parameter,
                    "metric": metric,
                    "min_metric": float(np.nanmin(vals)),
                    "max_metric": float(np.nanmax(vals)),
                    "metric_span": float(np.nanmax(vals) - np.nanmin(vals)),
                    "reference_metric": ref,
                    "relative_span": rel,
                    "n_values": len(values),
                }
            )
        metric_rows.sort(key=lambda r: abs(float(r["relative_span"])), reverse=True)
        for rank, row in enumerate(metric_rows, start=1):
            row["rank"] = rank
            out.append(row)
    return out


def _plot_sensitivity(rank_rows: list[dict[str, Any]], out_dir: Path) -> None:
    metrics = [
        "early_drop_fraction",
        "min_edge_traction_norm",
        "time_to_min_edge_traction_s",
        "peak_edge_velocity_um_s",
        "max_edge_traction_norm",
        "final_edge_traction_norm",
        "min_active_strain",
        "max_active_strain",
    ]
    titles = {
        "early_drop_fraction": "Drop fraction",
        "min_edge_traction_norm": r"$T_{min}$",
        "time_to_min_edge_traction_s": "Time to min",
        "peak_edge_velocity_um_s": "Peak edge velocity",
        "max_edge_traction_norm": r"$T_{max}$",
        "final_edge_traction_norm": r"$T_{final}$",
        "min_active_strain": r"min $\varepsilon_a$",
        "max_active_strain": r"max $\varepsilon_a$",
    }
    for top_only, name in [
        (True, "FigS_sensitivity_top5_preview"),
        (False, "FigS_sensitivity_fullparams_preview"),
    ]:
        fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), metrics):
            rows = [r for r in rank_rows if r["metric"] == metric]
            rows.sort(key=lambda r: abs(float(r["relative_span"])), reverse=True)
            if top_only:
                rows = rows[:5]
            if not rows:
                ax.set_axis_off()
                continue
            labels = [r.get("scientific_label", r["parameter"]) for r in rows][::-1]
            values = [float(r["relative_span"]) for r in rows][::-1]
            ax.barh(labels, values, color="#4E83B1", edgecolor="black", linewidth=0.4)
            ax.set_title(titles.get(metric, metric))
            ax.set_xlabel("Relative span")
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle("Preview only: true model rescan, filtered parameters", fontsize=12)
        fig.savefig(out_dir / f"{name}.pdf")
        fig.savefig(out_dir / f"{name}.png", dpi=250)
        plt.close(fig)


def _plot_distribution(rows: list[dict[str, Any]], metric: str, xlabel: str, out_path: Path) -> None:
    values = np.asarray([float(r[metric]) for r in rows if r["status"] == "ok" and np.isfinite(float(r[metric]))], dtype=float)
    if values.size == 0:
        return
    q05, q50, q95 = np.nanquantile(values, [0.05, 0.50, 0.95])
    fig, ax = plt.subplots(figsize=(4.8, 3.5), constrained_layout=True)
    ax.hist(values, bins=min(24, max(8, int(np.sqrt(values.size)))), density=True, color="#9ECAE1", edgecolor="white")
    ax.axvline(q50, color="#08519C", linewidth=2.0, label="median")
    ax.axvline(q05, color="#D55E00", linestyle="--", linewidth=1.5, label="5th/95th")
    ax.axvline(q95, color="#D55E00", linestyle="--", linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability density")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=250)
    plt.close(fig)


def _series_bands(timeseries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ["edge_traction_norm", "edge_velocity", "active_strain", "volume_norm", "radius_norm"]
    times = sorted({float(r["t"]) for r in timeseries})
    out = []
    for key in keys:
        for t in times:
            vals = np.asarray([float(r[key]) for r in timeseries if float(r["t"]) == t], dtype=float)
            out.append(
                {
                    "series": key,
                    "t": t,
                    "q05": float(np.nanquantile(vals, 0.05)),
                    "q50": float(np.nanquantile(vals, 0.50)),
                    "q95": float(np.nanquantile(vals, 0.95)),
                }
            )
    return out


def _plot_trajectory(timeseries: list[dict[str, Any]], bands: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.3), constrained_layout=True)
    sample_ids = sorted({int(r["sample"]) for r in timeseries})
    for sample in sample_ids[:80]:
        rows = sorted([r for r in timeseries if int(r["sample"]) == sample], key=lambda r: float(r["t"]))
        ax.plot([float(r["t"]) for r in rows], [float(r["edge_traction_norm"]) for r in rows], color="#6BAED6", alpha=0.12, linewidth=0.6)
    rows = sorted([r for r in bands if r["series"] == "edge_traction_norm"], key=lambda r: float(r["t"]))
    t = np.asarray([float(r["t"]) for r in rows])
    q05 = np.asarray([float(r["q05"]) for r in rows])
    q50 = np.asarray([float(r["q50"]) for r in rows])
    q95 = np.asarray([float(r["q95"]) for r in rows])
    ax.fill_between(t, q05, q95, color="#3182BD", alpha=0.25, label="5-95%")
    ax.plot(t, q50, color="#08519C", linewidth=2.0, label="median")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\overline{T}$")
    ax.set_title("Uncertainty trajectory preview")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=250)
    plt.close(fig)


def _metric_quantile_rows(rows: list[dict[str, Any]], metrics: list[str]) -> list[dict[str, Any]]:
    ok_rows = [r for r in rows if r["status"] == "ok"]
    out = []
    for metric in metrics:
        vals = np.asarray([float(r[metric]) for r in ok_rows if metric in r and np.isfinite(float(r[metric]))], dtype=float)
        if vals.size == 0:
            continue
        out.append(
            {
                "section": "metric_quantiles",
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


def _reliability_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] == "failed"]
    rejected = [r for r in rows if str(r["status"]).startswith("rejected")]
    out = [
        {"section": "reliability", "quantity": "attempted_samples", "value": len(rows), "description": "number of parameter draws attempted"},
        {"section": "reliability", "quantity": "failed_runs", "value": len(failed), "description": "model runs that failed numerically before branch filtering"},
        {"section": "reliability", "quantity": "rejected_runs", "value": len(rejected), "description": "successful model runs rejected by branch criteria"},
        {"section": "reliability", "quantity": "retained_samples", "value": len(ok), "description": "parameter sets included in uncertainty statistics"},
    ]
    if not ok:
        return out
    min_t = np.asarray([float(r["min_edge_traction_norm"]) for r in ok])
    drop = np.asarray([float(r["early_drop_fraction"]) for r in ok])
    max_t = np.asarray([float(r["max_edge_traction_norm"]) for r in ok])
    final_t = np.asarray([float(r["final_edge_traction_norm"]) for r in ok])
    extras = [
        ("median_drop", float(np.nanmedian(drop)), "median of per-set drop_i"),
        ("q05_min_T", float(np.nanquantile(min_t, 0.05)), "5th percentile of per-set Tmin"),
        ("q95_min_T", float(np.nanquantile(min_t, 0.95)), "95th percentile of per-set Tmin"),
        ("q05_drop", float(np.nanquantile(drop, 0.05)), "5th percentile of per-set drop_i"),
        ("q95_drop", float(np.nanquantile(drop, 0.95)), "95th percentile of per-set drop_i"),
        ("median_max_T", float(np.nanmedian(max_t)), "median of per-set Tmax"),
        ("q05_max_T", float(np.nanquantile(max_t, 0.05)), "5th percentile of per-set Tmax"),
        ("q95_max_T", float(np.nanquantile(max_t, 0.95)), "95th percentile of per-set Tmax"),
        ("median_final_T", float(np.nanmedian(final_t)), "median of per-set final T"),
        ("q05_final_T", float(np.nanquantile(final_t, 0.05)), "5th percentile of per-set final T"),
        ("q95_final_T", float(np.nanquantile(final_t, 0.95)), "95th percentile of per-set final T"),
        ("proportion_min_T_gt_1", float(np.nanmean(min_t > 1.0)), "fraction with Tmin > 1"),
        ("proportion_max_T_gt_1", float(np.nanmean(max_t > 1.0)), "fraction with Tmax > 1"),
        ("proportion_final_T_gt_1", float(np.nanmean(final_t > 1.0)), "fraction with final T > 1"),
        ("proportion_drop_negative", float(np.nanmean(drop < 0.0)), "fraction with negative drop"),
    ]
    out.extend({"section": "reliability", "quantity": k, "value": v, "description": d} for k, v, d in extras)
    return out


def _parameter_table(config: dict[str, Any], references: dict[str, float]) -> tuple[list[dict[str, Any]], str]:
    rows = []
    for p in config["sensitivity_parameters"]:
        name = p["runner_parameter"]
        ref = references[name]
        sens_values = _sampled_values(p, ref)
        unc_range = p["uncertainty_range"]
        rows.append(
            {
                "Parameter": p["scientific_label"],
                "Reference value": f"{_display_value(p, ref):.8g}",
                "Sensitivity scan range": f"{min(_display_value(p, v) for v in sens_values):.8g}--{max(_display_value(p, v) for v in sens_values):.8g}",
                "Sensitivity sampled values": ", ".join(f"{_display_value(p, v):.8g}" for v in sens_values),
                "Uncertainty sampling range": _display_uncertainty_range(p),
                "Sampling distribution": p["uncertainty_distribution"],
                "Included?": "Yes",
                "Reason": p["reason"],
            }
        )
    for item in config["excluded_parameters"]:
        rows.append(
            {
                "Parameter": item["name"],
                "Reference value": references.get(item["name"], ""),
                "Sensitivity scan range": "excluded",
                "Sensitivity sampled values": "excluded",
                "Uncertainty sampling range": "excluded",
                "Sampling distribution": "excluded",
                "Included?": "No",
                "Reason": item["reason"],
            }
        )
    cols = list(rows[0].keys())
    latex = ["\\begin{tabular}{llllllll}", "\\hline", " & ".join(cols) + r" \\", "\\hline"]
    for r in rows:
        latex.append(" & ".join(str(r[c]).replace("_", r"\_") for c in cols) + r" \\")
    latex.extend(["\\hline", "\\end{tabular}", ""])
    return rows, "\n".join(latex)


def _completed_sensitivity_value(rows: list[dict[str, Any]], parameter: str, value: float) -> bool:
    for row in rows:
        if row.get("parameter") != parameter or row.get("status") != "ok":
            continue
        try:
            row_value = float(row.get("value", "nan"))
        except (TypeError, ValueError):
            continue
        if np.isclose(row_value, float(value), rtol=1e-10, atol=1e-15):
            return True
    return False


def _baseline_metrics_from_rows(rows: list[dict[str, Any]], metrics: list[str]) -> dict[str, float] | None:
    for row in rows:
        if row.get("parameter") == "baseline" and row.get("status") == "ok":
            out: dict[str, float] = {}
            for metric in metrics:
                if metric in row:
                    out[metric] = float(row[metric])
            return out
    return None


def run(
    config: dict[str, Any],
    *,
    skip_sensitivity: bool = False,
    resume_sensitivity: bool = False,
    uncertainty_n_samples: int | None = None,
    resume_uncertainty: bool = False,
    no_early_drop_rejection: bool = False,
) -> None:
    _add_dynamics_path(config)
    from osmotic_cell_dynamics import setup_parameters_2d

    out_root = ROOT / config["output_dir"]
    sens_out = out_root / "sensitivity"
    unc_out = out_root / "uncertainty"
    sens_out.mkdir(parents=True, exist_ok=True)
    unc_out.mkdir(parents=True, exist_ok=True)
    progress_log = out_root / "run_progress.log"
    _append_progress(progress_log, f"run_start case={config['case']} output_dir={out_root}")

    baseline_params = setup_parameters_2d(parameter_set=config["parameter_set"])
    references = {
        "v_max": float(baseline_params.v_max),
        "active_strain_scale": float(baseline_params.active_strain_scale),
        "rho_0": float(baseline_params.rho_0),
        "hypotonic_k": float(baseline_params.hypotonic_k),
        "hypotonic_final_fraction": float(baseline_params.hypotonic_final_fraction),
        "hypertonic_k": float(baseline_params.hypertonic_k),
        "hypertonic_final_fraction": float(baseline_params.hypertonic_final_fraction),
        "lambda_sf": float(baseline_params.lambda_sf),
        "gamma": float(baseline_params.gamma),
        "mu": float(baseline_params.mu),
        "nu_SF": float(baseline_params.nu_SF),
        "alpha": float(baseline_params.alpha),
        "beta": float(baseline_params.beta),
        "Em": float(baseline_params.Em),
    }

    table_rows, table_latex = _parameter_table(config, references)
    _write_csv(out_root / "parameter_perturbation_table_preview.csv", table_rows)
    (out_root / "parameter_perturbation_table_preview.tex").write_text(table_latex, encoding="utf-8")

    if skip_sensitivity:
        print("Skipping filtered sensitivity; existing temporary sensitivity outputs are left unchanged.")
        _append_progress(progress_log, "sensitivity_skipped")
    else:
        summary_rows: list[dict[str, Any]] = []
        timeseries_rows: list[dict[str, Any]] = []
        baseline_metrics: dict[str, float] | None = None
        if resume_sensitivity:
            summary_rows = _read_csv(sens_out / "sensitivity_summary.checkpoint.csv")
            timeseries_rows = _read_csv(sens_out / "sensitivity_timeseries.checkpoint.csv")
            baseline_metrics = _baseline_metrics_from_rows(summary_rows, config["output_metrics"])
            _append_progress(
                progress_log,
                f"sensitivity_resume requested summary_rows={len(summary_rows)} timeseries_rows={len(timeseries_rows)} baseline_found={baseline_metrics is not None}",
            )
            print(f"Resuming sensitivity from checkpoint: {len(summary_rows)} summary rows")

        if baseline_metrics is None:
            print("Running filtered sensitivity baseline")
            _append_progress(progress_log, "sensitivity_baseline_start")
            t0_run = time.perf_counter()
            t_base, enriched_base, baseline_metrics = _run_one(
                parameter_set=config["parameter_set"],
                overrides={},
                time_total=float(config["time_total_sensitivity"]),
                dt=float(config["dt"]),
                quadrature_order=int(config["quadrature_order"]),
                case=config["case"],
            )
            _append_progress(progress_log, f"sensitivity_baseline_done elapsed_s={time.perf_counter() - t0_run:.3f}")
            summary_rows = [{"parameter": "baseline", "value": "baseline", "status": "ok", **baseline_metrics}]
            timeseries_rows = _series_rows(label="baseline", parameter="baseline", value="baseline", sample="", t=t_base, enriched=enriched_base)
            _write_csv(sens_out / "sensitivity_summary.checkpoint.csv", summary_rows)
            _write_csv(sens_out / "sensitivity_timeseries.checkpoint.csv", timeseries_rows)
        for p in config["sensitivity_parameters"]:
            name = p["runner_parameter"]
            print(f"Running filtered sensitivity parameter: {name}")
            for value in _sampled_values(p, references[name]):
                if resume_sensitivity and _completed_sensitivity_value(summary_rows, name, value):
                    print(f"Skipping completed sensitivity parameter: {name}={value}")
                    _append_progress(progress_log, f"sensitivity_point_skipped parameter={name} value={value}")
                    continue
                _append_progress(progress_log, f"sensitivity_point_start parameter={name} value={value}")
                t0_run = time.perf_counter()
                row: dict[str, Any] = {
                    "parameter": name,
                    "scientific_label": p["scientific_label"],
                    "value": value,
                    "reference_value": references[name],
                    "status": "ok",
                }
                try:
                    t, enriched, metrics = _run_one(
                        parameter_set=config["parameter_set"],
                        overrides={name: value},
                        time_total=float(config["time_total_sensitivity"]),
                        dt=float(config["dt"]),
                        quadrature_order=int(config["quadrature_order"]),
                        case=config["case"],
                    )
                    row.update(metrics)
                    timeseries_rows.extend(_series_rows(label=f"{name}={value}", parameter=name, value=value, sample="", t=t, enriched=enriched))
                except Exception as exc:
                    row["status"] = "failed"
                    row["error"] = repr(exc)
                summary_rows.append(row)
                _append_progress(
                    progress_log,
                    f"sensitivity_point_done parameter={name} value={value} status={row['status']} elapsed_s={time.perf_counter() - t0_run:.3f} completed_rows={len(summary_rows)}",
                )
                checkpoint_rank_rows = _rank_sensitivity(summary_rows, baseline_metrics, config["output_metrics"])
                label_map = {p["runner_parameter"]: p["scientific_label"] for p in config["sensitivity_parameters"]}
                for checkpoint_row in checkpoint_rank_rows:
                    checkpoint_row["scientific_label"] = label_map.get(checkpoint_row["parameter"], checkpoint_row["parameter"])
                _write_csv(sens_out / "sensitivity_summary.checkpoint.csv", summary_rows)
                _write_csv(sens_out / "sensitivity_rank.checkpoint.csv", checkpoint_rank_rows)
                _write_csv(sens_out / "sensitivity_timeseries.checkpoint.csv", timeseries_rows)
        rank_rows = _rank_sensitivity(summary_rows, baseline_metrics, config["output_metrics"])
        label_map = {p["runner_parameter"]: p["scientific_label"] for p in config["sensitivity_parameters"]}
        for row in rank_rows:
            row["scientific_label"] = label_map.get(row["parameter"], row["parameter"])
        _write_csv(sens_out / "sensitivity_summary.csv", summary_rows)
        _write_csv(sens_out / "sensitivity_rank.csv", rank_rows)
        _write_csv(sens_out / "sensitivity_timeseries.csv", timeseries_rows)
        sens_config = {
            **config,
            "reference_values": references,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "python": sys.executable,
            "python_version": sys.version,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
        }
        (sens_out / "sensitivity_config.json").write_text(json.dumps(sens_config, indent=2, default=_json_default), encoding="utf-8")
        _plot_sensitivity(rank_rows, sens_out)
        _append_progress(progress_log, f"sensitivity_done rows={len(summary_rows)}")

    print("Running filtered uncertainty")
    _append_progress(progress_log, "uncertainty_start")
    rng = np.random.default_rng(int(config["uncertainty_seed"]))
    sample_rows: list[dict[str, Any]] = []
    retained_timeseries: list[dict[str, Any]] = []
    params = config["sensitivity_parameters"]
    n_uncertainty = int(uncertainty_n_samples if uncertainty_n_samples is not None else config["uncertainty_n_samples"])
    all_overrides = [
        {
            p["runner_parameter"]: _sample_uncertainty_value(rng, p, references[p["runner_parameter"]])
            for p in params
        }
        for _ in range(n_uncertainty)
    ]
    start_i = 0
    if resume_uncertainty:
        sample_rows = _read_csv(unc_out / "uncertainty_samples.checkpoint.csv")
        retained_timeseries = _read_csv(unc_out / "uncertainty_timeseries.checkpoint.csv")
        if sample_rows:
            start_i = max(int(r["sample"]) for r in sample_rows if str(r.get("sample", "")).strip()) + 1
            print(f"Resuming uncertainty from checkpoint: starting at sample {start_i}/{n_uncertainty}")
    for i in range(start_i, n_uncertainty):
        overrides = all_overrides[i]
        _append_progress(progress_log, f"uncertainty_sample_start sample={i}")
        t0_run = time.perf_counter()
        row: dict[str, Any] = {
            "sample": i,
            "status": "ok",
            **{f"param_{k}": v for k, v in overrides.items()},
        }
        try:
            t, enriched, metrics = _run_one(
                parameter_set=config["parameter_set"],
                overrides=overrides,
                time_total=float(config["time_total_uncertainty"]),
                dt=float(config["dt"]),
                quadrature_order=int(config["quadrature_order"]),
                case=config["case"],
            )
            row.update(metrics)
            early_drop = float(metrics.get("early_drop_fraction", float("nan")))
            early_min = float(metrics.get("early_min_edge_traction_norm", float("nan")))
            if (not no_early_drop_rejection) and (not np.isfinite(early_drop) or early_drop <= 0.0 or early_min >= 1.0):
                row["status"] = "rejected_no_early_drop"
                row["rejection_reason"] = "early hypotonic branch did not produce T_edge/T_edge(0) < 1"
            else:
                retained_timeseries.extend(_series_rows(label=f"sample_{i}", parameter="uncertainty", value="sample", sample=i, t=t, enriched=enriched))
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = repr(exc)
        sample_rows.append(row)
        _append_progress(
            progress_log,
            f"uncertainty_sample_done sample={i} status={row['status']} elapsed_s={time.perf_counter() - t0_run:.3f} completed={len(sample_rows)}/{n_uncertainty}",
        )
        if True:
            _write_csv(unc_out / "uncertainty_samples.checkpoint.csv", sample_rows)
            _write_csv(unc_out / "uncertainty_timeseries.checkpoint.csv", retained_timeseries)
            print(f"Uncertainty checkpoint: {i + 1}/{n_uncertainty} samples attempted")
    retained_rows = [r for r in sample_rows if r["status"] == "ok"]
    bands = _series_bands(retained_timeseries) if retained_timeseries else []
    summary = _reliability_rows(sample_rows) + _metric_quantile_rows(sample_rows, config["output_metrics"])
    _write_csv(unc_out / "uncertainty_samples.csv", sample_rows)
    _write_csv(unc_out / "uncertainty_retained.csv", retained_rows)
    _write_csv(unc_out / "uncertainty_timeseries.csv", retained_timeseries)
    _write_csv(unc_out / "uncertainty_summary.csv", summary)
    _write_csv(unc_out / "uncertainty_bands.csv", bands)
    unc_config = {
        **config,
        "reference_values": references,
        "sampled_parameters": params,
        "retained_criteria": "all successful model runs retained; early-drop branch rejection disabled" if no_early_drop_rejection else "retained if early_drop_fraction is finite and > 0, and early_min_edge_traction_norm < 1.0",
        "no_early_drop_rejection": bool(no_early_drop_rejection),
        "retained_count": len(retained_rows),
        "attempted_count": len(sample_rows),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }
    (unc_out / "uncertainty_config.json").write_text(json.dumps(unc_config, indent=2, default=_json_default), encoding="utf-8")
    if bands:
        _plot_trajectory(retained_timeseries, bands, unc_out / "FigS_uncertainty_trajectory_preview.pdf")
    dist_specs = [
        ("early_drop_fraction", r"Drop $\Delta T$"),
        ("min_edge_traction_norm", r"$T_{min}$"),
        ("final_edge_traction_norm", r"$T_{final}$"),
        ("time_to_min_edge_traction_s", "Time to minimum traction (s)"),
        ("max_edge_traction_norm", r"$T_{max}$"),
    ]
    for metric, label in dist_specs:
        _plot_distribution(retained_rows, metric, label, unc_out / f"FigS_uncertainty_distribution_{metric}_preview.pdf")
    _append_progress(progress_log, f"run_done sensitivity_skipped={skip_sensitivity} attempted_uncertainty={len(sample_rows)} retained={len(retained_rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtered true sensitivity and uncertainty rebuild.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--skip-sensitivity", action="store_true", help="Reuse existing temporary sensitivity outputs and run uncertainty only.")
    parser.add_argument("--uncertainty-samples", type=int, default=None, help="Override uncertainty sample count for this temporary run.")
    parser.add_argument("--resume-uncertainty", action="store_true", help="Resume uncertainty from checkpoint CSV files in the temporary output directory.")
    parser.add_argument("--no-early-drop-rejection", action="store_true", help="Retain all successful uncertainty runs instead of filtering by the early-drop branch.")
    args = parser.parse_args()
    run(
        _load_config(args.config),
        skip_sensitivity=args.skip_sensitivity,
        uncertainty_n_samples=args.uncertainty_samples,
        resume_uncertainty=args.resume_uncertainty,
        no_early_drop_rejection=args.no_early_drop_rejection,
    )


if __name__ == "__main__":
    main()
