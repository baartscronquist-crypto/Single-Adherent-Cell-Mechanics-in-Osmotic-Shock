from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("bj5_hypotonic_logistic_no_rho0_config.json")
BASE_RUNNER_PATH = ROOT / "temp_sensitivity_uncertainty_bj5_no_reject" / "run_bj5_no_reject.py"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_base_runner():
    spec = importlib.util.spec_from_file_location("bj5_base_runner", BASE_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load base runner from {BASE_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bj5_base_runner"] = module
    spec.loader.exec_module(module)
    return module


def generate_logistic_pai(model_type: str, t: float | np.ndarray, pai_out0: float, params: Any) -> float | np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    kind = model_type.lower()
    if kind in {"hypotonic", "hypo_gentle", "hypo_steep"}:
        stim = params.hypotonic
    elif kind in {"hypertonic", "hyper_gentle", "hyper_steep"}:
        stim = params.hypertonic
    else:
        out = np.ones_like(t_arr) * pai_out0
        return float(out) if np.isscalar(t) else out

    tau = float(stim["k"])
    t_start = float(stim["t0"])
    pai_final = float(stim["pai_final"])
    if tau <= 0.0:
        out = np.ones_like(t_arr) * pai_out0
        return float(out) if np.isscalar(t) else out

    x = t_arr - t_start
    smooth = 1.0 / (1.0 + np.exp(-(12.0 / tau) * (x - tau / 2.0)))
    out = pai_out0 + (pai_final - pai_out0) * smooth
    return float(out) if np.isscalar(t) else out


def _install_protocol_and_baseline(config: dict[str, Any]) -> None:
    dynamics_root = ROOT / config["real_model_package_root"]
    if str(dynamics_root) not in sys.path:
        sys.path.insert(0, str(dynamics_root))

    import osmotic_cell_dynamics
    import osmotic_cell_dynamics.dynamics as dynamics
    import osmotic_cell_dynamics.stimulus as stimulus

    baseline_overrides = dict(config.get("baseline_overrides", {}))
    original_setup = dynamics.setup_parameters_2d

    def setup_with_logistic_baseline(*args: Any, overrides: dict[str, Any] | None = None, **kwargs: Any):
        merged = dict(baseline_overrides)
        if overrides:
            merged.update(overrides)
        return original_setup(*args, overrides=merged, **kwargs)

    stimulus.generate_smooth_pai = generate_logistic_pai
    dynamics.generate_smooth_pai = generate_logistic_pai
    dynamics.setup_parameters_2d = setup_with_logistic_baseline
    osmotic_cell_dynamics.setup_parameters_2d = setup_with_logistic_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hypotonic no-rho0 sensitivity/uncertainty with the manuscript logistic shock protocol.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--resume-sensitivity", action="store_true")
    parser.add_argument("--uncertainty-samples", type=int, default=None)
    parser.add_argument("--resume-uncertainty", action="store_true")
    parser.add_argument("--no-early-drop-rejection", action="store_true")
    args = parser.parse_args()

    config = _load_json(args.config)
    base_runner = _load_base_runner()
    _install_protocol_and_baseline(config)
    base_runner.run(
        config,
        skip_sensitivity=args.skip_sensitivity,
        resume_sensitivity=args.resume_sensitivity,
        uncertainty_n_samples=args.uncertainty_samples,
        resume_uncertainty=args.resume_uncertainty,
        no_early_drop_rejection=args.no_early_drop_rejection,
    )


if __name__ == "__main__":
    main()
