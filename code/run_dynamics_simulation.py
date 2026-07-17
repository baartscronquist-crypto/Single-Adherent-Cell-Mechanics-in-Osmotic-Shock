#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from osmotic_cell_dynamics import MODEL_PARAMETER_SETS, run_dynamics_simulation


def _parse_override(value: str) -> tuple[str, Any]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Overrides must use name=value syntax.")
    key, raw = value.split("=", 1)
    key = key.strip()
    raw = raw.strip()
    if not key:
        raise argparse.ArgumentTypeError("Override name cannot be empty.")
    try:
        parsed: Any = float(raw)
    except ValueError:
        parsed = raw
    return key, parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one osmotic cell dynamics simulation ported from MATLAB."
    )
    parser.add_argument(
        "--case",
        choices=["hypotonic", "hypertonic"],
        action="append",
        dest="cases",
        help="Osmotic condition to simulate. Repeat for multiple cases. Default: hypotonic.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: results_dynamics_python_<timestamp>.",
    )
    parser.add_argument(
        "--parameter-set",
        choices=sorted(MODEL_PARAMETER_SETS),
        default="bm",
        help="Named parameter set. Default: bm.",
    )
    parser.add_argument(
        "--override",
        type=_parse_override,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override a model parameter after loading the named set.",
    )
    parser.add_argument(
        "--time-total",
        type=float,
        default=None,
        help="Override total simulated time in seconds. Useful for tests.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=None,
        help="Override time step in seconds. Default comes from setup_parameters_2D.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress messages from the time loop.",
    )
    parser.add_argument(
        "--quadrature-order",
        type=int,
        default=None,
        help="Gauss-Legendre order for Bessel energy integrals. Default: 48.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = tuple(args.cases or ["hypotonic"])
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"results_dynamics_python_{stamp}")

    artifacts = run_dynamics_simulation(
        cases=cases,
        output_dir=output_dir,
        parameter_set=args.parameter_set,
        parameter_overrides=dict(args.override),
        time_total=args.time_total,
        dt=args.dt,
        quadrature_order=args.quadrature_order,
        progress=not args.quiet,
    )
    print(f"Saved outputs to: {artifacts.output_dir}")


if __name__ == "__main__":
    main()
