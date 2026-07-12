#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat


DEFAULT_FIELDS = (
    "R",
    "h",
    "r",
    "sigma",
    "volume",
    "pai_in",
    "pai_out",
    "delta_pai",
    "delta_dP",
    "Pi_total",
    "U_SF",
    "phi_k",
    "phi_gamma",
    "phi_m",
)


def _struct_to_dict(value):
    if hasattr(value, "_fieldnames"):
        return {field: _struct_to_dict(getattr(value, field)) for field in value._fieldnames}
    if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        return _struct_to_dict(value.item())
    return value


def load_case(path: Path, case: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = loadmat(path, squeeze_me=True, struct_as_record=False)
    storage = _struct_to_dict(data["results_storage"])
    if case not in storage:
        available = ", ".join(storage)
        raise KeyError(f"case {case!r} not found in {path}; available cases: {available}")
    result = {
        key: np.asarray(value, dtype=float).ravel()
        for key, value in storage[case].items()
        if np.asarray(value).ndim <= 1
    }
    t = np.asarray(result.get("t", data.get("t")), dtype=float).ravel()
    result["t"] = t
    return t, result


def compare_fields(
    reference_path: Path,
    candidate_path: Path,
    *,
    case: str,
    fields: tuple[str, ...],
    max_time: float | None,
) -> list[dict[str, float | str]]:
    t_ref, ref = load_case(reference_path, case)
    t_cand, cand = load_case(candidate_path, case)
    if max_time is not None:
        mask = t_cand <= max_time
        t_cand = t_cand[mask]
    rows: list[dict[str, float | str]] = []
    for field in fields:
        if field not in ref or field not in cand:
            continue
        y_ref = np.asarray(ref[field], dtype=float).ravel()
        y_cand = np.asarray(cand[field], dtype=float).ravel()[: len(t_cand)]
        ref_interp = np.interp(t_cand, t_ref, y_ref)
        scale = float(np.nanmax(np.abs(ref_interp))) or 1.0
        diff = y_cand - ref_interp
        rows.append(
            {
                "field": field,
                "rel_rmse": float(np.sqrt(np.nanmean(diff * diff)) / scale),
                "rel_max": float(np.nanmax(np.abs(diff)) / scale),
                "candidate_final": float(y_cand[-1]),
                "reference_final": float(ref_interp[-1]),
                "final_diff": float(diff[-1]),
            }
        )
    return rows


def print_table(rows: list[dict[str, float | str]]) -> None:
    print(
        f"{'field':<12} {'rel_rmse':>12} {'rel_max':>12} "
        f"{'candidate_final':>18} {'reference_final':>18} {'final_diff':>14}"
    )
    for row in rows:
        print(
            f"{row['field']:<12} "
            f"{row['rel_rmse']:12.4e} "
            f"{row['rel_max']:12.4e} "
            f"{row['candidate_final']:18.8g} "
            f"{row['reference_final']:18.8g} "
            f"{row['final_diff']:14.6g}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a Python dynamics MAT file against a MATLAB reference MAT file."
    )
    parser.add_argument("reference", type=Path, help="MATLAB reference dynamic_data.mat")
    parser.add_argument("candidate", type=Path, help="Python candidate dynamic_data.mat")
    parser.add_argument("--case", default="hypotonic", help="Case name to compare")
    parser.add_argument(
        "--max-time",
        type=float,
        default=None,
        help="Only compare candidate samples up to this time in seconds.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        default=list(DEFAULT_FIELDS),
        help="Result fields to compare.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = compare_fields(
        args.reference,
        args.candidate,
        case=args.case,
        fields=tuple(args.fields),
        max_time=args.max_time,
    )
    print_table(rows)


if __name__ == "__main__":
    main()
