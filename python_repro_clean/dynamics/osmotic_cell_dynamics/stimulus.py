from __future__ import annotations

import numpy as np

from .parameters import Params


def generate_smooth_pai(
    model_type: str,
    t: float | np.ndarray,
    pai_out0: float,
    params: Params,
) -> float | np.ndarray:
    """Port of generateSmoothPai.m."""

    t_arr = np.asarray(t, dtype=float)
    kind = model_type.lower()
    if kind in {"hypotonic", "hypo_gentle", "hypo_steep"}:
        stim = params.hypotonic
    elif kind in {"hypertonic", "hyper_gentle", "hyper_steep"}:
        stim = params.hypertonic
    else:
        out = np.ones_like(t_arr) * pai_out0
        return float(out) if np.isscalar(t) else out

    t_start = float(stim["t0"])
    k = float(stim["k"])
    pai_final = float(stim["pai_final"])
    if k <= 0.0:
        out = np.ones_like(t_arr) * pai_out0
        return float(out) if np.isscalar(t) else out

    duration = 8.0 / k
    t_end = t_start + duration
    out = np.zeros_like(t_arr)

    pre = t_arr < t_start
    trans = (t_arr >= t_start) & (t_arr <= t_end)
    post = t_arr > t_end

    out[pre] = pai_out0
    out[post] = pai_final
    if np.any(trans):
        progress = (t_arr[trans] - t_start) / duration
        smooth_progress = 3.0 * progress**2 - 2.0 * progress**3
        out[trans] = pai_out0 + (pai_final - pai_out0) * smooth_progress

    return float(out) if np.isscalar(t) else out
