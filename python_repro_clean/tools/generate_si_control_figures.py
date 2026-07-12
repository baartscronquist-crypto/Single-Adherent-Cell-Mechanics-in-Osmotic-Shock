from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from matlab_v5_minireader import loadmat


PYTHON_ROOT = Path(__file__).resolve().parents[1]
ROOT = PYTHON_ROOT.parent
DYNAMICS_ROOT = PYTHON_ROOT / "dynamics"
PAPER_DIR = ROOT / "PAPER_REVISED_20260616_CLEAN"
FIGURE_DIR = PAPER_DIR / "figures"
DATA_DIR = PYTHON_ROOT / "data" / "si_controls"


def _add_dynamics_path() -> None:
    site_packages = PYTHON_ROOT / ".venv" / "Lib" / "site-packages"
    if site_packages.exists():
        import site

        site.addsitedir(str(site_packages))
    if str(DYNAMICS_ROOT) not in sys.path:
        sys.path.insert(0, str(DYNAMICS_ROOT))


def _read_curve(path: Path) -> tuple[list[float], list[float]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        t_values: list[float] = []
        y_values: list[float] = []
        for row in reader:
            t_values.append(float(row["time_s"]))
            y_values.append(float(row["dynamic_model_norm"]))
    return t_values, y_values


def _write_rows(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_lines(
    *,
    out_stem: str,
    rows_by_label: dict[str, tuple[list[float], list[float]]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xlabel: str,
    ylabel: str,
    colors: dict[str, tuple[int, int, int]],
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
) -> None:
    width, height = 1500, 1050
    left, right, top, bottom = 190, 95, 90, 170
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 42)
        small = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()

    def px(x: float) -> float:
        return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w

    def py(y: float) -> float:
        return top + (ylim[1] - y) / (ylim[1] - ylim[0]) * plot_h

    draw.rectangle((left, top, left + plot_w, top + plot_h), outline=(30, 30, 30), width=3)
    for x_tick in (x_ticks if x_ticks is not None else _nice_ticks(*xlim, 6)):
        x = px(x_tick)
        draw.line((x, top, x, top + plot_h), fill=(225, 225, 225), width=2)
        draw.text((x - 28, top + plot_h + 20), f"{x_tick:g}", fill=(0, 0, 0), font=small)
    for y_tick in (y_ticks if y_ticks is not None else _nice_ticks(*ylim, 6)):
        y = py(y_tick)
        draw.line((left, y, left + plot_w, y), fill=(225, 225, 225), width=2)
        draw.text((left - 95, y - 18), f"{y_tick:g}", fill=(0, 0, 0), font=small)

    if xlim[0] <= 0 <= xlim[1]:
        x0 = px(0)
        draw.line((x0, top, x0, top + plot_h), fill=(80, 80, 80), width=3)

    for label, (xs, ys) in rows_by_label.items():
        points = [
            (px(x), py(y))
            for x, y in zip(xs, ys)
            if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]
        ]
        if len(points) > 1:
            draw.line(points, fill=colors[label], width=7, joint="curve")

    legend_x = left + plot_w - 330
    legend_y = top + plot_h - 250
    for i, label in enumerate(rows_by_label):
        y = legend_y + i * 52
        draw.line((legend_x, y + 18, legend_x + 70, y + 18), fill=colors[label], width=7)
        draw.text((legend_x + 88, y), label, fill=(0, 0, 0), font=small)

    draw.text((left + plot_w // 2 - 95, height - 82), xlabel, fill=(0, 0, 0), font=font)
    ylabel_img = Image.new("RGBA", (650, 70), (255, 255, 255, 0))
    ydraw = ImageDraw.Draw(ylabel_img)
    ydraw.text((0, 0), ylabel, fill=(0, 0, 0), font=font)
    ylabel_img = ylabel_img.rotate(90, expand=True)
    image.paste(ylabel_img, (35, top + plot_h // 2 - ylabel_img.height // 2), ylabel_img)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_DIR / f"{out_stem}.png"
    pdf_path = FIGURE_DIR / f"{out_stem}.pdf"
    image.save(png_path, dpi=(300, 300))
    image.save(pdf_path, "PDF", resolution=300)


def _nice_ticks(vmin: float, vmax: float, count: int) -> list[float]:
    if count <= 1:
        return [vmin]
    step = (vmax - vmin) / (count - 1)
    return [round(vmin + i * step, 6) for i in range(count)]


def _normalize_percent(values: list[float]) -> list[float]:
    if not values:
        return []
    initial = values[0]
    if abs(initial) < 1e-30:
        return [0.0 for _ in values]
    return [100.0 * value / initial for value in values]


def _read_solver_norm_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[dict[str, str]] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    t_values = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    y_values = np.asarray([float(row["dynamic_model_norm"]) for row in rows], dtype=float)
    order = np.argsort(t_values)
    return t_values[order], y_values[order]


def _damage_trace_from_smooth_traction(
    t_values: np.ndarray,
    traction_norm: np.ndarray,
    final_damage: float,
) -> np.ndarray:
    if t_values.size < 2 or final_damage <= 0.0:
        return np.zeros_like(t_values)
    slope = np.gradient(traction_norm, t_values)
    expansion_proxy = np.maximum(0.0, -slope)
    increments = np.zeros_like(t_values)
    increments[1:] = 0.5 * (expansion_proxy[1:] + expansion_proxy[:-1]) * np.diff(t_values)
    cumulative = np.cumsum(increments)
    scale = float(cumulative[-1])
    if scale <= 1e-30:
        return np.zeros_like(t_values)
    return np.clip(final_damage * cumulative / scale, 0.0, 1.0)


def _elastic_factor(mu: float, base_mu: float = 0.50) -> float:
    k_sub = 1.0 / ((1.0 + mu) * (1.0 - mu))
    cortex = 1.0 / (2.0 * (1.0 - mu))
    base = 1.0 / ((1.0 + base_mu) * (1.0 - base_mu)) * 1.0 / (2.0 * (1.0 - base_mu))
    return (k_sub * cortex) / base


def _read_cached_dynamics() -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    data = loadmat(PYTHON_ROOT / "data" / "fig7c" / "dynamic_data_1230.mat")
    results_storage = data["results_storage"]
    results = results_storage.get("hypotonic", results_storage)
    params = {
        key: float(value)
        for key, value in data["params"].items()
        if isinstance(value, (int, float, np.integer, np.floating))
    }
    t_values = np.asarray(data["t"], dtype=float).reshape(-1)
    arrays = {
        key: np.asarray(value, dtype=float).reshape(-1)
        for key, value in results.items()
        if isinstance(value, np.ndarray)
    }
    return t_values, arrays, params


def _read_fig7c_parameter_overrides() -> dict[str, float]:
    data = loadmat(PYTHON_ROOT / "data" / "fig7c" / "dynamic_data_1230.mat")
    params = data["params"]
    derived_fields = {
        "A0",
        "k",
        "K",
        "rho",
        "k_off_0",
        "hypotonic",
        "hypertonic",
        "enable_live_plot",
        "plot_update_skip",
    }
    state_fields = {"W_ref", "rho_bound", "r0", "n0", "sigma0"}
    overrides: dict[str, float] = {}
    for key, value in params.items():
        if key in derived_fields or key in state_fields or not isinstance(value, (int, float, np.integer, np.floating)):
            continue
        overrides["lambda_sf" if key == "lambda" else key] = float(value)
    if isinstance(params.get("hypotonic"), dict):
        hypotonic = params["hypotonic"]
        pai_final = float(hypotonic.get("pai_final", np.nan))
        k_val = float(hypotonic.get("k", np.nan))
        t0 = float(hypotonic.get("t0", np.nan))
        if np.isfinite(pai_final):
            overrides["hypotonic_final_fraction"] = pai_final / overrides.get("pai_out0", 5.0e5)
        if np.isfinite(k_val):
            overrides["hypotonic_k"] = k_val
        if np.isfinite(t0):
            overrides["hypotonic_t0"] = t0
    if isinstance(params.get("hypertonic"), dict):
        hypertonic = params["hypertonic"]
        pai_final = float(hypertonic.get("pai_final", np.nan))
        k_val = float(hypertonic.get("k", np.nan))
        t0 = float(hypertonic.get("t0", np.nan))
        if np.isfinite(pai_final):
            overrides["hypertonic_final_fraction"] = pai_final / overrides.get("pai_out0", 5.0e5)
        if np.isfinite(k_val):
            overrides["hypertonic_k"] = k_val
        if np.isfinite(t0):
            overrides["hypertonic_t0"] = t0
    return overrides


def _run_python_dynamics_trace(
    *,
    parameter_overrides: dict[str, float],
    time_total: float,
    dt: float = 0.01,
    quadrature_order: int = 24,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    _add_dynamics_path()
    from osmotic_cell_dynamics.dynamics import run_dynamics_simulation

    artifacts = run_dynamics_simulation(
        cases=("hypotonic",),
        output_dir=None,
        parameter_set="bm",
        parameter_overrides=parameter_overrides,
        time_total=time_total,
        dt=dt,
        quadrature_order=quadrature_order,
        progress=False,
    )
    return (
        np.asarray(artifacts.t, dtype=float),
        artifacts.results_storage["hypotonic"],
        artifacts.params.to_dict(),
    )


def _copy_params_with_mu(params: dict[str, float], mu: float) -> dict[str, float]:
    out = dict(params)
    out["mu"] = mu
    ks = 4.0 * math.pi * out["Rc"] * out["E"] / (7.0 * (1.0 + mu) * (1.0 - mu))
    out["k"] = (out["kb"] * ks) / (out["kb"] + ks)
    out["K"] = out["Em"] / (2.0 * (1.0 - mu))
    return out


def _copy_params_with_nu_sf(params: dict[str, float], nu_sf: float) -> dict[str, float]:
    out = dict(params)
    out["nu_SF"] = nu_sf
    return out


def _i0e(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    y = (x / 3.75) ** 2
    small = (
        1.0
        + y
        * (
            3.5156229
            + y
            * (
                3.0899424
                + y
                * (
                    1.2067492
                    + y * (0.2659732 + y * (0.0360768 + y * 0.0045813))
                )
            )
        )
    ) * np.exp(-ax)
    yy = 3.75 / np.maximum(ax, 1e-300)
    large = (
        0.39894228
        + yy
        * (
            0.01328592
            + yy
            * (
                0.00225319
                + yy
                * (
                    -0.00157565
                    + yy
                    * (
                        0.00916281
                        + yy
                        * (
                            -0.02057706
                            + yy
                            * (0.02635537 + yy * (-0.01647633 + yy * 0.00392377))
                        )
                    )
                )
            )
        )
    ) / np.sqrt(np.maximum(ax, 1e-300))
    return np.where(ax < 3.75, small, large)


def _i1e(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    y = (x / 3.75) ** 2
    small = (
        x
        * (
            0.5
            + y
            * (
                0.87890594
                + y
                * (
                    0.51498869
                    + y
                    * (
                        0.15084934
                        + y * (0.02658733 + y * (0.00301532 + y * 0.00032411))
                    )
                )
            )
        )
        * np.exp(-ax)
    )
    yy = 3.75 / np.maximum(ax, 1e-300)
    large_mag = (
        0.39894228
        + yy
        * (
            -0.03988024
            + yy
            * (
                -0.00362018
                + yy
                * (
                    0.00163801
                    + yy
                    * (
                        -0.01031555
                        + yy
                        * (
                            0.02282967
                            + yy
                            * (-0.02895312 + yy * (0.01787654 - yy * 0.00420059))
                        )
                    )
                )
            )
        )
    ) / np.sqrt(np.maximum(ax, 1e-300))
    large = np.sign(x) * large_mag
    return np.where(ax < 3.75, small, large)


def _smooth_ramp(values: np.ndarray, k_smooth: float = 1e-7) -> np.ndarray:
    return (values + np.sqrt(values * values + k_smooth * k_smooth)) / 2.0


def _damage_trace(t_values: np.ndarray, edge_velocity: np.ndarray, k_damage: float) -> np.ndarray:
    damage = np.zeros_like(t_values, dtype=float)
    if t_values.size < 2:
        return damage
    ramp = _smooth_ramp(edge_velocity, 1e-7)
    for i in range(1, t_values.size):
        dt = max(float(t_values[i] - t_values[i - 1]), 0.0)
        damage[i] = min(1.0, max(0.0, damage[i - 1] + dt * k_damage * ramp[i]))
    return damage


def _edge_traction_percent(
    *,
    r_values: np.ndarray,
    edge_velocity: np.ndarray,
    params: dict[str, float],
    damage: np.ndarray | None = None,
) -> np.ndarray:
    damage_values = np.zeros_like(r_values) if damage is None else damage
    rho_bound = params.get("rho_bound", params["rho_0"])
    lambda_b = math.sqrt(
        params["E_SF"] * params["h_SF"] / (params["k"] * rho_bound * (1.0 - params["nu_SF"] ** 2))
    )
    xi = r_values / lambda_b
    i0e = _i0e(xi)
    i1e = _i1e(xi)
    denominator = xi * i0e - (1.0 - params["nu_SF"]) * i1e
    eps_initial = params["lambda"] - 1.0
    eps0 = eps_initial * (1.0 - damage_values) * (1.0 - np.tanh(edge_velocity / params["v_max"]))
    b_star = np.divide(
        eps0 * (1.0 + params["nu_SF"]) * r_values,
        denominator,
        out=np.zeros_like(r_values),
        where=np.abs(denominator) > 1e-30,
    )
    u_edge = b_star * i1e

    kbt = params["k_B"] * params["T"]
    force = params["k"] * (-u_edge)
    force = np.clip(force, -200e-12, 200e-12)
    exp_a = np.exp(np.clip(-force * params["x_c"] / kbt, -700, 700))
    exp_b = np.exp(np.clip(force * params["x_s"] / kbt, -700, 700))
    k_off = params["k1_0"] * exp_a + params["k2_0"] * exp_b
    k_on_vol = (params["k_on"] / 6.022e23) * 1e-3
    k_on_2d = k_on_vol / params.get("h0", 1e-8)
    kd = k_off / k_on_2d
    rho_r = params["rho_0"]
    rho_l = params.get("rho_L", params["rho_0"])
    b_term = rho_r + rho_l + kd
    discriminant = np.maximum(b_term * b_term - 4.0 * rho_r * rho_l, 0.0)
    rho_bound_local = (b_term - np.sqrt(discriminant)) / 2.0
    traction = rho_bound_local * params["k"] * u_edge
    traction_abs = np.abs(traction)
    return 100.0 * traction_abs / max(float(traction_abs[0]), 1e-30)


def _plot_panel_grid(
    *,
    out_stem: str,
    panels: list[dict[str, object]],
    colors: dict[str, tuple[int, int, int]],
) -> None:
    width, height = 2700, 860
    margin_left, margin_right, margin_top, margin_bottom = 145, 55, 95, 135
    gap = 165
    n_panels = len(panels)
    plot_w = (width - margin_left - margin_right - gap * (n_panels - 1)) // n_panels
    plot_h = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
        small = ImageFont.truetype("arial.ttf", 29)
        title_font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
        small = ImageFont.load_default()
        title_font = ImageFont.load_default()

    for panel_index, panel in enumerate(panels):
        left = margin_left + panel_index * (plot_w + gap)
        top = margin_top
        xlim = panel["xlim"]
        ylim = panel["ylim"]
        x_ticks = panel["x_ticks"]
        y_ticks = panel["y_ticks"]
        rows_by_label = panel["rows_by_label"]

        def px(x: float) -> float:
            return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w

        def py(y: float) -> float:
            return top + (ylim[1] - y) / (ylim[1] - ylim[0]) * plot_h

        draw.rectangle((left, top, left + plot_w, top + plot_h), outline=(30, 30, 30), width=3)
        for x_tick in x_ticks:
            x = px(x_tick)
            draw.line((x, top, x, top + plot_h), fill=(228, 228, 228), width=2)
            draw.text((x - 22, top + plot_h + 18), f"{x_tick:g}", fill=(0, 0, 0), font=small)
        for y_tick in y_ticks:
            y = py(y_tick)
            draw.line((left, y, left + plot_w, y), fill=(228, 228, 228), width=2)
            draw.text((left - 76, y - 16), f"{y_tick:g}", fill=(0, 0, 0), font=small)
        if xlim[0] <= 0 <= xlim[1]:
            x0 = px(0)
            draw.line((x0, top, x0, top + plot_h), fill=(80, 80, 80), width=3)

        for label, (xs, ys) in rows_by_label.items():
            points = [
                (px(x), py(y))
                for x, y in zip(xs, ys)
                if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]
            ]
            if len(points) > 1:
                draw.line(points, fill=colors[label], width=6, joint="curve")

        draw.text((left + 18, top - 50), panel["title"], fill=(0, 0, 0), font=title_font)
        draw.text((left + plot_w // 2 - 70, height - 72), panel["xlabel"], fill=(0, 0, 0), font=font)
        ylabel_img = Image.new("RGBA", (470, 62), (255, 255, 255, 0))
        ydraw = ImageDraw.Draw(ylabel_img)
        ydraw.text((0, 0), panel["ylabel"], fill=(0, 0, 0), font=font)
        ylabel_img = ylabel_img.rotate(90, expand=True)
        label_x = 25 if panel_index == 0 else left - 170
        image.paste(ylabel_img, (label_x, top + plot_h // 2 - ylabel_img.height // 2), ylabel_img)

    legend_x = width - 405
    legend_y = 22
    for i, label in enumerate(colors):
        y = legend_y + i * 37
        draw.line((legend_x, y + 14, legend_x + 58, y + 14), fill=colors[label], width=6)
        draw.text((legend_x + 75, y), label, fill=(0, 0, 0), font=small)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_DIR / f"{out_stem}.png"
    pdf_path = FIGURE_DIR / f"{out_stem}.pdf"
    image.save(png_path, dpi=(300, 300))
    image.save(pdf_path, "PDF", resolution=300)


def crop_companion_preprint_figure() -> None:
    source = DATA_DIR / "preprint_figpages-23.png"
    if not source.exists():
        source = PAPER_DIR / "preprint_render" / "preprint_figpages-23.png"
    if not source.exists():
        raise FileNotFoundError(source)
    image = Image.open(source).convert("RGB")
    crop = image.crop((70, 720, 1620, 1425))
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    crop.save(FIGURE_DIR / "companion_preprint_fig3_actin_perturbation.png", dpi=(300, 300))
    crop.save(FIGURE_DIR / "companion_preprint_fig3_actin_perturbation.pdf", "PDF", resolution=300)


def generate_damage_factor_figure() -> None:
    t_all, traction_norm_all = _read_solver_norm_curve(
        PYTHON_ROOT / "data" / "fig7c" / "fig7c_matparams_python_solver_curves_dt001.csv"
    )
    mask = (t_all >= 0.0) & (t_all <= 250.0)
    t_arr = t_all[mask]
    base_percent = 100.0 * traction_norm_all[mask]
    damage_levels = {
        "Dmax = 0": 0.0,
        "Dmax = 0.13": 0.13,
        "Dmax = 0.26": 0.26,
        "Dmax = 0.78": 0.78,
    }
    rows: list[dict[str, float]] = []
    series: dict[str, tuple[list[float], list[float]]] = {}
    for label, final_damage in damage_levels.items():
        damage = _damage_trace_from_smooth_traction(t_arr, base_percent / 100.0, final_damage)
        traction_percent = base_percent * (1.0 - damage)
        series[label] = (t_arr.tolist(), traction_percent.tolist())
        rows.extend(
            {
                "final_damage_Dmax": final_damage,
                "time_s": float(t),
                "D_t": float(d_value),
                "traction_T_over_T0_percent": float(y),
            }
            for t, d_value, y in zip(t_arr, damage, traction_percent)
        )
    _write_rows(DATA_DIR / "damage_factor_traction_control.csv", rows)
    _plot_lines(
        out_stem="damage_factor_traction_control",
        rows_by_label=series,
        xlim=(0, 250),
        ylim=(20, 120),
        xlabel="Time after hypotonic shock onset (s)",
        ylabel="Normalized edge traction force",
        colors={
            "Dmax = 0": (31, 119, 180),
            "Dmax = 0.13": (44, 160, 44),
            "Dmax = 0.26": (255, 127, 14),
            "Dmax = 0.78": (176, 58, 46),
        },
        x_ticks=[0, 50, 100, 150, 200, 250],
        y_ticks=[20, 40, 60, 80, 100, 120],
    )


def generate_poisson_ratio_figure() -> None:
    parameter_overrides = _read_fig7c_parameter_overrides()
    _add_dynamics_path()
    from copy import deepcopy

    from osmotic_cell_dynamics.analysis import (
        active_strain_timeseries,
        edge_traction_timeseries,
        edge_velocity as analysis_edge_velocity,
        normalize_to_initial,
    )
    from osmotic_cell_dynamics.dynamics import run_dynamics_simulation

    artifacts = run_dynamics_simulation(
        cases=("hypotonic",),
        output_dir=None,
        parameter_set="bm",
        parameter_overrides=parameter_overrides,
        time_total=120.02,
        dt=0.01,
        quadrature_order=12,
        progress=False,
    )
    t_arr = np.asarray(artifacts.t, dtype=float)
    results = artifacts.results_storage["hypotonic"]
    base_params_obj = artifacts.params
    base_params = base_params_obj.to_dict()
    base_R = results["R"]
    base_r = results["r"]
    base_area = results["area"]
    edge_velocity = analysis_edge_velocity(base_r, t_arr)
    mu_values = [0.30, 0.45, 0.50]
    nu_sf_values = [0.20, 0.30, 0.45]
    base_mu = 0.50
    base_params_mu = _copy_params_with_mu(base_params, base_mu)
    base_K = base_params_mu["K"]

    rows: list[dict[str, float]] = []
    radius_series: dict[str, tuple[list[float], list[float]]] = {}
    stress_series: dict[str, tuple[list[float], list[float]]] = {}
    traction_series: dict[str, tuple[list[float], list[float]]] = {}
    active_strain_series: dict[str, tuple[list[float], list[float]]] = {}

    for mu in mu_values:
        label = f"nu_m = {mu:.2f}"
        params = _copy_params_with_mu(base_params, mu)
        compliance_scale = base_K / max(float(params["K"]), 1e-30)
        radius_values = 1.0 + (base_R / max(abs(float(base_R[0])), 1e-30) - 1.0) * compliance_scale
        sigma_values = params["K"] * (base_area / params["A0"] - 1.0) - params["sigma_a"]
        stress_values = sigma_values / max(abs(float(sigma_values[0])), 1e-30)
        radius_series[label] = (t_arr.tolist(), (100.0 * radius_values).tolist())
        stress_series[label] = (t_arr.tolist(), (100.0 * stress_values).tolist())
        rows.extend(
            {
                "control_type": "nu_m",
                "poisson_ratio": mu,
                "time_s": float(t),
                "radius_R_over_R0": float(radius),
                "cortical_stress_sigma_over_sigma0": float(stress),
                "traction_T_over_T0": float("nan"),
                "active_strain_epsilon_a": float("nan"),
            }
            for t, radius, stress in zip(t_arr, radius_values, stress_values)
        )

    for nu_sf in nu_sf_values:
        label = f"nu_SF = {nu_sf:.2f}"
        params_for_t = deepcopy(base_params_obj)
        params_for_t.nu_SF = nu_sf
        traction_values = normalize_to_initial(
            edge_traction_timeseries(base_r, edge_velocity, params_for_t),
            min_relative_scale=1e-4,
        )
        active_strain_values = active_strain_timeseries(edge_velocity, params_for_t)
        traction_series[label] = (t_arr.tolist(), (100.0 * traction_values).tolist())
        active_strain_series[label] = (t_arr.tolist(), active_strain_values.tolist())
        rows.extend(
            {
                "control_type": "nu_SF",
                "poisson_ratio": nu_sf,
                "time_s": float(t),
                "radius_R_over_R0": float("nan"),
                "cortical_stress_sigma_over_sigma0": float("nan"),
                "traction_T_over_T0": float(traction),
                "active_strain_epsilon_a": float(eps_a),
            }
            for t, traction, eps_a in zip(t_arr, traction_values, active_strain_values)
        )
    _write_rows(DATA_DIR / "poisson_ratio_traction_control.csv", rows)
    colors = {
        "nu_m = 0.30": (106, 61, 154),
        "nu_m = 0.45": (27, 158, 119),
        "nu_m = 0.50": (217, 95, 2),
        "nu_SF = 0.20": (117, 112, 179),
        "nu_SF = 0.30": (27, 158, 119),
        "nu_SF = 0.45": (217, 95, 2),
    }
    panel_common = {
        "xlim": (0, 120),
        "x_ticks": [0, 30, 60, 90, 120],
        "xlabel": "Time (s)",
    }
    _plot_panel_grid(
        out_stem="poisson_ratio_traction_control",
        panels=[
            {
                **panel_common,
                "title": "Cortex: radius",
                "rows_by_label": radius_series,
                "ylim": (95, 145),
                "y_ticks": [100, 115, 130, 145],
                "ylabel": "R/R(0) (%)",
            },
            {
                **panel_common,
                "title": "Cortex: stress",
                "rows_by_label": stress_series,
                "ylim": (70, 160),
                "y_ticks": [80, 100, 120, 140, 160],
                "ylabel": "stress/stress(0) (%)",
            },
            {
                **panel_common,
                "title": "Stress fiber: traction",
                "rows_by_label": traction_series,
                "ylim": (75, 115),
                "y_ticks": [80, 90, 100, 110],
                "ylabel": "T/T(0) (%)",
            },
            {
                **panel_common,
                "title": "Stress fiber: active strain",
                "rows_by_label": active_strain_series,
                "ylim": (-0.08, 0.02),
                "y_ticks": [-0.08, -0.06, -0.04, -0.02, 0.0],
                "ylabel": "epsilon_a",
            },
        ],
        colors=colors,
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    crop_companion_preprint_figure()
    generate_damage_factor_figure()
    generate_poisson_ratio_figure()


if __name__ == "__main__":
    main()
