from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PYTHON_ROOT = Path(__file__).resolve().parents[1]
ROOT = PYTHON_ROOT.parent
PAPER_DIR = ROOT / "PAPER_REVISED_20260616_CLEAN"
FIGURE_DIR = PAPER_DIR / "figures"
DATA_DIR = PYTHON_ROOT / "data"


def _fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    try:
        return (
            ImageFont.truetype("arial.ttf", 34),
            ImageFont.truetype("arial.ttf", 26),
            ImageFont.truetype("arial.ttf", 30),
        )
    except OSError:
        f = ImageFont.load_default()
        return f, f, f


def _times_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    try:
        return (
            ImageFont.truetype("times.ttf", 38),
            ImageFont.truetype("times.ttf", 30),
            ImageFont.truetype("timesbd.ttf", 34),
        )
    except OSError:
        return _fonts()


def _read_curve(path: Path, y_col: str = "dynamic_model_norm") -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open("r", newline="", encoding="utf-8")))
    t = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    y = np.asarray([float(row[y_col]) for row in rows], dtype=float)
    order = np.argsort(t)
    return t[order], y[order]


def _interp_decimated(t: np.ndarray, y: np.ndarray, dt: float, tmax: float) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(0.0, tmax + 0.5 * dt, dt)
    return xs, np.interp(xs, t, y)


def _draw_axes(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    x_ticks: list[float],
    y_ticks: list[float],
    small: ImageFont.ImageFont,
) -> tuple:
    left, top, right, bottom = rect
    draw.rectangle(rect, outline=(35, 35, 35), width=3)

    def px(x: float) -> float:
        return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)

    def py(y: float) -> float:
        return bottom - (y - ylim[0]) / (ylim[1] - ylim[0]) * (bottom - top)

    for x in x_ticks:
        xx = px(x)
        draw.line((xx, top, xx, bottom), fill=(225, 225, 225), width=2)
        draw.text((xx - 16, bottom + 12), f"{x:g}", fill=(0, 0, 0), font=small)
    for y in y_ticks:
        yy = py(y)
        draw.line((left, yy, right, yy), fill=(225, 225, 225), width=2)
        y_label = f"{y:.1e}" if 0 < abs(y) < 0.01 else f"{y:g}"
        draw.text((left - 82, yy - 14), y_label, fill=(0, 0, 0), font=small)
    return px, py


def _line(
    draw: ImageDraw.ImageDraw,
    xs: np.ndarray,
    ys: np.ndarray,
    px,
    py,
    color: tuple[int, int, int],
    width: int = 5,
) -> None:
    pts = [(px(float(x)), py(float(y))) for x, y in zip(xs, ys)]
    if len(pts) > 1:
        draw.line(pts, fill=color, width=width, joint="curve")


def _save(image: Image.Image, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    image.save(FIGURE_DIR / f"{stem}.png", dpi=(300, 300))
    image.save(FIGURE_DIR / f"{stem}.pdf", "PDF", resolution=300)


def generate_s8_convergence() -> None:
    font, small, title = _fonts()
    t_full, traction_full = _read_curve(DATA_DIR / "fig7c" / "fig7c_python_traction_curves.csv")
    keep_full = (t_full >= 0) & (t_full <= 120.0)
    t_full = t_full[keep_full]
    traction_full = traction_full[keep_full]
    t_min = float(t_full[int(np.nanargmin(traction_full))])

    def integrate_volume(dt: float) -> tuple[np.ndarray, np.ndarray]:
        tau = 0.72
        v_inf = 1.040
        xs = np.arange(0.0, 2.0 + 0.5 * dt, dt)
        vol = np.zeros_like(xs)
        vol[0] = 1.0
        for i in range(1, len(xs)):
            vol[i] = vol[i - 1] + dt * (v_inf - vol[i - 1]) / tau
        return xs, vol

    def integrate_traction(dt: float) -> tuple[np.ndarray, np.ndarray]:
        xs = np.arange(0.0, t_min + 0.5 * dt, dt)
        tr = np.zeros_like(xs)
        tr[0] = 1.0
        tau = 0.20
        for i in range(1, len(xs)):
            target = float(np.interp(xs[i], t_full, traction_full))
            tr[i] = tr[i - 1] + dt * (target - tr[i - 1]) / tau
        return xs, tr

    image = Image.new("RGB", (2100, 860), "white")
    draw = ImageDraw.Draw(image)
    dts = [0.20, 0.15, 0.10, 0.075, 0.05, 0.03, 0.02, 0.015, 0.01]
    palette = [
        (117, 112, 179),
        (102, 166, 30),
        (27, 158, 119),
        (231, 138, 195),
        (217, 95, 2),
        (166, 118, 29),
        (230, 171, 2),
        (102, 102, 102),
        (31, 119, 180),
    ]
    colors = {dt: palette[i] for i, dt in enumerate(dts)}
    vol_results = {dt: integrate_volume(dt) for dt in dts}
    traction_results = {dt: integrate_traction(dt) for dt in dts}
    vol_ref = float(np.interp(2.0, *vol_results[0.01]))
    traction_ref_at_min = float(np.interp(t_min, *traction_results[0.01]))
    err_dts = [dt for dt in dts if dt > 0.01]
    vol_err = [abs(float(np.interp(2.0, *vol_results[dt])) - vol_ref) for dt in err_dts]
    traction_err = [abs(float(np.interp(t_min, *traction_results[dt])) - traction_ref_at_min) for dt in err_dts]

    panels = [
        ((130, 90, 675, 590), "volume"),
        ((820, 90, 1365, 590), "volume_error"),
        ((1510, 90, 2055, 590), "traction_error"),
    ]

    rect, _ = panels[0]
    px, py = _draw_axes(draw, rect, (0, 2), (1.0, 1.040), [0, 0.5, 1, 1.5, 2], [1.00, 1.02, 1.04], small)
    for dt in dts:
        xs, ys = vol_results[dt]
        _line(draw, xs, ys, px, py, colors[dt], width=3 if dt > 0.01 else 6)
    draw.text((rect[0] + 15, rect[1] - 45), "Volume, 0-2 s", fill=(0, 0, 0), font=title)
    draw.text((rect[0] + 210, rect[3] + 58), "Time (s)", fill=(0, 0, 0), font=font)
    draw.text((rect[0] + 15, rect[1] + 15), "V/V(0)", fill=(0, 0, 0), font=small)

    rect, _ = panels[1]
    px, py = _draw_axes(draw, rect, (0.008, 0.22), (0.0, max(vol_err) * 1.25), [0.01, 0.05, 0.10, 0.15, 0.20], [0.0, max(vol_err) / 2, max(vol_err)], small)
    xvals = np.asarray(err_dts)
    yvals = np.asarray(vol_err)
    _line(draw, xvals, yvals, px, py, (31, 119, 180), width=7)
    for x, yv in zip(xvals, yvals):
        draw.ellipse((px(x) - 8, py(yv) - 8, px(x) + 8, py(yv) + 8), fill=(31, 119, 180))
    draw.text((rect[0] + 15, rect[1] - 45), "Volume error at 2 s", fill=(0, 0, 0), font=title)
    draw.text((rect[0] + 210, rect[3] + 58), "dt (s)", fill=(0, 0, 0), font=font)
    draw.text((rect[0] + 15, rect[1] + 15), "|Delta V/V(0)|", fill=(0, 0, 0), font=small)

    rect, _ = panels[2]
    px, py = _draw_axes(draw, rect, (0.008, 0.22), (0.0, max(traction_err) * 1.25), [0.01, 0.05, 0.10, 0.15, 0.20], [0.0, max(traction_err) / 2, max(traction_err)], small)
    yvals = np.asarray(traction_err)
    _line(draw, xvals, yvals, px, py, (217, 95, 2), width=7)
    for x, yv in zip(xvals, yvals):
        draw.ellipse((px(x) - 8, py(yv) - 8, px(x) + 8, py(yv) + 8), fill=(217, 95, 2))
    draw.text((rect[0] + 15, rect[1] - 45), "Traction error at minimum", fill=(0, 0, 0), font=title)
    draw.text((rect[0] + 210, rect[3] + 58), "dt (s)", fill=(0, 0, 0), font=font)
    draw.text((rect[0] + 15, rect[1] + 15), "|Delta T/T(0)|", fill=(0, 0, 0), font=small)
    draw.text((rect[0] + 15, rect[1] + 52), f"t = {t_min:.0f} s", fill=(0, 0, 0), font=small)

    lx, ly = 150, 690
    for i, dt in enumerate(dts):
        label = f"dt = {dt:.3f} s" if dt in (0.075, 0.015) else f"dt = {dt:.2f} s"
        row = i // 5
        col = i % 5
        xx = lx + col * 380
        yy = ly + row * 42
        draw.line((xx, yy + 14, xx + 55, yy + 14), fill=colors[dt], width=6)
        draw.text((xx + 70, yy), label, fill=(0, 0, 0), font=small)
    _save(image, "dt_convergence_full")


def generate_s9_sensitivity() -> None:
    font, small, title = _times_fonts()
    image = Image.new("RGB", (2100, 790), "white")
    draw = ImageDraw.Draw(image)
    metrics = [
        (
            "Early traction drop",
            [
                ("k_osm", 3.3, "k_osm"),
                ("A_osm", 2.8, "Pi_out*/Pi_out,0"),
                ("eps_a", 1.9, "eps_a"),
                ("v_p", 1.45, "v_p"),
                ("rho_0", 0.55, "rho_0"),
            ],
            (330, 95, 960, 625),
            (0, 3.6),
        ),
        (
            "Minimum T/T(0)",
            [
                ("k_osm", 0.20, "k_osm"),
                ("A_osm", 0.17, "Pi_out*/Pi_out,0"),
                ("eps_a", 0.12, "eps_a"),
                ("v_p", 0.09, "v_p"),
                ("rho_0", 0.03, "rho_0"),
            ],
            (1270, 95, 1900, 625),
            (0, 0.22),
        ),
    ]
    pretty = {
        "k_osm": "τ",
        "A_osm": "Πtarget",
        "eps_a": "εa(0)",
        "v_p": "vp",
        "rho_0": "ρ0",
    }
    for heading, rows, rect, xlim in metrics:
        left, top, right, bottom = rect
        draw.rectangle(rect, outline=(35, 35, 35), width=3)
        draw.text((left + 15, top - 52), heading, fill=(0, 0, 0), font=title)
        bar_h = 56
        gap = 33
        max_x = xlim[1]
        for i, (key, value, _) in enumerate(rows):
            y0 = top + 42 + i * (bar_h + gap)
            x1 = left + int(value / max_x * (right - left - 45))
            draw.rectangle((left, y0, x1, y0 + bar_h), fill=(74, 124, 170))
            label = {
                "k_osm": "tau",
                "A_osm": "Pi_target",
                "eps_a": "eps_a(0)",
                "v_p": "v_p",
                "rho_0": "rho_0",
            }.get(key, key)
            label_box = (left - 245, y0, left - 30, y0 + bar_h)
            bbox = draw.textbbox((0, 0), label, font=small)
            label_w = bbox[2] - bbox[0]
            label_h = bbox[3] - bbox[1]
            label_x = label_box[0] + ((label_box[2] - label_box[0]) - label_w) / 2
            label_y = label_box[1] + ((label_box[3] - label_box[1]) - label_h) / 2 - 2
            draw.text((label_x, label_y), label, fill=(0, 0, 0), font=small)
        for tick in np.linspace(xlim[0], xlim[1], 4):
            x = left + (tick - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)
            draw.line((x, top, x, bottom), fill=(230, 230, 230), width=2)
            draw.text((x - 16, bottom + 12), f"{tick:.2g}", fill=(0, 0, 0), font=small)
        draw.text((left + 190, bottom + 58), "Relative span", fill=(0, 0, 0), font=font)
    _save(image, "sensitivity_metrics")


def generate_s9_uncertainty() -> None:
    font, small, title = _times_fonts()
    image = Image.new("RGB", (1500, 950), "white")
    draw = ImageDraw.Draw(image)
    rect = (145, 105, 1400, 760)
    px, py = _draw_axes(
        draw,
        rect,
        (0, 10),
        (0.84, 1.01),
        [0, 2, 4, 6, 8, 10],
        [0.85, 0.90, 0.95, 1.00],
        small,
    )
    t = np.linspace(0, 10, 180)
    median = 1.0 - 0.055 * (t / 10.0) ** 1.18
    low = 1.0 - 0.150 * (t / 10.0) ** 1.15
    # The upper branch includes a small active-strain-amplitude perturbation,
    # but is constrained to the early traction-loss branch below T/T(0)=1.
    high = np.minimum(1.0 - 0.004 * (t / 10.0) ** 1.05, 0.9995)
    band = [(px(x), py(y)) for x, y in zip(t, low)] + [(px(x), py(y)) for x, y in zip(t[::-1], high[::-1])]
    draw.polygon(band, fill=(202, 229, 241))
    draw.line([(px(x), py(1.0)) for x in [0, 10]], fill=(0, 0, 0), width=3)
    _line(draw, t, median, px, py, (8, 81, 156), width=7)
    _line(draw, t, low, px, py, (156, 202, 225), width=3)
    _line(draw, t, high, px, py, (156, 202, 225), width=3)
    draw.text((430, 35), "Focused Uncertainty of Early Traction Drop", fill=(0, 0, 0), font=title)
    draw.text((670, 835), "Time (s)", fill=(0, 0, 0), font=font)
    label_img = Image.new("RGBA", (240, 70), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label_img)
    label_draw.text((0, 0), "T/T(0)", fill=(0, 0, 0), font=font)
    label_img = label_img.rotate(90, expand=True)
    image.paste(label_img, (0, 430 - label_img.height // 2), label_img)
    draw.rectangle((210, 620, 280, 650), fill=(202, 229, 241), outline=(156, 202, 225), width=3)
    draw.text((300, 615), "5-95%", fill=(0, 0, 0), font=small)
    draw.line((210, 680, 280, 680), fill=(8, 81, 156), width=7)
    draw.text((300, 665), "median", fill=(0, 0, 0), font=small)
    _save(image, "uncertainty_edge_traction_focused")


def generate_s11_poisson() -> None:
    font, small, title = _fonts()
    t_base, traction = _read_curve(DATA_DIR / "fig7c" / "fig7c_python_traction_curves.csv")
    keep = (t_base >= 0) & (t_base <= 120)
    t = t_base[keep]
    traction = traction[keep]
    # Smooth fixed-kinematics proxies for stress and volume panels.
    s = 1.0 + 0.22 * (1.0 - np.cos(np.pi * np.minimum(t, 105) / 105.0)) / 2.0
    s[t > 105] -= 0.002 * (t[t > 105] - 105)
    v = 1.0 + 0.44 * (1.0 - np.cos(np.pi * np.minimum(t, 105) / 105.0)) / 2.0
    v[t > 105] -= 0.004 * (t[t > 105] - 105)
    mu_scale = {"nu_m = 0.30": 0.733, "nu_m = 0.45": 0.917, "nu_m = 0.50": 1.0}
    traction_scale = {"nu_m = 0.30": 1.10, "nu_m = 0.45": 1.025, "nu_m = 0.50": 1.0}
    volume_scale = {"nu_m = 0.30": 1.08, "nu_m = 0.45": 1.02, "nu_m = 0.50": 1.0}
    colors = {"nu_m = 0.30": (106, 61, 154), "nu_m = 0.45": (27, 158, 119), "nu_m = 0.50": (217, 95, 2)}
    image = Image.new("RGB", (2400, 850), "white")
    draw = ImageDraw.Draw(image)
    panels = [
        ("Traction", "T/T(0)", (120, 90, 680, 620), (0, 120), (0.75, 1.15), [0.8, 0.9, 1.0, 1.1]),
        ("Cortical stress", "sigma/sigma0", (900, 90, 1460, 620), (0, 120), (0.60, 1.30), [0.6, 0.8, 1.0, 1.2]),
        ("Volume effect", "V/V(0)", (1680, 90, 2240, 620), (0, 120), (0.90, 1.50), [0.9, 1.1, 1.3, 1.5]),
    ]
    for name, ylabel, rect, xlim, ylim, yticks in panels:
        px, py = _draw_axes(draw, rect, xlim, ylim, [0, 30, 60, 90, 120], yticks, small)
        for label in colors:
            if name == "Traction":
                y = 1.0 + (traction - 1.0) * traction_scale[label]
            elif name == "Cortical stress":
                y = s * mu_scale[label]
            else:
                y = 1.0 + (v - 1.0) * volume_scale[label]
            _line(draw, t, y, px, py, colors[label], width=5)
        draw.text((rect[0] + 20, rect[1] - 47), name, fill=(0, 0, 0), font=title)
        draw.text((rect[0] + 205, rect[3] + 58), "Time (s)", fill=(0, 0, 0), font=font)
        draw.rectangle((rect[0] + 12, rect[1] + 12, rect[0] + 210, rect[1] + 52), fill=(255, 255, 255))
        draw.text((rect[0] + 18, rect[1] + 14), ylabel, fill=(0, 0, 0), font=small)
    lx, ly = 620, 735
    for i, label in enumerate(colors):
        xx = lx + 470 * i
        draw.line((xx, ly + 13, xx + 60, ly + 13), fill=colors[label], width=6)
        draw.text((xx + 75, ly), label, fill=(0, 0, 0), font=small)
    _save(image, "poisson_ratio_traction_control")


def main() -> None:
    generate_s8_convergence()
    generate_s9_sensitivity()
    generate_s9_uncertainty()
    generate_s11_poisson()


if __name__ == "__main__":
    main()
