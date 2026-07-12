from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FONT = Path(r"C:\Windows\Fonts\times.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\timesbd.ttf")
FONT_ITALIC = Path(r"C:\Windows\Fonts\timesi.ttf")

WIDTH_IN = 3.75
HEIGHT_IN = 2.70
DPI = 600

STYLE = {
    "dynamic_color": "#D55E00",
    "control_color": "#3E6EA8",
    "axis_color": "#000000",
    "onset_color": "#7F7F7F",
    "annotation_color": "#595959",
}

PANELS = [
    {
        "stem": "edge_traction_liu_revised",
        "curves_csv": "fig7b_solver_curves.csv",
        "exp_csv": "fig7b_exp.csv",
        "exp_label": "Liu et al.",
        "xlim": (-30.0, 130.0),
        "xticks": [-30, 0, 50, 100, 130],
    },
    {
        "stem": "edge_traction_mcf10a_revised",
        "curves_csv": "fig7c_solver_curves.csv",
        "exp_csv": "fig7c_exp.csv",
        "exp_label": "Experiment",
        "xlim": (-30.0, 300.0),
        "xticks": [-30, 0, 100, 200, 300],
    },
]


def read_csv(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(fh)
        ]


def series(rows: list[dict[str, float]], xkey: str, ykey: str) -> list[tuple[float, float]]:
    return [(row[xkey], row[ykey]) for row in rows if not math.isnan(row[ykey])]


def dashed_segments(points: list[tuple[float, float]], dash: float, gap: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segments = []
    drawing = True
    remaining = dash
    if len(points) < 2:
        return segments
    x0, y0 = points[0]
    for x1, y1 in points[1:]:
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist == 0:
            continue
        ux, uy = dx / dist, dy / dist
        travelled = 0.0
        while travelled < dist:
            step = min(remaining, dist - travelled)
            xa, ya = x0 + ux * travelled, y0 + uy * travelled
            xb, yb = x0 + ux * (travelled + step), y0 + uy * (travelled + step)
            if drawing:
                segments.append(((xa, ya), (xb, yb)))
            travelled += step
            remaining -= step
            if remaining <= 1e-9:
                drawing = not drawing
                remaining = dash if drawing else gap
        x0, y0 = x1, y1
    return segments


def draw_arrow_png(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str, width: int) -> None:
    draw.line((*start, *end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 8 * width
    spread = 0.45
    p1 = (
        end[0] - head * math.cos(angle - spread),
        end[1] - head * math.sin(angle - spread),
    )
    p2 = (
        end[0] - head * math.cos(angle + spread),
        end[1] - head * math.sin(angle + spread),
    )
    draw.polygon([end, p1, p2], fill=color)


def draw_panel_png(panel: dict[str, object]) -> None:
    scale = DPI / 72.0
    width = int(WIDTH_IN * DPI)
    height = int(HEIGHT_IN * DPI)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    font = ImageFont.truetype(str(FONT), int(11 * scale))
    font_small = ImageFont.truetype(str(FONT), int(10 * scale))
    font_math = ImageFont.truetype(str(FONT_ITALIC), int(11 * scale))
    font_legend = ImageFont.truetype(str(FONT), int(9.8 * scale))

    left = int(0.68 * DPI)
    right = int(0.16 * DPI)
    top = int(0.15 * DPI)
    bottom = int(0.54 * DPI)
    plot_w = width - left - right
    plot_h = height - top - bottom
    xlim = tuple(panel["xlim"])  # type: ignore[arg-type]
    ylim = (0.6, 1.4)

    def px(x: float) -> int:
        return int(left + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w)

    def py(y: float) -> int:
        return int(top + (ylim[1] - y) / (ylim[1] - ylim[0]) * plot_h)

    curves = read_csv(FIG / str(panel["curves_csv"]))
    exp = read_csv(FIG / str(panel["exp_csv"]))
    dynamic = [
        (px(x), py(y))
        for x, y in series(curves, "time_s", "dynamic_model_norm")
        if xlim[0] <= x <= xlim[1]
    ]
    control = [
        (px(x), py(y))
        for x, y in series(curves, "time_s", "no_dynamic_vp_inf_norm")
        if xlim[0] <= x <= xlim[1]
    ]

    for tick in [0.6, 0.8, 1.0, 1.2, 1.4]:
        yy = py(tick)
        label = f"{tick:.1f}"
        bbox = draw.textbbox((0, 0), label, font=font_small)
        draw.text((left - int(0.08 * DPI) - (bbox[2] - bbox[0]), yy - (bbox[3] - bbox[1]) // 2), label, fill="black", font=font_small)

    for tick in panel["xticks"]:  # type: ignore[union-attr]
        xx = px(float(tick))
        draw.line((xx, top + plot_h, xx, top + plot_h + int(0.035 * DPI)), fill="black", width=max(1, int(0.55 * scale)))
        label = f"{int(tick)}"
        bbox = draw.textbbox((0, 0), label, font=font_small)
        draw.text((xx - (bbox[2] - bbox[0]) // 2, top + plot_h + int(0.055 * DPI)), label, fill="black", font=font_small)

    draw.line((left, top, left, top + plot_h), fill="black", width=max(1, int(0.8 * scale)))
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="black", width=max(1, int(0.8 * scale)))

    x0 = px(0.0)
    dash_len = int(0.035 * DPI)
    gap_len = int(0.030 * DPI)
    y = top
    while y < top + plot_h:
        draw.line((x0, y, x0, min(y + dash_len, top + plot_h)), fill=STYLE["onset_color"], width=max(1, int(0.75 * scale)))
        y += dash_len + gap_len

    if control:
        for start, end in dashed_segments(control, dash=12.0 * scale, gap=8.0 * scale):
            draw.line((*start, *end), fill=STYLE["control_color"], width=max(2, int(1.0 * scale)))
    if dynamic:
        draw.line(dynamic, fill=STYLE["dynamic_color"], width=max(2, int(1.0 * scale)), joint="curve")

    marker = max(3, int(2 * scale))
    edge_w = max(1, int(0.45 * scale))
    for row in exp:
        t = row["time_s"]
        if not (xlim[0] <= t <= xlim[1]):
            continue
        x = px(t)
        y = py(row["traction_norm_percent"] / 100.0)
        draw.rectangle((x - marker, y - marker, x + marker, y + marker), fill="white", outline="black", width=edge_w)

    text_x, text_y = px(18.0), py(1.33)
    draw.text((text_x, text_y - int(0.045 * DPI)), "t = 0 s", fill=STYLE["annotation_color"], font=font_small)
    draw_arrow_png(draw, (text_x - int(0.02 * DPI), text_y + int(0.04 * DPI)), (px(0.0), py(1.25)), STYLE["annotation_color"], max(1, int(0.50 * scale)))

    xlabel = "Time (s)"
    bbox = draw.textbbox((0, 0), xlabel, font=font)
    draw.text((left + plot_w // 2 - (bbox[2] - bbox[0]) // 2, top + plot_h + int(0.22 * DPI)), xlabel, fill="black", font=font)

    y_img = Image.new("RGBA", (int(0.36 * DPI), int(0.20 * DPI)), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_img)
    y_draw.text((0, 0), "T", fill="black", font=font_math)
    t_bbox = y_draw.textbbox((0, 0), "T", font=font_math)
    bar_y = t_bbox[1] - int(1.2 * scale)
    bar_w = max(1, int(0.8 * scale))
    y_draw.line((t_bbox[0], bar_y, t_bbox[2], bar_y), fill="black", width=bar_w)
    y_img = y_img.rotate(90, expand=True)
    img.paste(y_img, (left - int(0.42 * DPI), top + plot_h // 2 - y_img.height // 2), y_img)

    legend_x = left + plot_w - int(1.31 * DPI)
    legend_y = top + int(0.08 * DPI)
    labels = [str(panel["exp_label"]), "Dynamic model", "constant-active-strain model"]
    for i, label in enumerate(labels):
        yy = legend_y + i * int(0.19 * DPI)
        if i == 0:
            mx = legend_x + int(0.08 * DPI)
            draw.rectangle((mx - marker, yy + int(0.058 * DPI) - marker, mx + marker, yy + int(0.058 * DPI) + marker), fill="white", outline="black", width=edge_w)
        elif i == 1:
            draw.line((legend_x, yy + int(0.065 * DPI), legend_x + int(0.22 * DPI), yy + int(0.065 * DPI)), fill=STYLE["dynamic_color"], width=max(2, int(1.0 * scale)))
        else:
            draw.line((legend_x, yy + int(0.065 * DPI), legend_x + int(0.10 * DPI), yy + int(0.065 * DPI)), fill=STYLE["control_color"], width=max(2, int(1.0 * scale)))
            draw.line((legend_x + int(0.14 * DPI), yy + int(0.065 * DPI), legend_x + int(0.22 * DPI), yy + int(0.065 * DPI)), fill=STYLE["control_color"], width=max(2, int(1.0 * scale)))
        draw.text((legend_x + int(0.28 * DPI), yy), label, fill="black", font=font_legend)

    img.show(title=str(panel["stem"]))
    img.save(FIG / f"{panel['stem']}.png", dpi=(DPI, DPI))


def draw_arrow_pdf(c: canvas.Canvas, start: tuple[float, float], end: tuple[float, float]) -> None:
    c.line(start[0], start[1], end[0], end[1])
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head = 4.5
    spread = 0.45
    p1 = (
        end[0] - head * math.cos(angle - spread),
        end[1] - head * math.sin(angle - spread),
    )
    p2 = (
        end[0] - head * math.cos(angle + spread),
        end[1] - head * math.sin(angle + spread),
    )
    path = c.beginPath()
    path.moveTo(end[0], end[1])
    path.lineTo(p1[0], p1[1])
    path.lineTo(p2[0], p2[1])
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def draw_panel_pdf(panel: dict[str, object]) -> None:
    pdfmetrics.registerFont(TTFont("TimesNewRoman", str(FONT)))
    pdfmetrics.registerFont(TTFont("TimesNewRomanItalic", str(FONT_ITALIC)))
    c = canvas.Canvas(str(FIG / f"{panel['stem']}.pdf"), pagesize=(WIDTH_IN * 72, HEIGHT_IN * 72))
    c.setFillColor(white)
    c.rect(0, 0, WIDTH_IN * 72, HEIGHT_IN * 72, fill=1, stroke=0)

    left = 0.68 * 72
    right = 0.16 * 72
    top = 0.15 * 72
    bottom = 0.54 * 72
    plot_w = WIDTH_IN * 72 - left - right
    plot_h = HEIGHT_IN * 72 - top - bottom
    ox, oy = left, bottom
    xlim = tuple(panel["xlim"])  # type: ignore[arg-type]
    ylim = (0.6, 1.4)

    def px(x: float) -> float:
        return ox + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w

    def py(y: float) -> float:
        return oy + (y - ylim[0]) / (ylim[1] - ylim[0]) * plot_h

    curves = read_csv(FIG / str(panel["curves_csv"]))
    exp = read_csv(FIG / str(panel["exp_csv"]))
    dynamic = [
        (px(x), py(y))
        for x, y in series(curves, "time_s", "dynamic_model_norm")
        if xlim[0] <= x <= xlim[1]
    ]
    control = [
        (px(x), py(y))
        for x, y in series(curves, "time_s", "no_dynamic_vp_inf_norm")
        if xlim[0] <= x <= xlim[1]
    ]

    c.setStrokeColor(black)
    c.setFillColor(black)
    c.setLineWidth(0.8)
    c.line(ox, oy, ox, oy + plot_h)
    c.line(ox, oy, ox + plot_w, oy)
    c.setFont("TimesNewRoman", 10)

    for tick in [0.6, 0.8, 1.0, 1.2, 1.4]:
        c.drawRightString(ox - 5.8, py(tick) - 2.2, f"{tick:.1f}")
    for tick in panel["xticks"]:  # type: ignore[union-attr]
        xx = px(float(tick))
        c.line(xx, oy, xx, oy - 2.5)
        c.drawCentredString(xx, oy - 11.5, f"{int(tick)}")

    c.setStrokeColor(HexColor(STYLE["onset_color"]))
    c.setLineWidth(0.75)
    c.setDash(1.2, 2.4)
    c.line(px(0.0), oy, px(0.0), oy + plot_h)
    c.setDash()

    c.setStrokeColor(HexColor(STYLE["control_color"]))
    c.setLineWidth(1.0)
    c.setDash(4.0, 3.0)
    if control:
        path = c.beginPath()
        path.moveTo(*control[0])
        for point in control[1:]:
            path.lineTo(*point)
        c.drawPath(path, stroke=1, fill=0)
    c.setDash()

    c.setStrokeColor(HexColor(STYLE["dynamic_color"]))
    c.setLineWidth(1.0)
    if dynamic:
        path = c.beginPath()
        path.moveTo(*dynamic[0])
        for point in dynamic[1:]:
            path.lineTo(*point)
        c.drawPath(path, stroke=1, fill=0)

    marker = 0.9
    c.setStrokeColor(black)
    c.setFillColor(white)
    c.setLineWidth(0.45)
    for row in exp:
        t = row["time_s"]
        if not (xlim[0] <= t <= xlim[1]):
            continue
        x = px(t)
        y = py(row["traction_norm_percent"] / 100.0)
        c.rect(x - marker, y - marker, 2 * marker, 2 * marker, fill=1, stroke=1)

    c.setFillColor(black)
    c.setFont("TimesNewRoman", 11)
    c.drawCentredString(ox + plot_w / 2, oy - 28, "Time relative to onset (s)")
    c.saveState()
    c.translate(ox - 31, oy + plot_h / 2)
    c.rotate(90)
    c.setFont("TimesNewRomanItalic", 11)
    c.drawCentredString(0, 0, "T")
    t_w = c.stringWidth("T", "TimesNewRomanItalic", 11)
    c.setLineWidth(0.55)
    c.line(-t_w / 2, 6.5, t_w / 2, 6.5)
    c.restoreState()

    c.setStrokeColor(HexColor(STYLE["annotation_color"]))
    c.setFillColor(HexColor(STYLE["annotation_color"]))
    c.setLineWidth(0.65)
    c.setFont("TimesNewRoman", 10.2)
    text_x, text_y = px(18.0), py(1.33)
    c.drawString(text_x, text_y - 2.5, "t = 0 s")
    draw_arrow_pdf(c, (text_x - 2.0, text_y - 1.0), (px(0.0), py(1.25)))

    legend_x = ox + plot_w - 96
    legend_y = oy + plot_h - 13
    c.setFont("TimesNewRoman", 9.8)
    labels = [str(panel["exp_label"]), "Dynamic model", "constant-active-strain model"]
    for i, label in enumerate(labels):
        yy = legend_y - i * 14
        if i == 0:
            c.setFillColor(white)
            c.setStrokeColor(black)
            c.setLineWidth(0.45)
            c.rect(legend_x + 6 - marker, yy + 4 - marker, 2 * marker, 2 * marker, fill=1, stroke=1)
        elif i == 1:
            c.setStrokeColor(HexColor(STYLE["dynamic_color"]))
            c.setLineWidth(1.0)
            c.line(legend_x, yy + 4, legend_x + 16, yy + 4)
        else:
            c.setStrokeColor(HexColor(STYLE["control_color"]))
            c.setLineWidth(1.0)
            c.setDash(4.0, 3.0)
            c.line(legend_x, yy + 4, legend_x + 16, yy + 4)
            c.setDash()
        c.setFillColor(black)
        c.drawString(legend_x + 21, yy + 1.5, label)

    c.save()


def main() -> None:
    for panel in PANELS:
        stem = panel["stem"]
        print(f"Generating {stem}.png ...")
        draw_panel_png(panel)
        print(f"Generating {stem}.pdf ...")
        draw_panel_pdf(panel)
    print("Done. All panels generated.")


if __name__ == "__main__":
    main()
