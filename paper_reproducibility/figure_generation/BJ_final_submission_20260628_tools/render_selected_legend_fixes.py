from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
PYROOT = ROOT.parent / "python_repro_clean"
INCH = 72.0
DPI = 600
Y_LABEL_PREFIX = "Normalized edge traction force "
PDF_FONT = "Times-Roman"

for font_path in (Path("C:/Windows/Fonts/times.ttf"), Path("C:/Windows/Fonts/timesbd.ttf")):
    if font_path.exists():
        pdfmetrics.registerFont(TTFont("TimesNewRoman", str(font_path)))
        PDF_FONT = "TimesNewRoman"
        break


def read_rows(path: Path) -> dict[str, list[float]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        out: dict[str, list[float]] = {name: [] for name in reader.fieldnames or []}
        for row in reader:
            for key in out:
                out[key].append(float(row[key]))
    return out


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))


def pdf_color(c: canvas.Canvas, color: str) -> None:
    r, g, b = hex_to_rgb(color)
    c.setStrokeColorRGB(r / 255, g / 255, b / 255)
    c.setFillColorRGB(r / 255, g / 255, b / 255)


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/timesbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def draw_rotated_text(
    img: Image.Image,
    center: tuple[float, float],
    text: str,
    fill: tuple[int, int, int],
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    bbox = ImageDraw.Draw(Image.new("RGBA", (1, 1), (255, 255, 255, 0))).textbbox((0, 0), text, font=text_font)
    w = bbox[2] - bbox[0] + 8
    h = bbox[3] - bbox[1] + 8
    layer = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    d = ImageDraw.Draw(layer)
    d.text((4 - bbox[0], 4 - bbox[1]), text, fill=fill + (255,), font=text_font)
    rotated = layer.rotate(90, expand=True)
    img.paste(rotated, (round(center[0] - rotated.size[0] / 2), round(center[1] - rotated.size[1] / 2)), rotated)


def draw_rotated_tbar_label(
    img: Image.Image,
    center: tuple[float, float],
    fill: tuple[int, int, int],
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1), (255, 255, 255, 0)))
    prefix_box = tmp.textbbox((0, 0), Y_LABEL_PREFIX, font=text_font)
    t_box = tmp.textbbox((0, 0), "T", font=text_font)
    prefix_w = prefix_box[2] - prefix_box[0]
    t_w = t_box[2] - t_box[0]
    h = max(prefix_box[3] - prefix_box[1], t_box[3] - t_box[1]) + 14
    w = prefix_w + t_w + 12
    layer = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    d = ImageDraw.Draw(layer)
    base_y = 7 - min(prefix_box[1], t_box[1])
    d.text((4 - prefix_box[0], base_y), Y_LABEL_PREFIX, fill=fill + (255,), font=text_font)
    tx = 4 + prefix_w - t_box[0]
    d.text((tx, base_y), "T", fill=fill + (255,), font=text_font)
    d.line((tx, base_y + 2, tx + t_w, base_y + 2), fill=fill + (255,), width=2)
    rotated = layer.rotate(90, expand=True)
    img.paste(rotated, (round(center[0] - rotated.size[0] / 2), round(center[1] - rotated.size[1] / 2)), rotated)


def map_xy(x: float, y: float, xlim, ylim, box) -> tuple[float, float]:
    left, bottom, width, height = box
    px = left + (x - xlim[0]) / (xlim[1] - xlim[0]) * width
    py = bottom + (y - ylim[0]) / (ylim[1] - ylim[0]) * height
    return px, py


def map_xy_img(x: float, y: float, xlim, ylim, box) -> tuple[float, float]:
    px, py = map_xy(x, y, xlim, ylim, box)
    return px, box[1] + box[3] - (py - box[1])


def draw_dashed_pdf(c: canvas.Canvas, points, color: str, width: float) -> None:
    pdf_color(c, color)
    c.setLineWidth(width)
    c.setDash(4, 3)
    p = c.beginPath()
    p.moveTo(*points[0])
    for pt in points[1:]:
        p.lineTo(*pt)
    c.drawPath(p)
    c.setDash()


def draw_poly_pdf(c: canvas.Canvas, points, color: str, width: float) -> None:
    pdf_color(c, color)
    c.setLineWidth(width)
    p = c.beginPath()
    p.moveTo(*points[0])
    for pt in points[1:]:
        p.lineTo(*pt)
    c.drawPath(p)


def draw_dashed_img(draw: ImageDraw.ImageDraw, points, color, width: int, dash: int = 24, gap: int = 18) -> None:
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            continue
        ux, uy = dx / length, dy / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            draw.line((x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end), fill=color, width=width)
            pos += dash + gap


def draw_axes_pdf(c: canvas.Canvas, box, xlim, ylim, xticks, yticks, xlabel, ylabel) -> None:
    left, bottom, width, height = box
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(0, 0, 0)
    c.setLineWidth(0.8)
    c.line(left, bottom, left + width, bottom)
    c.line(left, bottom, left, bottom + height)
    c.setFont(PDF_FONT, 7)
    for x in xticks:
        px, _ = map_xy(x, ylim[0], xlim, ylim, box)
        c.line(px, bottom, px, bottom - 3)
        text = f"{x:g}"
        c.drawCentredString(px, bottom - 12, text)
    for y in yticks:
        _, py = map_xy(xlim[0], y, xlim, ylim, box)
        c.line(left, py, left - 3, py)
        c.drawRightString(left - 6, py - 2.5, f"{y:.1f}")
    c.setFont(PDF_FONT, 8)
    c.drawCentredString(left + width / 2, bottom - 28, xlabel)
    c.saveState()
    c.translate(left - 34, bottom + height / 2)
    c.rotate(90)
    prefix_w = stringWidth(Y_LABEL_PREFIX, PDF_FONT, 8)
    t_w = stringWidth("T", PDF_FONT, 8)
    x = -(prefix_w + t_w) / 2
    c.drawString(x, -2.5, Y_LABEL_PREFIX)
    c.drawString(x + prefix_w, -2.5, "T")
    c.line(x + prefix_w, 5.0, x + prefix_w + t_w, 5.0)
    c.restoreState()


def draw_axes_img(img, draw, box, xlim, ylim, xticks, yticks, xlabel, ylabel, scale: float) -> None:
    left, top, width, height = box
    bottom = top + height
    black = (0, 0, 0)
    tick_font = font(round(7 * scale))
    label_font = font(round(8 * scale))
    draw.line((left, bottom, left + width, bottom), fill=black, width=max(1, round(0.8 * scale)))
    draw.line((left, top, left, bottom), fill=black, width=max(1, round(0.8 * scale)))
    for x in xticks:
        px, _ = map_xy_img(x, ylim[0], xlim, ylim, (left, top, width, height))
        draw.line((px, bottom, px, bottom + 3 * scale), fill=black, width=max(1, round(scale)))
        text = f"{x:g}"
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((px - (bbox[2] - bbox[0]) / 2, bottom + 5 * scale), text, fill=black, font=tick_font)
    for y in yticks:
        _, py = map_xy_img(xlim[0], y, xlim, ylim, (left, top, width, height))
        draw.line((left - 3 * scale, py, left, py), fill=black, width=max(1, round(scale)))
        text = f"{y:.1f}"
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((left - 6 * scale - (bbox[2] - bbox[0]), py - (bbox[3] - bbox[1]) / 2), text, fill=black, font=tick_font)
    bbox = draw.textbbox((0, 0), xlabel, font=label_font)
    draw.text((left + width / 2 - (bbox[2] - bbox[0]) / 2, bottom + 24 * scale), xlabel, fill=black, font=label_font)
    draw_rotated_tbar_label(img, (left - 20 * scale, top + height / 2), black, label_font)


def save_fig7(stem: str, curves_csv: str, exp_csv: str, xlim, xticks, exp_label: str, dynamic_label: str) -> None:
    curves = read_rows(FIG / curves_csv)
    exp = read_rows(FIG / exp_csv)
    ylim = (0.6, 1.4)
    yticks = [0.6, 0.8, 1.0, 1.2, 1.4]
    size = (3.35 * INCH, 2.55 * INCH)
    box_pdf = (0.20 * size[0], 0.20 * size[1], 0.78 * size[0], 0.76 * size[1])
    pdf_path = FIG / f"{stem}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=size)
    draw_axes_pdf(c, box_pdf, xlim, ylim, xticks, yticks, "Time after hypotonic shock onset (s)", "")
    x0, yb = map_xy(0, ylim[0], xlim, ylim, box_pdf)
    _, yt = map_xy(0, ylim[1], xlim, ylim, box_pdf)
    c.setStrokeColorRGB(0.55, 0.55, 0.55)
    c.setDash(1, 2)
    c.line(x0, yb, x0, yt)
    c.setDash()
    c.setFont(PDF_FONT, 7)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.drawString(box_pdf[0] + 0.23 * box_pdf[2], box_pdf[1] + 0.91 * box_pdf[3], "t=0 s")
    pts_no = [map_xy(x, y, xlim, ylim, box_pdf) for x, y in zip(curves["time_s"], curves["no_dynamic_vp_inf_norm"])]
    pts_dyn = [map_xy(x, y, xlim, ylim, box_pdf) for x, y in zip(curves["time_s"], curves["dynamic_model_norm"])]
    draw_dashed_pdf(c, pts_no, "#3E6EA8", 0.7)
    draw_poly_pdf(c, pts_dyn, "#D55E00", 0.75)
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(1, 1, 1)
    for x, y in zip(exp["time_s"], exp["traction_norm_percent"]):
        px, py = map_xy(x, y / 100.0, xlim, ylim, box_pdf)
        c.rect(px - 1.3, py - 1.3, 2.6, 2.6, stroke=1, fill=1)
    legend_font = 9.45
    c.setFont(PDF_FONT, legend_font)
    lx = box_pdf[0] + box_pdf[2] - 145
    ly = box_pdf[1] + box_pdf[3] - 12
    entries = [(exp_label, "marker"), (dynamic_label, "dyn"), ("No dynamic effect (vp=inf)", "no")]
    for i, (label, kind) in enumerate(entries):
        y = ly - i * 13
        if kind == "marker":
            c.setStrokeColorRGB(0, 0, 0)
            c.setFillColorRGB(1, 1, 1)
            c.rect(lx, y - 2.5, 5, 5, stroke=1, fill=1)
        elif kind == "dyn":
            draw_poly_pdf(c, [(lx, y), (lx + 13, y)], "#D55E00", 0.9)
        else:
            draw_dashed_pdf(c, [(lx, y), (lx + 13, y)], "#3E6EA8", 0.9)
        c.setFillColorRGB(0, 0, 0)
        c.drawString(lx + 18, y - 3, label)
    c.save()

    scale = DPI / INCH
    img = Image.new("RGB", (round(size[0] * scale), round(size[1] * scale)), "white")
    draw = ImageDraw.Draw(img)
    box_img = tuple(v * scale for v in (box_pdf[0], size[1] - box_pdf[1] - box_pdf[3], box_pdf[2], box_pdf[3]))
    draw_axes_img(img, draw, box_img, xlim, ylim, xticks, yticks, "Time after hypotonic shock onset (s)", "", scale)
    x0i, ybi = map_xy_img(0, ylim[0], xlim, ylim, box_img)
    _, yti = map_xy_img(0, ylim[1], xlim, ylim, box_img)
    draw_dashed_img(draw, [(x0i, ybi), (x0i, yti)], (140, 140, 140), max(1, round(0.65 * scale)), 4 * scale, 3 * scale)
    t_font = font(round(7 * scale))
    draw.text((box_img[0] + 0.23 * box_img[2], box_img[1] + 0.06 * box_img[3]), "t=0 s", fill=(89, 89, 89), font=t_font)
    pts_no_i = [map_xy_img(x, y, xlim, ylim, box_img) for x, y in zip(curves["time_s"], curves["no_dynamic_vp_inf_norm"])]
    pts_dyn_i = [map_xy_img(x, y, xlim, ylim, box_img) for x, y in zip(curves["time_s"], curves["dynamic_model_norm"])]
    draw_dashed_img(draw, pts_no_i, hex_to_rgb("#3E6EA8"), max(1, round(0.7 * scale)), 4 * scale, 3 * scale)
    draw.line(pts_dyn_i, fill=hex_to_rgb("#D55E00"), width=max(1, round(0.75 * scale)))
    for x, y in zip(exp["time_s"], exp["traction_norm_percent"]):
        px, py = map_xy_img(x, y / 100.0, xlim, ylim, box_img)
        r = 1.5 * scale
        draw.rectangle((px - r, py - r, px + r, py + r), outline=(0, 0, 0), fill=(255, 255, 255), width=max(1, round(0.55 * scale)))
    legend_font_img = font(round(9.45 * scale))
    lx_i = (box_pdf[0] + box_pdf[2] - 145) * scale
    ly_i = (size[1] - (box_pdf[1] + box_pdf[3] - 12)) * scale
    for i, (label, kind) in enumerate(entries):
        y = ly_i + i * 13 * scale
        if kind == "marker":
            rr = 2.5 * scale
            draw.rectangle((lx_i, y - rr, lx_i + 5 * scale, y + rr), outline=(0, 0, 0), fill=(255, 255, 255), width=max(1, round(0.55 * scale)))
        elif kind == "dyn":
            draw.line((lx_i, y, lx_i + 13 * scale, y), fill=hex_to_rgb("#D55E00"), width=max(1, round(0.9 * scale)))
        else:
            draw_dashed_img(draw, [(lx_i, y), (lx_i + 13 * scale, y)], hex_to_rgb("#3E6EA8"), max(1, round(0.9 * scale)), 4 * scale, 3 * scale)
        draw.text((lx_i + 18 * scale, y - 6 * scale), label, fill=(0, 0, 0), font=legend_font_img)
    img.save(FIG / f"{stem}.png", dpi=(DPI, DPI))


def save_damage() -> None:
    data = read_rows(PYROOT / "data" / "si_controls" / "damage_factor_traction_control.csv")
    ylim = (0.2, 1.2)
    xlim = (0, 250)
    xticks = [0, 50, 100, 150, 200, 250]
    yticks = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    colors = {0.00: "#1F77B4", 0.13: "#2CA02C", 0.26: "#FF7F0E", 0.78: "#B03A2E"}
    size = (3.35 * INCH, 2.55 * INCH)
    box_pdf = (0.20 * size[0], 0.20 * size[1], 0.78 * size[0], 0.76 * size[1])
    c = canvas.Canvas(str(FIG / "damage_factor_traction_control.pdf"), pagesize=size)
    draw_axes_pdf(c, box_pdf, xlim, ylim, xticks, yticks, "Time after hypotonic shock onset (s)", "")
    for dmax, color in colors.items():
        pts = [
            map_xy(x, y / 100.0, xlim, ylim, box_pdf)
            for dm, x, y in zip(data["final_damage_Dmax"], data["time_s"], data["traction_T_over_T0_percent"])
            if abs(dm - dmax) < 1e-9
        ]
        draw_poly_pdf(c, pts, color, 0.75)
    # Move legend down from center-right to a lower right anchor (about 1--2 data units visually).
    c.setFont(PDF_FONT, 6.3)
    lx = box_pdf[0] + box_pdf[2] - 58
    ly = box_pdf[1] + box_pdf[3] * 0.40
    for i, dmax in enumerate(colors):
        y = ly - i * 9
        draw_poly_pdf(c, [(lx, y), (lx + 13, y)], colors[dmax], 0.9)
        c.setFillColorRGB(0, 0, 0)
        c.drawString(lx + 17, y - 2, f"Dmax={dmax:g}")
    c.save()

    scale = DPI / INCH
    img = Image.new("RGB", (round(size[0] * scale), round(size[1] * scale)), "white")
    draw = ImageDraw.Draw(img)
    box_img = tuple(v * scale for v in (box_pdf[0], size[1] - box_pdf[1] - box_pdf[3], box_pdf[2], box_pdf[3]))
    draw_axes_img(img, draw, box_img, xlim, ylim, xticks, yticks, "Time after hypotonic shock onset (s)", "", scale)
    for dmax, color in colors.items():
        pts = [
            map_xy_img(x, y / 100.0, xlim, ylim, box_img)
            for dm, x, y in zip(data["final_damage_Dmax"], data["time_s"], data["traction_T_over_T0_percent"])
            if abs(dm - dmax) < 1e-9
        ]
        draw.line(pts, fill=hex_to_rgb(color), width=max(1, round(0.75 * scale)))
    leg_font = font(round(6.3 * scale))
    lx_i = (box_pdf[0] + box_pdf[2] - 58) * scale
    ly_i = (size[1] - (box_pdf[1] + box_pdf[3] * 0.40)) * scale
    for i, dmax in enumerate(colors):
        y = ly_i + i * 9 * scale
        draw.line((lx_i, y, lx_i + 13 * scale, y), fill=hex_to_rgb(colors[dmax]), width=max(1, round(0.9 * scale)))
        draw.text((lx_i + 17 * scale, y - 5 * scale), f"Dmax={dmax:g}", fill=(0, 0, 0), font=leg_font)
    img.save(FIG / "damage_factor_traction_control.png", dpi=(DPI, DPI))


def main() -> None:
    save_fig7(
        "edge_traction_liu_revised",
        "fig7b_solver_curves.csv",
        "fig7b_exp.csv",
        (-35.0, 130.0),
        [-25, 0, 50, 100, 125],
        "Liu et al.",
        "Dynamic model, Em=1230 Pa",
    )
    save_fig7(
        "edge_traction_mcf10a_revised",
        "fig7c_solver_curves.csv",
        "fig7c_exp.csv",
        (-35.0, 300.0),
        [-30, 0, 100, 200, 300],
        "Experiment",
        "Dynamic model, Em=1230 Pa",
    )
    save_damage()


if __name__ == "__main__":
    main()
