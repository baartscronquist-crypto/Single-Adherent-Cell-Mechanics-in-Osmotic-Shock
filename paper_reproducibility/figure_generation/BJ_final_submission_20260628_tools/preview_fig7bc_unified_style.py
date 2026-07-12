from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
INCH = 72.0
DPI = 600
PDF_FONT = "Times-Roman"

for font_path in (Path("C:/Windows/Fonts/times.ttf"), Path("C:/Windows/Fonts/timesbd.ttf")):
    if font_path.exists():
        pdfmetrics.registerFont(TTFont("TimesNewRoman", str(font_path)))
        PDF_FONT = "TimesNewRoman"
        break


@dataclass(frozen=True)
class PanelStyle:
    size: tuple[float, float] = (3.35 * INCH, 2.55 * INCH)
    margins: tuple[float, float, float, float] = (0.20, 0.20, 0.78, 0.76)
    font_family: str = PDF_FONT
    tick_font_size: float = 11.0
    label_font_size: float = 12.0
    legend_font_size: float = 13.45
    legend_small_font_size: float = 12.45
    axis_linewidth: float = 0.8
    tick_linewidth: float = 0.8
    tick_length: float = 3.0
    dynamic_linewidth: float = 2.25
    constant_linewidth: float = 2.25
    dash_pattern: tuple[float, float] = (4.0, 3.0)
    dynamic_color: str = "#D55E00"
    constant_color: str = "#3E6EA8"
    marker_size: float = 4.6
    marker_edge_width: float = 1.55
    marker_face: str = "#FFFFFF"
    marker_edge: str = "#000000"
    t0_color: str = "#8C8C8C"
    t0_linewidth: float = 1.95
    t0_dash_pattern: tuple[float, float] = (1.0, 3.0)
    t0_label_font_size: float = 11.0
    legend_handlelength: float = 13.0
    legend_handletextpad: float = 18.0
    legend_labelspacing: float = 15.0
    legend_text_xscale: float = 0.82


def read_rows(path: Path) -> dict[str, list[float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        out: dict[str, list[float]] = {name: [] for name in reader.fieldnames or []}
        for row in reader:
            for key in out:
                out[key].append(float(row[key]))
    return out


def rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def set_pdf_color(c: canvas.Canvas, color: str) -> None:
    r, g, b = rgb(color)
    c.setStrokeColorRGB(r / 255, g / 255, b / 255)
    c.setFillColorRGB(r / 255, g / 255, b / 255)


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/timesbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def panel_box(style: PanelStyle) -> tuple[float, float, float, float]:
    width, height = style.size
    left, bottom, box_w, box_h = style.margins
    return left * width, bottom * height, box_w * width, box_h * height


def map_pdf(
    x: float,
    y: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    box: tuple[float, float, float, float],
) -> tuple[float, float]:
    left, bottom, width, height = box
    return (
        left + (x - xlim[0]) / (xlim[1] - xlim[0]) * width,
        bottom + (y - ylim[0]) / (ylim[1] - ylim[0]) * height,
    )


def map_img(
    x: float,
    y: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    box: tuple[float, float, float, float],
) -> tuple[float, float]:
    left, top, width, height = box
    return (
        left + (x - xlim[0]) / (xlim[1] - xlim[0]) * width,
        top + height - (y - ylim[0]) / (ylim[1] - ylim[0]) * height,
    )


def curve_points(
    curves: dict[str, list[float]],
    column: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    box: tuple[float, float, float, float],
    mapper,
) -> list[tuple[float, float]]:
    return [
        mapper(x, y, xlim, ylim, box)
        for x, y in zip(curves["time_s"], curves[column])
        if xlim[0] <= x <= xlim[1]
    ]


def draw_pdf_line(
    c: canvas.Canvas,
    points: list[tuple[float, float]],
    color: str,
    linewidth: float,
    dash: tuple[float, float] | None = None,
) -> None:
    if not points:
        return
    set_pdf_color(c, color)
    c.setLineWidth(linewidth)
    c.setLineCap(1)
    if dash is not None:
        c.setDash(*dash)
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    c.drawPath(path)
    c.setDash()


def draw_img_dashed(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: tuple[int, int, int],
    linewidth: int,
    dash: float,
    gap: float,
) -> None:
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            continue
        ux, uy = dx / length, dy / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            draw.line(
                (x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end),
                fill=color,
                width=linewidth,
            )
            pos += dash + gap


def draw_tbar_pdf(c: canvas.Canvas, x: float, y: float, style: PanelStyle) -> None:
    c.saveState()
    c.translate(x, y)
    c.rotate(90)
    c.setFont(style.font_family, style.label_font_size)
    c.setFillColorRGB(0, 0, 0)
    t_width = stringWidth("T", style.font_family, style.label_font_size)
    c.drawString(-t_width / 2, -3.5, "T")
    c.setLineWidth(0.5)
    c.line(-t_width / 2, 6.5, t_width / 2, 6.5)
    c.restoreState()


def draw_tbar_img(
    img: Image.Image,
    center: tuple[float, float],
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1), (255, 255, 255, 0)))
    bbox = tmp.textbbox((0, 0), "T", font=text_font)
    layer = Image.new("RGBA", (bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 18), (255, 255, 255, 0))
    d = ImageDraw.Draw(layer)
    x = 8 - bbox[0]
    y = 8 - bbox[1]
    d.text((x, y), "T", fill=(0, 0, 0, 255), font=text_font)
    d.line((x, y + 2, x + bbox[2] - bbox[0], y + 2), fill=(0, 0, 0, 255), width=2)
    rotated = layer.rotate(90, expand=True)
    img.paste(rotated, (round(center[0] - rotated.size[0] / 2), round(center[1] - rotated.size[1] / 2)), rotated)


def draw_compressed_img_text(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    scale_x: float,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=text_font)
    layer = Image.new("RGBA", (bbox[2] - bbox[0] + 8, bbox[3] - bbox[1] + 8), (255, 255, 255, 0))
    d = ImageDraw.Draw(layer)
    d.text((4 - bbox[0], 4 - bbox[1]), text, fill=(0, 0, 0, 255), font=text_font)
    layer = layer.resize((max(1, round(layer.size[0] * scale_x)), layer.size[1]), Image.Resampling.LANCZOS)
    img.paste(layer, (round(xy[0]), round(xy[1])), layer)


def apply_panel_style_pdf(
    c: canvas.Canvas,
    style: PanelStyle,
    box: tuple[float, float, float, float],
    xlim: tuple[float, float],
    xticks: list[float],
    ylim: tuple[float, float],
    yticks: list[float],
) -> None:
    left, bottom, width, height = box
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(0, 0, 0)
    c.setLineWidth(style.axis_linewidth)
    c.line(left, bottom, left + width, bottom)
    c.line(left, bottom, left, bottom + height)
    c.setFont(style.font_family, style.tick_font_size)
    for x in xticks:
        px, _ = map_pdf(x, ylim[0], xlim, ylim, box)
        c.line(px, bottom, px, bottom - style.tick_length)
        c.drawCentredString(px, bottom - 17, f"{x:g}")
    for y in yticks:
        _, py = map_pdf(xlim[0], y, xlim, ylim, box)
        c.line(left, py, left - style.tick_length, py)
        c.drawRightString(left - 7, py - 4, f"{y:.1f}")
    c.setFont(style.font_family, style.label_font_size)
    c.drawCentredString(left + width / 2, bottom - 36, "Time after hypotonic shock onset (s)")
    draw_tbar_pdf(c, left - 39, bottom + height / 2, style)


def apply_panel_style_img(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    style: PanelStyle,
    box: tuple[float, float, float, float],
    xlim: tuple[float, float],
    xticks: list[float],
    ylim: tuple[float, float],
    yticks: list[float],
    scale: float,
) -> None:
    left, top, width, height = box
    bottom = top + height
    tick_font = font(round(style.tick_font_size * scale))
    label_font = font(round(style.label_font_size * scale))
    draw.line((left, bottom, left + width, bottom), fill=(0, 0, 0), width=round(style.axis_linewidth * scale))
    draw.line((left, top, left, bottom), fill=(0, 0, 0), width=round(style.axis_linewidth * scale))
    for x in xticks:
        px, _ = map_img(x, ylim[0], xlim, ylim, box)
        draw.line((px, bottom, px, bottom + style.tick_length * scale), fill=(0, 0, 0), width=round(style.tick_linewidth * scale))
        text = f"{x:g}"
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((px - (bbox[2] - bbox[0]) / 2, bottom + 5 * scale), text, fill=(0, 0, 0), font=tick_font)
    for y in yticks:
        _, py = map_img(xlim[0], y, xlim, ylim, box)
        draw.line((left - style.tick_length * scale, py, left, py), fill=(0, 0, 0), width=round(style.tick_linewidth * scale))
        text = f"{y:.1f}"
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((left - 7 * scale - (bbox[2] - bbox[0]), py - (bbox[3] - bbox[1]) / 2), text, fill=(0, 0, 0), font=tick_font)
    xlabel = "Time after hypotonic shock onset (s)"
    bbox = draw.textbbox((0, 0), xlabel, font=label_font)
    draw.text((left + width / 2 - (bbox[2] - bbox[0]) / 2, bottom + 24 * scale), xlabel, fill=(0, 0, 0), font=label_font)
    draw_tbar_img(img, (left - 39 * scale, top + height / 2), label_font)


def render_panel(
    *,
    stem: str,
    curves_csv: str,
    exp_csv: str,
    xlim: tuple[float, float],
    xticks: list[float],
    exp_label: str,
    style: PanelStyle,
) -> None:
    curves = read_rows(FIG / curves_csv)
    exp = read_rows(FIG / exp_csv)
    ylim = (0.6, 1.4)
    yticks = [0.6, 0.8, 1.0, 1.2, 1.4]
    box = panel_box(style)
    pdf_path = FIG / f"{stem}.pdf"

    c = canvas.Canvas(str(pdf_path), pagesize=style.size)
    apply_panel_style_pdf(c, style, box, xlim, xticks, ylim, yticks)
    x0, y_bottom = map_pdf(0, ylim[0], xlim, ylim, box)
    _, y_top = map_pdf(0, ylim[1], xlim, ylim, box)
    set_pdf_color(c, style.t0_color)
    c.setLineWidth(style.t0_linewidth)
    c.setDash(*style.t0_dash_pattern)
    c.line(x0, y_bottom, x0, y_top)
    c.setDash()
    c.setFont(style.font_family, style.t0_label_font_size)
    c.setFillColorRGB(0.35, 0.35, 0.35)
    c.drawString(box[0] + 0.23 * box[2], box[1] + 0.06 * box[3], "t = 0s")

    draw_pdf_line(
        c,
        curve_points(curves, "no_dynamic_vp_inf_norm", xlim, ylim, box, map_pdf),
        style.constant_color,
        style.constant_linewidth,
        style.dash_pattern,
    )
    draw_pdf_line(
        c,
        curve_points(curves, "dynamic_model_norm", xlim, ylim, box, map_pdf),
        style.dynamic_color,
        style.dynamic_linewidth,
    )
    c.setStrokeColorRGB(0, 0, 0)
    c.setFillColorRGB(1, 1, 1)
    c.setLineWidth(style.marker_edge_width)
    marker_r = style.marker_size / 2
    for x, y_percent in zip(exp["time_s"], exp["traction_norm_percent"]):
        if xlim[0] <= x <= xlim[1]:
            px, py = map_pdf(x, y_percent / 100.0, xlim, ylim, box)
            c.rect(px - marker_r, py - marker_r, style.marker_size, style.marker_size, stroke=1, fill=1)

    legend_x = box[0] + box[2] - 145
    legend_y = box[1] + box[3] - 12
    entries = [
        (exp_label, "marker", style.legend_font_size),
        ("Dynamic model", "dynamic", style.legend_font_size),
        ("constant-active-strain model", "constant", style.legend_small_font_size),
    ]
    for i, (label, kind, font_size) in enumerate(entries):
        y = legend_y - i * style.legend_labelspacing
        if kind == "marker":
            c.setStrokeColorRGB(0, 0, 0)
            c.setFillColorRGB(1, 1, 1)
            c.setLineWidth(style.marker_edge_width)
            c.rect(legend_x, y - marker_r, style.marker_size, style.marker_size, stroke=1, fill=1)
        elif kind == "dynamic":
            draw_pdf_line(c, [(legend_x, y), (legend_x + style.legend_handlelength, y)], style.dynamic_color, style.dynamic_linewidth)
        else:
            draw_pdf_line(c, [(legend_x, y), (legend_x + style.legend_handlelength, y)], style.constant_color, style.constant_linewidth, style.dash_pattern)
        c.setFillColorRGB(0, 0, 0)
        c.setFont(style.font_family, font_size)
        if kind == "constant":
            c.saveState()
            c.translate(legend_x + style.legend_handletextpad, y - 4)
            c.scale(style.legend_text_xscale, 1)
            c.drawString(0, 0, label)
            c.restoreState()
        else:
            c.drawString(legend_x + style.legend_handletextpad, y - 4, label)
    c.save()

    scale = DPI / INCH
    img = Image.new("RGB", (round(style.size[0] * scale), round(style.size[1] * scale)), "white")
    draw = ImageDraw.Draw(img)
    box_img = (box[0] * scale, (style.size[1] - box[1] - box[3]) * scale, box[2] * scale, box[3] * scale)
    apply_panel_style_img(img, draw, style, box_img, xlim, xticks, ylim, yticks, scale)
    x0_i, y_bottom_i = map_img(0, ylim[0], xlim, ylim, box_img)
    _, y_top_i = map_img(0, ylim[1], xlim, ylim, box_img)
    draw_img_dashed(
        draw,
        [(x0_i, y_bottom_i), (x0_i, y_top_i)],
        rgb(style.t0_color),
        round(style.t0_linewidth * scale),
        style.t0_dash_pattern[0] * scale,
        style.t0_dash_pattern[1] * scale,
    )
    t0_font = font(round(style.t0_label_font_size * scale))
    draw.text((box_img[0] + 0.23 * box_img[2], box_img[1] + 0.88 * box_img[3]), "t = 0s", fill=(89, 89, 89), font=t0_font)

    draw_img_dashed(
        draw,
        curve_points(curves, "no_dynamic_vp_inf_norm", xlim, ylim, box_img, map_img),
        rgb(style.constant_color),
        round(style.constant_linewidth * scale),
        style.dash_pattern[0] * scale,
        style.dash_pattern[1] * scale,
    )
    draw.line(
        curve_points(curves, "dynamic_model_norm", xlim, ylim, box_img, map_img),
        fill=rgb(style.dynamic_color),
        width=round(style.dynamic_linewidth * scale),
    )
    for x, y_percent in zip(exp["time_s"], exp["traction_norm_percent"]):
        if xlim[0] <= x <= xlim[1]:
            px, py = map_img(x, y_percent / 100.0, xlim, ylim, box_img)
            r = marker_r * scale
            draw.rectangle((px - r, py - r, px + r, py + r), outline=(0, 0, 0), fill=(255, 255, 255), width=round(style.marker_edge_width * scale))

    legend_x_i = legend_x * scale
    legend_y_i = (style.size[1] - legend_y) * scale
    for i, (label, kind, font_size) in enumerate(entries):
        y = legend_y_i + i * style.legend_labelspacing * scale
        if kind == "marker":
            r = marker_r * scale
            draw.rectangle((legend_x_i, y - r, legend_x_i + style.marker_size * scale, y + r), outline=(0, 0, 0), fill=(255, 255, 255), width=round(style.marker_edge_width * scale))
        elif kind == "dynamic":
            draw.line((legend_x_i, y, legend_x_i + style.legend_handlelength * scale, y), fill=rgb(style.dynamic_color), width=round(style.dynamic_linewidth * scale))
        else:
            draw_img_dashed(
                draw,
                [(legend_x_i, y), (legend_x_i + style.legend_handlelength * scale, y)],
                rgb(style.constant_color),
                round(style.constant_linewidth * scale),
                style.dash_pattern[0] * scale,
                style.dash_pattern[1] * scale,
            )
        legend_font = font(round(font_size * scale))
        if kind == "constant":
            draw_compressed_img_text(
                img,
                draw,
                (legend_x_i + style.legend_handletextpad * scale, y - 8 * scale),
                label,
                legend_font,
                style.legend_text_xscale,
            )
        else:
            draw.text((legend_x_i + style.legend_handletextpad * scale, y - 8 * scale), label, fill=(0, 0, 0), font=legend_font)

    img.save(FIG / f"{stem}.png", dpi=(DPI, DPI))


def main() -> None:
    style = PanelStyle()
    render_panel(
        stem="preview_edge_traction_liu_unified_style",
        curves_csv="fig7b_solver_curves.csv",
        exp_csv="fig7b_exp.csv",
        xlim=(-30.0, 130.0),
        xticks=[-25, 0, 25, 50, 75, 100, 125],
        exp_label="Liu et al.",
        style=style,
    )
    render_panel(
        stem="preview_edge_traction_mcf10a_unified_style",
        curves_csv="fig7c_solver_curves.csv",
        exp_csv="fig7c_exp.csv",
        xlim=(-30.0, 300.0),
        xticks=[0, 100, 200, 300],
        exp_label="Experiment",
        style=style,
    )
    print("Preview files written to:")
    print(FIG / "preview_edge_traction_liu_unified_style.pdf")
    print(FIG / "preview_edge_traction_mcf10a_unified_style.pdf")


if __name__ == "__main__":
    main()
