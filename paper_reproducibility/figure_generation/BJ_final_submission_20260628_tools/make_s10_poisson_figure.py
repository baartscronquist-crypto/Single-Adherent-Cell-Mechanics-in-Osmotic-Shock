from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "python_repro_clean" / "data" / "si_controls" / "poisson_ratio_traction_control.csv"
FIG = ROOT / "figures"
FONT = Path(r"C:\Windows\Fonts\times.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\timesbd.ttf")
FONT_ITALIC = Path(r"C:\Windows\Fonts\timesi.ttf")

WIDTH_IN = 9.6
HEIGHT_IN = 3.0
DPI = 600


PANELS = [
    {
        "title": "Cortex: radius",
        "control": "nu_m",
        "column": "radius_R_over_R0",
        "ylabel": "R\u0304",
        "ylim": (0.95, 1.45),
        "yticks": [1.0, 1.15, 1.30, 1.45],
        "colors": {0.30: "#6A3D9A", 0.45: "#1B9E77", 0.50: "#D95F02"},
        "legend_subscript": "m",
    },
    {
        "title": "Cortex: stress",
        "control": "nu_m",
        "column": "cortical_stress_sigma_over_sigma0",
        "ylabel": "\u03c3\u0304",
        "ylim": (0.70, 1.60),
        "yticks": [0.8, 1.0, 1.2, 1.4, 1.6],
        "colors": {0.30: "#6A3D9A", 0.45: "#1B9E77", 0.50: "#D95F02"},
        "legend_subscript": "m",
    },
    {
        "title": "Stress fiber: traction",
        "control": "nu_SF",
        "column": "traction_T_over_T0",
        "ylabel": "T\u0304",
        "ylim": (0.75, 1.15),
        "yticks": [0.8, 0.9, 1.0, 1.1],
        "colors": {0.20: "#7570B3", 0.30: "#1B9E77", 0.45: "#D95F02"},
        "legend_subscript": "SF",
    },

]


def load_rows() -> list[dict[str, float | str]]:
    with DATA.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, float | str]] = []
        for row in reader:
            parsed: dict[str, float | str] = {"control_type": row["control_type"]}
            for key, value in row.items():
                if key == "control_type":
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def panel_data(rows: list[dict[str, float | str]], panel: dict[str, object], value: float) -> list[tuple[float, float]]:
    control = str(panel["control"])
    column = str(panel["column"])
    out = []
    for row in rows:
        if row["control_type"] != control:
            continue
        if abs(float(row["poisson_ratio"]) - value) > 1e-9:
            continue
        y = float(row[column])
        if y == y:
            out.append((float(row["time_s"]), y))
    return out


def draw_png(rows: list[dict[str, float | str]]) -> None:
    scale = DPI / 72.0
    width = int(WIDTH_IN * DPI)
    height = int(HEIGHT_IN * DPI)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), int(8 * scale))
    font_small = ImageFont.truetype(str(FONT), int(7 * scale))
    font_title = ImageFont.truetype(str(FONT), int(10 * scale))
    font_bold = ImageFont.truetype(str(FONT_BOLD), int(10 * scale))
    font_math = ImageFont.truetype(str(FONT_ITALIC), int(8 * scale))
    font_math_small = ImageFont.truetype(str(FONT_ITALIC), int(7 * scale))

    left, right = int(0.58 * DPI), int(0.18 * DPI)
    top, bottom = int(0.36 * DPI), int(0.42 * DPI)
    gap_x = int(0.58 * DPI)
    plot_w = (width - left - right - gap_x * 2) // 3
    plot_h = height - top - bottom
    origins = [
        (left, top),
        (left + plot_w + gap_x, top),
        (left + 2 * (plot_w + gap_x), top),
    ]

    def text_center(x: int, y: int, text: str, font_obj: ImageFont.FreeTypeFont) -> None:
        bbox = draw.textbbox((0, 0), text, font=font_obj)
        draw.text((x - (bbox[2] - bbox[0]) // 2, y), text, fill="black", font=font_obj)

    def draw_png_legend_label(x: int, y: int, subscript: str, value: float) -> None:
        font_sub = ImageFont.truetype(str(FONT_ITALIC), int(5.4 * scale))
        nu = "\u03bd"
        nu_bbox = draw.textbbox((0, 0), nu, font=font_math_small)
        sub_bbox = draw.textbbox((0, 0), subscript, font=font_sub)
        draw.text((x, y), nu, fill="black", font=font_math_small)
        sub_x = x + (nu_bbox[2] - nu_bbox[0]) - int(0.01 * DPI)
        sub_y = y + int(0.045 * DPI)
        draw.text((sub_x, sub_y), subscript, fill="black", font=font_sub)
        eq_x = sub_x + (sub_bbox[2] - sub_bbox[0]) + int(0.02 * DPI)
        draw.text((eq_x, y), f"={value:.2f}", fill="black", font=font_math_small)

    for idx, (panel, origin) in enumerate(zip(PANELS, origins)):
        ox, oy = origin
        xlim = (0.0, 120.0)
        ylim = tuple(panel["ylim"])  # type: ignore[arg-type]

        def px(x: float) -> int:
            return int(ox + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w)

        def py(y: float) -> int:
            return int(oy + (ylim[1] - y) / (ylim[1] - ylim[0]) * plot_h)

        draw.text((ox - int(0.18 * DPI), oy - int(0.23 * DPI)), "abcd"[idx], fill="black", font=font_bold)
        text_center(ox + plot_w // 2, oy - int(0.23 * DPI), str(panel["title"]), font_title)

        for ytick in panel["yticks"]:  # type: ignore[union-attr]
            yy = py(float(ytick))
            draw.line((ox, yy, ox + plot_w, yy), fill=(224, 224, 224), width=max(1, int(0.55 * scale)))
            label = f"{float(ytick):g}"
            bbox = draw.textbbox((0, 0), label, font=font_small)
            draw.text((ox - int(0.08 * DPI) - (bbox[2] - bbox[0]), yy - (bbox[3] - bbox[1]) // 2), label, fill="black", font=font_small)
        for xtick in [0, 30, 60, 90, 120]:
            xx = px(float(xtick))
            draw.line((xx, oy + plot_h, xx, oy + plot_h + int(0.045 * DPI)), fill="black", width=max(1, int(0.6 * scale)))
            label = str(xtick)
            bbox = draw.textbbox((0, 0), label, font=font_small)
            draw.text((xx - (bbox[2] - bbox[0]) // 2, oy + plot_h + int(0.06 * DPI)), label, fill="black", font=font_small)

        draw.line((ox, oy, ox, oy + plot_h), fill="black", width=max(1, int(0.8 * scale)))
        draw.line((ox, oy + plot_h, ox + plot_w, oy + plot_h), fill="black", width=max(1, int(0.8 * scale)))

        for value, color in panel["colors"].items():  # type: ignore[union-attr]
            pts = panel_data(rows, panel, float(value))
            coords = [(px(x), py(y)) for x, y in pts[::8]]
            if len(coords) > 1:
                draw.line(coords, fill=color, width=max(2, int(0.9 * scale)), joint="curve")

        text_center(ox + plot_w // 2, oy + plot_h + int(0.20 * DPI), "Time (s)", font)
        y_label = str(panel["ylabel"])
        y_img = Image.new("RGBA", (int(0.82 * DPI), int(0.22 * DPI)), (255, 255, 255, 0))
        y_draw = ImageDraw.Draw(y_img)
        y_draw.text((0, 0), y_label, fill="black", font=font_math)
        y_img = y_img.rotate(90, expand=True)
        img.paste(y_img, (ox - int(0.42 * DPI), oy + plot_h // 2 - y_img.height // 2), y_img)

        lx = ox + int(0.12 * DPI) if idx == 0 else ox + plot_w - int(0.86 * DPI)
        ly = oy + int(0.07 * DPI)
        for j, (value, color) in enumerate(panel["colors"].items()):  # type: ignore[union-attr]
            yy = ly + j * int(0.13 * DPI)
            draw.line((lx, yy + int(0.04 * DPI), lx + int(0.18 * DPI), yy + int(0.04 * DPI)), fill=color, width=max(2, int(0.9 * scale)))
            draw_png_legend_label(lx + int(0.22 * DPI), yy, str(panel["legend_subscript"]), float(value))

    img.save(FIG / "poisson_ratio_traction_control.png", dpi=(DPI, DPI))


def draw_pdf(rows: list[dict[str, float | str]]) -> None:
    pdfmetrics.registerFont(TTFont("TimesNewRoman", str(FONT)))
    pdfmetrics.registerFont(TTFont("TimesNewRomanBold", str(FONT_BOLD)))
    pdfmetrics.registerFont(TTFont("TimesNewRomanItalic", str(FONT_ITALIC)))
    c = canvas.Canvas(str(FIG / "poisson_ratio_traction_control.pdf"), pagesize=(WIDTH_IN * 72, HEIGHT_IN * 72))
    c.setFillColor(white)
    c.rect(0, 0, WIDTH_IN * 72, HEIGHT_IN * 72, fill=1, stroke=0)

    left, right = 0.58 * 72, 0.18 * 72
    top, bottom = 0.36 * 72, 0.42 * 72
    gap_x = 0.58 * 72
    plot_w = (WIDTH_IN * 72 - left - right - gap_x * 2) / 3
    plot_h = HEIGHT_IN * 72 - top - bottom
    origins = [
        (left, HEIGHT_IN * 72 - top - plot_h),
        (left + plot_w + gap_x, HEIGHT_IN * 72 - top - plot_h),
        (left + 2 * (plot_w + gap_x), HEIGHT_IN * 72 - top - plot_h),
    ]

    def draw_pdf_legend_label(c: canvas.Canvas, x: float, y: float, subscript: str, value: float) -> None:
        c.setFont("TimesNewRomanItalic", 7)
        c.drawString(x, y, "\u03bd")
        nu_w = pdfmetrics.stringWidth("\u03bd", "TimesNewRomanItalic", 7)
        c.setFont("TimesNewRomanItalic", 5.4)
        c.drawString(x + nu_w - 0.6, y - 2.4, subscript)
        sub_w = pdfmetrics.stringWidth(subscript, "TimesNewRomanItalic", 5.4)
        c.setFont("TimesNewRomanItalic", 7)
        c.drawString(x + nu_w + sub_w + 1.0, y, f"={value:.2f}")

    for idx, (panel, origin) in enumerate(zip(PANELS, origins)):
        ox, oy = origin
        xlim = (0.0, 120.0)
        ylim = tuple(panel["ylim"])  # type: ignore[arg-type]

        def px(x: float) -> float:
            return ox + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w

        def py(y: float) -> float:
            return oy + (y - ylim[0]) / (ylim[1] - ylim[0]) * plot_h

        c.setFont("TimesNewRomanBold", 10)
        c.setFillColor(black)
        c.drawString(ox - 13, oy + plot_h + 10, "abcd"[idx])
        c.setFont("TimesNewRoman", 10)
        c.drawCentredString(ox + plot_w / 2, oy + plot_h + 10, str(panel["title"]))

        c.setStrokeColor(HexColor("#E0E0E0"))
        c.setLineWidth(0.55)
        c.setFont("TimesNewRoman", 7)
        for ytick in panel["yticks"]:  # type: ignore[union-attr]
            yy = py(float(ytick))
            c.line(ox, yy, ox + plot_w, yy)
            c.setFillColor(black)
            c.drawRightString(ox - 6, yy - 2, f"{float(ytick):g}")

        c.setStrokeColor(black)
        c.setLineWidth(0.8)
        c.line(ox, oy, ox, oy + plot_h)
        c.line(ox, oy, ox + plot_w, oy)
        for xtick in [0, 30, 60, 90, 120]:
            xx = px(float(xtick))
            c.line(xx, oy, xx, oy - 3)
            c.drawCentredString(xx, oy - 11, str(xtick))

        for value, color in panel["colors"].items():  # type: ignore[union-attr]
            pts = panel_data(rows, panel, float(value))
            coords = [(px(x), py(y)) for x, y in pts[::8]]
            if len(coords) > 1:
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(0.9)
                path = c.beginPath()
                path.moveTo(*coords[0])
                for point in coords[1:]:
                    path.lineTo(*point)
                c.drawPath(path, stroke=1, fill=0)

        c.setFillColor(black)
        c.setFont("TimesNewRoman", 8)
        c.drawCentredString(ox + plot_w / 2, oy - 24, "Time (s)")
        c.saveState()
        c.translate(ox - 30, oy + plot_h / 2)
        c.rotate(90)
        c.setFont("TimesNewRomanItalic", 8)
        c.drawCentredString(0, 0, str(panel["ylabel"]))
        c.restoreState()

        lx = ox + 12 if idx == 0 else ox + plot_w - 62
        ly = oy + plot_h - 14
        c.setFont("TimesNewRomanItalic", 7)
        for j, (value, color) in enumerate(panel["colors"].items()):  # type: ignore[union-attr]
            yy = ly - j * 10
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(0.9)
            c.line(lx, yy, lx + 13, yy)
            c.setFillColor(black)
            draw_pdf_legend_label(c, lx + 17, yy - 2, str(panel["legend_subscript"]), float(value))

    c.save()


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    draw_png(rows)
    draw_pdf(rows)


if __name__ == "__main__":
    main()
