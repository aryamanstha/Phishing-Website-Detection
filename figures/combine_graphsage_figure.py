"""Combine panel A (drawn by make_graphsage_panel_a.py) with panel B from the FigureLabs image.

Run from the project root (after make_graphsage_panel_a.py):
    uv run python figures/combine_graphsage_figure.py

Inputs:  figures/graphsage_panel_a.png      (panel A, drawn by code)
         figures/graphsage_figurelabs.webp  (FigureLabs figure; only its panel B is used)
Output:  figures/graphsage_architecture.png
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
TEXT = (31, 41, 51)
DIVIDER = (200, 205, 212)

# panel B in the FigureLabs image: right of its vertical divider (x = 518), below its title
PANEL_B_BOX = (528, 76, 1376, 768)
SCALE_B = 2  # the FigureLabs image is small (1376 × 768); upscale panel B to match panel A's sharpness

panel_a = Image.open(HERE / "graphsage_panel_a.png").convert("RGB")
panel_b = Image.open(HERE / "graphsage_figurelabs.webp").convert("RGB").crop(PANEL_B_BOX)
panel_b = panel_b.resize((panel_b.width * SCALE_B, panel_b.height * SCALE_B), Image.LANCZOS)

# same height for both panels
height = panel_b.height
panel_a = panel_a.resize((round(panel_a.width * height / panel_a.height), height), Image.LANCZOS)

margin, gap, title_h = 60, 90, 150
width = margin + panel_a.width + gap + panel_b.width + margin
canvas = Image.new("RGB", (width, title_h + height + margin), "white")
canvas.paste(panel_a, (margin, title_h))
canvas.paste(panel_b, (margin + panel_a.width + gap, title_h))

draw = ImageDraw.Draw(canvas)
x_div = margin + panel_a.width + gap // 2
draw.line([(x_div, title_h + 10), (x_div, title_h + height - 10)], fill=DIVIDER, width=3)


def font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "Arial Bold.ttf" if bold else "Arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    import matplotlib  # DejaVu ships with matplotlib
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / names[0]
    return ImageFont.truetype(str(path), size)


title = "GraphSAGE on a URL / n-gram graph"
f = font(64, bold=True)
w = draw.textlength(title, font=f)
draw.text(((width - w) / 2, 40), title, fill=TEXT, font=f)

out = HERE / "graphsage_architecture.png"
canvas.save(out, dpi=(300, 300))
print("saved", out, canvas.size)
