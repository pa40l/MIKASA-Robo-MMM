"""Draw the InterruptedCooking recipe cards: one PNG per (spice, step number).

Each card shows the step number in the top-left corner, a jar silhouette in the spice's
colour (the same colour as the jar in the scene) and the spice's name. Run once; the
PNGs are committed under my_scenes/assets/interrupted_cooking/.

    python tools/make_recipe_cards.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SPICES = {  # name -> RGB, kept in step with my_scenes/interrupted_cooking.py SPICE_COLORS
    "paprika": (204, 38, 26),
    "turmeric": (242, 191, 26),
    "basil": (51, 140, 51),
}
STEPS = 4
OUT = Path(__file__).resolve().parents[1] / "my_scenes/assets/interrupted_cooking"
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def card(name, rgb, step, side=512):
    im = Image.new("RGB", (side, side), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.rectangle([6, 6, side - 7, side - 7], outline=(40, 40, 40), width=10)
    # jar: body + white cap
    cx, w, top, bottom = side // 2, 150, 150, 400
    d.rounded_rectangle([cx - w // 2, top, cx + w // 2, bottom], radius=28, fill=rgb, outline=(30, 30, 30), width=6)
    d.rectangle([cx - w // 2 - 8, top - 50, cx + w // 2 + 8, top + 4], fill=(245, 245, 245), outline=(30, 30, 30), width=6)
    f = font(64)
    tw = d.textlength(name.upper(), font=f)
    d.text(((side - tw) / 2, 420), name.upper(), fill=(25, 25, 25), font=f)
    d.ellipse([24, 24, 124, 124], fill=(30, 30, 30))
    fs = font(72)
    sw = d.textlength(str(step), font=fs)
    d.text((74 - sw / 2, 34), str(step), fill=(255, 255, 255), font=fs)
    # Unflipped, like tools/make_digit_cards.py: SAPIEN maps the PNG's top row to the
    # top of utils/assets/fridge_picture.obj (SeasonDish's cards render upright).
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rgb in SPICES.items():
        for step in range(1, STEPS + 1):
            card(name, rgb, step).save(OUT / f"{name}_{step}.png")
    print("wrote", len(SPICES) * STEPS, "cards to", OUT)


if __name__ == "__main__":
    main()
