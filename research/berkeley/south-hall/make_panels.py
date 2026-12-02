"""Combine the stored same-camera renders and four exterior views for inspection."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REFERENCE = Path(__file__).with_name("heldout-2018.json")


def gallery(rows, columns, size, footer=None):
    w, h = size
    title_height = 38
    band = h + title_height
    height = ((len(rows) + columns - 1) // columns) * band
    canvas = Image.new("RGB", (columns * w, height + (35 if footer else 0)), "#20262b")
    draw = ImageDraw.Draw(canvas)
    for i, (label, path) in enumerate(rows):
        x, y = (i % columns) * w, (i // columns) * band
        draw.text(
            (x + 11, y + 8), label, fill="white", font=ImageFont.load_default(size=20)
        )
        with Image.open(path) as source:
            canvas.paste(
                source.convert("RGB").resize(size, Image.Resampling.LANCZOS),
                (x, y + title_height),
            )
    if footer:
        draw.text(
            (11, height + 9), footer, fill="white", font=ImageFont.load_default(size=15)
        )
    return canvas


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--photo", type=Path, help="Original CC BY-SA image for the reference panel"
    )
    args = cli.parse_args()
    target = args.directory
    views = target / "views"
    panels = [
        (side.capitalize(), views / f"{side}.png")
        for side in ("east", "north", "west", "south")
    ]
    gallery(panels, 2, (600, 425)).save(
        target / "south-hall-four-sides.jpg", quality=92
    )
    if args.photo:
        reference = json.loads(REFERENCE.read_text())
        if (
            hashlib.sha256(args.photo.read_bytes()).hexdigest()
            != reference["original_sha256"]
        ):
            raise ValueError("Reference photograph differs from the frozen original")
        panels = [
            ("Independent photograph (2018)", args.photo),
            ("Campus baseline", target / "baseline-views/photo-camera.png"),
            ("South Hall reconstruction", views / "photo-camera.png"),
        ]
        footer = "Photograph by HOUYIMIN, Wikimedia Commons, CC BY-SA 4.0. Resized.   Both GLBs use the same camera and lighting."
        gallery(panels, 3, (540, 405), footer).save(
            target / "photo-baseline-reconstruction.jpg", quality=92
        )


if __name__ == "__main__":
    main()
