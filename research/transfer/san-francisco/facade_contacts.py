"""Rebuild the credited San Francisco photo sheets from the frozen reference manifest."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from textwrap import shorten
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps


def photo_bytes(photo, cache):
    dest = cache / f"{photo['id']}.jpg"
    if dest.exists():
        data = dest.read_bytes()
    else:
        request = Request(photo["reference_url"], headers={"User-Agent": "Worldblox SF educational facade study"})
        with urlopen(request, timeout=40) as response:
            data = response.read()
    if sha256(data).hexdigest() != photo["sha256"]:
        raise ValueError(f"Photo {photo['id']} differs from the frozen bytes at {dest}")
    if not dest.exists():
        dest.write_bytes(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("facade-photos.json").read_text())
    caption = ImageFont.load_default(size=13)
    for split in ("development", "holdout", "landmark audit"):
        group = [p for p in manifest["photos"] if p["split"] == split]
        sheet = Image.new("RGB", (352 * min(3, len(group)), 274 * ((len(group) + 2) // 3)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, photo in enumerate(group):
            x, y = (index % 3) * 352 + 4, (index // 3) * 274 + 4
            with Image.open(BytesIO(photo_bytes(photo, args.cache))) as source:
                if source.size != (photo["reference_width_px"], photo["reference_height_px"]):
                    raise ValueError(f"Unexpected photo dimensions for {photo['id']}")
                preview = ImageOps.exif_transpose(source).convert("RGB")
                preview.thumbnail((341, 201), Image.Resampling.LANCZOS)
                sheet.paste(preview, (x, y))
            for offset, line in enumerate((photo["subject"], f"{photo['district']} | Commons {photo['id']}",
                                           f"{photo['author']} | {photo['license']}")):
                draw.text((x, y + 204 + 19 * offset), shorten(line, width=51, placeholder="…"),
                          font=caption, fill="black")
        path = args.output / f"facades-{split.replace(' ', '-')}.jpg"
        sheet.save(path, quality=90)
        print(f"{len(group)} verified reference photos in {path}")


if __name__ == "__main__":
    main()
