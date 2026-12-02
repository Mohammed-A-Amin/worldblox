"""Build private, ordered source contact sheets for visual coverage and occlusion checks."""

import json
from pathlib import Path

from PIL import Image, ImageDraw
from sparse_fit import CACHE, HERE

if __name__ == "__main__":
    rows = {
        r["id"]: r for r in json.loads((HERE / "retrieval.json").read_bytes())["photos"]
    }
    out = Path("build/kartaview-facades")
    out.mkdir(exist_ok=True, parents=True)
    for feature, site in json.loads((HERE / "split.json").read_bytes())[
        "sites"
    ].items():
        sheet = Image.new("RGB", (350 * 5, 220 * len(site["groups"])), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for row, group in enumerate(site["groups"]):
            for col, f in enumerate(group["frames"]):
                id = f["id"]
                p = rows[id]
                x, y = 350 * col, 220 * row
                if "sha1" in p:
                    with Image.open(CACHE / (p["sha1"] + ".jpg")) as photo:
                        photo.thumbnail((348, 196))
                        sheet.paste(photo, (x, y))
                d.text(
                    (x + 3, y + 198),
                    f"{f['shotDate'][:10]}   {id}   #{f['sequenceIndex']}",
                    fill="white",
                )
        sheet.save(out / (feature + "-contact.jpg"), quality=88)
