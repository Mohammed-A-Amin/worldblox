"""Open only the selected building's originals and verify their pinned Commons digests."""

import hashlib
import io
import json

from PIL import Image, ImageOps
from urllib.request import Request, urlopen
from metadata import HERE, COMMONS, OUT


def fetch(titles, stem, role="construction"):
    records = json.loads(COMMONS.read_bytes())["files"]
    folder = OUT / "originals"
    folder.mkdir(exist_ok=True)
    rows = []
    for i, title in enumerate(titles):
        r = records[title]
        sha = r["sha1"]
        p = folder / (sha + ".jpg")
        if not p.exists():
            url = r["original"]
            with urlopen(
                Request(url, headers={"User-Agent": "Worldblox-UC-Berkeley-CS180/0.1"}),
                timeout=45,
            ) as response:
                raw = response.read(40_000_001)
            if len(raw) > 40_000_000 or hashlib.sha1(raw).hexdigest() != sha:
                raise ValueError("Changed selected photo")
            p.write_bytes(raw)
        data = p.read_bytes()
        if hashlib.sha1(data).hexdigest() != sha:
            raise ValueError("Different local source")
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        im.thumbnail((1100, 900), Image.Resampling.LANCZOS)
        im.save(OUT / (stem + str(i) + ".jpg"))
        rows.append(
            {
                "index": i,
                "title": title,
                "sha1": sha,
                "sha256": hashlib.sha256(data).hexdigest(),
                "page": r["page"],
                "license": r["license"],
                "source_role": role,
                "actual_dims": list(Image.open(io.BytesIO(data)).size),
            }
        )
    (HERE / (stem + "-images.json")).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run = json.loads((HERE / "source-shortlist.json").read_bytes())["selected"]
    fetch([r["id"] for r in run["selected_cameras"]], "selected")
    anchored = json.loads((HERE / "anchored-shortlist.json").read_bytes())
    titles = anchored["target"]["direct_commons_ids"]
    fetch(titles, "independent", role="independent_photo_audit")
