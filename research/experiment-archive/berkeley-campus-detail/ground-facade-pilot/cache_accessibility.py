from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageOps

from campus_references import fetch
from worldblox.export import write_json


root = Path("build/berkeley-campus-detail")
catalogue = json.loads((root/"ground-photo-accessibility-index.json").read_bytes())
photos = root/"accessibility-photos"
photos.mkdir(exist_ok=True)
tasks = {}
for page, building in catalogue["results"].items():
    for candidate in building.get("images", ()):
        if not candidate["exterior_cue"]:
            continue
        photo = tasks.setdefault(candidate["url"], {**candidate, "matches": []})
        photo["matches"].append(dict(page=page, title=building["page_title"], features=building["features"]))


def save(photo):
    path = photos/(sha256(photo["url"].encode()).hexdigest()[:18]+".jpg")
    try:
        if not path.exists():
            with Image.open(BytesIO(fetch(photo["url"]))) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                image.thumbnail((1280, 1280))
                image.save(path, quality=93)
        with Image.open(path) as image:
            return dict(photo, file=path.name, replay_image_sha256=sha256(path.read_bytes()).hexdigest(),
                        size_px=image.size, status="downloaded")
    except (OSError, ValueError) as error:
        return dict(photo, status=str(error))


with ThreadPoolExecutor(max_workers=5) as pool:
    rows = list(pool.map(save, tasks.values()))
matched = sorted({fid for row in rows if row["status"]=="downloaded"
                  for match in row["matches"] for fid in match["features"]})
write_json(photos/"receipt.json", dict(photos=rows, building_features=matched,
                                      stats=dict(Counter(row["status"] for row in rows))))
accepted=[row for row in rows if row["status"]=="downloaded"]
for start in range(0,len(accepted),20):
    page=accepted[start:start+20]
    sheet=Image.new("RGB",(1380, 204*((len(page)+4)//5)), "#f1eee7")
    draw=ImageDraw.Draw(sheet)
    for i, row in enumerate(page):
        x=(i%5)*276
        y=(i//5)*204
        with Image.open(photos/row["file"]) as image:
            fit=ImageOps.contain(image,(266,165))
            sheet.paste(fit,(x+(276-fit.width)//2,y+2))
        draw.text((x+5,y+170),row["matches"][0]["title"][:40],fill="#141715")
        draw.text((x+5,y+185),row["alt"][:48],fill="#404946")
    sheet.save(photos/f"contact-sheet-{start//20+1:02d}.jpg",quality=91)
print(len(accepted),"downloaded ground-view leads across",len(matched),"mapped features")
