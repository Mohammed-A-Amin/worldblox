from pathlib import Path
import json
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw

base = Path("build/berkeley-campus-detail")
dst = base / "area-reviews/40"
series = json.loads((base / "campus-photo-catalogue-expanded.json").read_text())
records = next(v for v in series.values() if isinstance(v, dict) and "File:California Hall.JPG" in v)
names = ["File:California Hall (Berkeley, CA).JPG", "File:California Hall.JPG", "File:CaliforniaHall.JPG",
         "File:Campus Historic District 778.jpg", "File:California Hall (UC Berkeley).jpg"]
paths = [("official west", base / "accessibility-photos/4531837fd85462397e.jpg"),
         ("official south", base / "accessibility-photos/a98ad4c5888552c143.jpg")]
for number, name in enumerate(names):
    record = records[name]
    print(number, record["capture_date_as_reported"], record["page"])
    path = dst / f"commons-{number}.jpg"
    if not path.exists():
        request = Request(record["original"], headers={"User-Agent": "WorldbloxBerkeleyClassResearch/1.0 (UC Berkeley course data)"})
        try:
            with urlopen(request, timeout=15) as reply:
                path.write_bytes(reply.read())
        except OSError as exc:
            print(name, str(exc))
            continue
    paths.append((name, path))
sheet = Image.new("RGB", (1200,900), (236,231,224))
draw = ImageDraw.Draw(sheet)
for number, (label, path) in enumerate(paths):
    photo = Image.open(path).convert("RGB")
    photo.thumbnail((398,270))
    x, y = (number % 3) * 400, (number // 3) * 300
    sheet.paste(photo, (x, y))
    draw.text((x, y + 273), label, fill=(29,32,40))
sheet.save(dst / "source-contact-sheet.jpg")
