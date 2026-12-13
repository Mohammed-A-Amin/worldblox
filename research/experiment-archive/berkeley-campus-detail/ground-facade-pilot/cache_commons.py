from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
import json
import re

from PIL import Image, ImageDraw, ImageOps
from campus_references import fetch
from catalogue_campus_photos import named_candidates, normalized


base = Path("build/berkeley-campus-detail")
photos = base/"commons-ground-leads"
photos.mkdir(exist_ok=True)
source = json.loads((base/"campus-photo-catalogue-expanded.json").read_bytes())
outside = re.compile(r"\b(exterior|façade|facade|entrance|portico|north|south|east|west|front|street|steps)\b", re.I)
exclude = re.compile(r"\b(aerial|bird.s.eye|interior|room|bookplate|poster|map|plan|model|rendering|painting|drawing|construction|roof|satellite|logo|meeting|students|banner|ribbon|plaque|ceremony|event|selfie|portrait)\b", re.I)
ranked = defaultdict(list)
for title, row in source["commons_files"].items():
    human = title.removeprefix("File:")
    if (not row["recognized_license_metadata"] or not row["original"] or
        row["mime"] not in {"image/jpeg","image/png","image/webp"} or
        min(row["height"],row["width"]) < 480 or exclude.search(human)):
        continue
    for identity in {link["feature_id"] for link in row["building_links"]}:
        name = source["buildings"][identity]["name"]
        words = " "+normalized(human)+" "
        exact = name and any(" "+normalized(alias)+" " in words for alias in named_candidates(name))
        if not exact and not outside.search(human):
            continue
        score = 3*bool(exact)+2*bool(outside.search(human))
        if score < 3:
            continue
        ranked[identity].append((score, title))
chosen = defaultdict(list)
for identity, choices in ranked.items():
    for _, title in sorted(choices,key=lambda key:(-key[0],key[1]))[:3]:
        chosen[title].append(identity)
print(len(chosen),"photos selected before image validation",flush=True)


def save(item):
    title, features = item
    row = source["commons_files"][title]
    path = photos/(sha256(title.encode()).hexdigest()[:18]+".jpg")
    spec = urlsplit(row["original"])
    filename = spec.path.rsplit("/",1)[-1]
    thumb = spec._replace(path=spec.path.replace("/commons/","/commons/thumb/",1)+"/960px-"+filename,
                          query="",fragment="").geturl()
    evidence = {**row,"selected_buildings":features}
    try:
        if not path.exists():
            try:
                raw = fetch(thumb)
            except (OSError,ValueError):
                raw = fetch(row["original"],18_000_000)
            with Image.open(BytesIO(raw)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image.thumbnail((1080,1080))
                image.save(path,quality=91)
        return dict(evidence, status="downloaded", file_local=path.name,
                    photo_sha256=sha256(path.read_bytes()).hexdigest())
    except (OSError,ValueError) as error:
        return dict(evidence,status=str(error))


with ThreadPoolExecutor(max_workers=4) as pool:
    entries=list(pool.map(save,sorted(chosen.items())))
good=[row for row in entries if row["status"]=="downloaded"]
(photos/"receipt.json").write_text(json.dumps({"photos":entries,"downloaded":len(good)},indent=2)+"\n")
for start in range(0,len(good),20):
    page=good[start:start+20]
    sheet=Image.new("RGB",(1400,204*((len(page)+4)//5)),"#f4f4f1")
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(page):
        x=(i%5)*280
        y=(i//5)*204
        with Image.open(photos/row["file_local"]) as image:
            picture=ImageOps.contain(image,(268,165))
            sheet.paste(picture,(x+(280-picture.width)//2,y+2))
        name=source["buildings"][row["selected_buildings"][0]]["name"]
        draw.text((x+4,y+170),name[:39],fill="#151717")
        draw.text((x+4,y+185),row["file"][:45],fill="#3c4042")
    sheet.save(photos/f"contact-sheet-{start//20+1:02d}.jpg",quality=91)
print(len(good),"candidate downloads across",len({fid for row in good for fid in row["selected_buildings"]}),"features",flush=True)
