"""Collect credited candidate wall images after the building and sequence split is frozen."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps

from worldblox.export import write_json


COMMONS = "https://commons.wikimedia.org/w/api.php"
AGENT = "Worldblox/0.1 Berkeley architecture research (public exterior reference)"
SEEDS = {
    "Wheeler Hall": "Wheeler Hall--UC Berkeley--Panoramic.jpg",
    "Durant Hall": "Durant Hall - 2015-07-25.JPG",
    "Bauer Wurster Hall": "2025 Bauer Wurster Hall-Facade- UC Berkeley.jpg",
    "Valley Life Sciences Building": "Exterior of the Valley Life Sciences Building dllu.jpg",
    "Haviland Hall": "Haviland Hall (Berkeley, CA).JPG",
    "Zellerbach Hall": "Berkeley Zellerbach Hall.jpg",
    "Moffitt Undergraduate Library": "Moffitt exterior.JPG",
    "Bancroft Library": "Bancroft Library - University of California, Berkeley - DSC04902.JPG",
    "Martin Luther King Jr. Student Union": "Back of Martin Luther King, Jr Student Union.jpg",
    "International House": "I-House Berkeley front.jpg",
    "Dwinelle Hall": "Dwinelle hall uc berkeley.jpg",
    "Soda Hall": "Soda Hall exterior 1.JPG",
    "Durant Food Court": "Durant-food-court.jpg",
    "Hearst Memorial Gymnasium": "Hearst Gymnasium for Women (Berkeley, CA).jpg",
    "Sproul Hall": "Berkeley15.jpg",
    "Li Ka Shing Center": "Li Ka Shing Center, UC Berkeley - Flickr - Joe Parks.jpg",
}


def fetch(url, limit=8_000_000):
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=10) as response:
                raw = response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("response exceeds limit")
            return raw
        except (URLError, TimeoutError):
            if attempt:
                raise
            time.sleep(.5)


def plain(text):
    return html.unescape(re.sub("<[^>]*>", "", text))


def commons(name, seed_data=None):
    options = dict(action="query", prop="imageinfo", iiprop="url|size|mime|extmetadata",
                   iiurlwidth=800, format="json", formatversion=2)
    if seed_data is not None and name in SEEDS:
        response = seed_data
    elif name in SEEDS:
        options["titles"] = "File:" + SEEDS[name]
        response = json.loads(fetch(COMMONS + "?" + urlencode(options)))
    else:
        options.update(generator="search", gsrnamespace=6, gsrlimit=2,
                       gsrsearch=f'"{name}" Berkeley')
        response = json.loads(fetch(COMMONS + "?" + urlencode(options)))
    for result in sorted(response.get("query", {}).get("pages", []), key=lambda a: a.get("index", 0)):
        if "imageinfo" not in result or "south hall" in result["title"].casefold():
            continue
        if name in SEEDS and result["title"].casefold() != ("File:" + SEEDS[name]).casefold():
            continue
        info = result["imageinfo"][0]
        if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        meta = info.get("extmetadata", {})
        get = lambda key: plain(meta.get(key, {}).get("value", ""))
        license_name = get("LicenseShortName")
        if not any(token in license_name.casefold() for token in ("cc by", "cc0", "public domain")):
            continue
        yield dict(provider="Wikimedia Commons", id=str(result["pageid"]), title=result["title"],
                   source=info["descriptionurl"], license=license_name, license_url=get("LicenseUrl"),
                   credit=get("Artist"), capture_date=get("DateTimeOriginal"),
                   image_url=info.get("thumburl", info["url"]), original_url=info["url"])


def street(opportunity):
    url = f"https://api.kartaview.org/2.0/photo/{opportunity['id']}"
    info = json.loads(fetch(url, 400_000))["result"]["data"]
    if str(info["sequenceId"]) != opportunity["sequence"]:
        raise ValueError("Unexpected street photo sequence")
    return dict(provider="KartaView", id=opportunity["id"], source=url,
                capture_date=opportunity["capture_date"], sequence=opportunity["sequence"],
                title=f"Street frame {opportunity['id']}", credit=(info.get("sequence") or {}).get("username"),
                license="CC BY-SA 4.0", license_url="https://kartaview.org/terms",
                image_url=info.get("imageLthUrl") or info["imageProcUrl"],
                original_url=info["imageProcUrl"])


def store(candidate, images):
    key = "commons" if candidate["provider"] == "Wikimedia Commons" else "street"
    path = images / f"{key}-{candidate['id']}.jpg"
    if not path.exists():
        try:
            raw = fetch(candidate["image_url"])
        except (URLError, TimeoutError, ValueError):
            raw = fetch(candidate["original_url"], 35_000_000)
        with Image.open(io.BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((1000, 1000))
            image.save(path, quality=92)
    return {**candidate, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "review": "candidate", "view": "unverified"}


def collect(row, images, reserved, seed_data):
    entries, errors = [], []
    name = row["name"]
    candidates = []
    if name and len(name) > 3:
        try:
            candidates.extend(commons(name, seed_data))
        except (URLError, TimeoutError, ValueError, KeyError) as exc:
            errors.append(f"Commons: {exc}")
    for opportunity in row["photo_opportunities"][:2]:
        if row["split"] == "development" and opportunity["sequence"] in reserved:
            continue
        try:
            candidates.append(street(opportunity))
        except (URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Street frame {opportunity['id']}: {exc}")
    for candidate in candidates:
        if not urlsplit(candidate["image_url"]).hostname:
            continue
        try:
            entries.append(store(candidate, images))
        except (URLError, TimeoutError, ValueError, OSError) as exc:
            errors.append(f"{candidate['id']}: {exc}")
    return dict(building=row["id"], name=name, split=row["split"],
                stratum=row["stratum"], photo_candidates=entries, errors=errors)


def boards(records, images, output):
    output.mkdir(exist_ok=True)
    for group in ("development", "pilot_holdout", "block_holdout"):
        items = [(r, photo) for r in records if r["split"] == group for photo in r["photo_candidates"]]
        for start in range(0, len(items), 20):
            page = items[start:start+20]
            sheet = Image.new("RGB", (1200, 227*((len(page)+3)//4)), "#f1eee7")
            draw = ImageDraw.Draw(sheet)
            for i, (row, photo) in enumerate(page):
                x, y = (i % 4)*300, i//4*227
                with Image.open(images / photo["file"]) as source:
                    image = ImageOps.contain(source, (290, 185))
                    sheet.paste(image, (x+(300-image.width)//2, y+2))
                draw.text((x+5, y+191), (row["name"] or row["building"])[:40], fill="#171815")
                draw.text((x+5, y+207), photo["file"], fill="#3f453b")
            sheet.save(output / f"{group}-{start//20+1}.jpg", quality=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refresh-seeds", action="store_true")
    args = parser.parse_args()
    frozen = args.output / "campus-freeze.json"
    raw = frozen.read_bytes()
    data = json.loads(raw)
    images = args.output / "Reference images"
    images.mkdir(exist_ok=True)
    rows = [r for r in data["population"] if r["split"] != "population"]
    seed_query = urlencode(dict(action="query", prop="imageinfo", iiprop="url|size|mime|extmetadata",
                                 iiurlwidth=800, format="json", formatversion=2,
                                 titles="|".join("File:" + title for title in SEEDS.values())))
    try:
        seed_data = json.loads(fetch(COMMONS + "?" + seed_query))
    except (URLError, TimeoutError, ValueError):
        seed_data = None
    manifest = args.output / "reference-candidates.json"
    previous = {}
    if args.refresh_seeds:
        prior = json.loads(manifest.read_text())
        if prior["freeze_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("Reference cache belongs to a different split")
        previous = {r["building"]: r for r in prior["buildings"]}
        rows = [r for r in rows if r["name"] in SEEDS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda r: collect(r, images, set(data["reserved_sequences"]), seed_data), rows))
    for record in records:
        old = previous.get(record["building"], {})
        known = {p["file"]: p for p in old.get("photo_candidates", [])}
        known.update({p["file"]: p for p in record["photo_candidates"]})
        previous[record["building"]] = {**record, "photo_candidates": list(known.values())}
    records = [previous[r["id"]] for r in data["population"] if r["split"] != "population"]
    write_json(manifest,
               dict(freeze_sha256=hashlib.sha256(raw).hexdigest(), buildings=records))
    boards(records, images, args.output / "Reference contact sheets")
    print(sum(len(r["photo_candidates"]) for r in records), "images", flush=True)
