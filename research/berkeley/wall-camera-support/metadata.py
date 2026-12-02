"""Recover camera location provenance and calibration hints for the fixed existing Commons inventory."""

import concurrent.futures
import hashlib
import json
import os
import re
import time
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("WORLDBLOX_WALL_CAMERA_OUTPUT", "build/wall-camera-support"))
COMMONS = Path("build/area-review/commons-building-photos.json")
API = "https://commons.wikimedia.org/w/api.php"
FIELDS = (
    "GPSLatitude",
    "GPSLatitudeRef",
    "GPSLongitude",
    "GPSLongitudeRef",
    "GPSImgDirection",
    "GPSImgDirectionRef",
    "FocalLength",
    "FocalLengthIn35mmFilm",
    "Model",
    "Make",
    "Orientation",
    "ImageWidth",
    "ImageLength",
)
CAMERA = re.compile(r"\{\{\s*(?:camera[ _]location|location(?:[ _]dec)?)\s*\|", re.I)
OBJECT = re.compile(r"\{\{\s*object[ _]location(?:[ _]dec)?\s*\|", re.I)


def run():
    inventory = json.loads(COMMONS.read_bytes())["files"]
    selected = sorted(inventory)
    cache = OUT / "metadata"
    cache.mkdir(exist_ok=True, parents=True)

    def query(chunk):
        key = hashlib.sha256("|".join(chunk).encode()).hexdigest()[:18]
        path = cache / (key + ".json")
        if not path.exists():
            params = {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "prop": "imageinfo|revisions",
                "iiprop": "metadata|extmetadata",
                "iiextmetadatafilter": "GPSLatitude|GPSLongitude|GPSImgDirection|GPSImgDirectionRef",
                "rvslots": "main",
                "rvprop": "content",
                "titles": "|".join(chunk),
            }
            for attempt in range(3):
                r = requests.get(
                    API,
                    params=params,
                    headers={
                        "User-Agent": "Worldblox CS180 research (Berkeley educational study; Commons metadata)"
                    },
                    timeout=35,
                )
                if r.status_code != 429:
                    break
                delay = r.headers.get("Retry-After", "10")
                time.sleep(float(delay) if delay.isdecimal() else 10)
            r.raise_for_status()
            source = r.json()
            time.sleep(0.5)
            if "query" not in source:
                raise ValueError(source.get("error"))
            path.write_bytes(r.content)
        result = {}
        for pg in json.loads(path.read_bytes())["query"]["pages"]:
            title = pg["title"]
            if title not in inventory:
                continue
            im = (pg.get("imageinfo") or [{}])[0]
            ex = im.get("extmetadata") or {}
            raw = {
                v["name"]: v["value"]
                for v in im.get("metadata", [])
                if v["name"] in FIELDS
            }
            body = (
                (pg.get("revisions") or [{}])[0]
                .get("slots", {})
                .get("main", {})
                .get("content", "")
            )
            row = {
                "pageid": pg.get("pageid"),
                "camera_template": bool(CAMERA.search(body)),
                "object_template": bool(OBJECT.search(body)),
                "exif": raw,
                "extended": {k: v.get("value") for k, v in ex.items()},
                "batch_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            result[title] = row
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        parts = pool.map(
            query, [selected[k : k + 16] for k in range(0, len(selected), 16)]
        )
        rows = {k: v for part in parts for k, v in part.items()}
    (HERE / "commons-camera-metadata.json").write_text(
        json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n"
    )
    print(
        len(rows),
        sum(r["camera_template"] for r in rows.values()),
        sum("GPSLatitude" in r["exif"] for r in rows.values()),
        flush=True,
    )


if __name__ == "__main__":
    run()
