"""Prepare blinded evaluation chips from an independent 2020 city aerial acquisition."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from paths import HERE, OUT, Grid, REGIONS

URL = "https://gis.cityofberkeley.info/arcgis3/rest/services/Imagery/ORTHOPHOTO_2020_3in/ImageServer"
TO_NATIVE = Transformer.from_crs(4326, 2227, always_xy=True)
SCALE = 22
W = 352
H = 176


def chip(station, source_url=URL, target_folder=None):
    region = station["region"]
    key = region + "-" + station["id"]
    folder = target_folder or OUT / (
        "reference-marina" if region == "marina" else "reference"
    )
    folder.mkdir(exist_ok=True)
    path = folder / (key + ".tif")
    g = Grid(REGIONS[region])
    p = np.array(station["p"])
    along = np.array(station["along"])
    normal = np.array([-along[1], along[0]])
    nx, ny = TO_NATIVE.transform(*g.lonlat(*p))
    bbox = [nx - 44, ny - 44, nx + 44, ny + 44]
    params = {
        "bbox": ",".join(f"{v:.6f}" for v in bbox),
        "bboxSR": 2227,
        "imageSR": 2227,
        "size": "352,352",
        "format": "tiff",
        "interpolation": "RSP_BilinearInterpolation",
        "adjustAspectRatio": "false",
        "f": "image",
    }
    if not (path.exists()):
        response = requests.get(source_url + "/exportImage", params=params, timeout=45)
        response.raise_for_status()
        with Image.open(io.BytesIO(response.content)) as im:
            if im.size != (352, 352):
                raise ValueError(f"Bad reference shape for {key}")
        path.write_bytes(response.content)
    with Image.open(path) as im:
        step = im.tag_v2[33550]
        tie = im.tag_v2[33922]
        img = np.asarray(im.convert("RGB"))
    u, v = np.meshgrid(
        (np.arange(W) + 0.5 - W / 2) / SCALE, (np.arange(H) + 0.5 - H / 2) / SCALE
    )
    xy = p + u[:, :, None] * normal + v[:, :, None] * along
    x, y = TO_NATIVE.transform(*g.lonlat(xy[:, :, 0], xy[:, :, 1]))
    coords = [(tie[4] - y) / step[1] - 0.5, (x - tie[3]) / step[0] - 0.5]
    data = np.stack(
        [map_coordinates(img[:, :, k], coords, order=1) for k in range(3)], axis=-1
    )
    out = Image.fromarray(data)
    out.save(folder / (key + ".png"))
    return {
        "id": station["id"],
        "region": region,
        "tif_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_ft": list(step[:2]),
        "center_m": p.tolist(),
        "along": along.tolist(),
        "bbox_2227_ft": bbox,
    }


def sheets(rows, target_folder=None):
    folder = target_folder or OUT / (
        "reference-marina" if rows[0]["region"] == "marina" else "reference"
    )
    # Bracket the horizontal evaluation row at the side margins. Mark ticks outside imagery.
    for start in range(0, len(rows), 8):
        subset = rows[start : start + 8]
        sheet = Image.new("RGB", (2 * (W + 12), 4 * (H + 43)), (24, 25, 26))
        d = ImageDraw.Draw(sheet)
        for j, r in enumerate(subset):
            x = (j % 2) * (W + 12) + 5
            y = (j // 2) * (H + 43) + 18
            tile = Image.open(folder / (r["region"] + "-" + r["id"] + ".png"))
            sheet.paste(tile, (x, y))
            d.text((x, y - 16), f"{start + j:02d}", fill="white")
            for dist in range(-8, 9):
                px = x + W // 2 + dist * SCALE
                d.line((px, y + H, px, y + H + 4), fill="white")
                if dist % 2 == 0:
                    d.text((px - 4, y + H + 5), str(dist), fill="white")
            for dist in range(-7, 8):
                px = x + W // 2 + dist * SCALE
                yy = y + H // 2
                fill = (
                    "magenta" if dist == 0 else ("yellow" if dist % 2 == 0 else "white")
                )
                d.line((px, yy - 9, px, yy - 6), fill=fill)
                d.line((px, yy + 6, px, yy + 9), fill=fill)
            for xx in (x, x + W - 1):
                d.line(
                    (xx - 4, y + H // 2, xx + 4, y + H // 2), fill="magenta", width=2
                )
        sheet.save(folder / f"sheet-{start:02d}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", choices=[*REGIONS, "both"], default="both")
    opt = p.parse_args()
    sample = []
    for name in ("campus", "ohlone") if opt.region == "both" else [opt.region]:
        sample.extend(json.loads((OUT / (name + "-sample.json")).read_bytes()))
    sample.sort(
        key=lambda v: hashlib.sha256(
            ("blind-width-label/" + v["region"] + v["id"]).encode()
        ).hexdigest()
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(chip, sample))
    sheets(records)
    (
        HERE
        / (
            "marina-reference-manifest.json"
            if opt.region == "marina"
            else "reference-manifest.json"
        )
    ).write_text(
        json.dumps(
            {
                "source": URL,
                "grid": "0.25 nominal survey feet per source pixel; 22 display pixels/m; horizontal positive distance follows left normal of OSM way in local east/south coordinates",
                "stations": records,
            },
            indent=1,
        )
        + "\n"
    )
    print("blinded chips", len(records), flush=True)
