"""Fetch one municipal orthophoto chip and resample it into the control-mark coordinate frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import requests
from fetch import ROOT
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from worldblox.grid import Grid


def turn(values, reg):
    """Columns advance to the camera's right and rows advance away from the mapped facade."""
    y, x = np.mgrid[:520, :920]
    axes = np.array(reg["world_axes"])
    xyz = (
        np.array(reg["world_origin"])
        + (x - 460)[:, :, None] * 0.05 * axes[0]
        + (y - 60)[:, :, None] * 0.05 * axes[2]
    )
    sx = ((xyz[:, :, 0] - 405) / 0.075 - 0.5).astype("float32")
    sz = ((xyz[:, :, 2] - 203) / 0.075 - 0.5).astype("float32")
    return cv2.remap(values, sx, sz, cv2.INTER_LINEAR)


def run(year):
    z, x = np.mgrid[:800, :800]
    local_x, local_z = 405 + (x + 0.5) * 0.075, 203 + (z + 0.5) * 0.075
    lon, lat = Grid().lonlat(local_x, local_z)
    tx, ty = Transformer.from_crs(4326, 2227, always_xy=True).transform(lon, lat)
    box = [tx.min() - 2, ty.min() - 2, tx.max() + 2, ty.max() + 2]
    resolution = "4in" if year == "2014" else "3in"
    url = f"https://gis.cityofberkeley.info/arcgis3/rest/services/Imagery/ORTHOPHOTO_{year}_{resolution}/ImageServer/exportImage"
    tif = ROOT / f"ortho{year}.tif"
    if not tif.exists():
        params = {
            "bbox": ",".join(map(str, box)),
            "bboxSR": 2227,
            "imageSR": 2227,
            "size": "900,900",
            "format": "tiff",
            "f": "image",
        }
        response = requests.get(url, params=params, timeout=45)
        response.raise_for_status()
        tif.write_bytes(response.content)
    with rasterio.open(tif) as dataset:
        pix_x, pix_y = (~dataset.transform) * (tx, ty)
        data = np.stack(
            [
                map_coordinates(b, [pix_y - 0.5, pix_x - 0.5], order=1)
                for b in dataset.read()[:3]
            ],
            axis=-1,
        )
    reg = json.loads(Path(__file__).with_name("construction.json").read_bytes())
    # Preserve the intermediate JPEG quantization used in the original marking session.
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(data, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75]
    )
    if not ok:
        raise ValueError("Failed to encode review chip")
    image = turn(cv2.imdecode(encoded, cv2.IMREAD_COLOR), reg)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
    cv2.imwrite(str(ROOT / f"review-{year}.jpg"), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("year", choices=["2014", "2017", "2020"])
    run(p.parse_args().year)
