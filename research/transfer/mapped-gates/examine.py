"""Extract signed, route-aligned cross sections at a mapped gate, from each survey."""

import json
from pathlib import Path
import sys
import hashlib
import numpy as np
from shapely.geometry import Point

from worldblox.grid import Grid
from worldblox.mapdata import load_map

sys.path.append(str(Path(__file__).resolve().parents[1] / "return-roofs"))
from returns_fit import extract


def gather(package, node, output):
    m = json.loads((package / "manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    sources = json.loads((package / "sources.json").read_bytes())["map"][
        "responses_sha256"
    ]
    tags = None
    for url, digest in sources.items():
        cache = Path(
            ".cache/osm", hashlib.sha256(url.encode()).hexdigest()[:24] + ".json"
        )
        data = cache.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Map checksum mismatch")
        for o in json.loads(data)["elements"]:
            if o["type"] == "node" and o["id"] == node:
                tags = o
    if not tags or tags.get("tags", {}).get("man_made") != "gate":
        raise ValueError("No mapped gate")
    center = np.array(grid.project(tags["lon"], tags["lat"]))
    pt = Point(center)
    _, sc, _ = load_map(grid, Path(".cache/osm"))
    ways = [
        f
        for f in sc.features
        if f.centerline is not None
        and f.kind == "road"
        and f.centerline.distance(pt) < 1
        and f.tags.get("highway") in ("pedestrian", "footway", "path")
    ]
    ref = max(ways, key=lambda f: f.geometry.area / f.centerline.length)
    line = ref.centerline
    along = line.project(pt)
    axis = np.subtract(
        line.interpolate(min(line.length, along + 3)).coords[0],
        line.interpolate(max(0, along - 3)).coords[0],
    )
    axis /= np.linalg.norm(axis)
    cross = np.array([-axis[1], axis[0]])
    info = dict(
        center=center.tolist(),
        axis=axis.tolist(),
        cross=cross.tolist(),
        route=ref.id,
        node=node,
    )
    for flight, key in [
        ("CA_AlamedaCo_3_2021", "primary"),
        ("USGS_LPC_CA_NoCAL_Wildfires_B5b_2018", "older"),
    ]:
        for cls, category in [((1, 6), "surface"), ((2,), "ground")]:
            cloud = extract(grid, pt.buffer(16), flight, classes=cls)
            delta = cloud[:, :2] - center
            np.save(
                output / f"{key}-{category}.npy",
                np.c_[delta @ cross, delta @ axis, cloud[:, 2:]],
            )
    (output / "frame.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    gather(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
