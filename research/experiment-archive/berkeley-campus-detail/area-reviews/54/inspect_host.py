"""Inspect the exact campus payload and transform Doe triangles to wall coordinates."""
import numpy as np

from benchmark_native import geometry_columns, load_place, once, read
from survey import EDGE, NATIVE

FEATURE = "r21101411"
OUT = np.array(EDGE["outward"])
AXIS = np.array(EDGE["axis"])
START = np.array(EDGE["start"])


def wall(points):
    east_south = points[..., [0, 2]] - START
    return np.stack((east_south @ AXIS, points[..., 1], east_south @ OUT), axis=-1)


def host():
    place = once(NATIVE)
    payload, placement_data, blobs, _, _ = load_place(place)
    geom = read(NATIVE / "Rebuilt/geometry/manifest.json")
    scale = payload["metersPerStud"]
    assert geom["meters_per_stud"] == scale == .28
    origin = np.array(geom["assembled_origin_east_up_south_m"])
    placements = [
        p for p in placement_data["modules"]
        if p.get("feature") == FEATURE or FEATURE in p.get("wall", "")
    ]
    nodes = {}
    kits = {}
    for part in payload["meshes"]:
        name = part["node"]
        if FEATURE in name or name in {"Kit-" + p["kit"] for p in placements}:
            points = (geometry_columns(part, blobs[part["key"]])[0].astype(float) + part["center"]) * scale
            if FEATURE in name:
                nodes.setdefault(name, []).append((part["key"], wall(points + origin)))
            else:
                kits.setdefault(name[4:], []).append(points)
    return place, scale, origin, nodes, placements, kits


if __name__ == "__main__":
    _, _, _, nodes, placements, _ = host()
    for name, parts in nodes.items():
        ts = np.concatenate([tri for _,tri in parts])
        sub = ts[(ts[:,:,0].min(axis=1) < 39) & (ts[:,:,0].max(axis=1) > 30)
                 & (ts[:,:,2].max(axis=1) > -.9) & (ts[:,:,1].min(axis=1) < 102)]
        print(name, len(sub), sorted(set(np.round(sub[:,:,2].ravel(),2)))[:90])
    print(len(placements))
    print([p for p in placements if 28 < wall(np.asarray(p["xyz"])+np.array(read(NATIVE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"]))[0] < 40][:25])
