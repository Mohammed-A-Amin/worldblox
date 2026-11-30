"""Write the official City3D example's two inputs to a fresh directory."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import shapely
from shapely.geometry.polygon import orient

from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import GEODETIC_RADIUS, _intersects, _mercator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--experiment", type=Path, default=Path("build/experiment"))
    parser.add_argument("--smallest", action="store_true")
    args = parser.parse_args()
    split = json.loads((args.experiment / "split.json").read_text())
    grid = Grid()
    features, _, source = load_map(grid, args.cache / "osm")
    if split["source_snapshot"]["map"] != source["responses_sha256"]:
        raise ValueError("Frozen OSM snapshot changed")
    selected = sorted([(k, p) for k, p, _ in features if k in split["locked"]])
    regions = [p.buffer(4) for _, p in selected]
    hull = shapely.union_all(regions)
    shapely.prepare(hull)
    boxes = []
    for region in regions:
        w, n, e, s = region.bounds
        lon, lat = grid.lonlat(np.array([w, e]), np.array([n, s]))
        x, y = _mercator(lon, lat)
        boxes.append((x.min() - 0.2, y.min() - 0.2, x.max() + 0.2, y.max() + 0.2))
    raw = args.cache / "worldblox/survey/raw/CA_AlamedaCo_3_2021"
    cube = json.loads((raw / "ept.json").read_text())["bounds"]
    paths = sorted(
        p
        for p in (raw / "ept-data").glob("*.laz")
        if any(_intersects(p.stem, b, cube) for b in boxes)
    )

    def read(path):
        c = laspy.read(path)
        lon = np.degrees(c.x / GEODETIC_RADIUS)
        lat = np.degrees(np.arctan(np.sinh(c.y / GEODETIC_RADIUS)))
        x, z = grid.project(lon, lat)
        keep = (
            shapely.contains_xy(hull, x, z)
            & np.isin(np.asarray(c.classification), [0, 1, 2, 3, 4, 5, 6, 8, 9, 17])
            & ~np.asarray(c.withheld, dtype=bool)
        )
        return np.column_stack([x[keep], -z[keep], np.asarray(c.z)[keep]])

    with ThreadPoolExecutor(8) as pool:
        points = np.concatenate(list(pool.map(read, paths)))
    if args.smallest:
        by_area = sorted(selected, key=lambda f: (f[1].area, f[0]))
        selected = [
            next(
                (k, p)
                for k, p in by_area
                if shapely.contains_xy(p, points[:, 0], -points[:, 1]).sum() >= 40
            )
        ]
        points = points[
            shapely.contains_xy(selected[0][1].buffer(4), points[:, 0], -points[:, 1])
        ]
    keys = np.floor(points / 0.45).astype("i4")
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    centroids = np.column_stack(
        [np.bincount(inverse, weights=points[:, i]) / counts for i in range(3)]
    )
    # An OBJ face represents one complete polyline footprint in the upstream CLI.
    vertices = []
    faces = []
    for _, p in selected:
        if p.interiors:
            raise ValueError("This comparator requires simple footprints")
        coords = list(orient(p, sign=-1).exterior.coords)[:-1]
        start = len(vertices) + 1
        faces.append("f " + " ".join(str(i) for i in range(start, start + len(coords))))
        vertices.extend(f"v {x:.5f} {-z:.5f} 0" for x, z in coords)
    args.out.mkdir(parents=True, exist_ok=False)
    prefix = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(centroids)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    (args.out / "002.ply").write_bytes(
        prefix.encode() + centroids.astype("<f4").tobytes()
    )
    (args.out / "002_footprint.obj").write_text("\n".join(vertices + faces) + "\n")
    print(
        json.dumps(
            {
                "features": [k for k, p in selected],
                "raw_returns": len(points),
                "voxel_centroids": len(centroids),
                "primary_ept_files": len(paths),
            }
        )
    )


if __name__ == "__main__":
    main()
