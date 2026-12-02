"""Probe every mapped hedge in the assembled GLB against its expected terrain-relative top."""
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

from worldblox.grid import Grid
from worldblox.mapdata import _measure, load_map
from worldblox.terrain import TerrainFaces
from waste_baskets import read_heights


def grade(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    grid = Grid(manifest["bounds_wsen"])
    _, scene, _ = load_map(grid, Path(".cache/osm"))
    points = []
    for f in scene.features:
        if f.kind == "hedge":
            p = f.geometry.intersection(grid.polygon).representative_point()
            points.append((f.id, p, _measure(f.tags.get("height"), 1.2)))
    xy = np.array([p.coords[0] for _, p, _ in points])
    actual = read_heights(folder, xy, {"hedges"})
    expected = np.full(len(xy), np.nan)
    for row in manifest["tiles"]:
        bounds = row["bounds_east_south_m"]
        keep = np.array([box(*bounds).covers(p) for _, p, _ in points])
        if keep.any():
            terrain = TerrainFaces(bounds, np.load(folder / "terrain" / (row["id"]+".npy")))
            expected[keep] = terrain.height(xy[keep]) + np.array([h for _, _, h in points])[keep]
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    return {"features": len(points), "within_2cm": int((abs(actual-expected)<.02).sum()),
            "largest_error_m": float(max(abs(actual-expected)))}


if __name__ == "__main__":
    print(json.dumps({Path(arg).name: grade(Path(arg)) for arg in sys.argv[1:]}, indent=2))
