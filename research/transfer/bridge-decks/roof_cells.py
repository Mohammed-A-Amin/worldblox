"""Prepare metric median cells from a projected, classified native solver input."""

from pathlib import Path
import json, sys, hashlib
import laspy
import numpy as np
import shapely
from scipy.spatial import cKDTree
from pyproj import Transformer
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def prepare(base, guides, out):
    out.mkdir(exist_ok=False, parents=True)
    g = Grid(json.loads((base / "manifest.json").read_bytes())["bounds_wsen"])
    shapes, _, src = load_map(g, Path(".cache/osm"))
    run = json.loads((guides / "run.json").read_bytes())
    assert run["construction_snapshot"]["map"] == src["responses_sha256"]
    cloud = laspy.read(guides / "reduced.laz")
    keep = np.asarray(cloud.classification) == 6
    assert keep.sum() == run["inputs"]["class_6_inferred_roof_cells"]
    crs = (
        cloud.header.parse_crs()
        or json.loads((guides / "footprints.geojson").read_bytes())["crs"][
            "properties"
        ]["name"]
    )
    to_geo = Transformer.from_crs(crs, 4326, always_xy=True)
    xy = np.column_stack(
        g.project(
            *to_geo.transform(np.asarray(cloud.x)[keep], np.asarray(cloud.y)[keep])
        )
    )
    z = np.asarray(cloud.z)[keep]
    tree = cKDTree(xy)
    groups = {}
    for fid, poly, _ in shapes:
        lo, hi = np.array(poly.bounds).reshape(2, 2)
        ids = np.array(
            tree.query_ball_point((hi + lo) / 2, np.linalg.norm(hi - lo) / 2 + 0.1),
            dtype=int,
        )
        ids = ids[shapely.contains_xy(poly.buffer(-0.2), *xy[ids].T)]
        if len(ids) < 40:
            continue
        cells = np.floor(xy[ids])
        _, idx = np.unique(cells, axis=0, return_inverse=True)
        order = np.argsort(idx)
        rows = []
        for group in np.split(order, np.flatnonzero(np.diff(idx[order])) + 1):
            take = ids[group]
            if len(take) >= 3:
                rows.append([*np.median(xy[take], axis=0), np.median(z[take])])
        if rows:
            groups[fid] = np.array(rows, dtype=np.float32)
    path = out / "cells.npz"
    np.savez_compressed(path, **groups)

    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    receipt = dict(
        bounds=g.bounds,
        construction_snapshot=run["construction_snapshot"],
        cells_sha256=digest(path),
        source_sha256=digest(guides / "reduced.laz"),
        guide_run_sha256=digest(guides / "run.json"),
        classification="Screened primary last/single returns labeled class 6 for the native solver, aggregated by metre cell",
    )
    (out / "source.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
