"""Read back the exported pier undersides and adjacent tile surfaces at 10 cm spacing."""

import json, re, sys
from pathlib import Path
import numpy as np
import trimesh
from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from shapely.geometry import box


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    sc = trimesh.load_scene(folder / "campus.glb", process=False)
    (member,) = [n for n in sc.graph.nodes_geometry if "_mapped_gate_" in n]
    gate = _world_mesh(sc, [member], origin)
    bounds = gate.bounds[:, [0, 2]]
    tiles = [
        t.key
        for t in Grid(manifest["bounds_wsen"]).tiles()
        if t.polygon.intersects(box(*bounds.ravel()))
    ]
    layers = [
        n
        for n in sc.graph.nodes_geometry
        if n[:7] in tiles
        and re.search(r"_(ground|(asphalt|concrete|pavers|brick|grass|gravel)_\d+)$", n)
    ]
    surf = _world_mesh(sc, layers, origin)
    xy = np.stack(
        np.meshgrid(*[np.arange(lo + 0.037, hi, 0.1) for lo, hi in bounds.T]), axis=-1
    ).reshape(-1, 2)
    floor = mesh_heights(surf, xy)
    rays = np.c_[xy[:, 0], np.full(len(xy), gate.bounds[0, 1] - 2), xy[:, 1]]
    hits, idx, _ = gate.ray.intersects_location(
        rays, np.tile([0, 1, 0], (len(rays), 1)), multiple_hits=False
    )
    keep = (hits[:, 1] < gate.bounds[0, 1] + 1) & np.isfinite(floor[idx])
    gap = hits[keep, 1] - floor[idx[keep]]
    return dict(
        package=folder.name,
        samples=len(gap),
        above_5cm=int(sum(gap > 0.05)),
        max_gap_m=float(gap.max()),
        max_penetration_m=float(-gap.min()),
    )


if __name__ == "__main__":
    print(json.dumps([check(Path(p)) for p in sys.argv[1:]], indent=2))
