"""Read pedestrian surface elevations across the threshold of every exported entrance."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

PAVING = {"brick", "concrete", "asphalt", "pavers", "gravel", "wood"}


def run(folder, offsets=(.08,)):
    m = json.loads((folder/"manifest.json").read_bytes())
    origin = np.asarray(m["assembled_origin_east_up_south_m"])
    grid = Grid(m["bounds_wsen"], m["tile_size_m"])
    _, scenery, _ = load_map(grid, Path(".cache/osm"), path_entries=True)
    scene = trimesh.load_scene(folder/"campus.glb", process=False)
    doors = {d.node:d for ds in scenery.entrances.values() for d in ds}
    rows, points = [], []
    for feature in m["features"]:
        for p in feature["pieces"]:
            for kind in ("mapped_doors", "mapped_access_points"):
                for r in p.get(kind, []):
                    d = doors[r["osm_node"]]
                    for offset in offsets:
                        line = d.origin + offset*d.normal + np.outer(np.linspace(-.45,.45,5)*d.width, d.axis)
                        points.extend(line)
                    rows.append(dict(node=d.node, building=feature["id"], name=feature["name"], kind=kind,
                                     threshold=r["threshold_elevation_m"]))
    xy = np.asarray(points)
    hits = np.full(len(xy), np.nan)
    for node in scene.graph.nodes_geometry:
        parts = node.rsplit("_",2)
        if len(parts)!=3 or parts[-2] not in PAVING or not parts[-1].isdigit():
            continue
        geom = _world_mesh(scene,[node],origin)
        lo,hi = geom.bounds[:,[0,2]]
        mask = ((xy>=lo)&(xy<=hi)).all(axis=1)
        if mask.any():
            hits[mask] = np.fmax(hits[mask],mesh_heights(geom,xy[mask]))
    for row, h in zip(rows, hits.reshape(-1,5*len(offsets))):
        row["paving_m"] = [float(v) if np.isfinite(v) else None for v in h]
    return dict(source=m['assembly_sha256'],rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("export",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--offsets", type=float, nargs="+", default=[.08])
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.export, args.offsets),indent=2)+"\n")
