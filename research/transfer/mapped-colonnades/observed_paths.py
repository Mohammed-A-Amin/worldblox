"""Export and hold out one flight when testing elevated, observed approach ribbons."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map


def run(folder, records, output, primary, holdout):
    m = json.loads((folder / "manifest.json").read_bytes())
    grid = Grid(m["bounds_wsen"])
    _, scenery, _ = load_map(grid, Path(".cache/osm"), building_passages=True)
    features = {f.id: f for f in scenery.features}
    assembled = trimesh.Scene()
    origin = np.asarray(m["assembled_origin_east_up_south_m"])
    checks = []
    for end in records:
        for fid in sorted({s["way"] for s in end["samples"]}):
            f = features[fid]
            if f.kind != "road" or f.tags.get("highway") != "footway":
                continue
            rows = [s for s in end["samples"] if s["way"] == fid]
            usable = [s[primary]["count"] >= 12 and s["paving_or_ground_m"] is not None
                      and s[primary]["median_m"] - s["paving_or_ground_m"] > .5 for s in rows]
            runs = np.split(np.flatnonzero(usable), np.where(np.diff(np.flatnonzero(usable)) != 1)[0] + 1)
            for indices in runs:
                if len(indices) < 4:
                    continue
                samples = [rows[i] for i in indices]
                stations = np.array([s["station_m"] for s in samples])
                levels = np.array([s[primary]["median_m"] for s in samples])
                if np.max(abs(np.diff(levels) / np.diff(stations))) > .12:
                    continue
                axis = f.centerline
                half_width = f.geometry.area / (2 * axis.length)
                centers = np.array([axis.interpolate(s).coords[0] for s in stations])
                tangents = np.gradient(centers, axis=0)
                sides = tangents[:, ::-1] * [-1, 1]
                sides *= half_width / np.linalg.norm(sides, axis=1)[:, None]
                rings = []
                faces = []
                for i, (c, side, level) in enumerate(zip(centers, sides, levels)):
                    for point, y in ((c-side, level), (c+side, level),
                                     (c+side, level-.10), (c-side, level-.10)):
                        rings.append([point[0], y, point[1]])
                    if i:
                        for j in range(4):
                            a = (i-1)*4+j
                            b = (i-1)*4+(j+1)%4
                            faces.extend([[a,b,b+4],[a,b+4,a+4]])
                last = (len(centers)-1)*4
                faces.extend([[0,2,1],[0,3,2],[last,last+1,last+2],[last,last+2,last+3]])
                solid = trimesh.Trimesh(np.asarray(rings)-origin, faces, process=False)
                if solid.volume < 0:
                    solid.invert()
                name = f'{end["gallery"]}_{end["endpoint"]}_{fid}_{indices[0]}'
                assembled.add_geometry(solid, node_name=name, geom_name=name)
                checks.append((name, axis, samples))
    if not checks:
        return []
    assembled.export(output)
    exported = trimesh.load_scene(output, process=False)
    result = []
    for name, axis, samples in checks:
        geom = exported.geometry[exported.graph[name][1]].copy()
        geom.apply_translation(origin)
        # Exclude edge probes where quantization can put a ray just outside the ribbon.
        items = [s for s in samples[1:-1] if s[holdout]["count"] >= 2]
        if not items:
            continue
        points = [axis.interpolate(s["station_m"]).coords[0] for s in items]
        predicted = mesh_heights(geom, np.array(points))
        reference = np.array([s[holdout]["median_m"] for s in items])
        assert np.isfinite(predicted).all() and geom.is_volume
        before = np.array([s["paving_or_ground_m"] for s in items])
        result.append(dict(node=name, probes=len(items), mesh_faces=len(geom.faces),
                           baseline_mae_m=float(abs(before-reference).mean()),
                           proposed_mae_m=float(abs(predicted-reference).mean())))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "trace", "mesh", "grade"):
        p.add_argument(key, type=Path)
    p.add_argument("primary")
    p.add_argument("holdout")
    a = p.parse_args()
    result = run(a.folder, json.loads(a.trace.read_bytes()), a.mesh, a.primary, a.holdout)
    a.grade.write_text(json.dumps(result, indent=2) + "\n")
