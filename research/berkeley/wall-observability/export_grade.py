"""Measure the exported building envelope at cells observed in an independent flight."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

from worldblox.campus_building_grade import _world_mesh, feature_nodes

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def outer_face_depths(mesh, edge, sites):
    """Intersect outward-normal rays with exported triangles over a +/-3 m strip."""
    faces = mesh.triangles
    horizontal = faces[:, :, [0, 2]] - edge["start"]
    along = horizontal @ edge["axis"]
    height = faces[:, :, 1]
    depth = horizontal @ edge["outward"]
    select = ((along.max(axis=1) >= sites[:, 0].min()) &
              (along.min(axis=1) <= sites[:, 0].max()) &
              (height.max(axis=1) >= sites[:, 1].min()) &
              (height.min(axis=1) <= sites[:, 1].max()) &
              (depth.max(axis=1) >= -3) & (depth.min(axis=1) <= 3))
    along, height, depth = along[select], height[select], depth[select]
    a, b = along[:, 1] - along[:, 0], along[:, 2] - along[:, 0]
    c, d = height[:, 1] - height[:, 0], height[:, 2] - height[:, 0]
    determinant = a*d - b*c
    valid = abs(determinant) > 1e-9
    result = []
    for s, h in sites:
        ds, dh = s - along[:, 0], h - height[:, 0]
        u = np.divide(ds*d - dh*b, determinant, where=valid, out=np.zeros_like(ds))
        v = np.divide(dh*a - ds*c, determinant, where=valid, out=np.zeros_like(ds))
        inside = valid & (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7)
        z = depth[:, 0] + u*(depth[:, 1]-depth[:, 0]) + v*(depth[:, 2]-depth[:, 0])
        hits = z[inside & (abs(z) <= 3)]
        result.append(max(hits) if hits.size else np.nan)
    return np.array(result)


def position(plane, along):
    return plane["offset_m"] + (along - plane["mid_m"]) * plane["slope"]


def metrics(values):
    return {"count": len(values), **({"mae_m": float(np.mean(values)),
            "p90_m": float(np.quantile(values, .90))} if len(values) else {})}


def run(export):
    manifest = load(export / "manifest.json")
    path = export / "campus.glb"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest["assembly_sha256"]
    scene = trimesh.load_scene(path, process=False)
    names = feature_nodes(scene, manifest["features"], None)
    source = load(HERE / "primary_lidar-planes.json")["results"]
    reference = load(HERE / "evaluation_only_lidar-planes.json")["results"]
    edges = load(HERE / "cross-flight.json")
    totals = defaultdict(list)
    records = {}
    attempted = 0
    for edge in edges:
        key = edge["id"]
        ref, primary = reference[key], source[key]
        if ref["status"] != "measured" or edge["family"] != "ordinary":
            continue
        cells = ref["occupied_1m_along_absolute_navd88"]
        sites = np.array(cells, dtype=float) + .5
        attempted += len(sites)
        nodes = [n for member in edge["members"] for n in names[member]]
        actual = outer_face_depths(_world_mesh(scene, nodes, manifest["assembled_origin_east_up_south_m"]), edge, sites) if nodes else np.full(len(sites), np.nan)
        truth = position(ref, sites[:, 0])
        matched = np.isfinite(actual)
        errors = abs(actual[matched] - truth[matched])
        totals["export_all_hits"].extend(errors)
        entry = {"eligible_cells": len(sites), "export": metrics(errors)}
        if primary["status"] == "measured":
            support = set(map(tuple, primary["occupied_1m_along_absolute_navd88"]))
            paired = matched & np.array([tuple(cell) in support for cell in cells])
            cur = abs(actual[paired] - truth[paired])
            pred = abs(position(primary, sites[paired, 0]) - truth[paired])
            totals["export_shared"].extend(cur)
            totals["plane_prediction_shared"].extend(pred)
            entry.update(export_shared=metrics(cur), plane_prediction_shared=metrics(pred))
        records[key] = entry
    return {"assembly_sha256": digest, "ordinary_independent_edges": len(records),
            "eligible_cells": attempted, "scores": {k: metrics(v) for k,v in totals.items()},
            "interpretation": "1 m occupied cell centers on independently fitted wall planes. First outward hit within +/-3 m among the mapped building parts. A shared-cell primary-plane prediction is a geometry target, not an edited or rendered mesh. Each cell is weighted equally.",
            "edges": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.export), indent=2) + "\n")
