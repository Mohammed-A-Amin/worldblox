"""Sample both delivered meshes in regional X-east/Y-elevation/Z-south coordinates.
Run from the project root using PYTHONPATH=. and the Worldblox Python environment.
The native experiment manifest supplies the X,Y,Z GLB translation in that frame.
"""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import trimesh

from worldblox.buildings import _lattice
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.street_review import verified_file
from worldblox.survey import prepare_survey


def scene_mesh(scene, names, origin):
    bodies = []
    for name in names:
        transform, geom = scene.graph[name]
        part = scene.geometry[geom].copy()
        part.apply_transform(transform)
        part.apply_translation(origin)
        bodies.append(part)
    if not bodies:
        raise ValueError("Empty mesh selection")
    return trimesh.util.concatenate(bodies)


def stats(h, target, mask):
    err = h[mask] - target[mask]
    return (
        {
            "points": len(err),
            "median_absolute_error_m": float(np.median(np.abs(err))),
            "p90_absolute_error_m": float(np.quantile(np.abs(err), 0.90)),
            "mean_absolute_error_m": float(np.mean(np.abs(err))),
            "median_signed_error_m": float(np.median(err)),
        }
        if len(err)
        else {"points": 0}
    )


parser = argparse.ArgumentParser()
parser.add_argument(
    "--worldblox", type=Path, default=Path("build/berkeley-walking-scale")
)
parser.add_argument("--roofer-dir", type=Path, default=Path("build/roofer-south-hall"))
parser.add_argument("--cache", type=Path, default=Path(".cache"))
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((args.worldblox / "manifest.json").read_bytes())
src = json.loads((args.worldblox / "sources.json").read_bytes())
grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
survey = prepare_survey(grid, args.cache / "worldblox")
features, _, map_source = load_map(grid, args.cache / "osm")
if src["map"]["responses_sha256"] != map_source["responses_sha256"] or any(
    survey.provenance[k]["snapshot_manifest_sha256"]
    != src["survey"][k]["snapshot_manifest_sha256"]
    for k in ("primary_lidar", "evaluation_only_lidar")
):
    raise ValueError("Pinned source lineage changed")
fid = "w24024509"
footprint = next(p for f, p, _ in features if f == fid)
owner = next(f["owner"] for f in manifest["features"] if f["id"] == fid)
entry = next(t for t in manifest["tiles"] if t["id"] == owner)
raw = verified_file(args.worldblox / entry["glb"], entry["sha256"])
tile = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
west, north, _, _ = entry["bounds_east_south_m"]
origin = [west, manifest["assembled_origin_east_up_south_m"][1], north]
names = [
    n
    for n in tile.graph.nodes_geometry
    if n.startswith(owner + "_" + fid + "_") and n.endswith("_building")
]
wb = scene_mesh(tile, names, origin)

# Fix the sampling protocol before any competitor output. Direct overlapping ground
# returns in a near-footprint annulus set the vertical offset independent of roofs.
checks = _lattice(footprint.buffer(10).difference(footprint.buffer(1)), 3.0)
offsets = survey.reference_ground(*checks.T) - survey.observed_ground(*checks.T)
offsets = offsets[np.isfinite(offsets)]
offset = np.median(offsets)
mad = np.median(np.abs(offsets - offset))
if len(offsets) < 10 or abs(offset) > 1 or mad > 0.5:
    raise ValueError("Insufficient stable local ground for a cross-flight grade")
xy = _lattice(footprint, 2.5)
raw_reference = survey.reference_surface(*xy.T)
good = np.isfinite(raw_reference) & (
    raw_reference - offset > survey.ground(*xy.T) + 1.4
)
xy, truth = xy[good], raw_reference[good] - offset
worldblox = mesh_heights(wb, xy)
provenance = {
    k: src["survey"][k]["dataset"] for k in ("primary_lidar", "evaluation_only_lidar")
}
summary = {
    "feature_id": fid,
    "name": "South Hall",
    "protocol": "Fixed 2.5 m footprint-interior lattice. Older first-return surface adjusted by the median local ground offset. Excludes points less than 1.4 m above modeled terrain. Common ray hits for paired comparisons. First airborne surfaces can contain foliage, attachments or differences between dates.",
    "datasets": provenance,
    "survey_snapshot_hashes": {
        k: src["survey"][k]["snapshot_manifest_sha256"] for k in provenance
    },
    "reference_target_count": len(truth),
    "ground_pair_count": len(offsets),
    "older_minus_newer_ground_m": float(offset),
    "ground_difference_mad_m": float(mad),
    "worldblox_source_tile": entry["glb"],
    "worldblox_tile_sha256": entry["sha256"],
    "worldblox_geometry_names": names,
    "worldblox_triangles": len(wb.faces),
    "worldblox_upward_triangles": int((wb.face_normals[:, 1] > 1e-8).sum()),
    "worldblox_points_hit": int(np.isfinite(worldblox).sum()),
    "worldblox_grade_all_own_hits": stats(worldblox, truth, np.isfinite(worldblox)),
}

roofer_path = args.roofer_dir / "south-hall-roofer.glb"
run = json.loads((args.roofer_dir / "run.json").read_bytes())
if run["feature"] != fid:
    raise ValueError("Unexpected Roofer feature")
raw = verified_file(roofer_path, run["glb"]["sha256"])
roofer_origin = run["glb"]["regional_origin_east_up_south_m"]
roofer_scene = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
native = scene_mesh(roofer_scene, roofer_scene.graph.nodes_geometry, roofer_origin)
roofer = mesh_heights(native, xy)
both = np.isfinite(roofer) & np.isfinite(worldblox)
summary.update(
    {
        "status": "paired",
        "roofer_glb": roofer_path.name,
        "roofer_glb_sha256": sha256(raw).hexdigest(),
        "roofer_origin_east_up_south_m": roofer_origin,
        "roofer_triangles": len(native.faces),
        "roofer_upward_triangles": int((native.face_normals[:, 1] > 1e-8).sum()),
        "roofer_points_hit": int(np.isfinite(roofer).sum()),
        "paired_points": int(both.sum()),
        "paired_coverage": float(both.mean()),
        "worldblox_paired": stats(worldblox, truth, both),
        "roofer_paired": stats(roofer, truth, both),
    }
)
write_json(out / "paired-results.json", summary)
with (out / "paired-samples.csv").open("w") as f:
    np.savetxt(
        f,
        np.column_stack((xy, truth, worldblox, roofer)),
        fmt="%.6f",
        delimiter=",",
        header="east_m,south_m,earlier_surface_aligned_m,worldblox_m,roofer_m",
        comments="",
    )
print(
    json.dumps(
        {k: summary[k] for k in ("paired_points", "worldblox_paired", "roofer_paired")},
        indent=2,
    )
)
