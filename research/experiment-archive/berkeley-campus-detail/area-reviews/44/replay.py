"""Transplant the supported Latimer archive and test it against packed native geometry."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from audit_native_walls import streamed_values
from benchmark_native import geometry_columns, once
from worldblox.studio_preview import pack

HERE = Path(__file__).resolve().parent
BUILD = Path("build")
NATIVE = BUILD / "berkeley-campus-detail/ground-photo-final"
ARCHIVE = BUILD / "campus-latimer-north-supported"
SURVEY = BUILD / "wall-observability"
OWNER = "w24024502"
EDGE = OWNER + "-e0001"


def read(path):
    return json.loads(path.read_text())


def triangles_mesh(triangles):
    return trimesh.Trimesh(triangles.reshape(-1, 3),
                           np.arange(triangles.size // 3).reshape(-1, 3), process=False)


def decode(place, origin, matches):
    (_, payload), = streamed_values(place, {"manifest"})
    meta = json.loads(payload)
    assert meta["metersPerStud"] == .28
    entries = {row["key"]: row for row in meta["meshes"] if matches(row["node"])}
    chunks = {key: [] for key in entries}
    for (_, key, part), payload in streamed_values(place, {"Geometry"}, keys=entries):
        chunks[key].append((part, payload))
    meshes = {}
    for key, row in entries.items():
        blob = base64.b64decode("".join(value for _, value in sorted(chunks[key])), validate=True)
        points = (geometry_columns(row, blob)[0] + row["center"]) * .28 + origin
        meshes.setdefault(row["node"], []).append(points)
    return {key: np.concatenate(parts) for key, parts in meshes.items()}


def wall_coordinates(points, edge):
    plan = points[..., [0, 2]] - edge["start"]
    return np.stack((plan @ edge["axis"], points[..., 1], plan @ edge["outward"]), axis=-1)


def outward_depth(local_triangles, stations_heights):
    a, b, c = np.moveaxis(local_triangles, 1, 0)
    u = b[:, :2] - a[:, :2]
    v = c[:, :2] - a[:, :2]
    determinant = u[:, 0]*v[:, 1] - v[:, 0]*u[:, 1]
    good = abs(determinant) > 1e-9
    offsets = stations_heights[:, None] - a[good, :2]
    x, y = offsets.transpose(2, 0, 1)
    u, v, determinant = u[good], v[good], determinant[good]
    along_u = (x*v[:, 1] - y*v[:, 0]) / determinant
    along_v = (u[:, 0]*y - u[:, 1]*x) / determinant
    inside = (along_u >= -1e-6) & (along_v >= -1e-6) & (along_u + along_v <= 1.000001)
    depth = a[good, 2] + along_u*(b-a)[good, 2] + along_v*(c-a)[good, 2]
    return np.max(np.where(inside, depth, -np.inf), axis=1, initial=-np.inf)


def grade(triangles, points):
    mesh = triangles_mesh(triangles)
    distances = np.concatenate([trimesh.proximity.closest_point_naive(mesh, sample)[1]
                                for sample in np.array_split(points, 40)])
    return dict(points=len(distances), mae_m=float(distances.mean()),
                p90_m=float(np.quantile(distances, .9)), within_10cm=int((distances <= .10).sum()))


def north_placements(place):
    for _, payload in streamed_values(place, {"LocalFacadePlacements", "FacadeBatches"}):
        records = json.loads(payload)
        for row in records if isinstance(records, list) else records["modules"]:
            if row.get("wall") == OWNER + "-0-1":
                yield row


def placed_triangles(row, template, origin):
    x, y, z = np.moveaxis(template, -1, 0)
    dx, dz = row["along"]
    x = x * row.get("widthScale", 1)
    y = y * row.get("heightScale", 1)
    z = z * row.get("depthScale", 1)
    oriented = np.stack((dx*x-dz*z, y, dz*x+dx*z), axis=-1)
    return oriented + origin + row["xyz"]


def main():
    edge = read(SURVEY / "edges.json")["features"][EDGE]
    fit = read(ARCHIVE / "sources.json")["latimer_frame"]["fit"]
    archive = read(ARCHIVE / "manifest.json")
    tile = next(tile for tile in archive["tiles"] if tile["id"] == "r01_c06")
    tile_origin = np.array(archive["assembled_origin_east_up_south_m"]) + tile["translation_in_assembled_m"]
    origin = np.array(read(NATIVE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    place = once(NATIVE)
    placements = list(north_placements(place))
    kits = {"Kit-" + row["kit"] for row in placements}
    ground_names = {"r01_c06_ground", "r01_c06_pavers_7", "r02_c06_ground"}
    native = decode(place, origin, lambda name: OWNER in name or name in kits or name in ground_names)
    ground = np.concatenate([body for name, body in native.items() if name in ground_names])
    instantiated = {
        row["id"]: placed_triangles(row, native["Kit-" + row["kit"]] - origin, origin)
        for row in placements}
    native = {key: body for key, body in native.items() if OWNER in key}
    scene = trimesh.load_scene(ARCHIVE / tile["glb"], process=False)
    parts = {}
    for node in scene.graph.nodes_geometry:
        if f"{OWNER}_north_" in node:
            matrix, key = scene.graph[node]
            parts[node] = scene.geometry[key].copy().apply_transform(matrix).apply_translation(tile_origin)
    assert len(parts) == 4 and all(body.is_volume for body in parts.values())
    x, d, z, cls, first, last = np.load(SURVEY / "evaluation_only_lidar.npz")[EDGE].T
    piers = np.array(fit["measured_column_centers_m"])
    half = fit["column_width_m"] / 2
    use = ((x > piers[0]-half) & (x < piers[-1]+half) & (z > fit["levels_m"][0])
           & (z < max(fit["cap_heights_m"])) & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1))))
    plan = edge["start"] + x[use, None]*edge["axis"] + d[use, None]*edge["outward"]
    points = np.c_[plan[:, 0], z[use], plan[:, 1]]
    assert len(points) == 771
    existing = np.concatenate([body for node, body in native.items() if not node.startswith("Collision-")])
    pier_front = fit["frontal_depth_offset"] + piers * fit["frontal_depth_slope"]
    toe_stations = piers[:, None] + np.array([-half+.03, 0, half-.03])
    toe_fronts = fit["frontal_depth_offset"] + toe_stations * fit["frontal_depth_slope"]
    feet = edge["start"] + toe_stations[..., None] * edge["axis"]
    contact_xy = feet[:, :, None] + (toe_fronts[:, :, None] - [.03, .16])[..., None] * edge["outward"]
    ground_at_piers = outward_depth(ground[..., [0, 2, 1]], contact_xy.reshape(-1, 2)).reshape(-1, 6)
    assert np.isfinite(ground_at_piers).all()
    concrete_body = next(body for name, body in parts.items() if name.endswith("_concrete"))
    local_concrete = wall_coordinates(concrete_body.vertices, edge)
    source_bottom = fit["levels_m"][0]
    seated_bottoms = np.minimum(source_bottom, ground_at_piers.min(axis=1)-.01)
    for station, bottom in zip(piers, seated_bottoms, strict=True):
        sole = (abs(local_concrete[:, 0]-station) <= half+.001) & (abs(local_concrete[:, 1]-source_bottom) < .001)
        assert sole.sum() >= 4
        concrete_body.vertices[sole, 1] = bottom
    assert concrete_body.is_volume
    panels = np.concatenate([body.triangles for body in parts.values()])
    bays = (piers[:-1] + piers[1:]) / 2
    levels = np.array(fit["levels_m"][1:])
    beam_probes = np.array([(s, level-.6) for s in bays for level in levels])
    pane_probes = np.array([(s+.2, level-2.4) for s in bays for level in levels])
    # Keep ground-floor detail and both end sections. Only remove whole generic
    # modules inside the archived elevated bay envelope.
    s0, s1 = piers[0]-half, piers[-1]+half
    z0 = levels[0] - np.median(np.diff(levels))/2 - .28
    z1 = min(fit["cap_heights_m"])
    suppressed, crossing = [], []
    for key, body in instantiated.items():
        local = wall_coordinates(body, edge)
        lo = local.min(axis=(0, 1))
        hi = local.max(axis=(0, 1))
        if lo[0] >= s0 and hi[0] <= s1 and lo[1] >= z0 and hi[1] <= z1:
            suppressed.append(key)
        elif lo[0] < s1 and hi[0] > s0 and lo[1] < z1 and hi[1] > z0:
            crossing.append(key)
    remaining = [body for key, body in instantiated.items() if key not in suppressed]
    reports = {}
    for name, probes in (("beam", beam_probes), ("pane", pane_probes)):
        reports[name] = {node: [float(v) if np.isfinite(v) else None for v in
                                outward_depth(wall_coordinates(body, edge), probes)]
                         for node, body in {**native, **{n:m.triangles for n,m in parts.items()}}.items()}
    base = np.concatenate((existing, *instantiated.values()))
    proposed = np.concatenate((existing, *remaining, panels))
    grades = {"native": grade(base, points), "replay": grade(proposed, points)}
    assert grades["replay"]["mae_m"] < grades["native"]["mae_m"]
    assert grades["replay"]["p90_m"] < grades["native"]["p90_m"]

    packed_scene = trimesh.Scene()
    for name, body in parts.items():
        packed_scene.add_geometry(body.copy().apply_translation(-origin), node_name=name, geom_name=name)
    glb = HERE / "latimer-north-patch.glb"
    glb.write_bytes(packed_scene.export(file_type="glb"))
    patch = HERE / "latimer-north-patch.rbxlx"
    pack(glb, patch, meters_per_stud=.28)
    decoded = decode(patch, origin, lambda name: OWNER in name)
    max_error = max(float(np.max(np.abs(decoded[name] - body.triangles)))
                    for name, body in parts.items())
    assert max_error < .0001
    concrete = next(body for name, body in decoded.items() if name.endswith("_concrete"))
    pier_probe_heights = np.array(fit["cap_heights_m"]) - .25
    pier_centers = np.c_[piers, pier_probe_heights]
    precision = outward_depth(wall_coordinates(concrete, edge), pier_centers) - pier_front
    assert abs(precision).max() < .0001

    retained_visuals = np.concatenate((existing, *remaining))
    patch_depths = {}
    for name, probes in (("beam", beam_probes), ("pane", pane_probes)):
        old_depth = outward_depth(wall_coordinates(retained_visuals, edge), probes)
        new_depth = outward_depth(wall_coordinates(np.concatenate(list(decoded.values())), edge), probes)
        assert np.isfinite(new_depth).all()
        patch_depths[name] = dict(clear_count=int((new_depth > old_depth + .001).sum()), count=len(probes))
    assert all(row["clear_count"] == row["count"] for row in patch_depths.values())
    old_bands = next(body for name, body in native.items() if name.endswith("_surveyed_wall_bands"))
    band_local = wall_coordinates(old_bands, edge)
    samples = np.array([(s, h) for s in np.arange(39.01, 57, .05)
                        for h in np.arange(138.14, 138.37, .035)])
    old_depth = outward_depth(band_local, samples)
    new_depth = outward_depth(wall_coordinates(panels, edge), samples)
    overlap = np.isfinite(old_depth) & np.isfinite(new_depth) & (samples[:, 0] < s1)
    band_clearance = new_depth[overlap] - old_depth[overlap]
    assert len(band_clearance) and band_clearance.min() > .001
    with place.open("rb") as stream:
        place_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = {"origin_m": origin.tolist(), "archive_tile_origin_m": tile_origin.tolist(),
                "archive_tile_to_native_studs": ((tile_origin-origin)/.28).tolist(),
                "grades": grades,
                "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
                "native_place_sha256": place_digest,
                "pier_cap_front_error_m": precision.tolist(),
                "pier_front_toe_ground_elevation_m": ground_at_piers.tolist(),
                "archive_pier_bottom_m": source_bottom,
                "adjusted_pier_bottoms_m": seated_bottoms.tolist(),
                "packed_max_position_error_m": max_error,
                "patch_faces": {name: len(triangles) for name, triangles in decoded.items()},
                "visibility_probes": patch_depths,
                "north_generic_instances": len(placements),
                "suppress_placement_ids": suppressed,
                "retained_crossing_placement_ids": crossing,
                "cut_envelope_station_elevation_m": [s0, s1, z0, z1],
                "old_band_overlap_probes": int(overlap.sum()),
                "minimum_forward_clearance_at_band_overlap_m": float(band_clearance.min()),
                "native_local_bounds": {
                    n: [q.min(axis=(0,1)).tolist(), q.max(axis=(0,1)).tolist()]
                    for n,t in native.items() for q in [wall_coordinates(t, edge)]},
                "pitch_m": np.diff(piers).tolist(), "probe_depths": reports}
    (HERE / "validation.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n")
    print(json.dumps(grades))


if __name__ == "__main__":
    main()
