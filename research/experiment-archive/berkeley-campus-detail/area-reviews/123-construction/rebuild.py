"""Rebuild the surveyed Bancroft-facing roof edge of RSF in the native place."""
import base64
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon, box

from benchmark_native import geometry_columns, once
from merge_checked_native import field, group_bytes, open_mapping, packed_group, serialized, write_with_edits
from worldblox.studio import put_bytes
from worldblox.studio_preview import pack_corners

OUT = Path(__file__).resolve().parent
CAMPUS = OUT.parents[1]
BASE = CAMPUS / "ground-photo-campus-v14-verified"
PROFILE = OUT.parent / "17/rsf-gallery-collision.json"
PREFIX = "r05_c02_w24025442_0_0_0_building"
SURVEY = Path(".cache/return-roofs-campus")
SCALE = .28
FULL_DEPTH = -8.
JOIN_DEPTH = -18.


def read(path):
    return json.loads(path.read_text())


def blob(xml):
    return base64.b64decode(b"".join(re.findall(rb'<string name="Value">([^<]+)', xml)), validate=True)


def encode_group(key, data):
    parent = ET.Element("root")
    put_bytes(parent, key, data)
    return ET.tostring(parent[0], encoding="utf-8")


def digest(data):
    return sha256(data).hexdigest()


def pack(points, uv, color=None):
    flat = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    lengths = np.linalg.norm(flat, axis=1)
    assert (lengths > 1e-8).all()
    normals = np.repeat((flat / lengths[:, None])[:, None], 3, axis=1)
    attributes = [(points, "<f4"), (normals, "<f4"), (uv, "<f4")]
    if color is not None:
        attributes.append((color, "u1"))
    return pack_corners(attributes)


def height(xy, native, values):
    barycentric = np.linalg.solve(np.vstack([native.T, np.ones(3)]), np.c_[xy, np.ones(len(xy))].T).T
    return barycentric @ values


def grade(triangles, points):
    heights = np.full(len(points), np.nan)
    for xyz in triangles:
        xz = xyz[:, [0, 2]]
        low, high = xz.min(0), xz.max(0)
        possible = np.where(np.all((points[:, :2] >= low-1e-6) & (points[:, :2] <= high+1e-6), axis=1))[0]
        bary = height(points[possible, :2], xz, np.eye(3))
        hit = (bary >= -1e-6).all(axis=1)
        heights[possible[hit]] = bary[hit] @ xyz[:, 1]
    assert np.isfinite(heights).all()
    error = abs(heights-points[:, 2])
    return {"cells": len(error), "median_absolute_error_m": float(np.median(error)),
            "p90_absolute_error_m": float(np.quantile(error, .90))}


def build(stage, old):
    profile = read(PROFILE)["profile"]
    anchor = np.asarray(profile["start"])
    basis = np.asarray(profile["basis"])
    origin = np.asarray(read(BASE / "Rebuilt/geometry/manifest.json")["assembled_origin_east_up_south_m"])
    roof = next(row for row in old["meshes"] if row["node"] == PREFIX+"-roof-finish")
    old_xyz, _, old_uv = geometry_columns(roof, blob(group_bytes(stage, "Geometry", roof["key"])))
    old_xyz = (old_xyz.astype(float) + roof["center"]) * SCALE + origin
    local = (old_xyz[:, :, [0, 2]] - anchor) @ basis
    primary_path = SURVEY / "w24025442-primary.npy"
    holdout_path = SURVEY / "w24025442-reference.npy"
    primary, holdout = [np.load(p) for p in (primary_path, holdout_path)]
    stations = np.linspace(0, profile["length_m"], 15)
    along, cross = ((primary[:, :2]-anchor) @ basis).T
    roof_levels = np.array([
        np.median(primary[(abs(along-station) < 3) & (cross > -8) & (cross < .8)
                          & (primary[:, 2] > 91) & (primary[:, 2] < 92.8), 2])
        for station in stations
    ])
    assert np.isfinite(roof_levels).all()

    def displaced(xy, old_y):
        weight = np.clip((xy[:, 1]-JOIN_DEPTH)/(FULL_DEPTH-JOIN_DEPTH), 0, 1)
        levels = np.interp(xy[:, 0], stations, roof_levels)
        return old_y + weight * (levels-old_y)

    def world(xy, y):
        xz = xy @ basis.T + anchor
        return np.c_[xz[:, 0], y, xz[:, 1]]

    roof_parts, uv_parts, skirt = [], [], []
    perimeter = Counter()
    lateral = [-100., *stations, 100.]
    depth = [-100., JOIN_DEPTH, FULL_DEPTH, 10.]
    cells = [box(a, c, b, d) for a, b in zip(lateral, lateral[1:]) for c, d in zip(depth, depth[1:])]
    for tri, xyz, uv in zip(local, old_xyz, old_uv):
        polygon = Polygon(tri)
        if tri[:, 1].max() <= JOIN_DEPTH:
            roof_parts.append(xyz)
            uv_parts.append(uv)
            continue
        for cell in cells:
            facet = polygon.intersection(cell)
            if facet.area < 1e-9:
                continue
            for part in constrained_delaunay_triangles(facet).geoms:
                xy = np.asarray(part.exterior.coords)[:3]
                # Match the original upward-facing triangle winding.
                if part.exterior.is_ccw != polygon.exterior.is_ccw:
                    xy = xy[::-1]
                original = height(xy, tri, xyz[:, 1])
                roof_parts.append(world(xy, displaced(xy, original)))
                uv_parts.append(height(xy, tri, uv))
        for i, j in [(0, 1), (1, 2), (2, 0)]:
            key = tuple(sorted((tuple(tri[i]), tuple(tri[j]))))
            perimeter[key] += 1

    for tri, xyz in zip(local, old_xyz):
        if tri[:, 1].max() <= JOIN_DEPTH:
            continue
        for i, j in [(0, 1), (1, 2), (2, 0)]:
            a, b = tri[[i, j]]
            if perimeter[tuple(sorted((tuple(a), tuple(b))))] != 1 or max(a[1], b[1]) <= JOIN_DEPTH:
                continue
            ts = [0., 1.]
            for axis, cuts in [(0, stations), (1, (JOIN_DEPTH, FULL_DEPTH))]:
                if abs(b[axis]-a[axis]) > 1e-8:
                    ts.extend(t for cut in cuts if 1e-7 < (t := (cut-a[axis])/(b[axis]-a[axis])) < 1-1e-7)
            ts = np.asarray(sorted(ts))
            xy = a + ts[:, None]*(b-a)
            lower_y = xyz[i, 1] + ts*(xyz[j, 1]-xyz[i, 1])
            upper_y = displaced(xy, lower_y)
            lower, upper = world(xy, lower_y-.02), world(xy, upper_y)
            for k in np.where(np.maximum(upper_y[:-1], upper_y[1:])-np.minimum(lower_y[:-1], lower_y[1:]) > .021)[0]:
                if max(upper_y[k:k+2]-lower_y[k:k+2]) <= 1e-6:
                    continue
                skirt.extend([[lower[k], lower[k+1], upper[k+1]], [lower[k], upper[k+1], upper[k]]])

    host = next(row for row in old["meshes"] if row["node"] == PREFIX+"-wall-finish")
    host_points = geometry_columns(host, blob(group_bytes(stage, "Geometry", host["key"])))[0]
    host_points = (host_points.astype(float) + host["center"]) * SCALE + origin
    host_mesh = trimesh.Trimesh(host_points.reshape(-1, 3), np.arange(host_points.size//3).reshape(-1, 3),
                                process=False)

    rebuilt = np.asarray(roof_parts)
    skirt = np.asarray(skirt)
    fascia_base = np.unique(skirt[::2, :2].reshape(-1, 3), axis=0)
    _, wall_distance, _ = trimesh.proximity.closest_point_naive(host_mesh, fascia_base)
    assert wall_distance.max() < .045, wall_distance.max()
    # Every upper fascia vertex must be a roof vertex after triangulation.
    roof_points = {tuple(p.round(5)) for p in rebuilt.reshape(-1, 3)}
    upper_points = np.concatenate([skirt[::2, 2], skirt[1::2, 2]])
    assert all(tuple(p.round(5)) in roof_points for p in upper_points)
    u, v = ((holdout[:, :2]-anchor) @ basis).T
    control = holdout[(u>1) & (u<stations[-1]-1) & (v>FULL_DEPTH) & (v<.8)
                      & (holdout[:, 2] > 91) & (holdout[:, 2] < 92.8)]
    metrics = {"before": grade(old_xyz, control), "after": grade(rebuilt, control)}
    assert metrics["after"]["p90_absolute_error_m"] < .25
    assert metrics["after"]["p90_absolute_error_m"] < metrics["before"]["p90_absolute_error_m"]

    def encode(points, uv, meta, color=None):
        pos = (points-origin)/SCALE
        assert (pos >= old["bounds"][0]).all() and (pos <= old["bounds"][1]).all()
        center = np.asarray(meta["center"])
        data, counts = pack(pos-center, uv, color)
        info = {**meta, "counts":counts, "faces":len(points)}
        return info, data

    new_roof, roof_data = encode(rebuilt, np.asarray(uv_parts), roof)
    paint = np.broadcast_to([163, 156, 143, 255], skirt.shape[:2]+(4,))
    fascia, fascia_data = encode(skirt, np.zeros(skirt.shape[:2]+(2,)), {
        **roof, "key":"rsf_123_bancroft_fascia", "node":PREFIX+"-bancroft-roof-fascia",
        "maps":{}, "doubleSided":True,
    }, paint)
    assert all(row["key"] != fascia["key"] for row in old["meshes"])
    return roof, [(new_roof, roof_data), (fascia, fascia_data)], {
        "control":metrics, "stations_m":stations.tolist(), "roof_levels_grid_m":roof_levels.tolist(),
        "full_depth_grid_offset_m":FULL_DEPTH, "join_depth_grid_offset_m":JOIN_DEPTH,
        "roof_fascia_join_vertices":len(upper_points), "fascia_wall_overlap_m":.02,
        "fascia_wall_contact_probes":len(fascia_base), "max_distance_to_packed_wall_m":float(wall_distance.max()),
        "source_sha256":{str(p):digest(p.read_bytes()) for p in (primary_path, holdout_path, PROFILE)},
    }


def main():
    source = once(BASE)
    candidate = OUT / "Berkeley Campus - RSF Bancroft Roof.rbxlx"
    staged = candidate.with_suffix(".pending")
    assert not candidate.exists() and not staged.exists()
    with open_mapping(source) as before:
        start, end, manifest = field(before, "manifest")
        assert read(source.with_name("conversion.json")) == {"place":source.name, **manifest}
        assert manifest["metersPerStud"] == SCALE
        prior, incoming, survey = build(before, manifest)
        updated = deepcopy(manifest)
        updated["meshes"][manifest["meshes"].index(prior)] = incoming[0][0]
        updated["meshes"].append(incoming[1][0])
        updated["triangles"] += sum(row["faces"] for row, _ in incoming) - prior["faces"]
        lo, hi = packed_group(before, "Geometry", prior["key"])
        edits = [(start, end, serialized(updated)),
                 (lo, hi, b"".join(encode_group(row["key"], payload) for row, payload in incoming))]
        edits.sort(key=lambda edit: edit[0])
        try:
            write_with_edits(before, staged, edits)
            with open_mapping(staged) as after:
                assert field(after, "manifest")[2] == updated
                cursor = shift = 0
                for a, b, payload in edits:
                    for offset in range(cursor, a, 4 << 20):
                        stop = min(a, offset+(4 << 20))
                        assert before[offset:stop] == after[offset+shift:stop+shift]
                    assert after[a+shift:a+shift+len(payload)] == payload
                    shift += len(payload)-(b-a)
                    cursor = b
                assert len(after) == len(before)+shift
                for offset in range(cursor, len(before), 4 << 20):
                    stop = min(len(before), offset+(4 << 20))
                    assert before[offset:stop] == after[offset+shift:stop+shift]
                for row, payload in incoming:
                    packed = blob(group_bytes(after, "Geometry", row["key"]))
                    assert packed == payload
                    assert all(np.isfinite(v).all() for v in geometry_columns(row, packed))
                base_sha, candidate_sha = digest(before), digest(after)
            staged.rename(candidate)
        finally:
            staged.unlink(missing_ok=True)

    receipt = {
        "status":"validated_candidate", "feature_id":"w24025442", "owner":"r05_c02",
        "base":str(source.resolve()), "base_sha256":base_sha,
        "candidate":str(candidate.resolve()), "candidate_sha256":candidate_sha,
        "node_scope_regex":rf"^{PREFIX}-(roof-finish|bancroft-roof-fascia)$",
        "recipe_keys":[row["key"] for row,_ in incoming], "placement_recipe_keys":[],
        "affected_nodes":[{"node":row["node"], "chunk":row["chunk"], "key":row["key"],
                           "faces":row["faces"], "packed_sha256":digest(payload)} for row,payload in incoming],
        "sources":[
            "https://www.berkeley.edu/wp-content/uploads/2024/04/rsf.jpg",
            "https://www.openstreetmap.org/way/1345304265",
            "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_AlamedaCo_3_2021/ept.json",
            "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018/ept.json",
            "research/transfer/return-roofs/campus.py",
        ],
        "observations":"The campus photo shows a tall concrete edge. Archived 2021 returns resolve a shallow crown along the approximately 68 m Bancroft run. The 2018 archive corroborates the crown. The roof material and projected UV mapping are inherited from the base.",
        "survey_and_contact":survey,
        "verification":"Packed readback and byte equality outside the manifest and target mesh span passed. Collision, paths, terrain, placements, images and adjacent geometry are byte-identical. The fascia upper boundary shares roof vertices and overlaps the previous wall top by 20 mm.",
        "held":"Lobby glazing, stair, gallery void and rear roof tiers were held. The indoor lobby position and dimensions require independent control. Behind the rebuilt band the roof blends into the original roof over 10 m. The fascia tint is photo-informed. Collision is inherited and the added roof fascia is visual-only. Studio was not opened.",
    }
    (OUT/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({"candidate":receipt["candidate"], "sha256":candidate_sha, **survey["control"]}, indent=2))


if __name__ == "__main__":
    main()
