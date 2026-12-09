"""Audit campus facade evidence and grade shipped native wall projections offline."""

import argparse
import base64
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from benchmark_native import geometry_columns, once, read
from worldblox.export import write_json


SHELL = re.compile(r"^r\d+_c\d+_(.+)_\d+_\d+_\d+_(?:building(?:-(?:wall|roof)-finish)?|surveyed_wall_bands)$")
GROUND_PHOTO = re.compile(r"^r\d+_c\d+_(.+)_\d+_ground_photo_(?:attic_)?(?:granite|stucco|glass|metal|wood)$")
ART_PRACTICE = re.compile(r"^r\d+_c\d+_(w\d+)_surveyed_east_(?:repeated_projections|bay_backing)$")
ROOT = Path(__file__).resolve().parents[1]


def streamed_values(path, folders, *, keys=None):
    """Release decoded XML elements and retain only the requested workspace values."""
    hierarchy = []
    for event, element in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if element.tag == "Item":
                hierarchy.append("")
            continue
        property_name = element.attrib.get("name")
        if element.tag == "string" and hierarchy:
            if property_name == "Name":
                hierarchy[-1] = element.text
            elif property_name == "Value" and hierarchy[:2] == ["ReplicatedStorage", "WorldbloxPreview"]:
                parts = tuple(hierarchy[2:])
                if parts[0] in folders and (keys is None or parts[1] in keys):
                    yield parts, element.text
        elif element.tag == "Item":
            hierarchy.pop()
        element.clear()


def native_walls(path, hosts, origin, scale, *, include_modules=True, include_roofs=False):
    """Decode wall skins and measured projections, excluding collision proxies."""
    meta = None
    placements = defaultdict(list)
    for parts, payload in streamed_values(path, {"manifest", "LocalFacadePlacements", "FacadeBatches"}):
        if parts[0] == "manifest":
            meta = json.loads(payload)
        elif include_modules:
            entries = json.loads(payload)
            if parts[0] == "LocalFacadePlacements":
                entries = entries["modules"]
            for item in entries:
                if feature_key(item["feature"]) in hosts:
                    placements[item["kit"]].append(item)
    if meta is None or meta["metersPerStud"] != scale:
        raise ValueError(f"Unexpected scale or missing manifest in {path}")

    # Geometry precedes its metadata in the XML. Re-read only chunks needed for these hosts.
    wanted = {}
    for info in meta["meshes"]:
        node = info["node"]
        if node.endswith("-roof-finish") and not include_roofs:
            continue
        match = SHELL.fullmatch(node) or ART_PRACTICE.fullmatch(node) or GROUND_PHOTO.fullmatch(node)
        kit = node.removeprefix("Kit-") if node.startswith("Kit-") else None
        if match and match[1] in hosts:
            wanted[info["key"]] = info, match[1], None
        elif kit in placements:
            wanted[info["key"]] = info, None, kit
    compressed = defaultdict(list)
    for (_, key, chunk), payload in streamed_values(path, {"Geometry"}, keys=wanted):
        compressed[key].append((chunk, payload))
    triangles = defaultdict(list)
    members = Counter()
    kits = defaultdict(list)
    for key, (info, fid, kit) in wanted.items():
        blob = base64.b64decode("".join(value for _, value in sorted(compressed.pop(key))), validate=True)
        positions = geometry_columns(info, blob)[0].astype(float)
        model = (positions + info["center"]) * scale
        if kit:
            kits[kit].append(model)
        else:
            triangles[fid].append(model + origin)
            if info["node"].endswith("_surveyed_wall_bands"):
                members[fid] += info["faces"]
    for kit, items in placements.items():
        authored = np.concatenate(kits[kit])
        for item in items:
            x, y, z = authored.transpose(2, 0, 1)
            dx, dz = item["along"]
            x = x * item.get("widthScale", 1)
            y = y * item.get("heightScale", 1)
            z = z * item.get("depthScale", 1)
            positioned = np.stack((dx*x-dz*z, y, dz*x+dx*z), axis=-1)
            triangles[feature_key(item["feature"])].append(positioned + origin + item["xyz"])
    meshes = {}
    for fid, parts in triangles.items():
        vertices = np.concatenate(parts).reshape(-1, 3)
        faces = np.arange(len(vertices)).reshape(-1, 3)
        meshes[fid] = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return meshes, members


def observed_rays(record, edge, points):
    axis, outward, start = (np.array(edge[key]) for key in ("axis", "outward", "start"))
    station, offset, height, cls, first, last = points.T
    supported = (abs(offset) < 2) & ((cls == 6) | ((cls == 1) & (first == 1) & (last == 1)))
    if record.get("orientation") == "vertical":
        supported &= ((height >= record["bottom_m"]) & (height <= record["top_m"])
                      & (abs(station - (record["start"] + record["end"]) / 2) < .30))
    else:
        supported &= ((station >= record["start"]) & (station <= record["end"])
                      & (abs(height - record["top_m"]) < .30))
    xy = start + station[supported, None] * axis + 3 * outward
    eyes = np.column_stack((xy[:, 0], height[supported], xy[:, 1]))
    headings = np.tile([-outward[0], 0, -outward[1]], (len(eyes), 1))
    return eyes, headings, offset[supported], start, outward


def wall_errors(mesh, rays):
    eyes, headings, offset, start, outward = rays
    result = np.full(len(eyes), np.nan)
    if mesh is not None and len(eyes):
        hits, indices, _ = mesh.ray.intersects_location(eyes, headings, multiple_hits=False)
        result[indices] = abs((hits[:, [0, 2]] - start) @ outward - offset[indices])
    return result


def read_manifest(build):
    return read(build / "Rebuilt/geometry/manifest.json")


def feature_key(fid):
    return fid.replace(":", "_")


def compare(before, after, observations):
    baseline, candidate = map(read_manifest, (before, after))
    frame = ("bounds_wsen", "assembled_origin_east_up_south_m", "meters_per_stud")
    if any(baseline[key] != candidate[key] for key in frame):
        raise ValueError("Native wall audit needs a common geographic frame and scale")
    origin = np.array(candidate[frame[1]])
    scale = candidate[frame[2]]
    inventory = read(observations / "edges.json")
    edges = inventory["features"]
    checks = {row["id"]: row["status"] for row in read(ROOT / "wall-observability/cross-flight.json")}
    if set(checks) != set(edges):
        raise ValueError("Cross-flight wall review used a different edge inventory")
    map_metadata = read(after / "Rebuilt/geometry/sources.json")["map"]["responses_sha256"]
    surveyed = candidate.get("wall_observations", {})
    expected_survey = inventory["flights"]["primary_lidar"]["cropped_sha256"]
    with (observations / "edges.json").open("rb") as stream:
        expected_edges = file_digest(stream, "sha256").hexdigest()
    if (surveyed.get("primary_sha256") != expected_survey
            or surveyed.get("edge_index_sha256") != expected_edges):
        raise ValueError("Candidate used a different wall observation snapshot")
    if map_metadata != inventory["map"]:
        raise ValueError("Wall audit needs the same OpenStreetMap snapshot")
    bands = {f["id"]: [record for piece in f["pieces"] for record in piece.get("surveyed_wall_bands", [])]
             for f in candidate["features"]}
    refinement = read(after / "Generation evidence.json").get("campus_refinement", {})
    replaced = set(refinement.get("native_landmarks", {}).get("excluded_features", ()))
    hosts = {feature_key(fid) for fid, records in bands.items() if records and fid not in replaced}
    left, _ = native_walls(once(before), hosts, origin, scale)
    right, shipped = native_walls(once(after), hosts, origin, scale)
    if set(shipped) != hosts:
        raise ValueError("Native mesh readback disagrees with the compiled projection hosts")
    path = observations / "evaluation_only_lidar.npz"
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != inventory["flights"]["evaluation_only_lidar"]["cropped_sha256"]:
        raise ValueError("Earlier flight archive changed")

    grades = []
    with np.load(path, allow_pickle=False) as held:
        for fid, records in bands.items():
            if fid in replaced:
                continue
            host = feature_key(fid)
            for r in records:
                key = r["edge"]
                rays = observed_rays(r, edges[key], held[key])
                errors = [wall_errors(meshes.get(host), rays) for meshes in (left, right)]
                common = np.isfinite(errors).all(axis=0)
                grades.append(dict(feature=fid, **r, held_returns=len(rays[0]), paired_returns=int(common.sum()),
                                   hit_counts=[int(np.isfinite(col).sum()) for col in errors],
                                   sum_abs_error_m=[float(col[common].sum()) for col in errors],
                                   within_25cm=[int((col[common] < .25).sum()) for col in errors]))

    observed_edges = defaultdict(list)
    for key, edge in edges.items():
        for fid in edge.get("members", (edge["feature"],)):
            observed_edges[fid].append(dict(edge=key, ring=edge["ring"], start_east_south_m=edge["start"],
                                            outward_east_south=edge["outward"], length_m=edge["length_m"],
                                            independent_plane=checks[key]))
    buildings = []
    for feature in candidate["features"]:
        fid = feature["id"]
        buildings.append(dict(id=fid, name=feature["name"], tile=feature["owner"],
                              mapped_doorways=sum(len(p.get("mapped_doors", [])) for p in feature["pieces"]),
                              observed_edge_candidates=observed_edges[fid],
                              fitted_wall_members=len(bands[fid]),
                              native_wall_member_triangles=shipped[feature_key(fid)]))
    points = sum(r["paired_returns"] for r in grades)
    return dict(before_place=str(once(before)), after_place=str(once(after)),
                building_features=len(buildings), edge_inventory=len(edges),
                edge_status_counts=dict(Counter(checks.values())),
                buildings_with_edge_candidates=sum(bool(f["observed_edge_candidates"]) for f in buildings),
                wall_members_compiled=sum(map(len, bands.values())),
                wall_members_superseded_by_landmarks=sum(len(bands.get(fid, ())) for fid in replaced),
                wall_members_shipped=len(grades), buildings_with_native_members=len(shipped),
                earlier_flight_sha256=digest,
                held_returns=sum(r["held_returns"] for r in grades), paired_returns=points,
                buildings_with_dual_flight_planes=sum(any(edge["independent_plane"] == "dual_confirmed"
                                                          for edge in f["observed_edge_candidates"]) for f in buildings),
                paired_mean_abs_error_m=[sum(r["sum_abs_error_m"][i] for r in grades) / points if points else None
                                         for i in range(2)],
                scope="Native wall skins, facade modules and survey members. Earlier-flight returns test local geometric depth.",
                wall_members=grades, buildings=buildings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, compare(args.before, args.after, args.observations))
