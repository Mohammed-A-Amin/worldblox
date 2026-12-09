"""Grade packed Berkeley MeshParts against held-out bridge and gate survey evidence."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import shapely
from shapely import LineString, Point
from shapely.ops import substring
import trimesh

from benchmark_native import geometry_columns, load_place, once, read
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map

PAVING = re.compile(r"_(pavers|asphalt|wood|wood-deck|gravel|concrete|brick)_\d+$")


def local_meshes(folder, center, radius, hosts=(), packed=None):
    geometry = folder / "Rebuilt/geometry"
    build = read(geometry / "manifest.json")
    origin = np.asarray(build["assembled_origin_east_up_south_m"])
    tiles = {
        tile.key for tile in Grid(build["bounds_wsen"]).tiles()
        if tile.polygon.intersects(Point(center).buffer(radius))
    }
    place = once(folder)
    payload, _, blobs, _, _ = load_place(place) if packed is None else packed
    groups = {name: [] for name in ("walking", "ground", "paving", "pavers", "gate", "context", *hosts)}
    for mesh in payload["meshes"]:
        name = mesh["node"]
        if name.removeprefix("Collision-")[:7] not in tiles:
            continue
        positions = geometry_columns(mesh, blobs[mesh["key"]])[0]
        triangles = (positions + mesh["center"]) * payload["metersPerStud"] + origin
        xz = triangles[:, :, [0, 2]]
        keep = ((xz.min(axis=1) <= center + radius) & (xz.max(axis=1) >= center - radius)).all(axis=1)
        owned_host = next((fid for fid in hosts if mesh.get("walkable") and name.endswith("_building")
                           and f"_{fid}_" in name), None)
        if owned_host:
            keep[:] = True
        if not keep.any():
            continue
        vertices, faces = np.unique(triangles[keep].reshape(-1, 3), axis=0, return_inverse=True)
        body = trimesh.Trimesh(vertices=vertices, faces=faces.reshape(-1, 3), process=False)
        if not mesh.get("collisionProxy"):
            groups["context"].append(body)
        if owned_host:
            groups[owned_host].append(body)
        if name.endswith("_ground"):
            groups["ground"].append(body)
        if any(f"_{material}_" in name for material in ("asphalt", "pavers", "brick", "concrete", "gravel")):
            groups["paving"].append(body)
        if "_pavers_" in name:
            groups["pavers"].append(body)
        if mesh.get("walkable") and (name.endswith("_ground") or PAVING.search(name)):
            groups["walking"].append(body)
        if "_mapped_gate_" in name:
            if not mesh.get("walkable"):
                raise ValueError("Sather Gate is missing its native collision flag")
            groups["gate"].append(body)
    return {
        key: trimesh.util.concatenate(meshes) if meshes else None
        for key, meshes in groups.items()
    }


def bridge_probe_data(frame, fit, data):
    center, axis, across = map(np.array, (frame["center"], frame["axis"], frame["across"]))
    half = frame["length_m"] / 2
    lo, hi = fit["lateral_limits_m"]
    cloud = np.load(data / "older-support.npy")
    cloud = cloud[(abs(cloud[:, 0]) < half - .5) & (cloud[:, 1] > lo + .25) & (cloud[:, 1] < hi - .25)]
    _, group = np.unique(np.floor(cloud[:, :2]), axis=0, return_inverse=True)
    order = np.argsort(group)
    samples = [np.median(cloud[ids], axis=0) for ids in np.split(order, np.flatnonzero(np.diff(group[order])) + 1)]
    return center, axis, across, half, np.asarray(samples)


def bridge_grades(mesh, probe):
    center, axis, across, half, samples = probe
    xy = center + samples[:, 0, None] * axis + samples[:, 1, None] * across
    z = mesh_heights(mesh["walking"], xy)
    paved = mesh_heights(mesh["pavers"], xy)
    error = abs(z - samples[:, 2])
    lane_stations = np.linspace(-half - 3, half + 3, 151)
    lanes = []
    for offset in (-1, 0, 1):
        lane = center + lane_stations[:, None] * axis + offset * across
        heights = mesh_heights(mesh["walking"], lane)
        steps = abs(np.diff(heights))
        lanes.append({"lateral_m": offset, "covered": int(np.isfinite(heights).sum()),
                      "max_step_m": float(np.nanmax(steps)), "changes_over_15cm": int((steps > .15).sum())})
    cross_sections = []
    lateral = np.linspace(-13, 13, 1041)
    for station in (-5, 0, 5):
        cross = center + station * axis + lateral[:, None] * across
        deck = mesh_heights(mesh["pavers"], cross)
        ground = mesh_heights(mesh["ground"], cross)
        eligible = np.flatnonzero(np.isfinite(deck) & (deck > ground + .2))
        bands = np.split(eligible, np.flatnonzero(np.diff(eligible) > 1) + 1)
        width = next((len(band) * .025 for band in bands if len(lateral)//2 in band), 0.)
        cross_sections.append({"station_m": station, "center_connected_raised_paving_width_m": width})
    return {"older_ground_cells": len(samples), "walking_hits": int(np.isfinite(z).sum()),
            "walking_mae_m": float(np.nanmean(error)), "walking_within_25cm": int((error <= .25).sum()),
            "paving_hits": int(np.isfinite(paved).sum()), "paving_within_25cm": int((abs(paved-samples[:, 2]) <= .25).sum()),
            "lanes": lanes, "cross_sections": cross_sections}


def nearby_route_burials(mesh, scenery, center):
    rows = []
    area = scenery.bounds.buffer(-1)
    for feature in scenery.features:
        if (feature.kind != "road" or feature.centerline is None
                or feature.tags.get("highway") not in {"pedestrian", "footway", "path", "steps"}):
            continue
        for line in shapely.get_parts(feature.centerline.intersection(area)):
            if line.geom_type != "LineString" or line.length < 3:
                continue
            sample = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(1, line.length, 2.)))
            rows.extend((feature.id, xy) for xy in sample[(abs(sample-center) <= 20).all(axis=1)])
    points = np.asarray([xy for _,xy in rows])
    depth = mesh_heights(mesh["ground"], points) - mesh_heights(mesh["paving"], points)
    return {"samples": len(rows), "buried": [
        {"way": rows[i][0], "east_south_m": points[i].tolist(), "depth_m": float(depth[i])}
        for i in np.flatnonzero(depth > .02)
    ]}


def gate_grades(mesh, gate, data):
    frame = gate["frame"]
    center, axis, cross = map(np.array, (frame["center"], frame["axis"], frame["cross"]))
    left, right = [pier["station_m"] for pier in gate["piers"]]
    floor = gate["ground_m"]
    cloud = np.load(data / "older-surface.npy")
    cloud = cloud[(cloud[:, 0] > left - 1) & (cloud[:, 0] < right + 1)
                  & (abs(cloud[:, 1]) < 1) & (cloud[:, 2] > floor + 1) & (cloud[:, 2] < floor + 9)]
    xy = center + cloud[:, 0, None] * cross + cloud[:, 1, None] * axis
    points = np.c_[xy[:, 0], cloud[:, 2], xy[:, 1]]
    _, distance, _ = mesh["context"].nearest.on_surface(points)
    lateral = np.linspace(left + 1.25, right - 1.25, 21)
    start = center + lateral[:, None] * cross - 2 * axis
    rays = np.c_[start[:, 0], np.full(len(start), floor + 1.65), start[:, 1]]
    hit, index, _ = mesh["context"].ray.intersects_location(
        rays, np.tile([axis[0], 0, axis[1]], (len(start), 1)), multiple_hits=False
    )
    return {"gate_faces": 0 if mesh["gate"] is None else len(mesh["gate"].faces), "older_points": len(points),
            "older_median_distance_m": float(np.median(distance)), "older_within_25cm": int((distance <= .25).sum()),
            "head_clearance_rays": len(start), "blocked_head_clearance_rays": int((np.linalg.norm(hit.reshape(-1,3)-rays[index], axis=1) < 4).sum())}


def passage_grades(folder, packed, features, scenery):
    footprints = {fid: shape for fid, shape, _ in features}
    paths = {feature.id: feature.centerline for feature in scenery.features}
    cases = (("Hildebrand Hall", "w24025035", "w1034049275"),
             ("Evans Hall", "r6411209", "w1365665765"))
    results = {}
    for name, host, path in cases:
        overlap = paths[path].intersection(footprints[host].buffer(-.12))
        xy = np.concatenate([
            shapely.get_coordinates(shapely.line_interpolate_point(
                piece, np.linspace(.05, piece.length-.05, 1+int(piece.length/.4)),
            ))
            for piece in shapely.get_parts(overlap) if piece.geom_type == "LineString" and piece.length > .1
        ])
        center = (xy.min(axis=0)+xy.max(axis=0))/2
        radius = float(np.max(abs(xy-center))) + 4
        mesh = local_meshes(folder, center, radius, (host,), packed)
        heights = mesh_heights(mesh["walking"], xy)
        samples = len(xy)
        interior = np.isfinite(heights)
        xy, heights = xy[interior], heights[interior]
        collision = mesh[host]
        head = np.c_[xy[:, 0], heights + 1.65, xy[:, 1]]
        mid = head - [0, .55, 0]
        if collision is None:
            raise ValueError(f"Missing host collision geometry for {name}")
        collision.merge_vertices()
        if not collision.is_watertight:
            raise ValueError(f"Host collision shell is not watertight for {name}")
        results[name] = {
            "way": path, "host": host, "positions": samples, "walking_hits": int(interior.sum()),
            "host_collision_watertight": collision.is_watertight,
            "body_and_head_probes_inside_host": int((collision.contains(head)&collision.contains(mid)).sum()),
            "method": "Host collision mesh sampled 1.10 m and 1.65 m above highest packed ground or paving",
        }
    return results


def wickson_grades(folder, packed, scenery, bridges):
    features = {f.id: f for f in scenery.features}
    results = {}
    for fid in ("w109187427", "w1236396874"):
        bridge = features[fid]
        line = bridge.centerline
        approaches = [features[way] for way in bridges[fid]["approach_ways"]]
        segments = []
        for end in (line.coords[0], line.coords[-1]):
            matching = [
                path.centerline if end == path.centerline.coords[0] else path.centerline.reverse()
                for path in approaches if end in (path.centerline.coords[0], path.centerline.coords[-1])
            ]
            if len(matching) != 1:
                raise ValueError(f"Ambiguous mapped approach to {fid}")
            part = matching[0]
            segments.append(substring(part, 0, min(3, part.length)))
        route = LineString([*segments[0].coords[::-1], *line.coords[1:], *segments[1].coords[1:]])
        station = np.linspace(.05, route.length - .05, 1 + int(route.length/.2))
        xy = shapely.get_coordinates(shapely.line_interpolate_point(route, station))
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        along = np.gradient(xy, axis=0)
        across = along[:, ::-1]*[-1, 1] / np.linalg.norm(along, axis=1)[:, None]
        half_lane = .3*min(f.geometry.area/f.centerline.length for f in [bridge, *approaches])
        walk = local_meshes(folder, center, 19, packed=packed)["walking"]
        lanes = []
        for offset in (-half_lane, 0., half_lane):
            levels = mesh_heights(walk, xy + offset*across)
            steps = abs(np.diff(levels))
            lanes.append({"lateral_m": offset, "covered": int(np.isfinite(levels).sum()),
                          "max_step_m": float(np.nanmax(steps)), "changes_over_15cm": int((steps > .15).sum())})
        results[fid] = {"samples_per_lane": len(station), "surface_owner": bridges[fid]["surface_owner"],
                        "approaches": bridges[fid]["approach_ways"], "lanes": lanes}
    return results


def compare(baseline, candidate, evidence_root, cache):
    geometry = candidate / "Rebuilt/geometry"
    bridges = read(geometry / "sources.json")["map"]["survey_bridge_trial"]
    fit = bridges["w188434142"]
    grid = Grid(read(geometry / "manifest.json")["bounds_wsen"])
    features, scenery, _ = load_map(grid, cache / "osm", building_passages=True)
    gate = read(candidate / "Generation evidence.json")["campus_refinement"]["sather_gate"]
    data = evidence_root / "sather-bridge-survey"
    frame = read(data / "frame.json")
    probe = bridge_probe_data(frame, fit, data)
    results = []
    for folder in (baseline, candidate):
        packed = load_place(once(folder))
        bridge = local_meshes(folder, np.asarray(frame["center"]), 23, packed=packed)
        gate_mesh = local_meshes(folder, np.asarray(gate["frame"]["center"]), 19, packed=packed)
        results.append({"place": str(once(folder)), "sather_bridge": bridge_grades(bridge, probe),
                        "sather_gate": gate_grades(gate_mesh, gate, evidence_root / "sather-gate-survey"),
                        "sather_nearby_route_burials": nearby_route_burials(bridge, scenery, probe[0]),
                        "covered_passages": passage_grades(folder, packed, features, scenery),
                        "wickson_crossing": wickson_grades(folder, packed, scenery, bridges)})
        del packed
    return {"method": "Offline readback of packed MeshPart geometry. Nearby reusable facade kit instances omitted.",
            "paired_builds": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "evidence_root", "report"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    write_json(args.report, compare(args.baseline, args.candidate, args.evidence_root, args.cache))
