"""Inspect P516 area 07 and compare central-stage aperture probes in metres."""

import base64
from collections import Counter, defaultdict
import hashlib
import html
import json
import mmap
from pathlib import Path
import re

import numpy as np
import trimesh
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from benchmark_native import geometry_columns
from stage import OPENINGS, metric
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

DETAIL = Path("build/berkeley-campus-detail")
OUTPUT = DETAIL / "area-reviews/07"
P516 = Path("build/berkeley-native-p516")
F25 = Path("build/measured-elevations/export")
OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_tiles(path, tiles, origin):
    """Read the native manifest and base64-decode only chunks matching the requested tiles."""
    triangles = defaultdict(list)
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as xml:
        match = re.search(rb'>manifest</string><string name="Value">(.*?)</string>', xml)
        meta = json.loads(html.unescape(match[1].decode()))
        for entry in meta["meshes"]:
            name = entry["node"]
            if entry.get("collisionProxy") or not name.startswith(tiles):
                continue
            token = b'<string name="Name">' + entry["key"].encode() + b'</string>'
            start = xml.find(token)
            assert start >= 0, entry["key"]
            end = xml.find(b"</Item></Item>", start)
            assert end > start, entry["key"]
            payload = re.findall(rb'<string name="Value">([^<]+)</string>', xml[start:end])
            blob = base64.b64decode(b"".join(payload), validate=True)
            positions, *_ = geometry_columns(entry, blob)
            xyz = (positions.astype(float) + entry["center"]) * meta["metersPerStud"] + origin
            triangles[name].append(xyz)
    return {key: np.concatenate(chunks) for key, chunks in triangles.items()}


def normal_hits(triangles, xy):
    """Return local Z intersections for a front-to-back line through an XY stage point."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac, offset = b - a, c - a, np.asarray(xy) - a[:, :2]
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    keep = abs(determinant) > 1e-9
    s = (offset[keep, 0] * ac[keep, 1] - offset[keep, 1] * ac[keep, 0]) / determinant[keep]
    t = (ab[keep, 0] * offset[keep, 1] - ab[keep, 1] * offset[keep, 0]) / determinant[keep]
    inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    return np.unique(np.round((a[keep, 2] + s * ab[keep, 2] + t * ac[keep, 2])[inside], 4)).tolist()


def building_osm(ids, grid):
    elements = read(OSM)["elements"]
    coordinates = {o["id"]: grid.project(o["lon"], o["lat"]) for o in elements if o["type"] == "node"}
    wanted = {int(key[1:].split(".")[0]): key for key in ids}
    tags, footprints = {}, {}
    for item in elements:
        if item["type"] != "way" or item["id"] not in wanted:
            continue
        key = wanted[item["id"]]
        tags[key] = item["tags"]
        footprints[key] = Polygon([coordinates[node] for node in item["nodes"]]).buffer(0)
    assert set(tags) == set(ids)
    return tags, footprints


def landscape(grid, tiles, native):
    elements = read(OSM)["elements"]
    nodes = {o["id"]: o for o in elements if o["type"] == "node"}
    coords = {key: grid.project(o["lon"], o["lat"]) for key, o in nodes.items()}
    out = {}
    for tile in grid.tiles():
        if tile.key not in tiles:
            continue
        area = tile.polygon
        path_kinds = {"footway", "path", "steps", "pedestrian", "service"}
        survey = []
        for item in elements:
            tags = item.get("tags", {})
            kind = tags.get("highway")
            if item["type"] != "way" or kind not in path_kinds:
                continue
            line = LineString([coords[n] for n in item["nodes"] if n in coords])
            portion = area.intersection(line)
            if portion.length > 0:
                point = portion.interpolate(.5, normalized=True)
                survey.append((item["id"], kind, (point.x, point.y), tags.get("name")))
        coords_and_tags = [(key, coords[key], o.get("tags", {})) for key, o in nodes.items()
                           if o.get("tags") and area.covers(Point(coords[key]))]
        entrances = [(key, p, t["entrance"]) for key, p, t in coords_and_tags if "entrance" in t]
        surfaces = np.concatenate([tris for name, tris in native.items()
                                   if name.startswith(tuple(f"{tile.key}_{m}" for m in
                                                            ("asphalt_", "concrete_", "pavers_")))])
        ground = native[tile.key + "_ground"]
        points = np.array([row[2] for row in survey] + [p for _, p, _ in entrances])
        heights = []
        for tris in (ground, surfaces):
            flat = tris.reshape(-1, 3)
            mesh = trimesh.Trimesh(vertices=flat, faces=np.arange(len(flat)).reshape(-1, 3), process=False)
            heights.append(mesh_heights(mesh, points))
        ground_height, pavement_height = heights

        def probe(i):
            g, p = ground_height[i], pavement_height[i]
            return dict(ground_y_m=float(g) if np.isfinite(g) else None,
                        pavement_y_m=float(p) if np.isfinite(p) else None,
                        pavement_minus_ground_m=float(p-g) if np.isfinite(p-g) else None)

        out[tile.key] = dict(
            mapped_tree_points=sum(tags.get("natural") == "tree" for _, _, tags in coords_and_tags),
            mapped_route_counts=dict(Counter(kind for _, kind, _, _ in survey)),
            route_midpoint_probes=[dict(id=f"w{key}", type=kind, east_south_m=list(p), name=name, **probe(i))
                                   for i, (key, kind, p, name) in enumerate(survey)],
            entrance_probes=[dict(id=f"n{key}", type=kind, east_south_m=list(p), **probe(i))
                             for i, (key, p, kind) in enumerate(entrances, len(survey))])
    return out


def stage_checks(native, receipt, deck_y):
    transform = np.array(receipt["asset"]["local_to_world_m"])
    # Align the historical aperture thresholds to the delivered stage floor.
    floor_shift = deck_y - transform[1, 3]
    transform[1, 3] += floor_shift
    inverse = np.linalg.inv(transform)
    backdrop = "r01_c07_w431122954_0_0_0_"
    baseline = np.concatenate([native[backdrop + kind] for kind in ("building", "pilasters")])
    baseline = trimesh.transform_points(baseline.reshape(-1, 3), inverse).reshape(-1, 3, 3)
    asset = OUTPUT / "greek-stage-local.glb"
    assert sha(asset) == receipt["asset"]["local_sha256"]
    scene = trimesh.load(asset, force="scene", process=False)
    mesh = scene.to_geometry()
    assert len(scene.geometry) == 13 and len(mesh.faces) == 828 and mesh.is_watertight
    rows = []
    for left, top, right, bottom in OPENINGS:
        w, h = right - left, bottom - top
        voids = [metric(left + a*w, top + b*h) for a, b in
                 ((.5, .5), (.15, .15), (.85, .15), (.15, .85), (.85, .85))]
        solid = [metric(left-8, top+.55*h), metric(right+8, top+.55*h),
                 metric((left+right)/2, top-8)]
        for purpose, points in (("opening", voids), ("adjacent wall", solid)):
            for point in points:
                before = normal_hits(baseline, point)
                proposed = normal_hits(mesh.triangles, point)
                assert bool(proposed) == (purpose == "adjacent wall")
                rows.append(dict(purpose=purpose, stage_xy_m=point.tolist(), p516_hits_z_m=before,
                                 p516_frontmost_hit_z_m=max(before) if before else None,
                                 candidate_hits_z_m=proposed))
    return dict(floor_shift_from_F25_m=floor_shift, local_to_regional_m=transform.tolist(),
                baseline_nodes=[backdrop + kind for kind in ("building", "pilasters")],
                baseline_triangles=len(baseline), candidate_parts=len(scene.geometry),
                candidate_triangles=len(mesh.faces), probes=rows)


def main():
    area = next(row for row in read(DETAIL / "area-reviews/assignments.json") if row["id"] == "07")
    tiles, ids = tuple(area["tiles"]), area["building_ids"]
    audit = read(DETAIL / "baseline-audit.json")
    manifest = read(P516 / "Rebuilt/geometry/manifest.json")
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    place = Path(audit["place"])
    assert sha(place) == audit["sha256"]
    evidence = read(P516 / "Generation evidence.json")
    native = native_tiles(place, tiles, origin)
    catalogue = read(DETAIL / "campus-photo-catalogue-expanded.json")["buildings"]
    photos = read(DETAIL / "photo-reference/download-receipt.json")["records"]
    grid = Grid(manifest["bounds_wsen"])
    tags, footprints = building_osm(ids, grid)
    buildings = []
    for row in audit["building_records"]:
        key = row["id"]
        if key not in ids:
            continue
        shape = footprints[key]
        related = {other: round(shape.intersection(poly).area / shape.area, 3)
                   for other, poly in footprints.items() if other != key and shape.intersects(poly)}
        nodes = sorted(name for name in native if name.startswith(tuple(f"{tile}_{key}_" for tile in tiles)))
        assert nodes, key
        buildings.append(dict(row, osm_tags=tags[key], osm_bounds_east_south_m=list(shape.bounds),
                              footprint_overlap_fraction=related, visual_nodes=nodes,
                              visual_triangles=sum(len(native[name]) for name in nodes),
                              catalogue_parent=catalogue[key]["parent"],
                              photo_lead_count=len(catalogue[key]["candidate_files"]),
                              camera_screened_stations=len(catalogue[key]["camera_screened_stations"]),
                              official_photos=[dict(url=p["url"], sha256=p.get("image_sha256"), file=p.get("file"))
                                               for p in photos if key in p["features"] and p["status"]=="downloaded"]))
    assert {b["id"] for b in buildings} == set(ids)
    grounds = {}
    footprints_union = unary_union([box(*tile["bounds_east_south_m"]) for tile in manifest["tiles"] if tile["id"] in tiles])
    for tile in tiles:
        rows = {name.removeprefix(tile + "_"): len(tris) for name, tris in native.items()
                if name.startswith(tile + "_") and not name.removeprefix(tile + "_").startswith(("w", "r"))}
        # Wood and retaining-wall batches begin with the same letter as way IDs.
        rows.update({name.removeprefix(tile + "_"): len(tris) for name, tris in native.items()
                     if name.startswith((tile + "_wood_", tile + "_wall_"))})
        ground = native[tile + "_ground"]
        grounds[tile] = dict(native_surface_triangles=rows,
                             native_ground_elevation_range_m=[float(ground[:,:,1].min()), float(ground[:,:,1].max())])
    stairs = [stair for stair in evidence["campus_refinement"]["ground"]["flights"] if stair["tile"] in tiles]
    assert all(stair["node"] in native for stair in stairs)
    receipt = read(F25 / "greek-stage-registered.json")
    deck_tri = native["r01_c07_w431122967_0_0_0_building"]
    deck_y = float(deck_tri[:,:,1].max())
    assert abs(deck_y - 122.92322387695316) < .001
    report = dict(buildings=buildings, tiles=grounds, stair_receipt=stairs, stage_deck_top_m=deck_y,
                  area_m2=footprints_union.area, landscape=landscape(grid, tiles, native),
                  stage=stage_checks(native, receipt, deck_y),
                  hashes=dict(native=sha(place), osm=sha(OSM), elevation_pdf=sha(Path(".cache/measured-elevations/greek-uc.pdf")),
                              photo=sha(Path(".cache/measured-elevations/stage-2009.jpg"))))
    assert report["hashes"]["elevation_pdf"] == receipt["sources"]["architectural_elevation"]["pdf_sha256"]
    assert report["hashes"]["photo"] == receipt["sources"]["verification_photo"]["sha256"]
    (OUTPUT / "readback.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
