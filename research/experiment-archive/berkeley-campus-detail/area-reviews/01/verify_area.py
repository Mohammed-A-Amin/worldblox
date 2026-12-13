"""Inspect three native P516 tiles and replay one separately packaged Oxford projection."""
import base64
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
import trimesh

from worldblox.experiment import mesh_heights
from worldblox.grid import Grid

sys.path.insert(0, str(Path("research/berkeley/accuracy-pilot").resolve()))
from benchmark_native import children_by_name, geometry_columns, once


DETAIL = Path("build/berkeley-campus-detail")
OUT = DETAIL / "area-reviews/01"
NATIVE = Path("build/berkeley-native-p516")
TRIAL = Path("build/oxford-surveyed-ledge")
LEDGER = Path("research/TRIALS.md")
OSM = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
OUTLINE = Path("build/oxford-wall-evidence/outline.wkb")
OLDER = Path("build/greenhouse-surveyed-ridges/USGS_LPC_CA_NoCAL_Wildfires_B5b_2018-oxford-ledge.npz")
PRIMARY = OLDER.with_name("CA_AlamedaCo_3_2021-oxford-ledge.npz")
FIT = Path("research/transfer/entrance-relief/oxford-ledge.json")
BUILDING = "w109187426"
NODE = "r00_c00_oxford_wall_projection"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def metrics(prediction, observed):
    valid = np.isfinite(prediction)
    errors = abs(prediction[valid] - observed[valid])
    return dict(probes=len(observed), hits=int(valid.sum()),
                within_25cm=int((errors < .25).sum()),
                median_error_m=float(np.median(errors)),
                p90_error_m=float(np.quantile(errors, .9)))


def native_geometry(place, origin, tiles):
    sections = children_by_name(ET.parse(place).getroot())
    package = children_by_name(children_by_name(sections["ReplicatedStorage"])["WorldbloxPreview"])
    payload = json.loads(package["manifest"].findtext('Properties/string[@name="Value"]'))
    blobs = children_by_name(package["Geometry"])
    for entry in payload["meshes"]:
        name = entry["node"].removeprefix("Collision-")
        if name[:7] not in tiles:
            continue
        parts = children_by_name(blobs[entry["key"]])
        packed = "".join(item.findtext('Properties/string[@name="Value"]')
                         for _, item in sorted(parts.items()))
        triangles = geometry_columns(entry, base64.b64decode(packed, validate=True))[0]
        xyz = (triangles.astype(float) + entry["center"]) * payload["metersPerStud"] + origin
        yield entry, name, xyz


def combine(triangles):
    vertices = np.concatenate(triangles).reshape(-1, 3)
    return trimesh.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)


def osm_context(grid):
    items = read(OSM)["elements"]
    nodes = {item["id"]: item for item in items if item["type"] == "node"}
    ways = {"w" + str(item["id"]): item for item in items if item["type"] == "way"}
    coordinates = {key: tuple(float(v) for v in grid.project(item["lon"], item["lat"]))
                   for key, item in nodes.items()}
    return nodes, ways, coordinates


def routes_and_planting(tile, nodes, ways, coordinates, paving, ground):
    counts = Counter()
    referenced_steps = []
    paths = []
    tile_geometry = tile.polygon
    for node_id, item in nodes.items():
        if not tile_geometry.covers(Point(coordinates[node_id])):
            continue
        tags = item.get("tags", {})
        counts["osm_tree_nodes"] += tags.get("natural") == "tree"
        counts["osm_entrance_nodes"] += "entrance" in tags
    for way_id, item in ways.items():
        tags = item.get("tags", {})
        kind = tags.get("highway")
        wooded = tags.get("natural") == "wood" or tags.get("landuse") == "forest"
        if not (wooded or kind in {"footway", "path", "steps", "pedestrian"}):
            continue
        line = LineString([coordinates[k] for k in item["nodes"]])
        if wooded and line.is_ring and Polygon(line).intersects(tile_geometry):
            counts["osm_wood_or_forest_ways"] += 1
        if kind not in {"footway", "path", "steps", "pedestrian"}:
            continue
        pieces = [part for part in shapely.get_parts(line.intersection(tile_geometry))
                  if part.geom_type == "LineString" and part.length > .3]
        if not pieces:
            continue
        xy = np.concatenate([shapely.get_coordinates(shapely.line_interpolate_point(
            part, np.linspace(.1, part.length-.1, max(2, int(part.length/.5)+1))))
            for part in pieces])
        surface = mesh_heights(paving, xy)
        soil = mesh_heights(ground, xy)
        row = dict(id=way_id, name=tags.get("name"), probes=len(xy),
                   paving_hits=int(np.isfinite(surface).sum()),
                   ground_hits=int(np.isfinite(soil).sum()),
                   paving_below_ground_by_more_than_5cm=int(np.sum(surface < soil - .05)))
        (referenced_steps if kind == "steps" else paths).append(row)
    return {
        "osm_counts": dict(counts),
        "mapped_stairs": referenced_steps,
        "mapped_paths": paths,
        "method": "Vertical probes at roughly 0.5 m along clipped OSM centerlines. A hit can be any local paved triangle (including a crossing surface). Ground is checked separately. This does not certify a route, stair riser, or entrance.",
    }


def main():
    area = next(row for row in read(DETAIL / "area-reviews/assignments.json") if row["id"] == "01")
    baseline_path = DETAIL / "baseline-audit.json"
    baseline = read(baseline_path)
    audit_rows = {row["id"]: row for row in baseline["building_records"]}
    catalogue_path = DETAIL / "campus-photo-catalogue-expanded.json"
    catalogue = read(catalogue_path)["buildings"]
    receipt_path = DETAIL / "photo-reference/download-receipt.json"
    receipt = read(receipt_path)
    native_manifest = read(NATIVE / "Rebuilt/geometry/manifest.json")
    native_features = {feature["id"]: feature for feature in native_manifest["features"]}
    trial_manifest = read(TRIAL / "manifest.json")
    trial_tile = next(row for row in trial_manifest["tiles"] if row["id"] == "r00_c00")
    grid = Grid(native_manifest["bounds_wsen"])
    origin = np.asarray(native_manifest["assembled_origin_east_up_south_m"])
    place = once(NATIVE)
    assert digest(place) == baseline["sha256"]
    nodes, ways, coordinates = osm_context(grid)
    sources = read(NATIVE / "Rebuilt/geometry/sources.json")
    assert digest(OSM) in sources["map"]["responses_sha256"].values()

    builds = {}
    for tile_id in area["tiles"]:
        builds[tile_id] = dict(meshes=Counter(), ground=[], paving=[])
    owner_shells = {key: [] for key in area["building_ids"]}
    projection_pane = shapely.from_wkb(OUTLINE.read_bytes())
    clip = np.array(projection_pane.bounds).reshape(2, 2)
    projection_controls = []
    paving_pattern = re.compile(r"_(asphalt|concrete|gravel|pavers|brick|wood)_\d+$")
    for entry, name, xyz in native_geometry(place, origin, builds):
        data = builds[name[:7]]
        if NODE == name:
            raise ValueError("Projection already present in P516")
        if entry.get("collisionProxy"):
            continue
        data["meshes"][name] += len(xyz)
        if match := re.match(r"^r\d\d_c\d\d_(w\d+)_", name):
            building = match[1]
            if building in owner_shells:
                owner_shells[building].append((name, xyz))
        if name.endswith("_ground"):
            data["ground"].append(xyz)
        if entry["walkable"] and paving_pattern.search(name):
            data["paving"].append(xyz)
        if name.startswith("r00_c00"):
            xz = xyz[:, :, [0, 2]]
            nearby = ((xz.min(axis=1) <= clip[1]) & (xz.max(axis=1) >= clip[0])).all(axis=1)
            if nearby.any():
                projection_controls.append(xyz[nearby])

    assert all(owner_shells.values())
    per_building = []
    for key in area["building_ids"]:
        tags = ways[key]["tags"]
        audit = audit_rows[key]
        feature = native_features[key]
        photo = next((entry for entry in receipt["records"] if key in entry["features"]), None)
        if photo and photo.get("status") == "downloaded":
            assert digest(DETAIL / "photo-reference" / photo["file"]) == photo["image_sha256"]
        address = " ".join(tags.get(k, "") for k in ("addr:housenumber", "addr:street")).strip()
        shell_nodes = sorted({node for node, _ in owner_shells[key]})
        vertices = np.concatenate([xyz for _, xyz in owner_shells[key]]).reshape(-1, 3)
        entrance_ids = sorted(n for n in ways[key]["nodes"] if "entrance" in nodes[n].get("tags", {}))
        assert catalogue[key]["parent"] == key and not tags.get("building:part")
        assert audit["tile"] == feature["owner"]
        per_building.append(dict(id=key, tile=feature["owner"],
                                 group=tags.get("name") or address or f"Unnamed mapped footprint {key}",
                                 feature_ids=[key], osm_type=tags["building"], osm_ref=f"https://www.openstreetmap.org/way/{key[1:]}",
                                 feature_piece_count=len(feature["pieces"]), native_nodes=shell_nodes,
                                 native_visible_triangle_count=sum(len(xyz) for _, xyz in owner_shells[key]),
                                 native_bounds_world_m=[vertices.min(0).tolist(), vertices.max(0).tolist()],
                                 frozen_procedural_modules=audit["procedural_modules"],
                                 frozen_historic_roof_comparison=audit.get("historic_roof_comparison"),
                                 frozen_independently_measured_facade_faces=audit["independent_facade_faces"],
                                 mapped_entrance_node_ids=entrance_ids,
                                 official_photo_receipt=photo,
                                 catalogue_candidate_files=catalogue[key].get("candidate_files", [])))

    trial_glb = TRIAL / trial_tile["glb"]
    assert digest(trial_glb) == trial_tile["sha256"]
    scene = trimesh.load_scene(trial_glb, process=False)
    transform, key = scene.graph[NODE]
    patch = scene.geometry[key].copy()
    patch.apply_transform(transform)
    patch.merge_vertices(merge_tex=True, merge_norm=True)
    assert patch.is_volume
    trial_origin = np.asarray(trial_manifest["assembled_origin_east_up_south_m"]) + trial_tile["translation_in_assembled_m"]
    assert np.allclose(trial_origin, origin + native_manifest["tiles"][0]["translation_in_assembled_m"])
    patch_path = OUT / "oxford-wall-projection.glb"
    export = trimesh.Scene()
    export.add_geometry(patch, geom_name=NODE, node_name=NODE)
    patch_path.write_bytes(export.export(file_type="glb"))
    delivered = trimesh.load_scene(patch_path, process=False)
    tf, geom = delivered.graph[NODE]
    mesh = delivered.geometry[geom].copy()
    mesh.apply_transform(tf)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    assert mesh.is_volume and len(mesh.faces) == 144
    mesh.apply_translation(trial_origin)

    old = np.load(OLDER)["points"]
    probes = old[shapely.contains_xy(projection_pane, *old[:, :2].T)]
    assert len(probes) == 240
    before = mesh_heights(combine(projection_controls), probes[:, :2])
    projected = mesh_heights(mesh, probes[:, :2])
    after = np.fmax(before, projected)
    before_stats = metrics(before, probes[:, 2])
    after_stats = metrics(after, probes[:, 2])
    host = Polygon([coordinates[n] for n in ways[BUILDING]["nodes"]])
    planform = shapely.union_all(shapely.polygons(mesh.triangles[:, :, [0, 2]]).tolist())
    assert planform.is_valid and abs(planform.area - read(FIT)["export_area_m2"]) < .01
    host_mesh = combine([xyz for name, xyz in owner_shells[BUILDING]
                         if name.endswith("_building-wall-finish")])
    wall_segments = trimesh.intersections.mesh_plane(
        host_mesh, [0, 1, 0], [0, float(mesh.bounds[:, 1].mean()), 0])
    wall_plan = shapely.unary_union([LineString(segment[:, [0, 2]]) for segment in wall_segments])
    assert not wall_plan.is_empty
    outdoor = []
    for tile in grid.tiles():
        if tile.key not in builds:
            continue
        data = builds[tile.key]
        ground = combine(data["ground"])
        paving = combine(data["paving"])
        outdoor.append(dict(tile=tile.key,
                            native_ground_triangles=len(ground.faces),
                            native_ground_elevation_m=ground.bounds[:,1].tolist(),
                            native_walkable_paving_triangles=len(paving.faces),
                            native_foliage_triangles=sum(n for k, n in data["meshes"].items() if "_foliage_" in k),
                            **routes_and_planting(tile, nodes, ways, coordinates, paving, ground)))

    verification = dict(method="Topmost visible upward-facing surface in the packed P516 tile versus the same surface with the reopened local GLB added in memory.",
                        p516=before_stats, p516_plus_projection=after_stats,
                        changed_top_surface_probes=int(np.sum(projected > before)),
                        candidate_triangles=len(mesh.faces), watertight=bool(mesh.is_watertight),
                        candidate_plan_area_m2=planform.area,
                        plan_distance_to_host_m=planform.distance(host),
                        plan_overlap_with_host_m2=planform.intersection(host).area,
                        plan_distance_to_native_wall_at_patch_midheight_m=planform.distance(wall_plan),
                        bounds_world_m=mesh.bounds.tolist())
    assert after_stats["within_25cm"] > before_stats["within_25cm"]
    assert verification["plan_distance_to_host_m"] < .30
    integrated_manifest_path = DETAIL / "complete/Rebuilt/geometry/manifest.json"
    integrated_manifest = read(integrated_manifest_path) if integrated_manifest_path.is_file() else None
    integrated_host = next((f for f in integrated_manifest["features"] if f["id"] == BUILDING), None) if integrated_manifest else None
    integrated_check = {
        "manifest_present": integrated_manifest is not None,
        "host_present": integrated_host is not None,
        "projection_named_in_manifest": NODE in json.dumps(integrated_manifest) if integrated_manifest else None,
        "packed_place_present": any((DETAIL / "complete/Roblox Studio").glob("**/*.rbxlx")),
        "scope": "Read-only snapshot. A manifest name check cannot rule out an equivalent unnamed mesh."
    }
    report = {
        "area_id": "01",
        "covered_ids": area["building_ids"],
        "tile_ids": area["tiles"],
        "build": str(NATIVE),
        "build_sha256": baseline["sha256"],
        "active_candidate": str(DETAIL / "complete"),
        "active_candidate_snapshot": integrated_check,
        "verified_observations": {
            "buildings": per_building,
            "outdoor_tile_checks": outdoor,
            "notes": [
                "Mapped names or street addresses identify separate footprints. The pinned OSM tags and catalogue parent records identify no cross-ID building parts among these 55 features. Native roof, wall, glazing and shell nodes are grouped under their owning ID. Unnamed addressless footprints retain their own IDs because their real-world relationship is unverified.",
                "The official receipt verifies downloaded photo bytes for the Natural Resources Laboratory, the Oxford Research Unit and University House. Catalogue and receipt photos establish visual leads; photo camera calibration is unavailable.",
                "Mapped stair w26131577 has 40/40 sampled paving hits, with 17 hits more than 5 cm below native terrain. The four unpaved centerline samples in the area belong to mapped footway w1564562942. A separate site check is needed before changing either way.",
                "Native canopy counts are from explicit foliage mesh nodes. The OSM tree and woodland counts are coverage leads. Neither inventory gives independent canopy shape, species or visibility."
            ]
        },
        "proposed_changes": [{
            "id": "area01-oxford-research-unit-wall-projection",
            "building_id": BUILDING,
            "tile_id": "r00_c00",
            "scope": "Add the surveyed parking-side exterior projection only. Preserve the host roof, walls, glazing and paths. Keep the 9 cm thickness and finish identified as estimates. Do not infer supports or apertures from this surface.",
            "source_links": [
                "https://www.berkeley.edu/map/oxford-research-unit/",
                "https://www.berkeley.edu/wp-content/uploads/2024/04/oxford.jpg",
                "https://nature.berkeley.edu/node/229",
                "https://www.fisheries.noaa.gov/inport/item/79240",
                "https://www.openstreetmap.org/way/109187426"
            ],
            "photo_observation": "Berkeley's building photo shows a narrow continuous horizontal projection above the ground-level storefront along the parking-side elevation. The glass bays and supports are visible. The photograph is uncalibrated and supplies no dimensions or material measurement.",
            "integration_condition": "Verify and close the measured host-side gap after visually registering the edge in the candidate. The GLB preserves the original survey outline. The patch is a candidate exterior asset and a matching test, and needs an attachment pass before release.",
            "source_sha256": {str(path): digest(path) for path in (trial_glb, OUTLINE, FIT, PRIMARY, OLDER)},
            "mesh": str(patch_path),
            "mesh_sha256": digest(patch_path),
            "node": NODE,
            "transform": {
                "axes": "X east, Y up, Z south",
                "units": "meters",
                "asset_frame": "r00_c00 tile local",
                "scale": [1, 1, 1],
                "rotation_xyzw": [0, 0, 0, 1],
                "translation_to_assembled_m": trial_tile["translation_in_assembled_m"],
                "translation_to_world_m": trial_origin.tolist(),
                "native_meters_per_stud": native_manifest["meters_per_stud"]
            },
            "verification": verification
        }],
        "unresolved_gaps": [
            "Recheck for equivalent projection geometry once the integrated candidate has completed export. The patch was graded against packed native P516 and composed only in memory.",
            "Independent survey returns include points beneath the projection, so top-surface p90 is sensitive to lower surfaces. The fit does not establish underside, supports, exact edge contact, thickness or material.",
            "Ground, path and stair probes check sampled top-surface presence and conflicts with native terrain. Street-level continuity, exact stair risers, cross slopes and individual doorway clearance remain unverified.",
            "Gateway's construction postdates the roof comparison flights. Use dated project elevations or a newer as-built capture for its individual facade and roof features.",
            "Canopy shape and frontage details for address-only and unidentified footprints require current location-specific evidence."
        ],
        "artifacts": [str(patch_path), str(OUT / "verify_area.py")],
        "input_sha256": {str(path): digest(path) for path in (OSM, baseline_path, catalogue_path, receipt_path)},
        "evidence_ledger": str(LEDGER),
        "archived_matched_camera_comparison": {
            "path": str(TRIAL / "comparison.jpg"),
            "scope": "Earlier research control and trial. P516 before and candidate are compared numerically in this review."
        },
        "ledger_trials": ["P321–322 greenhouse roof", "P323–325 Oxford projection", "P509 pavement", "P516 art pass"]
    }
    assert len(per_building) == len(set(area["building_ids"])) == 55
    (OUT / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(verification, indent=2))
    for row in outdoor:
        print(row["tile"], row["osm_counts"], row["native_foliage_triangles"],
              [(name, len(row[name]), sum(p["paving_hits"] for p in row[name]), sum(p["probes"] for p in row[name]))
               for name in ("mapped_stairs", "mapped_paths")])


if __name__ == "__main__":
    main()
