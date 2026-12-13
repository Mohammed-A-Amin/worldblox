"""Reproduce Area 05 inventory and the Giannini stair integration control."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box

import json

from native_subset import read_native, triangles
from worldblox.grid import Grid

OUT = Path(__file__).parent
DETAIL = OUT.parents[1]
NATIVE = Path("build/berkeley-native-p516")
MAP = Path(".cache/osm/a34cccfeb0fa9cfd8466a8b1.json")
SOURCE = Path("research/berkeley/giannini-views")
PHOTO_SOURCE = "https://www.berkeley.edu/wp-content/uploads/2024/04/giannini.jpg"
STEREO_SOURCE = "https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/tree/ba2938ee53ed123b179e1fc1b1adad58ae83c97e/giannini-hall"
CAMPUS_SOURCE = "https://dac.berkeley.edu/wayfinding/campus-buildings/giannini-hall"


def read(path):
    return json.loads(path.read_text())


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def ground_hit(tri, x, z):
    u = tri[:, 1] - tri[:, 0]
    v = tri[:, 2] - tri[:, 0]
    dx, dz = x - tri[:, 0, 0], z - tri[:, 0, 2]
    det = u[:, 0] * v[:, 2] - u[:, 2] * v[:, 0]
    keep = abs(det) > 1e-8
    a = (dx[keep] * v[keep, 2] - dz[keep] * v[keep, 0]) / det[keep]
    b = (u[keep, 0] * dz[keep] - u[keep, 2] * dx[keep]) / det[keep]
    hit = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
    return (tri[keep, 0, 1] + a * u[keep, 1] + b * v[keep, 1])[hit]


def main():
    assignment = next(a for a in read(DETAIL / "area-reviews/assignments.json") if a["id"] == "05")
    tiles, ids = assignment["tiles"], assignment["building_ids"]
    audit = read(DETAIL / "baseline-audit.json")
    catalogue = read(DETAIL / "campus-photo-catalogue-expanded.json")
    photos = read(DETAIL / "photo-reference/download-receipt.json")["records"]
    geo = read(NATIVE / "Rebuilt/geometry/manifest.json")
    origin = np.array(geo["assembled_origin_east_up_south_m"])
    grid = Grid(geo["bounds_wsen"])
    tile_bounds = {tile.key: tile.polygon for tile in grid.tiles() if tile.key in tiles}
    place = next(NATIVE.glob("Roblox Studio/**/*.rbxlx"))
    package, native = read_native(place)
    assert sha256(package).hexdigest() == audit["sha256"]
    mesh_entries = [row for row in native["meshes"] if not row.get("collisionProxy")]
    assert sha256(MAP.read_bytes()).hexdigest() in catalogue["map_sha256"].values()
    elements = read(MAP)["elements"]
    nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    ways = {"w" + str(e["id"]): e for e in elements if e["type"] == "way"}

    def way_coords(way):
        points = [nodes[k] for k in way["nodes"] if k in nodes]
        return np.column_stack(grid.project([p["lon"] for p in points], [p["lat"] for p in points]))

    footprint = {fid: Polygon(way_coords(ways[fid])) for fid in ids}
    official_photo_notes = {
        "w24024683": "Repeated horizontal balcony bands and a recessed, screened lower level.",
        "w24024680": "Paved approach beside lawn and mature trees immediately in front of the entry canopy. The tile has no native foliage material chunk.",
        "w24024682": "Regular punched window rows, with columns at a recessed lower bay.",
        "w24024685": "Red pitched roof, two pale chimneys and green shutters front a paved terrace.",
        "w431328514": "Tall glazed section with projecting overhead slats, adjacent tan wings and planted verge.",
        "w24025040": "Long formal colonnade and brick-toned central entrance steps, with lawn and foreground tree canopy.",
        "w24025041": "Curved central pavilion with rusticated masonry and a tall arched opening.",
        "w24025042": "Pale masonry exterior with lawn and a mature foreground tree. The separate stereo series documents the main stair geometry.",
    }
    inventory = []
    audit_by_id = {r["id"]: r for r in audit["building_records"]}
    for fid in ids:
        row = audit_by_id[fid]
        c = catalogue["buildings"][fid]
        parent = c["parent"]
        mount = [e for e in mesh_entries if f"_{fid}_" in e["node"]]
        shells = [e for e in mount if "_building" in e["node"]]
        assert len({e["node"] for e in shells}) == row["native_shell_nodes"]
        entrances = [
            {"osm_node": n["id"], "tags": n["tags"]}
            for key in ways[fid]["nodes"] if (n := nodes.get(key)) and "entrance" in n.get("tags", {})
        ]
        records = [p for p in photos if set(p["features"]) & {fid, parent}]
        for p in records:
            if p["status"] == "downloaded":
                assert sha256((DETAIL / "photo-reference" / p["file"]).read_bytes()).hexdigest() == p["image_sha256"]
        inventory.append({
            **row, "real_building": row["name"] or "Unidentified mapped standalone structure",
            "mapped_parent": parent, "osm_tags": ways[fid]["tags"],
            "source_url": "https://www.openstreetmap.org/way/" + fid[1:],
            "centroid_east_south_m": list(footprint[fid].centroid.coords)[0],
            "footprint_area_sqm": footprint[fid].area, "native_mesh_nodes": [e["node"] for e in mount],
            "osm_footprint_entrances": entrances, "photo_receipts": records,
            "official_photo_observation": official_photo_notes.get(fid),
            "commons_candidates": len(c["candidate_files"]), "screened_photo_stations": len(c["camera_screened_stations"]),
        })
    unnamed = next(r for r in inventory if r["id"] == "w1099694530")
    unnamed["nearest_named_footprints"] = sorted(
        ({"name": audit_by_id[fid]["name"], "distance_m": poly.distance(footprint[unnamed["id"]])}
         for fid, poly in footprint.items() if fid != unnamed["id"]),
        key=lambda r: r["distance_m"],
    )[:3]

    outdoor = {}
    for tile, bounds in tile_bounds.items():
        trees = [n["id"] for n in nodes.values() if n.get("tags", {}).get("natural") == "tree"
                 and bounds.covers(Point(*grid.project(n["lon"], n["lat"])))]
        paths, steps = [], []
        for fid, way in ways.items():
            if way.get("tags", {}).get("highway") not in {"footway", "path", "pedestrian", "steps"}:
                continue
            coords = way_coords(way)
            if len(coords) < 2 or not LineString(coords).intersects(bounds):
                continue
            if way["tags"]["highway"] == "steps":
                steps.append({"id": fid, "tags": way["tags"]})
            else:
                paths.append(fid)
        material_faces = Counter()
        for e in mesh_entries:
            if match := re.fullmatch(tile + r"_([a-z_]+)(?:_\d+)?", e["node"]):
                material_faces[match[1]] += e["faces"]
        posts = np.load(NATIVE / f"Rebuilt/geometry/terrain/{tile}.npy")
        finite = posts[np.isfinite(posts)]
        outdoor[tile] = {
            "native_material_triangles": material_faces, "mapped_tree_nodes": trees,
            "mapped_path_ways": paths, "mapped_step_ways": steps,
            "terrain_posts_shape": list(posts.shape), "terrain_finite": int(len(finite)),
            "terrain_elevation_range_m": [float(finite.min()), float(finite.max())],
        }

    toe_path = SOURCE / "toe-fit.json"
    independent_path = SOURCE / "independent-grade.json"
    toe = read(toe_path)
    independent = read(independent_path)
    assert sha256(toe_path.read_bytes()).hexdigest() == independent["seals"]["toe-fit.json"]
    names = ("low_left_outer", "low_left_front", "low_right_front", "low_right_outer")
    points = np.array([toe["source_controls"][name]["xyz_world"] for name in names])
    section = box(*np.r_[points[:, [0, 2]].min(axis=0) - 2, points[:, [0, 2]].max(axis=0) + 2])
    survey_check = independent["methods"]["stereo_toe"]
    sample_bounds = [425, 229, 439, 250]

    def check_native(place_package, metadata, base_origin):
        parts = {}
        decoded = 0
        for entry in metadata["meshes"]:
            name = entry["node"]
            if entry.get("collisionProxy") or not re.match(r"r01_c0[23]_(?:ground|concrete|brick|asphalt|pavers|grass|.*w24025042)", name):
                continue
            center = np.array(entry["center"]) * metadata["metersPerStud"] + base_origin
            if name.endswith("_ground") and not section.buffer(22).covers(Point(*center[[0, 2]])):
                continue
            tri = triangles(place_package, entry, metadata["metersPerStud"], base_origin)
            xy = tri[:, :, [0, 2]]
            keep = np.all(xy.max(axis=1) >= sample_bounds[:2], axis=1) & np.all(xy.min(axis=1) <= sample_bounds[2:], axis=1)
            parts.setdefault(name, []).append(tri[keep])
            decoded += 1
        parts = {name: np.concatenate(group) for name, group in parts.items() if any(len(t) for t in group)}
        probes = []
        for point in points:
            surfaces = {}
            for name, tri in parts.items():
                hits = ground_hit(tri, point[0], point[2])
                nearby = hits[abs(hits - point[1]) < 5]
                if len(nearby):
                    surfaces[name] = round(float(max(nearby)), 5)
            probes.append({"ground_and_paving_hits_within_5m": surfaces,
                           "highest_hit_minus_control_m": round(max(surfaces.values()) - point[1], 4) if surfaces else None})
        direction = points[2, [0, 2]] - points[1, [0, 2]]
        normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        pavement = np.concatenate([tri for name, tri in parts.items() if "_building" not in name])
        profiles = []
        for fraction in (.25, .5, .75):
            center = points[1, [0, 2]] + fraction * direction
            profile = []
            for offset in (-.3, -.15, 0, .15, .3):
                hits = ground_hit(pavement, *(center + offset * normal))
                profile.append(round(float(max(hits)), 5) if len(hits) else None)
            profiles.append({"fraction_along_straight_nosing": fraction, "highest_surface_m": profile})
        return {
            "cross_nosing_offsets_m": [-.3, -.15, 0, .15, .3],
            "cross_nosing_profiles": profiles,
            "decoded_mesh_chunks": decoded, "local_nodes_with_triangles_in_probe_box": sorted(parts),
            "dedicated_stair_chunks_near_toe": [
                name for name in parts if re.fullmatch(r"r01_c0[23]_concrete_9\d\d", name)
                or (("stair" in name.lower()) and "_w24025042_" in name)
            ],
            "point_probes": dict(zip(names, probes)),
        }

    before = check_native(package, native, origin)
    candidate = list((DETAIL / "complete").glob("Roblox Studio/**/*.rbxlx"))
    candidate_check = {"status": "No integrated native place was available at replay time"}
    candidate_geometry = DETAIL / "complete/Rebuilt/geometry"
    if (candidate_geometry / "manifest.json").is_file():
        candidate_geo = read(candidate_geometry / "manifest.json")
        candidate_check["intermediate_geometry_manifest"] = {
            "assignment_ids_present": [fid for fid in ids if any(f["id"] == fid for f in candidate_geo["features"])],
            "area_tile_triangle_counts": {
                t["id"]: t["triangles"] for t in candidate_geo["tiles"] if t["id"] in tiles
            },
            "terrain_max_absolute_delta_m": {
                tile: float(np.nanmax(np.abs(
                    np.load(candidate_geometry / f"terrain/{tile}.npy")
                    - np.load(NATIVE / f"Rebuilt/geometry/terrain/{tile}.npy")
                ))) for tile in tiles
            },
        }
    if candidate and (DETAIL / "complete/Generation evidence.json").is_file():
        candidate_geo = read(DETAIL / "complete/Rebuilt/geometry/manifest.json")
        payload, metadata = read_native(candidate[0])
        candidate_check.update({
            "status": "Read back selected native mesh chunks",
            "sha256": sha256(payload).hexdigest(),
            **check_native(payload, metadata, np.array(candidate_geo["assembled_origin_east_up_south_m"])),
        })

    artifact = {
        "id": "w24025042-southeast-lowest-nosing", "host_building_id": "w24025042",
        "owner_tile": "r01_c02", "intersected_tiles": ["r01_c02", "r01_c03"],
        "role": "Integration control polyline of four observed contour bends. Side-wing chords are straight constraints between landmarks, with the actual rounded outlines still unresolved.",
        "axes": ["east", "up", "south"], "unit": "metres", "grid_bounds_wsen": geo["bounds_wsen"],
        "assembled_transform": {"subtract_m": origin.tolist(), "divide_by_for_studs": geo["meters_per_stud"]},
        "point_names": names, "absolute_points_m": points.tolist(),
        "assembled_points_studs": ((points - origin) / geo["meters_per_stud"]).tolist(),
        "segments": [[0, 1], [1, 2], [2, 3]],
        "archived_registration_path": str(toe_path), "archived_registration_sha256": sha256(toe_path.read_bytes()).hexdigest(),
        "source_links": [PHOTO_SOURCE, STEREO_SOURCE, CAMPUS_SOURCE],
        "numeric_check": {
            "outer_span_m": float(np.linalg.norm((points[3] - points[0])[[0, 2]])),
            "straight_run_m": float(np.linalg.norm((points[2] - points[1])[[0, 2]])),
            "held_out_aerial_outer_span_m": independent["reference_lower_outer_m"],
            "held_out_aerial_straight_run_m": independent["reference_lower_straight_m"],
            "held_out_aerial_four_bend_mean_error_m": survey_check["toe"]["mean_horizontal_m"],
            "held_out_aerial_four_bend_max_error_m": survey_check["toe"]["max_horizontal_m"],
            "held_out_camera_four_bend_errors_px": [read(SOURCE / "stair-check/results.json")["points"][name]["heldout_full_px"] for name in names],
        },
    }
    assert np.allclose(np.array(artifact["assembled_points_studs"]) * geo["meters_per_stud"] + origin, points)
    assert abs(artifact["numeric_check"]["outer_span_m"] - independent["reference_lower_outer_m"]) < .05
    assert abs(artifact["numeric_check"]["straight_run_m"] - independent["reference_lower_straight_m"]) < .2
    write("giannini-nosing-control.json", artifact)
    artifact_sha256 = sha256((OUT / "giannini-nosing-control.json").read_bytes()).hexdigest()
    write("review.json", {
        "area_id": "05", "tile_ids": tiles, "covered_ids": ids,
        "verified_observations": {
            "baseline_sha256": audit["sha256"], "building_groups": inventory,
            "outdoor_by_tile": outdoor, "giannini_toe_native_probe_box_east_south": sample_bounds,
            "giannini_toe_native_baseline": before, "integrated_candidate": candidate_check,
        },
        "proposed_changes": [{
            "id": artifact["id"],
            "scope": "Restore the lowest flared nosing of Giannini Hall's southeast main entrance stair. Use the four georeferenced bend anchors across the r01_c02/r01_c03 seam. Treat the courtyard tie-in and host-wall attachment as separate merge checks.",
            "source_links": artifact["source_links"],
            "artifact": "giannini-nosing-control.json", "artifact_sha256": artifact_sha256,
            "prior_approach": "See the earlier verified stair replay in build/berkeley-campus-local-stair and research/TRIALS.md. That asset used inferred intermediate treads and belongs to an earlier campus assembly.",
            "acceptance": "Match the four control bends with aerial registration uncertainty in mind. Check projected contour in frame 225 and continuous terrain, pavement and collision support on both sides of the seam.",
        }],
        "unresolved_gaps": [
            "Independent façade measurements are absent for all 12 assigned baseline IDs. Source photo counts and mapped doorway tags do not verify individual windows or threshold geometry.",
            "The contemporary roof shape and street frontage of Anchor House require date-matched evidence before edits. The older flight may predate that construction.",
            "w1099694530 is mapped as a standalone unnamed structure with no catalogue photo. Its ownership and real name remain unresolved.",
            "Tree and path inventories compare mapping and emitted meshes. Canopy dimensions, unmapped trees, stair continuity away from Giannini and public approach accessibility still require independent ground-level evidence.",
            "Morgan Hall reference shows mature entry-side crowns, while the assigned tile emits no foliage mesh. Canopy location, height and survey epoch need checking before planting geometry.",
            "The four-bend control is horizontal geometry with elevation tied to the earlier classified-ground datum. It does not measure the rounded wing profile, riser heights, rear tips, or doorway position.",
        ],
        "artifact_paths": ["review.json", "giannini-nosing-control.json", "native_subset.py", "replay.py", "PLAN.md"],
    })


if __name__ == "__main__":
    main()
