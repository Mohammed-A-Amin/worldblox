"""Measure a released region and produce one repeatable work queue for its evaluators."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from pyproj import Geod

from .campus_building_grade import feature_nodes, grade_campus
from .campus_environment_grade import grade_environment
from .export import write_json
from .facade_evaluation import FacadeArtifact, assess_facades, load_facade_packet
from .grid import METERS_PER_STUD, Grid
from .view_selection import select_views


def scale_grade(scene, manifest):
    """Measure the transformed terrain in each tile, including the partial edge tiles."""
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    if manifest["meters_per_stud"] != METERS_PER_STUD:
        raise ValueError("Region and Roblox import unit conventions differ")
    origin = np.asarray(manifest["assembled_origin_east_up_south_m"])[[0, 2]]
    edges, errors = [], {}
    for tile in grid.tiles():
        node = tile.key + "_ground"
        if node not in scene.graph.nodes_geometry:
            raise ValueError(f"Missing ground for {tile.key}")
        transform, key = scene.graph[node]
        points = (
            trimesh.transform_points(scene.geometry[key].vertices, transform)[:, [0, 2]]
            + origin
        )
        bounds = np.r_[points.min(axis=0), points.max(axis=0)]
        edges.append(bounds)
        errors[tile.key] = float(np.max(np.abs(bounds - tile.bounds)))
    edges = np.asarray(edges)
    spans = edges[:, 2:].max(axis=0) - edges[:, :2].min(axis=0)
    w, s, e, n = grid.bounds
    lat = (n + s) / 2
    geod = Geod(ellps="WGS84")
    return {
        "meters_per_stud": METERS_PER_STUD,
        "exported_ground_span_east_south_m": spans.tolist(),
        "wgs84_midline_span_east_south_m": [
            geod.inv(w, lat, e, lat)[2],
            geod.inv(w, s, w, n)[2],
        ],
        "expected_horizontal_studio_studs": (spans / METERS_PER_STUD).tolist(),
        "tile_bbox_max_error_m": errors,
        "max_tile_bbox_error_m": max(errors.values()),
        "tile_tolerance_m": 0.002,
        "all_tile_bounds_pass": max(errors.values()) <= 0.002,
        "basis": "Actual transformed GLB vertices, projected grid control and WGS84 midlines. Studio sizes are expected import dimensions.",
    }


def photo_leads(inventory, manifest, map_hashes):
    if inventory is None:
        return {}
    ids = {f["id"]: f["owner"] for f in manifest["features"]}
    if (
        inventory["map_responses_sha256"] != map_hashes
        or inventory["bounds_wsen"] != manifest["bounds_wsen"]
        or {fid: b["tile"] for fid, b in inventory["buildings"].items()} != ids
    ):
        raise ValueError("Photo inventory and source feature snapshot differ")
    return {
        fid: len(
            {
                inventory["files"][f]["sha1"]
                for f in building["candidate_files"]
                if inventory["files"][f]["recognized_license_metadata"]
            }
        )
        for fid, building in inventory["buildings"].items()
    }


def work_items(manifest, buildings, environment, facades, leads, scale):
    """A public diagnostic queue. All observations shown to proposers are exposed."""
    items = []
    for f in buildings["features"]:
        fid = f["id"]
        face_grade = facades.get(fid, {})
        n = leads.get(fid)
        if face_grade.get("views"):
            action = "Inspect missed visible details and seek independent views of the remaining elevations."
        elif n:
            action = "Identify current exterior views, separate capture sessions and register construction views to metric controls."
        else:
            action = "Find existing route imagery, building-linked photographs or surveyed elevations; retain the shell until evidence can be registered."
        items.append(
            {
                "kind": "building",
                "id": fid,
                "tile": f["owner_tile"],
                "name": f["name"],
                "assembly_sha256": buildings["assembly_sha256"],
                "mesh_nodes": f["mesh_nodes"],
                "mesh_bounds_east_up_south_m": f.get("mesh_bounds_east_up_south_m"),
                "source_footprint": f["footprint"],
                "independent_roof": f["independent_roof"],
                "facade_faces": face_grade.get("faces", {}),
                "facade_status": "registered_view_measured"
                if face_grade.get("views")
                else "no_registered_reference",
                "candidate_images_with_recognized_license_metadata": n,
                "next_facade_action": action,
            }
        )
    for tile in manifest["tiles"]:
        key = tile["id"]
        t = environment["tiles"][key]
        tasks = []
        if scale["tile_bbox_max_error_m"][key] > scale["tile_tolerance_m"]:
            tasks.append("Repair the tile transform or unit scale.")
        if t["terrain"]["exported_ground_hits"] < t["terrain"]["grid_samples"]:
            tasks.append("Locate gaps in exported terrain.")
        if (
            t["routes"]["by_status"].get("material_present_at_or_above_terrain", 0)
            < t["routes"]["samples"]
        ):
            tasks.append(
                "Inspect the reported route locations for missing or buried geometry."
            )
        if t["water"].get("at_or_above_ground", 0) < t["water"].get(
            "mapped_positions", 0
        ):
            tasks.append("Check water visibility and channel or pool elevations.")
        if t["groundcover"].get("at_or_above_ground", 0) < t["groundcover"].get(
            "mapped_positions", 0
        ):
            tasks.append(
                "Inspect grass and playing-field overlays where the terrain covers them."
            )
        if t["vegetation"].get("reference_without_exported_crown", 0):
            tasks.append(
                "Inspect uncovered tall-green samples against the construction flight for missing crowns."
            )
        if not t["terrain"]["independent_ground"]["compared_samples"]:
            tasks.append("Find independent ground-height controls.")
        items.append(
            {
                "kind": "environment",
                "id": key,
                "tile": key,
                "assembly_sha256": environment["assembly_sha256"],
                "walk_camera": t["walking_view"],
                "checks": tasks,
                "route_examples": t["routes"]["example_findings"],
                "tile_bounds_east_south_m": tile["bounds_east_south_m"],
            }
        )
    return items


def run(
    build,
    output,
    *,
    cache=Path(".cache"),
    assembly=None,
    placement_receipt=None,
    photo_inventory=None,
    packets=(),
    camera_catalog=None,
    frame_budget=96,
    rebind_placed_facade=False,
    exposure_ledger=None,
):
    build, output = Path(build), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    manifest_path = build / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    artifact = FacadeArtifact(assembly or build / manifest["assembly"])
    scale = scale_grade(artifact.scene, manifest)
    buildings = grade_campus(
        build, cache, assembly=assembly, placement_receipt=placement_receipt
    )
    environment = grade_environment(build, cache, assembly=assembly)
    if {buildings["assembly_sha256"], environment["assembly_sha256"]} != {
        artifact.sha256
    }:
        raise ValueError("The evaluated assets changed during the review")
    features = {f["id"]: f for f in manifest["features"]}
    if {r["id"] for r in buildings["features"]} != set(features) or set(
        environment["tiles"]
    ) != set(scale["tile_bbox_max_error_m"]):
        raise ValueError("Incomplete region coverage")
    facades = {}
    placed = (
        json.loads(Path(placement_receipt).read_bytes()) if placement_receipt else None
    )
    owners = (
        feature_nodes(artifact.scene, manifest["features"], placed) if packets else {}
    )
    for path in packets:
        spec = load_facade_packet(path)
        fid = spec["feature_id"]
        if fid not in features or fid in facades:
            raise ValueError(f"Unknown or repeated facade feature: {fid}")
        if spec["views"]:
            allowed = set(owners.get(fid, ()))
            if rebind_placed_facade and placed and placed["feature_id"] == fid:
                if (
                    spec["target"].get("placed_landmark_sha256")
                    != placed["landmark_source_sha256"]
                ):
                    raise ValueError(
                        "Rebinding requires the same verified standalone landmark"
                    )
                spec["target"]["sha256"] = artifact.sha256
            if not set(spec["target"]["nodes"]) <= allowed or not np.allclose(
                spec["target"]["origin_east_up_south_m"],
                manifest["assembled_origin_east_up_south_m"],
                rtol=0,
                atol=1e-6,
            ):
                raise ValueError(
                    f"Facade target nodes or coordinate frame do not belong to {fid}"
                )
        facades[fid] = assess_facades(artifact, spec, exposure_ledger=exposure_ledger)
    inventory = (
        json.loads(Path(photo_inventory).read_bytes()) if photo_inventory else None
    )
    leads = photo_leads(inventory, manifest, buildings["source_osm_response_hashes"])
    items = work_items(manifest, buildings, environment, facades, leads, scale)
    selected = (
        select_views(build, camera_catalog, cache, frame_budget)
        if camera_catalog
        else None
    )
    if selected:
        by_feature = {}
        for frame in selected["selected"]:
            for fid in frame["feature_ids"]:
                by_feature.setdefault(fid, []).append(frame["frame"])
        for item in items:
            if item["kind"] == "building":
                item["shortlisted_street_frame_ids"] = by_feature.get(item["id"], [])
    inputs = [manifest_path, build / "sources.json", *packets]
    inputs += [
        Path(p) for p in (photo_inventory, placement_receipt, camera_catalog) if p
    ]
    report = {
        "schema": 1,
        "assembly_sha256": artifact.sha256,
        "bounds_wsen": manifest["bounds_wsen"],
        "source_files": [
            {"path": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
            for p in inputs
        ],
        "scale": scale,
        "tiles": len(environment["tiles"]),
        "building_features": len(features),
        "roof_status": buildings["roof_status_counts"],
        "environment_totals": environment["totals"],
        "features_with_photo_leads": sum(n > 0 for n in leads.values())
        if inventory
        else None,
        "features_with_registered_views": sum(
            bool(f["views"]) for f in facades.values()
        ),
        "faces_with_independent_measurements": sum(
            f["faces_with_independent_measurements"] for f in facades.values()
        ),
        "facade_evidence_status": dict(
            Counter(i["facade_status"] for i in items if i["kind"] == "building")
        ),
        "shortlist": {
            k: selected[k]
            for k in (
                "input_frames",
                "selected_frames",
                "candidate_features",
                "patches_with_second_angle",
            )
        }
        if selected
        else None,
        "work_items": len(items),
        "validation_role": "Shared diagnostic and regression measurements. Reserve a new capture session and geographic test before using feedback to select another generation rule.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "review"
        stage.mkdir()
        for file, value in [
            ("summary", report),
            ("buildings", buildings),
            ("environment", environment),
            ("facades", facades),
        ]:
            write_json(stage / (file + ".json"), value)
        if selected:
            write_json(stage / "selected-street-views.json", selected)
        with (stage / "work-queue.jsonl").open("w") as f:
            for item in items:
                f.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--assembly", type=Path)
    parser.add_argument("--placement-receipt", type=Path)
    parser.add_argument("--photo-inventory", type=Path)
    parser.add_argument("--camera-catalog", type=Path)
    parser.add_argument("--frame-budget", type=int, default=96)
    parser.add_argument(
        "--rebind-placed-facade",
        action="store_true",
        help="Remeasure an identical landmark in another verified assembly of the same region",
    )
    parser.add_argument(
        "--exposure-ledger",
        type=Path,
        help="Shared evaluator database for previously unseen, reserved captures",
    )
    parser.add_argument(
        "--facade-packet", dest="packets", type=Path, action="append", default=[]
    )
    args = parser.parse_args()
    result = run(**vars(args))
    print(
        f"{result['tiles']} tiles, {result['building_features']} building features, {result['work_items']} work items -> {args.output}"
    )


if __name__ == "__main__":
    main()
