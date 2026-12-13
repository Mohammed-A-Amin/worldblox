"""Compare the P516 brick to the archived compact landing on identical local probes."""
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point, box
import trimesh

from check_native import OUT, MANIFEST, digest
from worldblox.experiment import mesh_heights
from worldblox.grid import Grid
from worldblox.mapdata import load_map

TILE = "r03_c04"
MANIFEST_ARCHIVE = Path("build/wheeler-compact-landing/manifest.json")
GLB = MANIFEST_ARCHIVE.parent / "tiles" / (TILE + ".glb")
SURVEY_FIT = Path("research/transfer/entrance-relief/wheeler-landing.json")


def main():
    native = json.loads((OUT / "native-readback.json").read_bytes())
    archive = json.loads(MANIFEST_ARCHIVE.read_bytes())
    old = np.load(OUT / "wheeler-readback.npz")
    scan, stations, distances = (old[k] for k in ("survey", "stations", "sample_distances"))
    q = np.vstack((scan[:, :2], stations.reshape(-1, 2)))
    tile = next(t for t in archive["tiles"] if t["id"] == TILE)
    shift = np.array(archive["assembled_origin_east_up_south_m"]) + tile["translation_in_assembled_m"]
    scene = trimesh.load_scene(GLB, process=False)
    landing = np.full(len(q), np.nan)
    nodes = []
    for node in scene.graph.nodes_geometry:
        if "_brick_" not in node:
            continue
        t, key = scene.graph[node]
        mesh = scene.geometry[key].copy()
        mesh.apply_transform(t)
        hits = mesh_heights(mesh, q - shift[[0, 2]]) + shift[1]
        if np.isfinite(hits).any():
            nodes.append(node)
            landing = np.fmax(landing, hits)
    base = old["brick"]
    n = len(scan)
    held = scan[:, 5] == 603
    assert np.isfinite(base[:n][held]).all() and np.isfinite(landing[:n][held]).all()
    base_tracks = base[n:].reshape(3, -1)
    proposed_tracks = landing[n:].reshape(3, -1)
    far = distances >= 2.6
    shared = np.isfinite(base_tracks[:, far]) & np.isfinite(proposed_tracks[:, far])
    archived_sill = 89.80081939697266
    native_sill = 89.73688121795655
    p516_composition_sill = 89.8846206665039
    fit = next(row["fit"] for row in json.loads(SURVEY_FIT.read_bytes())
               if row["train"] == [604., 611., 612.])
    result = {
        "feature_id": "r7981332", "door_osm_node": 12632518271,
        "threshold_approach_way": "w1364194340", "tile_id": TILE,
        "target_material": "brick", "survey_source": "CA_AlamedaCo_3_2021",
        "survey_url": "https://usgs.entwine.io/CA_AlamedaCo_3_2021/ept.json",
        "fit_source": str(SURVEY_FIT), "fit_sha256": digest(SURVEY_FIT),
        "native_sha256": native["native_sha256"],
        "readback_npz_sha256": digest(OUT / "wheeler-readback.npz"),
        "archive_tile_glb": str(GLB), "archive_tile_glb_sha256": digest(GLB),
        "archive_manifest_sha256": digest(MANIFEST_ARCHIVE),
        "archive_matching_nodes": nodes, "archive_tile_to_metric_translation_east_up_south_m": shift.tolist(),
        "native_placement": {k: v for k, v in native.items() if k.endswith("_m") and "bounds" not in k},
        "meters_per_stud": native["meters_per_stud"],
        "held_strip": 603, "training_strips": [604, 611, 612], "held_probes": int(sum(held)),
        "native_held_mae_m": float(np.mean(abs(base[:n][held] - scan[held, 2]))),
        "archived_landing_held_mae_m": float(np.mean(abs(landing[:n][held] - scan[held, 2]))),
        "near_threshold_offsets_m": {"outward": .08, "lateral": [-.4, 0., .4]},
        "native_brick_at_threshold_m": base_tracks[:, 0].tolist(),
        "archived_brick_at_threshold_m": proposed_tracks[:, 0].tolist(),
        "native_sill_m": native_sill, "archive_sill_m": archived_sill,
        "archived_composition_landmark_sill_m": p516_composition_sill,
        "native_max_threshold_gap_m": float(max(abs(base_tracks[:, 0] - native_sill))),
        "archived_patch_and_archive_sill_max_gap_m": float(max(abs(proposed_tracks[:, 0] - archived_sill))),
        "archived_patch_under_archived_composition_landmark_sill_max_gap_m": float(max(abs(proposed_tracks[:, 0] - p516_composition_sill))),
        "far_probes_paired": int(shared.sum()),
        "far_probes_coverage_changes": int(np.count_nonzero(np.isfinite(base_tracks[:, far]) != np.isfinite(proposed_tracks[:, far]))),
        "far_max_difference_m": float(np.max(abs(base_tracks[:, far][shared] - proposed_tracks[:, far][shared]))) if shared.any() else None,
        "integration": "Use the archived fit as evidence for a local blend inside the current way outline. Compose against a jointly verified entry/sill. The experimental tile is not a replacement for the integrated tile.",
    }
    result["fit_coefficients"] = {k: fit[k] for k in ("side_slope", "out_slope", "sill_m")}
    result["fit_formula"] = (
        "y = sill_m + side_slope * lateral_m + out_slope * (outward_m - 0.08); "
        "lateral/outward coordinates are dot products with the respective axis after subtracting the door origin."
    )
    for key in ("side_axis_east_south", "out_axis_east_south"):
        result["native_placement"][key] = native[key]
    (OUT / "wheeler-landing-evidence.json").write_text(json.dumps(result, indent=2) + "\n")

    manifest = json.loads(MANIFEST.read_bytes())
    features, scenery, source = load_map(Grid(manifest["bounds_wsen"]), Path(".cache/osm"))
    tiles = {t["id"]: box(*t["bounds_east_south_m"]) for t in manifest["tiles"] if t["id"] in native["tile_inventory"]}
    inventories = {}
    for tid, boundary in tiles.items():
        entries = [{"id": f.id, "kind": f.kind, "material": f.material, "name": f.tags.get("name"),
                    "highway": f.tags.get("highway"), "centerline_in_tile_m": round(f.centerline.intersection(boundary).length, 2) if f.centerline is not None else None}
                   for f in scenery.features if f.geometry.intersects(boundary)]
        mapped_doors = [{"node": d.node, "feature": fid, "east_south_m": d.origin.tolist()}
                        for fid, doors in scenery.entrances.items() for d in doors if boundary.covers(Point(d.origin))]
        inventories[tid] = {"feature_rows": entries, "mapped_doors": mapped_doors}
    lookup = {i: (p, t) for i, p, t in features}
    adjacent = {}
    for fid in ("w1034706054", "w1543112788"):
        poly, tags = lookup[fid]
        adjacent[fid] = {"tags": tags, "shared_boundary_with": [
            {"id": k, "name": v[1].get("name"), "shared_m": round(poly.boundary.intersection(v[0].boundary).length, 2)}
            for k, v in lookup.items() if k != fid and poly.boundary.intersection(v[0].boundary).length > .5]}
    (OUT / "mapped-outdoors.json").write_text(json.dumps({"tiles": inventories, "unnamed_feature_contacts": adjacent}, indent=2) + "\n")


if __name__ == "__main__":
    main()
