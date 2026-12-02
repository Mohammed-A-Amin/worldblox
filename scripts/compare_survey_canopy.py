"""Compare two geometry releases at identical sites and report canopy placement risk."""

import argparse
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.campus_environment_grade import _lattice, grade_environment
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.street_review import surface_heights, surface_meshes
from worldblox.survey import prepare_survey


def read(folder, name):
    return json.loads((folder / name).read_text())


def ray_differences(grid, origin, scenes, survey):
    delta = Counter()
    errors = [[], []]
    for tile in grid.tiles():
        points = _lattice(tile.bounds)
        x, z = points.T
        local = points - origin[[0, 2]]
        surfaces = [surface_meshes(scene, tile.key, {"foliage"}) for scene in scenes]
        ground = surface_heights(surfaces[0].get("ground"), local) + origin[1]
        candidate_ground = surface_heights(surfaces[1].get("ground"), local) + origin[1]
        if not np.allclose(ground, candidate_ground, atol=1e-6, rtol=0, equal_nan=True):
            raise ValueError("Ground geometry differs at the paired sample sites")
        foliage = [
            surface_heights(s.get("foliage"), local) + origin[1] for s in surfaces
        ]
        prev, now = [y >= ground + 2 for y in foliage]
        added = ~prev & now
        base = survey.ground(x, z)
        ref_top = survey.reference_surface(x, z)
        old_height = ref_top - base
        primary_height = survey.surface(x, z) - base
        red = survey.color(x, z)[:, 0].astype(float)
        nir = survey.nir(x, z)
        if nir is None:
            raise ValueError("Paired optical/height comparison requires an NIR band")
        sum_bands = red + nir
        green = (nir - red) >= 0.35 * sum_bands
        valid = (sum_bands > 0) & np.isfinite(old_height)
        delta.update(
            new_exported_crown_samples=int(added.sum()),
            previously_covered_now_missing=int((prev & ~now).sum()),
            new_earlier_flight_or_imagery_missing=int((added & ~valid).sum()),
            new_low_in_both_flights=int(
                (added & (old_height < 2) & (primary_height < 2)).sum()
            ),
        )
        for tag, condition in {"tall": old_height >= 2, "low": old_height < 2}.items():
            for spectral, mask in {
                "green": green,
                "below_green_threshold": ~green,
            }.items():
                delta[f"new_{tag}_{spectral}"] += int(
                    (added & valid & condition & mask).sum()
                )
        common = prev & now & valid & green & (old_height >= 2)
        for y, err in zip(foliage, errors):
            err.extend((y[common] - ref_top[common]).tolist())
    return dict(delta), [
        {
            "samples": len(ds),
            "median_absolute_m": float(np.median(np.abs(ds))) if ds else None,
            "p90_absolute_m": float(np.quantile(np.abs(ds), 0.9)) if ds else None,
        }
        for ds in errors
    ]


def clearances(accepted, buildings, scenery):
    xy = np.array([p["east_south_m"] for p in accepted], dtype=float).reshape(-1, 2)
    points = shapely.points(xy)
    radii = np.array([p["radius_m"] for p in accepted])
    groups = {
        "building_footprints": [p for _, p, _ in buildings],
        "mapped_roads_paths_steps_bridges": [
            f.geometry
            for f in scenery.features
            if f.kind in {"road", "steps", "bridge"}
        ],
        "mapped_water": [f.geometry for f in scenery.features if f.material == "water"],
        "existing_grove_or_tree_conservative_envelopes": [
            f.geometry.buffer(7.5)
            for f in scenery.features
            if f.kind in {"grove", "tree"}
        ],
    }
    result = {}
    for name, shapes in groups.items():
        idx, dist = shapely.STRtree(shapes).query_nearest(
            points, all_matches=False, return_distance=True
        )
        distance = dist - radii[idx[0].astype(int)]
        result[name] = {
            "overlap_count": int((distance < -1e-6).sum()),
            "minimum_clearance_m": float(distance.min()) if len(distance) else None,
        }
    return result


def compare(baseline, candidate, cache):
    folders = [baseline, candidate]
    manifests = [read(p, "manifest.json") for p in folders]
    for field in (
        "bounds_wsen",
        "tile_size_m",
        "policy",
        "assembled_origin_east_up_south_m",
    ):
        if manifests[0][field] != manifests[1][field]:
            raise ValueError(f"Pair has different {field}")
    grades = [grade_environment(p, cache) for p in folders]
    for key in ("osm_responses_sha256", "survey_snapshot_ids"):
        if grades[0][key] != grades[1][key]:
            raise ValueError(f"Pair has different {key}")
    origin = np.array(manifests[0]["assembled_origin_east_up_south_m"])
    grid = Grid(manifests[0]["bounds_wsen"], manifests[0]["tile_size_m"])
    survey = prepare_survey(grid, cache / "worldblox")
    buildings, scenery, src = load_map(grid, cache / "osm")
    if src["responses_sha256"] != grades[0]["osm_responses_sha256"]:
        raise ValueError("OSM snapshots differ from release")
    scenes = [
        trimesh.load(
            p / m["assembly"], force="scene", process=False, skip_materials=True
        )
        for p, m in zip(folders, manifests)
    ]
    delta, common = ray_differences(grid, origin, scenes, survey)
    catalog = read(candidate, "survey-canopy.json")
    claims = catalog["accepted"]
    xy = np.array([c["east_south_m"] for c in claims], dtype=float).reshape(-1, 2)
    old = survey.reference_surface(*xy.T) - survey.ground(*xy.T)
    return {
        "method": "Paired exported geometry on identical 4 m sites. The baseline diagnosis motivated the candidate. Earlier returns, primary ground and primary imagery form a diagnostic proxy. No tree-instance ground truth or independently mapped species.",
        "assembly_sha256": [g["assembly_sha256"] for g in grades],
        "source_snapshots": grades[0]["survey_snapshot_ids"],
        "candidate_eligible_peaks": catalog["eligible_peaks"],
        "candidate_dropped_map_or_existing_tree": catalog[
            "excluded_by_map_or_existing_crown"
        ],
        "candidate_accepted": len(claims),
        "vegetation_by_release": [g["totals"]["vegetation"] for g in grades],
        "additional_ray_hits": delta,
        "error_on_common_sites_by_release": common,
        "historical_center_support": {
            "with_height": int(np.isfinite(old).sum()),
            "at_least_two_m": int((old >= 2).sum()),
            "below_two_m": int((old < 2).sum()),
        },
        "crown_disks_vs_input_geometry": clearances(claims, buildings, scenery),
        "triangles": [sum(t["triangles"] for t in m["tiles"]) for m in manifests],
        "glb_bytes": [m["assembly_bytes"] for m in manifests],
        "tiles_with_changed_crown_coverage": sum(
            any(
                entry["vegetation"][k] != grades[0]["tiles"][t]["vegetation"][k]
                for k in ("matched_crown_samples", "exported_crown_hits")
            )
            for t, entry in grades[1]["tiles"].items()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.cache)
    result["reproduce_from_repository_root"] = shlex.join(
        ["python", "-m", "scripts.compare_survey_canopy", *sys.argv[1:]]
    )
    write_json(args.output, result)
