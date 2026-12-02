"""Compare exported survey crowns at identical independent height and field sites."""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import park
import shapely
import trimesh
from inventory import field_observations, matched_stems
from overhang import is_path, path_sites, propose
from shapely import Point, STRtree

from worldblox.canopy import _exclusions, infer_survey_canopy
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.mapdata import Feature, Scenery, _prop, load_map
from worldblox.street_review import surface_heights, surface_meshes
from worldblox.terrain_fit import raster_centers

HERE = Path(__file__).resolve().parent
REGIONS = {
    "mosswood": park.MODEL,
    "berkeley": Path("build/berkeley-survey-guided"),
    "oakland": Path("build/review-group-replay/oakland-production-rigid/rigid"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(grid, survey, radii, filename):
    scene = trimesh.Scene()
    for (x, z), radius in sorted(radii.items()):
        h = round(float(survey.surface(x, z) - survey.ground(x, z)), 3)
        feature = Feature(
            f"survey-crown:{x}:{z}",
            "tree",
            "",
            Point(x, z),
            {"height": str(h), "diameter_crown": str(2 * radius)},
        )
        for material, mesh in _prop(feature, grid.polygon, survey):
            key = f"{feature.id}_{material}"
            scene.add_geometry(mesh, node_name=key, geom_name=key)
    filename.write_bytes(scene.export(file_type="glb"))
    return trimesh.load(filename, force="scene", process=False)


def signed_error(values):
    values = values[np.isfinite(values)]
    return {
        "n": len(values),
        "absolute_mean_m": float(np.mean(np.abs(values))) if len(values) else None,
        "p90_abs_m": float(np.quantile(np.abs(values), 0.9)) if len(values) else None,
    }


def sampled_heights(scene, radii, grid):
    """Sample every occupied square-metre cell center, including overlapping crowns."""
    output = {}
    for (x, z), radius in radii.items():
        mesh = scene.geometry[f"survey-crown:{x}:{z}_foliage"]
        xy = raster_centers(
            (
                max(0, x - radius),
                max(0, z - radius),
                min(grid.width, x + radius + 1e-8),
                min(grid.height, z + radius + 1e-8),
            ),
            1,
            (0.5, 0.5),
        )
        y = mesh_heights(mesh, xy)
        for pt, height in zip(xy[np.isfinite(y)], y[np.isfinite(y)]):
            key = tuple(pt)
            output[key] = max(height, output.get(key, -np.inf))
    return output


def occupied_observations(all_xy, survey):
    x, z = all_xy.T
    earlier = survey.reference_surface(x, z)
    ground = survey.ground(x, z)
    red = survey.color(x, z)[:, 0].astype(float)
    nir = survey.nir(x, z).astype(float)
    green = (nir + red > 0) & (nir - red >= 0.35 * (nir + red))
    return earlier, ground, green


def counts(mask, older, ground, green):
    measured = np.isfinite(older) & np.isfinite(ground)
    high = measured & (older >= ground + 2)
    return {
        "sites": int(mask.sum()),
        "earlier_unmeasured": int((mask & ~measured).sum()),
        "earlier_tall": int((mask & high).sum()),
        "earlier_low": int((mask & measured & ~high).sum()),
        "earlier_tall_and_green": int((mask & high & green).sum()),
    }


def clearance(scene, radii, original, paths, hard, grid, compiled, manifest):
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    xy_groups, below_groups = [], []
    distances, hard_clear, trunks = [], [], []
    adjusted = [key for key, r in radii.items() if r != original.get(key)]

    def footprint(mesh):
        return shapely.MultiPoint(mesh.vertices[:, [0, 2]]).convex_hull

    keys = list(radii)
    all_crowns = STRtree(
        [footprint(scene.geometry[f"survey-crown:{x}:{z}_foliage"]) for x, z in keys]
    )
    neighboring_intersections = set()
    for x, z in adjusted:
        radius = radii[x, z]
        crown = scene.geometry[f"survey-crown:{x}:{z}_foliage"]
        stem = scene.geometry[f"survey-crown:{x}:{z}_bark"]
        stem_shape = footprint(stem)
        crown_shape = footprint(crown)
        for j in all_crowns.query(crown_shape, predicate="intersects"):
            if (
                keys[j] != (x, z)
                and crown_shape.intersection(all_crowns.geometries[j]).area > 1e-6
            ):
                neighboring_intersections.add(tuple(sorted(((x, z), keys[j]))))
        if len(paths):
            trunks.append(
                stem_shape.distance(paths.geometries[paths.nearest(stem_shape)])
            )
        if len(hard):
            hard_clear.append(
                crown_shape.distance(hard.geometries[hard.nearest(crown_shape)])
            )
        sites = path_sites(paths, x, z, radius)
        if len(sites):
            reflected = crown.copy()
            reflected.apply_scale([1, -1, 1])
            below = -mesh_heights(reflected, sites)
            ok = np.isfinite(below)
            xy_groups.extend(sites[ok])
            below_groups.extend(below[ok])
    if xy_groups:
        xy = np.asarray(xy_groups)
        for tile in grid.tiles():
            w, n, e, s = tile.bounds
            take = (w <= xy[:, 0]) & (xy[:, 0] < e) & (n <= xy[:, 1]) & (xy[:, 1] < s)
            if not np.any(take):
                continue
            surfaces = surface_meshes(
                compiled,
                tile.key,
                {
                    "asphalt",
                    "concrete",
                    "gravel",
                    "stone",
                    "wood",
                    "dirt",
                    "brick",
                    "sand",
                    "grass",
                    "metal",
                    "paving_stones",
                },
            )
            points = xy[take] - origin[[0, 2]]
            levels = np.asarray(
                [
                    surface_heights(mesh, points) + origin[1]
                    for mesh in surfaces.values()
                ]
            )
            highest = np.max(np.where(np.isfinite(levels), levels, -np.inf), axis=0)
            distances.extend((np.asarray(below_groups)[take] - highest).tolist())
    valid = np.asarray(distances)
    valid = valid[np.isfinite(valid)]
    return {
        "changed_crowns": len(adjusted),
        "neighboring_crowns_overlapping_in_plan": len(neighboring_intersections),
        "path_sites": len(distances),
        "sites_with_paved_or_ground_surface": len(valid),
        "under_2_5m": int((valid < 2.5).sum()),
        "minimum_over_rendered_surface_m": float(min(valid)) if len(valid) else None,
        "minimum_emitted_trunk_to_paths_m": min(trunks, default=None),
        "minimum_emitted_crown_to_other_blockers_m": min(hard_clear, default=None),
    }


def run(region, output, cache):
    if region == "mosswood":
        grid, survey = park.source(cache)
    else:
        grid, survey = run_path(str(HERE.parent / "crown-fitting/evaluate.py"))[
            "prepare"
        ](region, cache)
    buildings, scenery, source = load_map(grid, cache / "osm")
    _, baseline = infer_survey_canopy(grid, survey, buildings, scenery)
    original = {tuple(r["east_south_m"]): r["radius_m"] for r in baseline["accepted"]}
    methods = {"setback": (original, {})}
    for label, guard in [("trunk_only", False), ("observed", True)]:
        methods[label] = propose(grid, survey, buildings, scenery, original, guard)
    manifest = json.loads((REGIONS[region] / "manifest.json").read_bytes())
    path = REGIONS[region] / manifest["assembly"]
    compiled = trimesh.load(path, force="scene", process=False, skip_materials=True)
    paths = STRtree([f.geometry for f in scenery.features if is_path(f)])
    nonpaths = [f for f in scenery.features if not is_path(f)]
    hard = _exclusions(buildings, Scenery(nonpaths, scenery.index, scenery.bounds))
    observations, inventory_source = (
        field_observations(grid, cache) if region == "berkeley" else (None, None)
    )
    hits, result = {}, {}
    for name, (radii, decisions) in methods.items():
        asset = output / f"{region}-{name}.glb"
        scene = generate(grid, survey, radii, asset)
        hits[name] = sampled_heights(scene, radii, grid)
        nonclosed = [key for key, mesh in scene.geometry.items() if not mesh.is_volume]
        radius_changes = [
            {"xz": key, "old": original.get(key), "new": r}
            for key, r in radii.items()
            if original.get(key) != r
        ]
        result[name] = {
            "crowns": len(radii),
            "triangles": sum(len(m.faces) for m in scene.geometry.values()),
            "nonvolume_meshes": nonclosed,
            "decisions": decisions,
            "radius_changes": radius_changes,
            "sha256": digest(asset),
            "clearance": clearance(
                scene, radii, original, paths, hard, grid, compiled, manifest
            ),
        }
        if observations is not None:
            result[name]["city_tree_center_matches_survey_crowns_only"] = matched_stems(
                observations, np.array(list(radii))
            )
    xy = np.array(sorted(set().union(*(set(h) for h in hits.values()))))
    older, ground, green = occupied_observations(xy, survey)
    values = {
        m: np.array([d.get(tuple(pt), np.nan) for pt in xy]) for m, d in hits.items()
    }
    # Include the previously exported mapped/grove foliage to avoid counting a duplicate as new cover.
    compiled_heights = np.full(len(xy), np.nan)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    for tile in grid.tiles():
        w, n, e, s = tile.bounds
        take = (w <= xy[:, 0]) & (xy[:, 0] < e) & (n <= xy[:, 1]) & (xy[:, 1] < s)
        if np.any(take):
            mesh = surface_meshes(compiled, tile.key, {"foliage"}).get("foliage")
            compiled_heights[take] = (
                surface_heights(mesh, xy[take] - origin[[0, 2]]) + origin[1]
            )
    on_path = np.zeros(len(xy), dtype=bool)
    on_path[paths.query(shapely.points(xy), predicate="intersects")[0]] = True
    control = values["setback"]
    for name, top in values.items():
        strata = {"region": np.ones(len(xy), dtype=bool)}
        if region == "berkeley":
            col = np.floor(xy[:, 0] / grid.tile_size)
            strata.update(west=col < 5, buffer=col == 5, east=col > 5)
        result[name]["paired"] = {}
        for area, valid in strata.items():
            added = valid & np.isfinite(top) & ~np.isfinite(control)
            common = (
                valid & np.isfinite(top) & np.isfinite(control) & (older >= ground + 2)
            )
            result[name]["paired"][area] = {
                "new": counts(added, older, ground, green),
                "new_above_mapped_paths": counts(added & on_path, older, ground, green),
                "new_beyond_compiled_foliage": counts(
                    added & ~np.isfinite(compiled_heights), older, ground, green
                ),
                "previous_hits_lost": int(
                    (valid & np.isfinite(control) & ~np.isfinite(top)).sum()
                ),
                "common_tall_top": signed_error((top - older)[common]),
            }
    return {
        "region": region,
        "bounds": grid.bounds,
        "source_sha256": source["responses_sha256"],
        "survey": {
            k: (
                survey.provenance[k].get("snapshot_manifest_sha256")
                or survey.provenance[k].get("sha256")
            )
            for k in ("primary_lidar", "evaluation_only_lidar", "naip")
        },
        "context_glb_sha256": digest(path),
        "inventory": inventory_source,
        "methods": result,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("region", choices=REGIONS)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    a = cli.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    write_json(a.output / f"{a.region}.json", run(a.region, a.output, a.cache))
