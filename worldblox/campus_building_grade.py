"""Measure each mapped building in the actual regional GLB against its available evidence."""

import argparse
import json
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import shapely
import trimesh

from .buildings import _lattice
from .experiment import mesh_heights
from .export import write_json
from .grid import Grid
from .mapdata import load_map
from .street_review import verified_file
from .survey import prepare_survey


def feature_nodes(scene, features, placement):
    # Consume all three mesh indices from the right. OSM multipart IDs themselves
    # can contain an escaped numeric suffix (e.g. r12:1 becomes r12_1).
    owners = {(f["owner"], f["id"].replace(":", "_")): f["id"] for f in features}
    grouped = defaultdict(list)
    inserted = set(placement["inserted_nodes"]) if placement else set()
    names = set(scene.graph.nodes_geometry)
    if placement and (
        not inserted <= names or set(placement["removed_old_nodes"]) & names
    ):
        raise ValueError("Assembly nodes disagree with landmark replacement record")
    for name in sorted(names):
        if name in inserted:
            grouped[placement["feature_id"]].append(name)
            continue
        pieces = name.split("_", 2)
        if len(pieces) == 3:
            owner = "_".join(pieces[:2])
            feature = re.fullmatch(r"([wr][\d._]+)_\d+_\d+_\d+_[a-zA-Z].*", pieces[2])
            if feature and (fid := owners.get((owner, feature[1]))):
                grouped[fid].append(name)
    return grouped


def _world_mesh(scene, names, origin):
    bodies = []
    for name in names:
        transform, geometry = scene.graph[name]
        part = scene.geometry[geometry]
        vertices = trimesh.transform_points(part.vertices, transform) + origin
        # Geometry only: avoid duplicating texture atlases and material bindings.
        bodies.append(
            trimesh.Trimesh(vertices=vertices, faces=part.faces, process=False)
        )
    return trimesh.util.concatenate(bodies)


def footprint_grade(mesh, source):
    """Orthographic silhouette of all upward triangle faces, keeping actual recesses and holes."""
    tri = mesh.triangles[:, :, [0, 2]]
    ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    signed = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    surfaces = tri[signed < -1e-9]
    if not len(surfaces) or source.is_empty or source.area <= 0:
        return {"status": "ungraded_missing_plan_area"}
    silhouette = shapely.union_all(shapely.polygons(surfaces))
    shared = silhouette.intersection(source).area

    def span(p):
        return (np.asarray(p.bounds[2:]) - p.bounds[:2]).tolist()

    return {
        "status": "source_consistency",
        "source_area_m2": source.area,
        "mesh_silhouette_area_m2": silhouette.area,
        "source_east_south_span_m": span(source),
        "mesh_east_south_span_m": span(silhouette),
        "centroid_offset_m": source.centroid.distance(silhouette.centroid),
        "intersection_over_union": shared / (silhouette.area + source.area - shared),
        "fraction_of_source_covered": shared / source.area,
        "fraction_of_mesh_in_source": shared / silhouette.area,
    }


def _error_summary(heights, truth):
    keep = np.isfinite(heights)
    errors = heights[keep] - truth[keep]
    if not len(errors):
        return {"status": "ungraded_no_mesh_hits", "mesh_hits": 0}
    return {
        "status": "measured" if len(errors) >= 20 else "sparse",
        "mesh_hits": len(errors),
        "median_absolute_m": float(np.median(np.abs(errors))),
        "p90_absolute_m": float(np.quantile(np.abs(errors), 0.90)),
        "median_signed_mesh_minus_reference_m": float(np.median(errors)),
    }


def _screened_roof(xy, heights, truth, polygon, survey):
    nir = survey.nir(*xy.T) if hasattr(survey, "nir") else None
    if nir is None:
        return {"status": "ungraded_no_near_infrared_evidence"}
    red = np.asarray(survey.color(*xy.T)[:, 0], dtype=float)
    nir = np.asarray(nir, dtype=float)
    signal = red + nir
    ndvi = (nir - red) / np.maximum(signal, 1.0)
    keep = shapely.contains_xy(polygon.buffer(-1), *xy.T) & (signal > 0) & (ndvi < 0.28)
    if not np.any(keep):
        return {
            "status": "ungraded_no_screened_independent_returns",
            "reference_sites": 0,
        }
    measured = _error_summary(heights[keep], truth[keep])
    return {
        **measured,
        "reference_sites": int(keep.sum()),
        "hit_fraction": measured["mesh_hits"] / int(keep.sum()),
    }


def independent_roof_grade(mesh, polygon, survey):
    # Retain the 10 m benchmark annulus when supported. Expand once to 20 m only
    # if the sparse ground sampling fails to provide ten paired observations.
    for radius in (10, 20):
        ring = polygon.buffer(radius).difference(polygon.buffer(1))
        ground_sites = _lattice(ring, 3)
        delta = survey.reference_ground(*ground_sites.T) - survey.observed_ground(
            *ground_sites.T
        )
        delta = delta[np.isfinite(delta)]
        if len(delta) >= 10:
            break
    grade = {"datum_ground_pairs": len(delta), "ground_search_radius_m": radius}
    if len(delta) < 10:
        return {**grade, "status": "ungraded_insufficient_paired_ground"}
    offset = float(np.median(delta))
    mad = float(np.median(np.abs(delta - offset)))
    grade.update({"older_minus_primary_ground_m": offset, "ground_mad_m": mad})
    if abs(offset) > 1 or mad > 0.5:
        return {**grade, "status": "ungraded_unstable_ground_registration"}

    # Bound work for stadium-sized features. Both surveys are sampled in the same regional frame.
    spacing = max(2.5, np.sqrt(polygon.area / 1200))
    xy = _lattice(polygon, spacing)
    if not len(xy):
        # Real 1 m raster cell centers can still lie inside tiny source polygons.
        spacing = 1.0
        xy = _lattice(polygon, spacing)
    grade.update({"lattice_spacing_m": float(spacing), "interior_sites": len(xy)})
    if not len(xy):
        return {**grade, "status": "ungraded_no_interior_sites"}
    truth = survey.reference_surface(*xy.T) - offset
    eligible = np.isfinite(truth) & (truth > survey.ground(*xy.T) + 1.4)
    grade["earlier_elevated_return_sites"] = int(eligible.sum())
    if not np.any(eligible):
        return {**grade, "status": "ungraded_no_independent_roof_returns"}
    xy, truth = xy[eligible], truth[eligible]
    heights = mesh_heights(mesh, xy)
    measured = _error_summary(heights, truth)
    return {
        **grade,
        **measured,
        "hit_fraction": measured["mesh_hits"] / grade["earlier_elevated_return_sites"],
        "screened": _screened_roof(xy, heights, truth, polygon, survey),
    }


def grade_campus(
    build: Path,
    cache: Path,
    *,
    assembly: Path | None = None,
    placement_receipt: Path | None = None,
):
    build, cache = Path(build), Path(cache)
    manifest = json.loads((build / "manifest.json").read_text())
    sources = json.loads((build / "sources.json").read_text())
    features = manifest["features"]
    if len({f["id"] for f in features}) != len(features):
        raise ValueError("Manifest repeats a building feature ID")
    placement = (
        json.loads(Path(placement_receipt).read_text()) if placement_receipt else None
    )
    digest = manifest["assembly_sha256"]
    if placement:
        if placement["campus_source_sha256"] != digest or placement[
            "feature_id"
        ] not in {f["id"] for f in features}:
            raise ValueError(
                "Replacement record belongs to a different build or building"
            )
        digest = placement["output_sha256"]
    raw = verified_file(assembly or (build / manifest["assembly"]), digest)
    scene = trimesh.load(BytesIO(raw), file_type="glb", force="scene", process=False)
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    osm, _, provenance = load_map(grid, cache / "osm")
    if provenance["responses_sha256"] != sources["map"]["responses_sha256"]:
        raise ValueError(
            "Source footprints differ from this build's pinned OSM responses"
        )
    polygons = {fid: poly.intersection(grid.polygon) for fid, poly, _ in osm}
    reference = sources["survey"].get("evaluation_only_lidar")
    survey = prepare_survey(grid, cache / "worldblox") if reference else None
    naip_digest = sources["survey"].get("naip", {}).get("sha256")
    if survey:
        for key in ("primary_lidar", "evaluation_only_lidar"):
            if (
                survey.provenance[key]["snapshot_manifest_sha256"]
                != sources["survey"][key]["snapshot_manifest_sha256"]
            ):
                raise ValueError(
                    "Airborne source snapshot differs from the recorded build"
                )
        if survey.provenance.get("naip", {}).get("sha256") != naip_digest:
            raise ValueError(
                "Vegetation-screening imagery differs from the recorded build"
            )
    grouped = feature_nodes(scene, features, placement)
    origin = np.array(manifest["assembled_origin_east_up_south_m"])
    rows = []
    for feature in sorted(features, key=lambda f: f["id"]):
        fid = feature["id"]
        names = grouped.get(fid, [])
        poly = polygons.get(fid)
        row = {
            "id": fid,
            "name": feature["name"],
            "owner_tile": feature["owner"],
            "parent_id": provenance.get("building_parent_ids", {}).get(fid, re.split(r"[.:]", fid, maxsplit=1)[0]),
            "clipped_at_selection": feature["clipped_at_selection"],
            "mesh_nodes": len(names),
        }
        rows.append(row)
        if not names or poly is None or poly.is_empty:
            status = (
                "ungraded_missing_mesh"
                if not names
                else "ungraded_missing_source_footprint"
            )
            row["footprint"] = row["independent_roof"] = {"status": status}
            continue
        mesh = _world_mesh(scene, names, origin)
        row["mesh_bounds_east_up_south_m"] = mesh.bounds.tolist()
        row["mesh_extent_east_up_south_m"] = mesh.extents.tolist()
        row["expected_studio_extent_studs"] = (
            mesh.extents / manifest["meters_per_stud"]
        ).tolist()
        row["footprint"] = footprint_grade(mesh, poly)
        row["independent_roof"] = (
            independent_roof_grade(mesh, poly, survey)
            if survey
            else {"status": "ungraded_no_independent_survey"}
        )
    roofs = [row["independent_roof"] for row in rows]
    measured = [roof for roof in roofs if roof["status"] == "measured"]
    screened = [roof.get("screened", {"status": roof["status"]}) for roof in roofs]
    screened_measured = [
        roof["median_absolute_m"] for roof in screened if roof["status"] == "measured"
    ]
    return {
        "assembly_sha256": digest,
        "bounds_wsen": manifest["bounds_wsen"],
        "meters_per_stud": manifest["meters_per_stud"],
        "source_osm_response_hashes": provenance["responses_sha256"],
        "vegetation_mask_imagery_sha256": naip_digest,
        "earlier_lidar_snapshot_sha256": reference["snapshot_manifest_sha256"]
        if reference
        else None,
        "primary_lidar_snapshot_sha256": sources["survey"]
        .get("primary_lidar", {})
        .get("snapshot_manifest_sha256"),
        "feature_count": len(rows),
        "unique_tiles_with_buildings": len({r["owner_tile"] for r in rows}),
        "source_consistency": "The input is the clipped OSM building or part polygon used to generate the model. The output is the union of upward faces in the actual GLB, including eaves and porches. Agreement measures build consistency only. Studio dimensions are calculated from the import convention, not physical survey.",
        "independent_accuracy": "A separately acquired airborne flight measures the upper visible surface. This is a reproducible published comparison; some of these buildings have been benchmarked before. Signed error is mesh minus locally aligned older survey. Vegetation, equipment and changes between dates may affect differences. Sparse denotes 1–19 mesh hits and measured denotes 20 or more. Facade placements, colors, street widths and wall heights are ungraded by this method.",
        "screened_roof_method": "Additional subset of the same independent points, at least 1 m inside the mapped polygon with valid red/near-infrared signal and NAIP NDVI below 0.28. It reduces edge/canopy ambiguity and can exclude green roofs. The acquisition used for the vegetation mask is also a generator input. Unscored broad results have no screened result.",
        "summary": {
            "mesh_building_nodes": sum(row["mesh_nodes"] for row in rows),
            "roof_reference_sites": sum(
                r.get("earlier_elevated_return_sites", 0) for r in roofs
            ),
            "roof_mesh_hits": sum(r.get("mesh_hits", 0) for r in roofs),
            "measured_building_median_of_median_absolute_m": float(
                np.median([r["median_absolute_m"] for r in measured])
            )
            if measured
            else None,
            "screened_reference_sites": sum(
                r.get("reference_sites", 0) for r in screened
            ),
            "screened_mesh_hits": sum(r.get("mesh_hits", 0) for r in screened),
            "screened_measured_building_median_of_median_absolute_m": float(
                np.median(screened_measured)
            )
            if screened_measured
            else None,
            "screened_feature_status_counts": dict(
                Counter(r["status"] for r in screened)
            ),
        },
        "roof_status_counts": dict(
            Counter(r["independent_roof"]["status"] for r in rows)
        ),
        "features": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--assembly", type=Path)
    parser.add_argument("--placement-receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = grade_campus(
        args.build,
        args.cache,
        assembly=args.assembly,
        placement_receipt=args.placement_receipt,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "features": report["feature_count"],
                "independent_roof": report["roof_status_counts"],
            }
        )
    )


if __name__ == "__main__":
    main()
