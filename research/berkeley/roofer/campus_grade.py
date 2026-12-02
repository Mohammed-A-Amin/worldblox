"""Grade serialized roof candidates and a construction-only selection policy."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh

from worldblox.buildings import _lattice
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import MAX_TRIANGLES, write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey
from worldblox.terrain_fit import raster_centers


def nonvegetated(survey, xy):
    red = survey.color(*xy.T)[:, 0].astype(float)
    nir = survey.nir(*xy.T).astype(float)
    return (nir + red > 0) & (nir - red < 0.28 * (nir + red))


def choose(original, native, polygon, survey):
    if native is None:
        return {"route": "no_usable_native"}
    xy = raster_centers(polygon.bounds, 1, (0.5, 0.5))
    h = survey.surface(*xy.T)
    valid = (
        shapely.contains_xy(polygon.buffer(-1), *xy.T)
        & nonvegetated(survey, xy)
        & np.isfinite(h)
        & (h > survey.ground(*xy.T) + 2.5)
    )
    xy, h = xy[valid], h[valid]
    base, new = [mesh_heights(m, xy) for m in (original, native)]
    both = np.isfinite(base) & np.isfinite(new)
    original_count = int(np.isfinite(base).sum())
    result = {
        "common_primary": int(both.sum()),
        "baseline_primary_hits": original_count,
        "route": "insufficient_primary_evidence",
    }
    if both.sum() < 20 or both.sum() < 0.98 * original_count:
        return result
    a, b = [float(np.quantile(abs(y[both] - h[both]), 0.9)) for y in (base, new)]
    return {
        **result,
        "original_primary_p90_m": a,
        "native_primary_p90_m": b,
        "route": "use_native" if b + 0.05 < a else "retain",
    }


def grade_one(base, native, poly, survey, evidence, selection):
    if "lattice_spacing_m" not in evidence:
        return {}
    xy = _lattice(poly, evidence["lattice_spacing_m"])
    truth = survey.reference_surface(*xy.T) - evidence["older_minus_primary_ground_m"]
    valid = (
        np.isfinite(truth)
        & shapely.contains_xy(poly.buffer(-1), *xy.T)
        & nonvegetated(survey, xy)
        & (truth > survey.ground(*xy.T) + 1.4)
    )
    xy, truth = xy[valid], truth[valid]
    old = mesh_heights(base, xy)
    new = mesh_heights(native, xy) if native is not None else old
    common = np.isfinite(old) & np.isfinite(new)
    result = {
        "independent_sites": len(xy),
        "original_hits": int(np.isfinite(old).sum()),
        "native_with_fallback_hits": int(np.isfinite(new).sum()),
        "selector_hits": int(
            np.isfinite(new if selection["route"] == "use_native" else old).sum()
        ),
        "paired": int(common.sum()),
    }
    if common.sum() >= 20:
        stats = {}
        for key, val in (
            ("worldblox", old),
            ("native_with_fallback", new),
            ("selector", new if selection["route"] == "use_native" else old),
        ):
            err = abs(val[common] - truth[common])
            stats[key] = {
                "p90": float(np.quantile(err, 0.9)),
                "median": float(np.median(err)),
            }
        result["errors_m"] = stats
    return result


def summarize(rows):
    checked = [r for r in rows if "errors_m" in r]
    totals = {
        k: sum(r.get(k, 0) for r in rows)
        for k in (
            "independent_sites",
            "original_hits",
            "native_with_fallback_hits",
            "selector_hits",
            "paired",
        )
    }
    result = {
        "features": len(rows),
        "scored": len(checked),
        "source_selection": dict(Counter(r["route"] for r in rows)),
        **totals,
    }
    for k in ("worldblox", "native_with_fallback", "selector"):
        p90 = [r["errors_m"][k]["p90"] for r in checked]
        result[k] = {
            "mean_building_p90_m": float(np.mean(p90)) if p90 else None,
            "mean_building_median_m": float(
                np.mean([r["errors_m"][k]["median"] for r in checked])
            )
            if checked
            else None,
            "over_2m": sum(v > 2 for v in p90),
            "total_triangles": sum(r["triangles"][k] for r in rows),
            "better_than_original_over_5cm": sum(
                r["errors_m"][k]["p90"] + 0.05 < r["errors_m"]["worldblox"]["p90"]
                for r in checked
            ),
            "worse_than_original_over_5cm": sum(
                r["errors_m"][k]["p90"] > r["errors_m"]["worldblox"]["p90"] + 0.05
                for r in checked
            ),
        }
    return result


def evaluate(folder, region, review, cache):
    run = json.loads((folder / "run.json").read_text())
    manifest = json.loads((region / "manifest.json").read_text())
    placement = json.loads((region / "with-south-hall.json").read_text())
    baseline = region / "with-south-hall.glb"
    ref = json.loads((review / "buildings.json").read_text())
    with baseline.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest() != ref["assembly_sha256"]
            or ref["assembly_sha256"] != placement["output_sha256"]
        ):
            raise ValueError("Reference measurements belong to a different campus")
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    survey = prepare_survey(grid, cache / "worldblox")
    shapes, _, osms = load_map(grid, cache / "osm")
    if (
        osms["responses_sha256"] != run["construction_snapshot"]["map"]
        or survey.provenance["primary_lidar"]["snapshot_manifest_sha256"]
        != run["construction_snapshot"]["survey"]
    ):
        raise ValueError("Candidate construction and evaluation adapters disagree")
    polygons = {k: p.intersection(grid.polygon) for k, p, _ in shapes}
    metrics = {f["id"]: f["independent_roof"] for f in ref["features"]}
    split = json.loads((Path(__file__).resolve().parents[1] / "split.json").read_text())
    source = trimesh.load(baseline, force="scene", process=False, skip_materials=True)
    nodes = feature_nodes(source, manifest["features"], placement)
    origin = np.array(run["origin"])
    if not np.allclose(origin, manifest["assembled_origin_east_up_south_m"]):
        raise ValueError("Campus coordinate origins differ")
    rows = []
    for ident, candidate in sorted(run["features"].items()):
        if ident == placement["feature_id"]:
            continue
        poly = polygons[ident]
        base = _world_mesh(source, nodes[ident], origin)
        native = None
        if (
            candidate["status"] == "exported"
            and candidate["triangles"] <= MAX_TRIANGLES
        ):
            name = folder / "models" / (ident + ".glb")
            if hashlib.sha256(name.read_bytes()).hexdigest() != candidate["sha256"]:
                raise ValueError(f"Changed native geometry for {ident}")
            native = trimesh.load(name, force="mesh", process=False)
            native.apply_translation(origin)
        choice = choose(base, native, poly, survey)
        evaluation = grade_one(base, native, poly, survey, metrics[ident], choice)
        original = len(base.faces)
        after = len(native.faces) if native is not None else original
        bounds = poly.bounds
        zone = (
            "west"
            if bounds[2] < grid.tile_size * 5
            else ("east" if bounds[0] >= grid.tile_size * 6 else "buffer")
        )
        rows.append(
            {
                "id": ident,
                "zone": zone,
                "native_status": candidate["status"],
                "native_mode": candidate.get("mode"),
                **choice,
                **evaluation,
                "triangles": {
                    "worldblox": original,
                    "native_with_fallback": after,
                    "selector": after if choice["route"] == "use_native" else original,
                },
            }
        )
    groups = {
        "campus_selection": rows,
        "west": [r for r in rows if r["zone"] == "west"],
        "east": [r for r in rows if r["zone"] == "east"],
        **{
            s: [r for r in rows if r["id"] in split[s]]
            for s in ("development", "locked")
        },
    }
    return {
        "input": run["mode"],
        "construction_snapshot": run["construction_snapshot"],
        "evaluation_snapshot": survey.provenance["evaluation_only_lidar"][
            "snapshot_manifest_sha256"
        ],
        "baseline_glb_sha256": ref["assembly_sha256"],
        "excludes_placed_landmark": placement["feature_id"],
        "native_status": run["state_counts"],
        "groups": {k: summarize(v) for k, v in groups.items()},
        "records": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--region", type=Path, default=Path("build/berkeley-fitted-terrain")
    )
    parser.add_argument(
        "--review", type=Path, default=Path("build/berkeley-fit-with-landmark-review")
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    data = evaluate(args.folder, args.region, args.review, args.cache)
    write_json(args.output, data)
    print(json.dumps(data["groups"]["campus_selection"], indent=2))
