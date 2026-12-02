"""Measure exact earlier/final route-material hits against terrain and independent flight evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from runpy import run_path

import numpy as np
import trimesh
from construct import file_hash, survey_from_pair

from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.street_review import (
    pinned_scenery,
    samples_by_material,
    surface_heights,
    surface_meshes,
)
from worldblox.survey import prepare_survey

side_probes = run_path(
    str(Path(__file__).resolve().parents[1] / "circulation-refinement/audit.py")
)["side_probes"]


def statistics(rows):
    before, after, prior, truth = rows[:, :4].T
    old = before - prior
    new = after - prior
    ref = np.isfinite(truth)
    changed = abs(after - before) > 0.0001

    def errors(mask):
        if not mask.any():
            return {"samples": 0}
        b = abs(before[mask] - truth[mask])
        a = abs(after[mask] - truth[mask])
        return {
            "samples": int(mask.sum()),
            "before_p90": float(np.quantile(b, 0.9)),
            "after_p90": float(np.quantile(a, 0.9)),
            "before_mean": float(np.mean(b)),
            "after_mean": float(np.mean(a)),
            "improved_over_1cm": int((a + 0.01 < b).sum()),
            "worse_over_1cm": int((a > b + 0.01).sum()),
        }

    return {
        "samples": len(old),
        "baseline_buried": int((old < -0.02).sum()),
        "candidate_buried": int((new < -0.02).sum()),
        "resolved": int(((old < -0.02) & (new >= -0.02)).sum()),
        "new_buried": int(((new < -0.02) & (old >= -0.02)).sum()),
        "baseline_deep": int((old < -0.50).sum()),
        "candidate_deep": int((new < -0.50).sum()),
        "new_gaps_30cm": int(((old <= 0.3) & (new > 0.3)).sum()),
        "new_gaps_50cm": int(((old <= 0.5) & (new > 0.5)).sum()),
        "changed_heights": int(changed.sum()),
        "older_height_all": errors(ref),
        "older_height_changed_only": errors(ref & changed),
    }


def grade(build, base, folder, cache):
    meta = json.loads((build / "manifest.json").read_bytes())
    sources = json.loads((build / "sources.json").read_bytes())
    run = json.loads((folder / "run.json").read_bytes())
    if file_hash(base) != run["input_sha256"]:
        raise ValueError("Baseline source mismatch")
    grid = Grid(meta["bounds_wsen"], meta["tile_size_m"])
    origin = np.array(meta["assembled_origin_east_up_south_m"])
    scenery = pinned_scenery(grid, cache, sources["map"]["responses_sha256"])
    prov = sources["survey"]
    primary = prov["primary_lidar"]["dataset"]
    earlier = prov["evaluation_only_lidar"]["dataset"]
    survey = (
        prepare_survey(grid, cache / "worldblox", source="alameda")
        if primary == "CA_AlamedaCo_3_2021"
        else survey_from_pair(grid, cache / "worldblox/survey", primary, earlier)
    )
    for k in ("primary_lidar", "evaluation_only_lidar"):
        if (
            survey.provenance[k]["snapshot_manifest_sha256"]
            != prov[k]["snapshot_manifest_sha256"]
        ):
            raise ValueError("Cannot verify input scan")
    baseline = trimesh.load(base, force="scene", process=False, skip_materials=True)
    scenes = {}
    for name in run["outputs"]:
        p = folder / (name + ".glb")
        if file_hash(p) != run["outputs"][name]["sha256"]:
            raise ValueError("Candidate checksum changed")
        scenes[name] = trimesh.load(
            p, force="scene", process=False, skip_materials=True
        )
    audits = {}
    for name, scene in scenes.items():
        affected = 0
        if scene.graph.nodes_geometry != baseline.graph.nodes_geometry and set(
            scene.graph.nodes_geometry
        ) != set(baseline.graph.nodes_geometry):
            raise ValueError("Different node inventory")
        for n in baseline.graph.nodes_geometry:
            a, k = baseline.graph[n]
            b, l = scene.graph[n]
            if not np.array_equal(a, b):
                raise ValueError("Changed matrix")
            old, new = baseline.geometry[k], scene.geometry[l]
            if not np.array_equal(old.faces, new.faces):
                raise ValueError("Changed triangles")
            if not np.array_equal(old.vertices[:, [0, 2]], new.vertices[:, [0, 2]]):
                raise ValueError("Changed plan position")
            dy = new.vertices[:, 1] - old.vertices[:, 1]
            if abs(dy).max() > 0.181 or dy.min() < -0.000001:
                raise ValueError("Exceeded vertical limit")
            if np.any(dy):
                affected += 1
                if not np.allclose(
                    np.ptp(dy[old.faces], axis=1), 0, rtol=0, atol=0.00001
                ):
                    raise ValueError("Warped geometry")
        audits[name] = {
            "matched_nodes": len(baseline.graph.nodes_geometry),
            "changed_nodes": affected,
            "equal_triangle_indices_and_horizontal_vertices": True,
        }
    groups = defaultdict(list)
    for tile in grid.tiles():
        near = [
            scenery.features[i]
            for i in scenery.index.query(tile.polygon, predicate="intersects")
        ]
        tests = {
            "centerline": samples_by_material(scenery, tile, grid),
            "offset": side_probes(near, tile, grid),
        }
        mats = set().union(*(set(t) for t in tests.values()))
        raw = surface_meshes(baseline, tile.key, mats)
        variants = {k: surface_meshes(s, tile.key, mats) for k, s in scenes.items()}
        for protocol, materials in tests.items():
            for mat, entries in materials.items():
                if not entries:
                    continue
                xy = np.asarray([e[1:] for e in entries])
                local = xy - origin[[0, 2]]
                before = surface_heights(raw.get(mat), local) + origin[1]
                ground = surface_heights(raw.get("ground"), local) + origin[1]
                primary_obs = survey.observed_ground(*xy.T)
                ref_ground = survey.reference_ground(*xy.T)
                truth = survey.reference_surface(*xy.T)
                rgb = survey.color(*xy.T)[:, 0].astype(float)
                nir = survey.nir(*xy.T).astype(float)
                keep = (
                    (rgb + nir > 0)
                    & (nir - rgb < 0.28 * (nir + rgb))
                    & (abs(ref_ground - primary_obs) < 0.3)
                    & (abs(truth - ref_ground) < 0.75)
                )
                # A same-site cross-flight stability screen tests heights in the common
                # vertical datum without absorbing the observed change into a local shift.
                truth = np.where(keep, truth, np.nan)
                for method, v in variants.items():
                    top = surface_heights(v.get(mat), local) + origin[1]
                    if not np.isfinite(np.c_[before, ground, top]).all():
                        raise ValueError("Missing paired surface")
                    for i, (way, x, z) in enumerate(entries):
                        region = "west" if tile.col < grid.cols // 2 else "east"
                        groups[(method, protocol, way.kind)].append(
                            (before[i], top[i], ground[i], truth[i], region, way.id)
                        )
    out = {}
    for (method, protocol, kind), rows in groups.items():
        held = {}
        for region in ("all", "west", "east"):
            subset = rows if region == "all" else [r for r in rows if r[4] == region]
            if not subset:
                continue
            vals = np.asarray([r[:4] for r in subset])
            totals = statistics(vals)
            totals["distinct_recovered_ways"] = len(
                {r[-1] for r in subset if r[0] - r[2] < -0.02 and r[1] - r[2] >= -0.02}
            )
            held[region] = totals
        out.setdefault(method, {}).setdefault(protocol, {})[kind] = held
    return {
        "run": run,
        "reference_snapshot": prov["evaluation_only_lidar"]["snapshot_manifest_sha256"],
        "assembly_checks": audits,
        "metrics": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--build", type=Path, default=Path("build/constrained-ground-fit/native")
    )
    p.add_argument(
        "--baseline",
        type=Path,
        default=Path("build/berkeley-campus-conservative/campus.glb"),
    )
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    result = grade(a.build, a.baseline, a.folder, a.cache)
    write_json(a.report, result)
    for method, p in result["metrics"].items():
        print(
            method,
            {
                k: {
                    r: (
                        v["all"]["baseline_buried"],
                        v["all"]["candidate_buried"],
                        v["all"]["new_gaps_30cm"],
                    )
                    for r, v in geo.items()
                }
                for k, geo in p.items()
            },
        )
