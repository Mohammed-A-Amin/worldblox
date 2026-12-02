"""Compare two complete reviews and ray-test both editions of each replaced shell at identical independent sites."""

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
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def read(path):
    return json.loads(path.read_bytes())


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_review(folder, digest):
    r = {
        key: read(folder / (key + ".json"))
        for key in (
            "buildings",
            "environment",
            "facades",
            "selected-street-views",
            "summary",
        )
    }
    r["jobs"] = {}
    for line in (folder / "work-queue.jsonl").read_text().splitlines():
        j = json.loads(line)
        assert j.pop("assembly_sha256") == digest
        key = (j["kind"], j["id"])
        assert key not in r["jobs"]
        r["jobs"][key] = j
    for key in ("buildings", "environment", "summary"):
        assert r[key]["assembly_sha256"] == digest
    assert len(r["jobs"]) == r["summary"]["building_features"] + r["summary"]["tiles"]
    return r


def topology(mesh):
    # UV coordinates and sharp shading split vertices in the emitted GLB. Weld only exact positions for physical topology.
    points, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
    w = trimesh.Trimesh(vertices=points, faces=indices[mesh.faces], process=False)
    return {
        "is_watertight": w.is_watertight,
        "consistent_winding": w.is_winding_consistent,
        "positive_signed_volume": w.volume > 0,
        "triangles": len(mesh.faces),
    }


def common_sites(poly, survey, grades, meshes):
    a, b = grades
    for field in (
        "datum_ground_pairs",
        "ground_search_radius_m",
        "older_minus_primary_ground_m",
        "ground_mad_m",
        "interior_sites",
        "lattice_spacing_m",
        "earlier_elevated_return_sites",
    ):
        assert a.get(field) == b.get(field)
    if not a.get("earlier_elevated_return_sites"):
        return {}, {}, []
    xy = _lattice(poly, a["lattice_spacing_m"])
    truth = survey.reference_surface(*xy.T) - a["older_minus_primary_ground_m"]
    valid = np.isfinite(truth) & (truth > survey.ground(*xy.T) + 1.4)
    xy, truth = xy[valid], truth[valid]
    assert len(xy) == a["earlier_elevated_return_sites"]
    h = np.array([mesh_heights(m, xy) for m in meshes])
    red = survey.color(*xy.T)[:, 0].astype(float)
    nir = survey.nir(*xy.T).astype(float)
    signal = red + nir
    screen = (
        shapely.contains_xy(poly.buffer(-1), *xy.T)
        & (signal > 0)
        & ((nir - red) / np.maximum(signal, 1) < 0.28)
    )
    cases = {}
    samples = {}
    traces = []
    for tag, eligible in [
        ("all_returns", np.ones(len(xy), dtype=bool)),
        ("screened", screen),
    ]:
        observed = np.isfinite(h) & eligible
        rows = (
            grades if tag == "all_returns" else [v.get("screened", {}) for v in grades]
        )
        for i, row in enumerate(rows):
            assert observed[i].sum() == row.get("mesh_hits", 0)
            if observed[i].any():
                assert (
                    abs(
                        np.quantile(abs(h[i, observed[i]] - truth[observed[i]]), 0.9)
                        - row["p90_absolute_m"]
                    )
                    < 1e-8
                )
        common = observed.all(axis=0)
        e = abs(h[:, common] - truth[common])
        cases[tag] = {
            "eligible": int(eligible.sum()),
            "common": int(common.sum()),
            "lost": int(np.sum(observed[0] & ~observed[1])),
            "gained": int(np.sum(observed[1] & ~observed[0])),
        }
        if e.shape[1]:
            q = np.quantile(e, 0.9, axis=1)
            cases[tag].update({"p90": q.tolist(), "delta": float(q[1] - q[0])})
            samples[tag] = e
            if tag == "screened":
                traces = [
                    np.column_stack((xy[common], truth[common])).astype("<f8").tobytes()
                ]
    return cases, samples, traces


def aggregate(rows, cohort):
    available = [r for r in rows if r.get(cohort, {}).get("common", 0) >= 20]
    met = np.array([r[cohort]["p90"] for r in available])
    d = met[:, 1] - met[:, 0] if len(met) else []
    worse = sorted(available, key=lambda r: -r[cohort]["delta"])
    best = sorted(available, key=lambda r: r[cohort]["delta"])

    def record(r):
        return {
            "id": r["id"],
            "name": r["name"],
            "region": r["region"],
            "common": r[cohort]["common"],
            "original_p90_m": r[cohort]["p90"][0],
            "candidate_p90_m": r[cohort]["p90"][1],
            "delta_m": r[cohort]["delta"],
        }

    counts = Counter()
    for r in rows:
        for k in ("eligible", "common", "lost", "gained"):
            counts[k] += r.get(cohort, {}).get(k, 0)
    if not len(met):
        return {"measured_buildings": 0, "counts": dict(counts)}
    return {
        "measured_buildings": len(met),
        "counts_all_observed_buildings": dict(counts),
        "mean_of_building_p90_m": met.mean(axis=0).tolist(),
        "median_of_building_p90_m": np.median(met, axis=0).tolist(),
        "improved": np.sum(d < -1e-6),
        "worsened": np.sum(d > 1e-6),
        "unchanged_within_one_micrometre": np.sum(np.abs(d) <= 1e-6),
        "improvements_over_10cm": np.sum(d < -0.1),
        "regressions_over_10cm": np.sum(d > 0.1),
        "p90_above_2m_before_after": (met > 2).sum(axis=0).tolist(),
        "new_over_2m": [
            r["id"] for r, vals in zip(available, met) if vals[0] <= 2 < vals[1]
        ],
        "recovered_below_or_at_2m": [
            r["id"] for r, vals in zip(available, met) if vals[1] <= 2 < vals[0]
        ],
        "worst_regressions": [record(r) for r in worse if r[cohort]["delta"] > 1e-6][
            :5
        ],
        "largest_improvements": [record(r) for r in best if r[cohort]["delta"] < -1e-6][
            :5
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "candidate",
        type=Path,
        help="Directory containing campus.glb, assembly.json, verified-placement.json and review/",
    )
    p.add_argument("output", type=Path)
    p.add_argument(
        "--region", type=Path, default=Path("build/constrained-ground-fit/native")
    )
    p.add_argument(
        "--control",
        type=Path,
        default=Path("build/constrained-ground-fit/native-stage2/guarded-campus.glb"),
    )
    p.add_argument(
        "--control-review",
        type=Path,
        default=Path("build/constrained-ground-fit/guarded-control-review"),
    )
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    a = p.parse_args()
    rec = read(a.candidate / "assembly.json")
    proof = read(a.candidate / "verified-placement.json")
    candidate = a.candidate / "campus.glb"
    oldsha, newsha = hashfile(a.control), hashfile(candidate)
    assert (
        oldsha == rec["parent_sha256"] == proof["verified_parent_input_sha256"]
        and newsha == rec["assembly_sha256"] == proof["output_sha256"]
    )
    o, n = (
        load_review(a.control_review, oldsha),
        load_review(a.candidate / "review", newsha),
    )
    assert o["jobs"].keys() == n["jobs"].keys()
    assert (
        o["buildings"]["source_osm_response_hashes"]
        == n["buildings"]["source_osm_response_hashes"]
    )
    for k in (
        "earlier_lidar_snapshot_sha256",
        "primary_lidar_snapshot_sha256",
        "vegetation_mask_imagery_sha256",
        "screened_roof_method",
    ):
        assert o["buildings"][k] == n["buildings"][k]
    for k in ("tiles", "totals", "survey_snapshot_ids", "osm_responses_sha256"):
        assert o["environment"][k] == n["environment"][k]
    assert (
        o["summary"]["scale"] == n["summary"]["scale"]
        and o["selected-street-views"] == n["selected-street-views"]
    )
    for k, f in o["facades"].items():
        assert f["model_sha256"] == oldsha and n["facades"][k]["model_sha256"] == newsha
        assert {i: v for i, v in f.items() if i != "model_sha256"} == {
            i: v for i, v in n["facades"][k].items() if i != "model_sha256"
        }
    assert set(o["facades"]) == set(n["facades"])
    replaced = {v["id"] for v in rec["replaced_nodes"].values()}
    assert set(proof["observed_changes"]["modified"]) == set(
        rec["replaced_nodes"]
    ) and not any(proof["observed_changes"][k] for k in ("added", "removed", "moved"))
    of, nf = (
        {f["id"]: f for f in review["buildings"]["features"]} for review in (o, n)
    )
    assert of.keys() == nf.keys()
    assert replaced <= of.keys()
    unchanged = set(of) - replaced
    assert all(
        of[f] == nf[f] and o["jobs"]["building", f] == n["jobs"]["building", f]
        for f in unchanged
    )
    envkeys = [k for k in o["jobs"] if k[0] == "environment"]
    assert all(o["jobs"][k] == n["jobs"][k] for k in envkeys)
    geo = read(a.region / "manifest.json")
    grid = Grid(geo["bounds_wsen"], geo["tile_size_m"])
    f, _, osm = load_map(grid, a.cache / "osm")
    assert osm["responses_sha256"] == o["buildings"]["source_osm_response_hashes"]
    polys = {fid: poly.intersection(grid.polygon) for fid, poly, _ in f}
    origin = np.asarray(geo["assembled_origin_east_up_south_m"])
    sv = prepare_survey(grid, a.cache / "worldblox")
    assert (
        sv.provenance["evaluation_only_lidar"]["snapshot_manifest_sha256"]
        == o["buildings"]["earlier_lidar_snapshot_sha256"]
    )
    scenes = [
        trimesh.load(path, force="scene", process=False, skip_materials=True)
        for path in (a.control, candidate)
    ]
    assert set(scenes[0].graph.nodes_geometry) == set(scenes[1].graph.nodes_geometry)
    nodes = feature_nodes(scenes[0], geo["features"], proof)
    rows = []
    covered = hashlib.sha256()
    pooled = {"all_returns": [], "screened": []}
    topology_counts = [Counter(), Counter()]
    areas = []
    for fid in sorted(replaced):
        pair = [of[fid], nf[fid]]
        poly = polys[fid]
        meshes = [_world_mesh(s, nodes[fid], origin) for s in scenes]
        r = {
            "id": fid,
            "name": pair[0]["name"],
            "region": "west"
            if poly.bounds[2] < grid.width * 0.45
            else "east"
            if poly.bounds[0] >= grid.width * 0.55
            else "buffer_or_spanning",
        }
        values, samples, trace = common_sites(
            poly, sv, [v["independent_roof"] for v in pair], meshes
        )
        r.update(values)
        covered.update(fid.encode())
        for t in trace:
            covered.update(t)
        for k, e in samples.items():
            pooled[k].append(e)
        for i, m in enumerate(meshes):
            for k, v in topology(m).items():
                topology_counts[i][k] += v
        pf = [v["footprint"] for v in pair]
        assert pf[0]["source_area_m2"] == pf[1]["source_area_m2"]
        r["silhouette_iou"] = [v["intersection_over_union"] for v in pf]
        areas.append([v["mesh_silhouette_area_m2"] for v in pf])
        r["centroid_offset_m"] = [v["centroid_offset_m"] for v in pf]
        rows.append(r)
    iou = np.array([r["silhouette_iou"] for r in rows])
    d = iou[:, 1] - iou[:, 0]
    allmeas = [
        r
        for r in of
        if nf[r]["independent_roof"].get("screened", {}).get("status") == "measured"
        and of[r]["independent_roof"].get("screened", {}).get("status") == "measured"
    ]
    totals = np.array(
        [
            [f[r]["independent_roof"]["screened"]["p90_absolute_m"] for f in (of, nf)]
            for r in allmeas
        ]
    )
    result = {
        "control_sha256": oldsha,
        "candidate_sha256": newsha,
        "review_hashes": {
            k: {f.name: hashfile(f) for f in sorted(path.iterdir()) if f.is_file()}
            for k, path in [
                ("control", a.control_review),
                ("candidate", a.candidate / "review"),
            ]
        },
        "buildings": len(of),
        "substituted_buildings": len(replaced),
        "unchanged_building_grades_and_packets": len(unchanged),
        "all_terrain_packets_and_environment_metrics_identical": len(envkeys),
        "studio_scale_metrics_identical": True,
        "same_landmark_source_and_world_signatures": proof[
            "verified_standalone_landmark_nodes"
        ],
        "registered_facade_views_and_scores_identical": True,
        "camera_shortlist_identical": True,
        "screened_common_locations_plus_reference_height_sha256": covered.hexdigest(),
        "modified_shell_topology_using_exact_position_weld": [
            dict(v) for v in topology_counts
        ],
        "same_reference_footprints": len(rows),
        "silhouette_iou": {
            "mean": iou.mean(axis=0).tolist(),
            "minimum": iou.min(axis=0).tolist(),
            "improved": int(np.sum(d > 1e-6)),
            "worsened": int(np.sum(d < -1e-6)),
            "unchanged_within_one_millionth": int(np.sum(abs(d) <= 1e-6)),
            "largest_drop": float(d.min()),
            "largest_drop_feature": rows[np.argmin(d)]["id"],
            "summed_projected_area_m2": np.sum(areas, axis=0).tolist(),
        },
        "campus_packet_p90": {
            "measured_in_both": len(allmeas),
            "mean_building_p90_m": totals.mean(axis=0).tolist(),
            "above_2m_before_after": (totals > 2).sum(axis=0).tolist(),
        },
        "substituted_roof_scores": {
            tag: {
                "all": aggregate(rows, tag),
                **{
                    k: aggregate([r for r in rows if r["region"] == k], tag)
                    for k in ("west", "east", "buffer_or_spanning")
                },
                "pooled_common_sample_p90_m": np.quantile(
                    np.concatenate(pooled[tag], axis=1), 0.9, axis=1
                ).tolist(),
            }
            for tag in pooled
        },
        "standard_grade_surface_discrepancy_m": n["environment"]["totals"]["terrain"][
            "independent_ground"
        ],
        "assembly_gltf_validator": proof["khronos_gltf_validator"],
        "per_building": rows,
        "scope": "Building-centric p90 uses at least 20 identical paired independent reference sites. Coverage losses and sparse cases are recorded separately. Plan silhouette matches the source footprint. Environment equivalence is measured from graded output. No physical roof planes, real materials or façade photographs were inferred from this comparison.",
    }
    write_json(a.output, result)


if __name__ == "__main__":
    main()
