"""Grade predeclared courtyard folds and a third scanner independently of construction."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from guard import HERE, OUT, SOURCE, fit, sha, write
from scipy.spatial import cKDTree
from survey import station_data


def perimeter(q):
    return np.concatenate(
        [
            a + (b - a) * np.arange(n)[:, None] / n
            for a, b in zip(q, np.roll(q, -1, axis=0), strict=True)
            if (n := int(np.ceil(np.linalg.norm(b - a) / 0.05)))
        ]
    )


def courtyard():
    import grade
    import grade_selection
    import grade_stereo
    from observability import measured_wall

    root = Path("build/eth3d-courtyard/courtyard")
    fit.DATA = grade.DATA = grade_stereo.DATA = root
    fit.CAL = root / "dslr_calibration_undistorted"
    area_root = HERE.parents[1] / "facade-view-coverage"
    areas = {
        **json.loads(
            (area_root.parent / "facade-selection/evaluation-areas.json").read_bytes()
        ),
        **json.loads((area_root / "reserved-labels.json").read_bytes()),
    }
    seals = json.loads((HERE / "courtyard-seal.json").read_bytes())
    out = {}
    for group, r in seals["groups"].items():
        view = json.loads((area_root / f"{group}-split.json").read_bytes())[
            "evaluation_image"
        ]
        ref = areas[view]
        cam = fit.cameras([view], {view: [1000, 666]})[view]
        plane = measured_wall(view, cam, ref, station="scan2.ply")
        n, c = np.array(plane["normal"]), np.array(plane["center"])
        arms = {}
        for arm, ref_seal in r["arms"].items():
            f = OUT / "courtyard" / f"{group}-{arm}.glb"
            assert (
                sha(f) == ref_seal["mesh_sha256"]
                and sha(f.with_suffix(".json")) == ref_seal["json_sha256"]
            )
            g = json.loads(f.with_suffix(".json").read_bytes())
            assert view not in g["construction_views"]
            result = grade_selection.run(group, arm, view, f, areas, {}, {}, geometry=g)
            rings = [perimeter(np.array(o["corners_m"])) for o in g["openings"]]
            flat = np.concatenate(rings)
            tree, scan = grade.laser_neighborhood(
                [flat.min(0) - 7, flat.max(0) + 7], station="scan2.ply"
            )
            checks = {}
            for i, j in result["pairs"]:
                d = tree.query(rings[i])[0]
                checks[j] = {
                    "parent_index": g["parent_indices"][i],
                    "nearest_perimeter_median_m": float(np.median(d)),
                    "center_distance_to_scanned_wall_m": float(
                        abs((np.asarray(g["openings"][i]["corners_m"]).mean(0) - c) @ n)
                    ),
                }
            result["per_matched_reference"] = checks
            result["joint_count_at_10cm"] = sum(
                row["nearest_perimeter_median_m"] <= 0.10 for row in checks.values()
            )
            result["wall_joint_count_at_10cm"] = sum(
                row["center_distance_to_scanned_wall_m"] <= 0.10
                for row in checks.values()
            )
            result["sha256"] = sha(f)
            print(
                group,
                arm,
                result["matched_boxes"],
                result["joint_count_at_10cm"],
                result["wall_joint_count_at_10cm"],
                result["unmatched_inside_audit"],
                result["covered_labeled_solid_px2"],
                flush=True,
            )
            arms[arm] = result
        out[group] = {
            "camera": view,
            "construction_decisions": dict(
                Counter(a["status"] for a in r["decisions"])
            ),
            "station2": scan["files"][0],
            "independent_wall": plane,
            "arms": arms,
        }
    write(
        HERE / "courtyard-results.json",
        {"seal_sha256": sha(HERE / "courtyard-seal.json"), "groups": out},
    )


def third_station():
    import grade

    grade.DATA = SOURCE
    seal = json.loads((HERE / "seal.json").read_bytes())
    flags = [
        r["parent_index"]
        for r in seal["groups"]["a"]["decisions"]
        if r["status"] == "flagged"
    ]
    subsets = {}
    for arm in ("keep", "correct"):
        f = OUT / f"a-{arm}.glb"
        s = seal["groups"]["a"]["arms"][arm]
        assert (
            sha(f) == s["mesh_sha256"]
            and sha(f.with_suffix(".json")) == s["json_sha256"]
        )
        g = json.loads(f.with_suffix(".json").read_bytes())
        import trimesh

        mesh = trimesh.load(f, force="scene", process=False)
        for index in flags:
            pos = g["parent_indices"].index(index)
            trans, geom = mesh.graph[f"opening_{pos}"]
            q = (
                trimesh.transform_points(mesh.geometry[geom].vertices, trans)
                @ fit.SOURCE_TO_GLTF
            )
            assert np.allclose(q, g["openings"][pos]["corners_m"], rtol=0, atol=2e-6)
            subsets[arm, index] = perimeter(q)
    flat = np.concatenate(list(subsets.values()))
    tree, scans = grade.laser_neighborhood(
        [flat.min(0) - 10, flat.max(0) + 10], station="scan3.ply"
    )
    _, data, t = station_data(SOURCE / "dslr_scan_eval", "scan3.ply")
    origin = t[:3, 3]
    target = flat - origin
    directions = target / np.linalg.norm(target, axis=1)[:, None]
    axis = directions.mean(0)
    axis /= np.linalg.norm(axis)
    cutoff = np.cos(
        np.max(np.arccos(np.clip(directions @ axis, -1, 1))) + np.deg2rad(0.21)
    )
    unit = []
    ranges = []
    for a in range(0, len(data), 250000):
        v = np.asarray(data[a : a + 250000], float) @ t[:3, :3].T
        d = np.linalg.norm(v, axis=1)
        mask = (d > 0) & (v @ axis > d * cutoff)
        unit.append(v[mask] / d[mask, None])
        ranges.append(d[mask])
    angular = cKDTree(np.concatenate(unit))
    ranges = np.concatenate(ranges)
    rad = 2 * np.sin(np.deg2rad(0.20) / 2)
    entries = {}
    for (arm, index), points in subsets.items():
        ds = tree.query(points)[0]
        assert ds.max() < 10
        vec = points - origin
        lens = np.linalg.norm(vec, axis=1)
        rays = angular.query_ball_point(vec / lens[:, None], rad)
        classes = Counter()
        for z, ids in zip(lens, rays, strict=True):
            if not ids:
                classes["no_angular_return"] += 1
                continue
            dif = float(np.quantile(ranges[ids], 0.10) - z)
            cat = (
                "foreground_blocker"
                if dif < -0.25
                else "farther_first_return"
                if dif > 0.25
                else "surface_consistent"
            )
            classes[cat] += 1
        entries[f"{arm}-{index}"] = {
            "samples": len(ds),
            "nearest_median_m": float(np.median(ds)),
            "nearest_p90_m": float(np.quantile(ds, 0.9)),
            "within_10cm": int(sum(ds <= 0.10)),
            "ray_classes": dict(classes),
        }
        print(arm, index, entries[f"{arm}-{index}"], flush=True)
    write(
        HERE / "station3-results.json",
        {
            "station": scans["files"][0],
            "origin_m": origin.tolist(),
            "protocol_sha256": sha(HERE / "TRANSFER.md"),
            "flagged_parent_indices": flags,
            "rows": entries,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("courtyard", "third"))
    if ap.parse_args().stage == "courtyard":
        courtyard()
    else:
        third_station()
