"""Grade closed physical G04 shells on the independent raw and raster acquisition."""

from collections import Counter
from pathlib import Path

import numpy as np
import shapely
import trimesh
from grade import station
from points import HERE, digest
from preview import windows, xy
from preview_grade import ground, heights, outline
from shell_trial import BASE, CROP, OUT, PLACEMENT, REGION, helper, load, shell_geometry

from worldblox.buildings import _lattice
from worldblox.campus_building_grade import _world_mesh, feature_nodes
from worldblox.experiment import mesh_heights
from worldblox.export import write_json
from worldblox.grid import Grid
from worldblox.mapdata import load_map
from worldblox.survey import prepare_survey


def inspect_streams(before, after, allowed):
    assembly = helper(
        "shell_writer", HERE.parent / "roof-residuals/assembly.py"
    ).RoofAssembly
    a, b = assembly(before.read_bytes()), assembly(after.read_bytes())
    assert b.binary[: len(a.binary)] == a.binary
    assert set(a.tree) == set(b.tree)
    for k in a.tree:
        if k in ("accessors", "bufferViews"):
            assert b.tree[k][: len(a.tree[k])] == a.tree[k]
        elif k not in ("buffers", "meshes"):
            assert a.tree[k] == b.tree[k]
    changed = []
    assert len(a.tree["meshes"]) == len(b.tree["meshes"])
    for m, n in zip(a.tree["meshes"], b.tree["meshes"], strict=True):
        if m == n:
            continue
        name = m["name"]
        assert name in allowed and m.keys() == n.keys()
        assert len(m["primitives"]) == len(n["primitives"]) == 1
        p, q = m["primitives"][0], n["primitives"][0]
        for k in m:
            if k != "primitives":
                assert m[k] == n[k]
        assert p.keys() == q.keys()
        for k in p:
            if k != "attributes":
                assert p[k] == q[k]
        assert p["attributes"].keys() == q["attributes"].keys()
        assert {
            k for k in p["attributes"] if p["attributes"][k] != q["attributes"][k]
        } <= {"POSITION", "NORMAL"}
        changed.append(name)
    assert set(changed) == allowed
    return {
        "geometry_assets": len(a.tree["meshes"]),
        "changed_shell_assets": len(changed),
        "nodes_with_identical_metadata": len(a.tree["nodes"]),
        "original_binary_bytes_preserved": len(a.binary),
        "texture_image_resources_preserved": len(a.tree["images"]),
        "material_resources_preserved": len(a.tree["materials"]),
    }


def assert_geometry(old, new):
    shell, unlocked, _ = shell_geometry(old)
    cand, _, _ = shell_geometry(new)
    assert np.array_equal(old.faces, new.faces)
    assert np.array_equal(old.vertices[:, [0, 2]], new.vertices[:, [0, 2]])
    assert np.array_equal(old.vertices[~unlocked], new.vertices[~unlocked])
    assert shell.is_volume == cand.is_volume and shell.body_count == cand.body_count
    if not shell.is_volume:
        assert np.array_equal(old.vertices, new.vertices)
    return {
        "original_and_candidate_are_volumes": bool(cand.is_volume),
        "wall_or_bottom_vertices_locked": int((~unlocked).sum()),
        "candidate_volume_change_m3": float(cand.volume - shell.volume),
        "unchanged_faces": len(new.faces),
    }


def planes(mesh):
    triangles = mesh.triangles
    roof = (
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[
            :, 1
        ]
        > 1e-8
    )
    polys = shapely.polygons(triangles[roof][:, :, [0, 2]])
    return polys, shapely.STRtree(polys)


def raw_sites(edges, source_raw, ref_raw, control):
    xz, truth = [], []
    polys, tree = planes(control)
    contours = []
    for edge in edges:
        key = edge["id"]
        refs = windows(ref_raw[key], edge["length_m"], shift=1.5)
        primary = windows(source_raw[key], edge["length_m"], shift=1.5)
        for (s, obs), (t, src) in zip(refs, primary, strict=True):
            assert s == t
            r = station(obs)
            if r["status"] != "roof_supported":
                continue
            expected = r["roof_edge_m"]
            line = shapely.LineString(xy(edge, [s + 1.5] * 2, [-3.1, 3.1])).buffer(
                0.001, cap_style="flat"
            )
            near = tree.query(line, predicate="intersects")
            value = (
                outline(shapely.union_all(polys[near]), edge, s + 1.5)
                if len(near)
                else None
            )
            if value is not None:
                contours.append([key, s + 1.5, expected, value])
            low, base = ground(obs), ground(src)
            if low is None or base is None or abs(low - base) > 0.75:
                continue
            group, _ = heights(obs, expected, low - base)
            if len(group):
                xz.extend(xy(edge, group[:, 0], group[:, 1]))
                truth.extend(group[:, 2])
    return np.array(xz).reshape(-1, 2), np.array(truth), contours


def whole_sites(poly, survey, grade):
    if "lattice_spacing_m" not in grade:
        return np.empty((0, 2)), np.array([])
    xz = _lattice(poly, grade["lattice_spacing_m"])
    y = survey.reference_surface(*xz.T) - grade["older_minus_primary_ground_m"]
    red = np.asarray(survey.color(*xz.T)[:, 0], float)
    nir = np.asarray(survey.nir(*xz.T), float)
    select = (
        np.isfinite(y)
        & (y > survey.ground(*xz.T) + 1.4)
        & shapely.contains_xy(poly.buffer(-1), *xz.T)
    )
    select &= (nir + red > 0) & ((nir - red) / np.maximum(nir + red, 1.0) < 0.28)
    return xz[select], y[select]


def compare_sites(models, xz, truth):
    if not len(xz):
        return np.empty((0, 2))
    roof = [mesh_heights(m, xz) for m in models]
    assert np.array_equal(np.isfinite(roof[0]), np.isfinite(roof[1]))
    return np.column_stack([r - truth for r in roof])


def scores(values, *, tails=False):
    common = values[np.isfinite(values).all(axis=1)]
    delta = abs(common[:, 1] - common[:, 0])
    changed = common[delta > 0.0001]

    def score(v):
        if not len(v):
            return {"n": 0}
        error = abs(v)
        diff = error[:, 1] - error[:, 0]
        result = {
            "n": len(v),
            "mae_original_candidate_m": error.mean(axis=0).tolist(),
            "p90_original_candidate_m": np.quantile(error, 0.90, axis=0).tolist(),
            "improved_over_005m": int((diff < -0.0501).sum()),
            "harmed_over_005m": int((diff > 0.0501).sum()),
        }

        if tails:
            harm = np.maximum(diff, 0)
            result.update(
                {
                    "adverse_increase_p95_m_including_zeros": float(
                        np.quantile(harm, 0.95)
                    ),
                    "max_adverse_increase_m": float(harm.max()),
                    "harmed_over_010m": int((diff > 0.1001).sum()),
                    "harmed_over_025m": int((diff > 0.2501).sum()),
                    "p95_original_candidate_m": np.quantile(
                        error, 0.95, axis=0
                    ).tolist(),
                }
            )
        return result

    return {
        "observed": len(values),
        "common": score(common),
        "physically_changed": score(changed),
    }


def grade(
    *,
    base=BASE,
    region=REGION,
    crop=CROP,
    output=OUT,
    placement=PLACEMENT,
    baseline_review=None,
    report=None,
    tails=False,
    survey=None,
):
    construction = load(output / "construction.json")
    target = output / "candidate.glb"
    assert (
        digest(target) == construction["candidate_sha256"]
        and digest(base) == construction["input_sha256"]
    )
    allowed = {
        e["shell_node"]
        for e in construction["features"]
        if e["route"] == "update_interior"
    }
    inspection = inspect_streams(base, target, allowed)
    scene = [trimesh.load(f, force="scene", process=False) for f in [base, target]]
    origin = np.array(construction["origin_east_up_south_m"])
    manifest = load(region / "manifest.json")
    orig_review = load(baseline_review or base.parent / "review/buildings.json")
    assert orig_review["assembly_sha256"] == construction["input_sha256"]
    grades = {v["id"]: v["independent_roof"] for v in orig_review["features"]}
    names = feature_nodes(
        scene[0],
        manifest["features"],
        load(placement) if placement is not None else None,
    )
    grid = Grid(manifest["bounds_wsen"], manifest["tile_size_m"])
    osm, _, info = load_map(grid, Path(".cache/osm"))
    assert info["responses_sha256"] == orig_review["source_osm_response_hashes"]
    parts = {i: p.intersection(grid.polygon) for i, p, _ in osm}
    if survey is None:
        survey = prepare_survey(grid, Path(".cache/worldblox"))
    source = load(crop / "edges.json")
    for label, verify in [
        ("evaluation_only_lidar", "earlier_lidar_snapshot_sha256"),
        ("primary_lidar", "primary_lidar_snapshot_sha256"),
    ]:
        assert (
            digest(crop / (label + ".npz"))
            == source["flights"][label]["cropped_sha256"]
        )
        assert (
            survey.provenance[label]["snapshot_manifest_sha256"]
            == source["flights"][label]["snapshot_manifest_sha256"]
            == orig_review[verify]
        )
    assert (
        survey.provenance["naip"]["sha256"]
        == orig_review["vegetation_mask_imagery_sha256"]
    )
    rows = []
    samples = {}
    with (
        np.load(crop / "primary_lidar.npz") as primary,
        np.load(crop / "evaluation_only_lidar.npz") as ref,
    ):
        for feature in construction["features"]:
            key = feature["id"]
            node = feature["shell_node"]
            mesh = [sc.geometry[sc.graph[node][1]] for sc in scene]
            checks = assert_geometry(*mesh)
            models = [_world_mesh(sc, names[key], origin) for sc in scene]
            xz, truth, contours = raw_sites(
                [source["features"][e] for e in feature["edges"]],
                primary,
                ref,
                models[0],
            )
            raw = compare_sites(models, xz, truth)
            xz, truth = whole_sites(parts[key], survey, grades[key])
            whole = compare_sites(models, xz, truth)
            expected = grades[key].get("screened", {})
            if len(whole):
                baseline_error = whole[np.isfinite(whole).all(axis=1), 0]
                assert len(baseline_error) == expected.get("mesh_hits", 0), (
                    key,
                    len(baseline_error),
                    expected,
                )
                if len(baseline_error):
                    assert (
                        abs(
                            np.quantile(abs(baseline_error), 0.90)
                            - expected["p90_absolute_m"]
                        )
                        < 1e-6
                    )
            samples[key] = (raw, whole)
            rows.append(
                {
                    "id": key,
                    "zone": feature["zone"],
                    "geometry": checks,
                    "route": feature["route"],
                    "registered_raw": scores(raw, tails=tails),
                    "screened_whole_roof": scores(whole, tails=tails),
                    "outline_sites": contours,
                }
            )

    def group(rows):
        result = {
            "features": len(rows),
            "routes": dict(Counter(r["route"] for r in rows)),
            "closed_shells": sum(
                r["geometry"]["original_and_candidate_are_volumes"] for r in rows
            ),
        }
        pts = [v for r in rows for v in r["outline_sites"]]
        per_edge = {}
        for k, _, expected, value in pts:
            per_edge.setdefault(k, []).append(abs(value - expected))
        result["physical_outline"] = {
            "sites": len(pts),
            "edges": len(per_edge),
            "equal_edge_mae_m_each": float(
                np.mean([np.mean(v) for v in per_edge.values()])
            )
            if per_edge
            else None,
            "max_xy_difference_m": 0,
        }
        for i, label in enumerate(("registered_raw", "screened_whole_roof")):
            values = np.concatenate([samples[r["id"]][i] for r in rows])
            summary = scores(values, tails=tails)
            changed = [r for r in rows if r[label]["physically_changed"]["n"]]
            pair = [
                r[label]["physically_changed"]["mae_original_candidate_m"]
                for r in changed
            ]
            summary["parents_with_a_changed_observation"] = len(changed)
            if pair:
                pair = np.array(pair)
                summary["equal_changed_parent_mae_m"] = pair.mean(axis=0).tolist()
                dif = pair[:, 1] - pair[:, 0]
                summary["changed_parents_improved_over_005m"] = int(
                    (dif < -0.0501).sum()
                )
                summary["changed_parents_harmed_over_005m"] = int((dif > 0.0501).sum())
                if tails:
                    rng = np.random.default_rng(180)
                    bootstrap = np.mean(
                        rng.choice(dif, size=(4000, len(dif)), replace=True), axis=1
                    )
                    worst = int(np.argmax(dif))
                    best = int(np.argmin(dif))
                    summary["equal_parent_mean_difference_ci95_m"] = np.quantile(
                        bootstrap, [0.025, 0.975]
                    ).tolist()
                    summary["worst_changed_parent"] = {
                        "id": changed[worst]["id"],
                        "mean_absolute_error_change_m": float(dif[worst]),
                    }
                    summary["best_changed_parent"] = {
                        "id": changed[best]["id"],
                        "mean_absolute_error_change_m": float(dif[best]),
                    }
            result[label] = summary
        return result

    record = {
        "assembly": inspection,
        "construction": construction,
        "evaluated_flight": source["flights"]["evaluation_only_lidar"],
        "all": group(rows),
        "by_zone": {
            z: group([r for r in rows if r["zone"] == z])
            for z in sorted({r["zone"] for r in rows})
        },
        "features": rows,
    }
    write_json(report or HERE / "berkeley-shell.json", record)


if __name__ == "__main__":
    grade()
